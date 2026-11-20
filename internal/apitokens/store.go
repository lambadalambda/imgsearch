// Package apitokens stores the API tokens that the owner creates in Settings.
//
// With no tokens (and no startup API key) the API is open. The first token
// turns authentication on; deleting the last one turns it off again.
package apitokens

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"database/sql"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"
)

const (
	tokenPrefix      = "imgs_"
	tokenRandomBytes = 32
	maxNameLength    = 100
	// lastUseInterval limits last_used_at writes to one per token per interval.
	lastUseInterval     = time.Minute
	lastUseWriteTimeout = 2 * time.Second
)

var (
	ErrNotFound    = errors.New("apitokens: token not found")
	ErrInvalidName = errors.New("apitokens: name must have 1 to 100 characters")
)

// Token is the stored record. It never contains the token itself.
type Token struct {
	ID         int64  `json:"id"`
	Name       string `json:"name"`
	Hint       string `json:"hint"`
	CreatedAt  string `json:"created_at"`
	LastUsedAt string `json:"last_used_at,omitempty"`
}

// Store keeps the token hashes in memory so request authentication does not
// query the database. It is the only writer of the api_tokens table: the
// hashes load once, so a second HTTP process on the same data directory
// would not see a token that this process creates or deletes.
type Store struct {
	db           *sql.DB
	cookieSecret string

	mu       sync.RWMutex
	hashes   map[string]int64
	lastUsed map[int64]time.Time
	// pending counts last-use writes in flight, so tests can wait for them.
	pending sync.WaitGroup
}

func NewStore(ctx context.Context, db *sql.DB) (*Store, error) {
	s := &Store{db: db, hashes: map[string]int64{}, lastUsed: map[int64]time.Time{}}
	secret, err := loadOrCreateCookieSecret(ctx, db)
	if err != nil {
		return nil, err
	}
	s.cookieSecret = secret

	rows, err := db.QueryContext(ctx, `SELECT id, token_hash FROM api_tokens`)
	if err != nil {
		return nil, fmt.Errorf("load api tokens: %w", err)
	}
	defer rows.Close()
	for rows.Next() {
		var id int64
		var hash string
		if err := rows.Scan(&id, &hash); err != nil {
			return nil, fmt.Errorf("scan api token: %w", err)
		}
		s.hashes[hash] = id
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("load api tokens: %w", err)
	}
	return s, nil
}

func loadOrCreateCookieSecret(ctx context.Context, db *sql.DB) (string, error) {
	generated, err := randomString(tokenRandomBytes)
	if err != nil {
		return "", err
	}
	if _, err := db.ExecContext(ctx, `INSERT OR IGNORE INTO api_auth(id, cookie_secret) VALUES (1, ?)`, generated); err != nil {
		return "", fmt.Errorf("store cookie secret: %w", err)
	}
	var secret string
	if err := db.QueryRowContext(ctx, `SELECT cookie_secret FROM api_auth WHERE id = 1`).Scan(&secret); err != nil {
		return "", fmt.Errorf("load cookie secret: %w", err)
	}
	return secret, nil
}

// CookieSecret signs the browser cookie. It is stable for a data directory.
func (s *Store) CookieSecret() string { return s.cookieSecret }

// Any reports whether at least one token exists, which makes authentication required.
func (s *Store) Any() bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.hashes) > 0
}

// Valid reports whether token is a current API token and records its use.
func (s *Store) Valid(token string) bool {
	token = strings.TrimSpace(token)
	if !strings.HasPrefix(token, tokenPrefix) {
		return false
	}
	// A map lookup by hash is safe here: the tokens are random and the hash
	// of a guess reveals nothing about a stored hash.
	hash := hashToken(token)
	s.mu.Lock()
	id, ok := s.hashes[hash]
	record := ok && time.Since(s.lastUsed[id]) >= lastUseInterval
	if record {
		s.lastUsed[id] = time.Now()
	}
	s.mu.Unlock()
	if record {
		// Best effort and off the request path: the database has one
		// connection, and a busy worker must not delay or reject a valid token.
		s.pending.Add(1)
		go func() {
			defer s.pending.Done()
			ctx, cancel := context.WithTimeout(context.Background(), lastUseWriteTimeout)
			defer cancel()
			_, _ = s.db.ExecContext(ctx, `UPDATE api_tokens SET last_used_at = datetime('now') WHERE id = ?`, id)
		}()
	}
	return ok
}

// Create makes a new token. The returned string is the only copy of the token.
func (s *Store) Create(ctx context.Context, name string) (string, Token, error) {
	name = strings.TrimSpace(name)
	if name == "" || len([]rune(name)) > maxNameLength {
		return "", Token{}, ErrInvalidName
	}
	random, err := randomString(tokenRandomBytes)
	if err != nil {
		return "", Token{}, err
	}
	plain := tokenPrefix + random
	hash := hashToken(plain)
	hint := tokenPrefix + "…" + plain[len(plain)-4:]

	var token Token
	err = s.db.QueryRowContext(ctx,
		`INSERT INTO api_tokens(name, token_hash, hint) VALUES (?, ?, ?) RETURNING id, name, hint, created_at`,
		name, hash, hint,
	).Scan(&token.ID, &token.Name, &token.Hint, &token.CreatedAt)
	if err != nil {
		return "", Token{}, fmt.Errorf("create api token: %w", err)
	}
	s.mu.Lock()
	s.hashes[hash] = token.ID
	s.mu.Unlock()
	return plain, token, nil
}

func (s *Store) List(ctx context.Context) ([]Token, error) {
	rows, err := s.db.QueryContext(ctx, `SELECT id, name, hint, created_at, COALESCE(last_used_at, '') FROM api_tokens ORDER BY id`)
	if err != nil {
		return nil, fmt.Errorf("list api tokens: %w", err)
	}
	defer rows.Close()
	tokens := []Token{}
	for rows.Next() {
		var token Token
		if err := rows.Scan(&token.ID, &token.Name, &token.Hint, &token.CreatedAt, &token.LastUsedAt); err != nil {
			return nil, fmt.Errorf("scan api token: %w", err)
		}
		tokens = append(tokens, token)
	}
	return tokens, rows.Err()
}

// Delete revokes a token at once.
func (s *Store) Delete(ctx context.Context, id int64) error {
	result, err := s.db.ExecContext(ctx, `DELETE FROM api_tokens WHERE id = ?`, id)
	if err != nil {
		return fmt.Errorf("delete api token: %w", err)
	}
	if affected, _ := result.RowsAffected(); affected == 0 {
		return ErrNotFound
	}
	s.mu.Lock()
	for hash, tokenID := range s.hashes {
		if tokenID == id {
			delete(s.hashes, hash)
		}
	}
	delete(s.lastUsed, id)
	s.mu.Unlock()
	return nil
}

func hashToken(token string) string {
	sum := sha256.Sum256([]byte(token))
	return hex.EncodeToString(sum[:])
}

func randomString(n int) (string, error) {
	buf := make([]byte, n)
	if _, err := rand.Read(buf); err != nil {
		return "", fmt.Errorf("generate random value: %w", err)
	}
	return base64.RawURLEncoding.EncodeToString(buf), nil
}
