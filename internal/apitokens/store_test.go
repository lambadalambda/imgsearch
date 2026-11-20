package apitokens

import (
	"context"
	"database/sql"
	"errors"
	"path/filepath"
	"strings"
	"testing"

	_ "github.com/mattn/go-sqlite3"

	"imgsearch/internal/db"
)

func openTestDB(t *testing.T, path string) *sql.DB {
	t.Helper()
	conn, err := sql.Open("sqlite3", path)
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	// One connection, as in production; also required for ":memory:".
	conn.SetMaxOpenConns(1)
	t.Cleanup(func() { _ = conn.Close() })
	if err := db.RunMigrations(context.Background(), conn); err != nil {
		t.Fatalf("run migrations: %v", err)
	}
	return conn
}

func newTestStore(t *testing.T) (*Store, *sql.DB) {
	t.Helper()
	conn := openTestDB(t, ":memory:")
	store, err := NewStore(context.Background(), conn)
	if err != nil {
		t.Fatalf("new store: %v", err)
	}
	return store, conn
}

func TestStoreHasNoTokensAtFirst(t *testing.T) {
	store, _ := newTestStore(t)
	if store.Any() {
		t.Fatalf("a new library must have no tokens, so the API stays open")
	}
	if store.Valid("imgs_anything") {
		t.Fatalf("no token can be valid before one is created")
	}
}

func TestCreateReturnsTokenOnceAndStoresOnlyItsHash(t *testing.T) {
	store, conn := newTestStore(t)
	ctx := context.Background()

	plain, created, err := store.Create(ctx, "  agent  ")
	if err != nil {
		t.Fatalf("create: %v", err)
	}
	if !strings.HasPrefix(plain, "imgs_") || len(plain) < 40 {
		t.Fatalf("unexpected token format: %q", plain)
	}
	if created.Name != "agent" {
		t.Fatalf("name must be trimmed: %q", created.Name)
	}
	if strings.Contains(created.Hint, plain) || !strings.HasSuffix(created.Hint, plain[len(plain)-4:]) {
		t.Fatalf("hint must show only the end of the token: %q", created.Hint)
	}

	var stored string
	if err := conn.QueryRowContext(ctx, `SELECT token_hash || ' ' || hint || ' ' || name FROM api_tokens`).Scan(&stored); err != nil {
		t.Fatalf("read row: %v", err)
	}
	if strings.Contains(stored, plain) {
		t.Fatalf("the database must not hold the token itself")
	}

	if !store.Any() || !store.Valid(plain) {
		t.Fatalf("the new token must be valid")
	}
	if store.Valid(plain+"x") || store.Valid("") {
		t.Fatalf("other values must not be valid")
	}

	listed, err := store.List(ctx)
	if err != nil || len(listed) != 1 || listed[0].ID != created.ID || listed[0].Hint != created.Hint {
		t.Fatalf("list: %+v err=%v", listed, err)
	}
}

func TestCreateRejectsBlankAndLongNames(t *testing.T) {
	store, _ := newTestStore(t)
	for _, name := range []string{"", "   ", strings.Repeat("n", 101)} {
		if _, _, err := store.Create(context.Background(), name); !errors.Is(err, ErrInvalidName) {
			t.Fatalf("name %q: want ErrInvalidName, got %v", name, err)
		}
	}
}

func TestDeleteRevokesTokenAndReopensAPIWhenLast(t *testing.T) {
	store, _ := newTestStore(t)
	ctx := context.Background()
	first, firstToken, _ := mustCreate(t, store, "one")
	second, _, _ := mustCreate(t, store, "two")

	if err := store.Delete(ctx, firstToken.ID); err != nil {
		t.Fatalf("delete: %v", err)
	}
	if store.Valid(first) || !store.Valid(second) || !store.Any() {
		t.Fatalf("only the deleted token must stop working")
	}
	if err := store.Delete(ctx, firstToken.ID); !errors.Is(err, ErrNotFound) {
		t.Fatalf("second delete: want ErrNotFound, got %v", err)
	}
	listed, _ := store.List(ctx)
	if err := store.Delete(ctx, listed[0].ID); err != nil {
		t.Fatalf("delete last: %v", err)
	}
	if store.Any() {
		t.Fatalf("with no tokens the API is open again")
	}
}

func TestTokensAndCookieSecretSurviveRestart(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tokens.sqlite")
	ctx := context.Background()
	conn := openTestDB(t, path)
	store, err := NewStore(ctx, conn)
	if err != nil {
		t.Fatalf("new store: %v", err)
	}
	plain, _, _ := mustCreate(t, store, "agent")
	secret := store.CookieSecret()
	if len(secret) < 32 {
		t.Fatalf("cookie secret too short: %d", len(secret))
	}

	reopened, err := NewStore(ctx, openTestDB(t, path))
	if err != nil {
		t.Fatalf("reopen store: %v", err)
	}
	if !reopened.Valid(plain) {
		t.Fatalf("token must stay valid after a restart")
	}
	if reopened.CookieSecret() != secret {
		t.Fatalf("cookie secret must be stable, or open browser tabs lose access on restart")
	}
}

func TestValidRecordsLastUse(t *testing.T) {
	store, _ := newTestStore(t)
	ctx := context.Background()
	plain, _, _ := mustCreate(t, store, "agent")
	listed, _ := store.List(ctx)
	if listed[0].LastUsedAt != "" {
		t.Fatalf("unused token has no last use: %q", listed[0].LastUsedAt)
	}
	store.Valid(plain)
	store.pending.Wait()
	listed, _ = store.List(ctx)
	if listed[0].LastUsedAt == "" {
		t.Fatalf("a used token must show its last use")
	}
}

func mustCreate(t *testing.T, store *Store, name string) (string, Token, error) {
	t.Helper()
	plain, token, err := store.Create(context.Background(), name)
	if err != nil {
		t.Fatalf("create %q: %v", name, err)
	}
	return plain, token, nil
}
