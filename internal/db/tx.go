package db

import (
	"context"
	"database/sql"
	"strings"
)

const stuckTransactionError = "cannot start a transaction within a transaction"

// DefaultMaxIdleConns is the idle size of the app's single-connection SQLite
// pool. internal/app configures the pool with it and recovery restores it.
const DefaultMaxIdleConns = 1

// RecoverHook, when set (internal/app sets it to a log line), is called each
// time a stuck connection is healed so the event is visible in the log.
var RecoverHook func(err error)

// IsStuckTransaction reports whether err means the connection is still inside a
// SQLite transaction that database/sql believes has ended.
//
// That happens when a COMMIT or ROLLBACK fails inside the driver: database/sql
// returns the connection to the pool for any error other than
// driver.ErrBadConn, even though SQLite is still in the transaction. Because the
// app runs one pooled connection, every later BEGIN then fails with this
// message and the worker stops claiming jobs until the process restarts.
func IsStuckTransaction(err error) bool {
	if err == nil {
		return false
	}
	return strings.Contains(strings.ToLower(err.Error()), stuckTransactionError)
}

// DiscardIdle closes the pool's idle connections so a connection stuck inside
// an unfinished transaction cannot break later transactions, then restores the
// pool's idle size. Only connections database/sql already considers finished
// are closed, so live transactions are never interrupted.
func DiscardIdle(database *sql.DB, maxIdle int) {
	if database == nil {
		return
	}
	database.SetMaxIdleConns(0)
	database.SetMaxIdleConns(maxIdle)
}

// BeginTxRecovering starts a transaction. If the pool hands back a connection
// that is stuck inside an aborted transaction, it discards the idle connections
// and retries once; every other error is returned unchanged.
//
// Recovery reconnects, so it only makes sense for a file-backed database: on a
// ":memory:" DSN the retry would silently open a new empty database. Production
// always uses a file (internal/app).
func BeginTxRecovering(ctx context.Context, database *sql.DB, maxIdle int) (*sql.Tx, error) {
	tx, err := database.BeginTx(ctx, nil)
	if err == nil || !IsStuckTransaction(err) {
		return tx, err
	}
	if RecoverHook != nil {
		RecoverHook(err)
	}
	DiscardIdle(database, maxIdle)
	return database.BeginTx(ctx, nil)
}
