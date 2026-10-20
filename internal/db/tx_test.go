package db

import (
	"context"
	"database/sql"
	"database/sql/driver"
	"errors"
	"fmt"
	"path/filepath"
	"sync/atomic"
	"testing"

	_ "github.com/mattn/go-sqlite3"
)

// openSingleConnDB mirrors production: one pooled connection, file-backed so a
// discarded connection can be reopened against the same data.
func openSingleConnDB(t *testing.T) *sql.DB {
	t.Helper()
	database, err := sql.Open("sqlite3", "file:"+filepath.Join(t.TempDir(), "test.sqlite")+"?_journal_mode=WAL&_busy_timeout=2000")
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	database.SetMaxOpenConns(1)
	database.SetMaxIdleConns(1)
	t.Cleanup(func() { _ = database.Close() })
	if _, err := database.Exec(`CREATE TABLE IF NOT EXISTS t(id INTEGER PRIMARY KEY)`); err != nil {
		t.Fatalf("create table: %v", err)
	}
	return database
}

// poisonConnection leaves the pooled connection inside a SQLite transaction
// that database/sql does not know about, which is the state an interrupted
// COMMIT leaves behind.
func poisonConnection(t *testing.T, database *sql.DB) {
	t.Helper()
	conn, err := database.Conn(context.Background())
	if err != nil {
		t.Fatalf("acquire conn: %v", err)
	}
	defer func() { _ = conn.Close() }()
	if err := conn.Raw(func(dc any) error {
		execer, ok := dc.(driver.Execer)
		if !ok {
			return fmt.Errorf("driver connection does not implement driver.Execer")
		}
		_, err := execer.Exec("BEGIN", nil)
		return err
	}); err != nil {
		t.Fatalf("begin behind database/sql: %v", err)
	}
}

func TestPoisonedConnectionBlocksLaterTransactions(t *testing.T) {
	database := openSingleConnDB(t)
	poisonConnection(t, database)

	tx, err := database.BeginTx(context.Background(), nil)
	if err == nil {
		_ = tx.Rollback()
		t.Fatal("expected the poisoned connection to reject a new transaction")
	}
	if !IsStuckTransaction(err) {
		t.Fatalf("expected a stuck-transaction error, got %v", err)
	}
}

func TestDiscardIdleRecoversPoisonedConnection(t *testing.T) {
	database := openSingleConnDB(t)
	poisonConnection(t, database)

	DiscardIdle(database, 1)

	tx, err := database.BeginTx(context.Background(), nil)
	if err != nil {
		t.Fatalf("transaction after discarding idle connections: %v", err)
	}
	if _, err := tx.Exec(`INSERT INTO t(id) VALUES(1)`); err != nil {
		t.Fatalf("insert: %v", err)
	}
	if err := tx.Commit(); err != nil {
		t.Fatalf("commit: %v", err)
	}
}

func TestBeginTxRecoversPoisonedConnectionOnce(t *testing.T) {
	database := openSingleConnDB(t)
	poisonConnection(t, database)

	tx, err := BeginTxRecovering(context.Background(), database, 1)
	if err != nil {
		t.Fatalf("BeginTx after poison: %v", err)
	}
	if _, err := tx.Exec(`INSERT INTO t(id) VALUES(2)`); err != nil {
		t.Fatalf("insert: %v", err)
	}
	if err := tx.Commit(); err != nil {
		t.Fatalf("commit: %v", err)
	}
}

// beginFailingDriver counts BEGIN attempts and always fails with a non-stuck
// error, so the test can prove no retry happens for unrelated failures.
type beginFailingDriver struct {
	attempts *int32
}

func (d beginFailingDriver) Open(string) (driver.Conn, error) {
	return fakeBeginConn{d.attempts}, nil
}

type fakeBeginConn struct {
	attempts *int32
}

func (c fakeBeginConn) Prepare(string) (driver.Stmt, error) { return nil, driver.ErrSkip }
func (c fakeBeginConn) Close() error                        { return nil }
func (c fakeBeginConn) Begin() (driver.Tx, error) {
	atomic.AddInt32(c.attempts, 1)
	return nil, errors.New("disk I/O error")
}

func TestBeginTxRecoveringDoesNotRetryUnrelatedErrors(t *testing.T) {
	var attempts int32
	sql.Register("begin-failing", beginFailingDriver{attempts: &attempts})
	database, err := sql.Open("begin-failing", "")
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer func() { _ = database.Close() }()

	if _, err := BeginTxRecovering(context.Background(), database, 1); err == nil {
		t.Fatal("expected the driver error to surface")
	}
	if got := atomic.LoadInt32(&attempts); got != 1 {
		t.Fatalf("expected exactly one BEGIN attempt for an unrelated error, got %d", got)
	}
}

func TestIsStuckTransactionIgnoresOtherErrors(t *testing.T) {
	if IsStuckTransaction(nil) {
		t.Fatal("nil is not a stuck transaction")
	}
	if IsStuckTransaction(fmt.Errorf("database is locked")) {
		t.Fatal("lock contention is not a stuck transaction")
	}
}
