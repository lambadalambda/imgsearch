package main

import (
	"context"
	"database/sql"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	_ "github.com/mattn/go-sqlite3"

	"imgsearch/internal/apitokens"
	"imgsearch/internal/app"
	"imgsearch/internal/db"
	"imgsearch/internal/vectorindex/bruteforce"
)

type fakeHTTPEmbedder struct{}

func (fakeHTTPEmbedder) EmbedText(context.Context, string) ([]float32, error) {
	return []float32{1, 0}, nil
}
func (fakeHTTPEmbedder) EmbedImage(context.Context, string) ([]float32, error) {
	return []float32{1, 0}, nil
}

func newTestRuntimeMux(t *testing.T, dataDir string) http.Handler {
	t.Helper()
	sqlDB, err := sql.Open("sqlite3", ":memory:")
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	dataRuntime := &app.DataRuntime{DB: sqlDB, DBPath: ":memory:", Index: bruteforce.NewIndex(sqlDB), VectorBackend: "bruteforce"}
	if err := app.Bootstrap(context.Background(), sqlDB, func(context.Context, *sql.DB) error { return nil }); err != nil {
		_ = dataRuntime.Close()
		t.Fatalf("bootstrap: %v", err)
	}
	runtime, err := app.NewRuntime(app.RuntimeOptions{
		Data:                 dataRuntime,
		DataDir:              dataDir,
		ModelID:              1,
		Embedder:             fakeHTTPEmbedder{},
		Index:                dataRuntime.Index,
		WorkerLeaseDuration:  30 * time.Second,
		WorkerRetryBaseDelay: 5 * time.Second,
		LiveInterval:         2 * time.Second,
		LiveImagesLimit:      120,
	})
	if err != nil {
		_ = dataRuntime.Close()
		t.Fatalf("new runtime: %v", err)
	}
	t.Cleanup(func() { _ = runtime.Close() })
	return runtime.Mux
}

func newUnavailableAPIHandler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/live", func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "unavailable", http.StatusServiceUnavailable)
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	})
	return mux
}

func TestServerMuxServesUIAndMedia(t *testing.T) {
	dataDir := t.TempDir()
	imagesDir := filepath.Join(dataDir, "images")
	if err := os.MkdirAll(imagesDir, 0o755); err != nil {
		t.Fatalf("mkdir images dir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(imagesDir, "probe.txt"), []byte("probe"), 0o644); err != nil {
		t.Fatalf("write probe file: %v", err)
	}

	mux := newTestRuntimeMux(t, dataDir)

	rootReq := httptest.NewRequest(http.MethodGet, "/", nil)
	rootRR := httptest.NewRecorder()
	mux.ServeHTTP(rootRR, rootReq)
	if rootRR.Code != http.StatusOK {
		t.Fatalf("root status: got=%d want=%d", rootRR.Code, http.StatusOK)
	}
	if !strings.Contains(rootRR.Body.String(), "<title>imgsearch</title>") {
		t.Fatalf("expected title in root html")
	}

	mediaReq := httptest.NewRequest(http.MethodGet, "/media/images/probe.txt", nil)
	mediaRR := httptest.NewRecorder()
	mux.ServeHTTP(mediaRR, mediaReq)
	if mediaRR.Code != http.StatusOK {
		t.Fatalf("media status: got=%d want=%d body=%s", mediaRR.Code, http.StatusOK, mediaRR.Body.String())
	}
	if mediaRR.Body.String() != "probe" {
		t.Fatalf("unexpected media body: %q", mediaRR.Body.String())
	}

	healthReq := httptest.NewRequest(http.MethodGet, "/healthz", nil)
	healthRR := httptest.NewRecorder()
	mux.ServeHTTP(healthRR, healthReq)
	if healthRR.Code != http.StatusOK {
		t.Fatalf("health status: got=%d want=%d", healthRR.Code, http.StatusOK)
	}
	if strings.TrimSpace(healthRR.Body.String()) != "ok" {
		t.Fatalf("unexpected health body: %q", healthRR.Body.String())
	}

}

func TestServerMuxAPIRoutesRequireTokenWhenConfigured(t *testing.T) {
	h := withAPISecurity(newUnavailableAPIHandler(), "secret-token", nil)

	unauthReq := httptest.NewRequest(http.MethodGet, "/api/live", nil)
	unauthRR := httptest.NewRecorder()
	h.ServeHTTP(unauthRR, unauthReq)
	if unauthRR.Code != http.StatusUnauthorized {
		t.Fatalf("unauthorized status: got=%d want=%d body=%s", unauthRR.Code, http.StatusUnauthorized, unauthRR.Body.String())
	}

	unauthWSReq := httptest.NewRequest(http.MethodGet, "/api/live", nil)
	unauthWSReq.Header.Set("Connection", "Upgrade")
	unauthWSReq.Header.Set("Upgrade", "websocket")
	unauthWSReq.Header.Set("Sec-WebSocket-Version", "13")
	unauthWSReq.Header.Set("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ==")
	unauthWSRR := httptest.NewRecorder()
	h.ServeHTTP(unauthWSRR, unauthWSReq)
	if unauthWSRR.Code != http.StatusUnauthorized {
		t.Fatalf("unauthorized websocket status: got=%d want=%d body=%s", unauthWSRR.Code, http.StatusUnauthorized, unauthWSRR.Body.String())
	}

	authReq := httptest.NewRequest(http.MethodGet, "/api/live", nil)
	authReq.Header.Set("X-Imgsearch-API-Key", "secret-token")
	authRR := httptest.NewRecorder()
	h.ServeHTTP(authRR, authReq)
	if authRR.Code != http.StatusServiceUnavailable {
		t.Fatalf("authorized status should reach handler: got=%d want=%d body=%s", authRR.Code, http.StatusServiceUnavailable, authRR.Body.String())
	}
}

func TestServerMuxWebRequestsSetAuthCookieWhenConfigured(t *testing.T) {
	h := withAPISecurity(newUnavailableAPIHandler(), "secret-token", nil)

	rootReq := httptest.NewRequest(http.MethodGet, "/", nil)
	rootRR := httptest.NewRecorder()
	h.ServeHTTP(rootRR, rootReq)
	if rootRR.Code != http.StatusOK {
		t.Fatalf("root status: got=%d want=%d", rootRR.Code, http.StatusOK)
	}
	setCookie := rootRR.Header().Get("Set-Cookie")
	if !strings.Contains(setCookie, "imgsearch_api_key=") {
		t.Fatalf("expected auth cookie, got %q", setCookie)
	}

	apiReq := httptest.NewRequest(http.MethodGet, "/api/live", nil)
	for _, c := range rootRR.Result().Cookies() {
		apiReq.AddCookie(c)
	}
	apiRR := httptest.NewRecorder()
	h.ServeHTTP(apiRR, apiReq)
	if apiRR.Code != http.StatusServiceUnavailable {
		t.Fatalf("cookie-auth status should reach handler: got=%d want=%d body=%s", apiRR.Code, http.StatusServiceUnavailable, apiRR.Body.String())
	}
}

func TestServerMuxDoesNotRequireTokenWhenNotConfigured(t *testing.T) {
	h := withAPISecurity(newUnavailableAPIHandler(), "", nil)

	req := httptest.NewRequest(http.MethodGet, "/api/live", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusServiceUnavailable {
		t.Fatalf("status should reach handler without auth configured: got=%d want=%d body=%s", rr.Code, http.StatusServiceUnavailable, rr.Body.String())
	}
}

func TestAPIExposureWarnings(t *testing.T) {
	for _, c := range []struct {
		name       string
		addr       string
		credential bool
		want       []string
	}{
		{"open on loopback is a notice", "127.0.0.1:8080", false, []string{"API is open"}},
		{"closed on loopback is quiet", "localhost:8080", true, nil},
		{"open on all interfaces is a warning", "0.0.0.0:8080", false, []string{"WARNING: API is open on 0.0.0.0:8080", "WARNING: the UI gives each visitor a cookie"}},
		{"closed on all interfaces still warns about the UI cookie", ":8080", true, []string{"WARNING: the UI gives each visitor a cookie"}},
		{"ipv6 loopback is loopback", "[::1]:8080", true, nil},
	} {
		got := apiExposureWarnings(c.addr, c.credential)
		if len(got) != len(c.want) {
			t.Fatalf("%s: got %d warnings %q, want %d", c.name, len(got), got, len(c.want))
		}
		for i, prefix := range c.want {
			if !strings.HasPrefix(got[i], prefix) {
				t.Fatalf("%s: warning %d = %q, want prefix %q", c.name, i, got[i], prefix)
			}
		}
	}
}

func TestConfiguredHTTPServerUsesSafeTimeoutDefaults(t *testing.T) {
	h := http.NewServeMux()
	server := configuredHTTPServer("127.0.0.1:8080", h)

	if server.Addr != "127.0.0.1:8080" {
		t.Fatalf("addr: got=%q", server.Addr)
	}
	if server.Handler != h {
		t.Fatalf("expected configured handler to be installed")
	}
	if server.ReadHeaderTimeout != defaultHTTPReadHeaderTimeout {
		t.Fatalf("read header timeout: got=%s want=%s", server.ReadHeaderTimeout, defaultHTTPReadHeaderTimeout)
	}
	if server.ReadTimeout != defaultHTTPReadTimeout {
		t.Fatalf("read timeout: got=%s want=%s", server.ReadTimeout, defaultHTTPReadTimeout)
	}
	if server.WriteTimeout != defaultHTTPWriteTimeout {
		t.Fatalf("write timeout: got=%s want=%s", server.WriteTimeout, defaultHTTPWriteTimeout)
	}
	if server.IdleTimeout != defaultHTTPIdleTimeout {
		t.Fatalf("idle timeout: got=%s want=%s", server.IdleTimeout, defaultHTTPIdleTimeout)
	}
	if server.MaxHeaderBytes != defaultHTTPMaxHeaderBytes {
		t.Fatalf("max header bytes: got=%d want=%d", server.MaxHeaderBytes, defaultHTTPMaxHeaderBytes)
	}
}

func TestServeHTTPWithShutdownReturnsAfterContextCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	server := configuredHTTPServer("127.0.0.1:0", http.NewServeMux())

	done := make(chan error, 1)
	go func() {
		done <- serveHTTPWithShutdown(ctx, server)
	}()

	time.Sleep(10 * time.Millisecond)
	cancel()

	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("serve with shutdown: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatalf("server shutdown did not complete after context cancellation")
	}
}

func TestServeHTTPWithShutdownReturnsListenError(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	defer func() { _ = listener.Close() }()

	server := configuredHTTPServer(listener.Addr().String(), http.NewServeMux())
	err = serveHTTPWithShutdown(context.Background(), server)
	if err == nil {
		t.Fatalf("expected listen error for already-bound address")
	}
}

func TestHTTPServerTimeoutConstantsAreSane(t *testing.T) {
	if defaultHTTPReadHeaderTimeout <= 0 {
		t.Fatalf("read header timeout must be positive: got=%s", defaultHTTPReadHeaderTimeout)
	}
	if defaultHTTPReadTimeout <= 0 {
		t.Fatalf("read timeout must be positive: got=%s", defaultHTTPReadTimeout)
	}
	if defaultHTTPReadTimeout < defaultHTTPReadHeaderTimeout {
		t.Fatalf("read timeout must be >= read header timeout: read=%s readHeader=%s", defaultHTTPReadTimeout, defaultHTTPReadHeaderTimeout)
	}
	if defaultHTTPWriteTimeout <= 0 {
		t.Fatalf("write timeout must be positive: got=%s", defaultHTTPWriteTimeout)
	}
	if defaultHTTPIdleTimeout <= 0 {
		t.Fatalf("idle timeout must be positive: got=%s", defaultHTTPIdleTimeout)
	}
	if defaultHTTPMaxHeaderBytes <= 0 {
		t.Fatalf("max header bytes must be positive: got=%d", defaultHTTPMaxHeaderBytes)
	}
}

func TestResolveAPIKeyIsEmptyWhenUnset(t *testing.T) {
	if apiKey := resolveAPIKey("   "); apiKey != "" {
		t.Fatalf("an unset api key must leave the API open: got=%q", apiKey)
	}
	if apiKey := resolveAPIKey(" secret-token "); apiKey != "secret-token" {
		t.Fatalf("api key: got=%q want=%q", apiKey, "secret-token")
	}
}

// The API is open by default. The first token from Settings closes it for
// clients without a credential; the UI keeps working through its cookie.
func TestServerMuxOpensByDefaultAndLocksWithFirstToken(t *testing.T) {
	conn, err := sql.Open("sqlite3", ":memory:")
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	t.Cleanup(func() { _ = conn.Close() })
	if err := db.RunMigrations(context.Background(), conn); err != nil {
		t.Fatalf("run migrations: %v", err)
	}
	tokens, err := apitokens.NewStore(context.Background(), conn)
	if err != nil {
		t.Fatalf("token store: %v", err)
	}
	h := withAPISecurity(newUnavailableAPIHandler(), "", tokens)
	call := func(path string, prepare func(*http.Request)) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodGet, path, nil)
		if prepare != nil {
			prepare(req)
		}
		rr := httptest.NewRecorder()
		h.ServeHTTP(rr, req)
		return rr
	}

	if rr := call("/api/live", nil); rr.Code != http.StatusServiceUnavailable {
		t.Fatalf("open API must reach the handler: got=%d", rr.Code)
	}
	pageCookies := call("/", nil).Result().Cookies()
	if len(pageCookies) != 1 {
		t.Fatalf("page load must mint one cookie while the API is open: %+v", pageCookies)
	}

	token, _, err := tokens.Create(context.Background(), "agent")
	if err != nil {
		t.Fatalf("create token: %v", err)
	}
	if rr := call("/api/live", nil); rr.Code != http.StatusUnauthorized {
		t.Fatalf("a token must close the API: got=%d", rr.Code)
	}
	if rr := call("/api/live", func(r *http.Request) { r.Header.Set("Authorization", "Bearer "+token) }); rr.Code != http.StatusServiceUnavailable {
		t.Fatalf("the token must give access: got=%d", rr.Code)
	}
	if rr := call("/api/live", func(r *http.Request) { r.AddCookie(pageCookies[0]) }); rr.Code != http.StatusServiceUnavailable {
		t.Fatalf("a browser tab from before the token must keep access: got=%d", rr.Code)
	}
	if rr := call("/llms.txt", nil); rr.Code == http.StatusUnauthorized {
		t.Fatalf("the API reference must stay open")
	}
}
