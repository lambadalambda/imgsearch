package httputil

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestAPIAuthMiddlewareAllowsNonAPIRequests(t *testing.T) {
	h := NewAPIAuthMiddleware("secret-token")(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	}))

	req := httptest.NewRequest(http.MethodGet, "/", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusNoContent {
		t.Fatalf("status: got=%d want=%d", rr.Code, http.StatusNoContent)
	}
}

func TestAPIAuthMiddlewareRejectsUnauthorizedAPIRequests(t *testing.T) {
	h := NewAPIAuthMiddleware("secret-token")(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	}))

	req := httptest.NewRequest(http.MethodGet, "/api/live", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusUnauthorized {
		t.Fatalf("status: got=%d want=%d body=%s", rr.Code, http.StatusUnauthorized, rr.Body.String())
	}
}

func TestAPIAuthMiddlewareAcceptsCookieToken(t *testing.T) {
	h := NewAPIAuthMiddleware("secret-token")(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	}))

	req := httptest.NewRequest(http.MethodGet, "/api/live", nil)
	req.AddCookie(&http.Cookie{Name: APIKeyCookieName, Value: NewAPIAuth(APIAuthConfig{APIKey: "secret-token"}).cookieValue})
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusNoContent {
		t.Fatalf("status: got=%d want=%d", rr.Code, http.StatusNoContent)
	}
}

func TestAPIAuthMiddlewareAcceptsBearerToken(t *testing.T) {
	h := NewAPIAuthMiddleware("secret-token")(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	}))

	req := httptest.NewRequest(http.MethodGet, "/api/live", nil)
	req.Header.Set("Authorization", "Bearer secret-token")
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusNoContent {
		t.Fatalf("status: got=%d want=%d body=%s", rr.Code, http.StatusNoContent, rr.Body.String())
	}
}

func TestAPIAuthMiddlewareRejectsInvalidToken(t *testing.T) {
	h := NewAPIAuthMiddleware("secret-token")(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	}))

	req := httptest.NewRequest(http.MethodGet, "/api/live", nil)
	req.Header.Set(APIKeyHeaderName, "wrong-token")
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusUnauthorized {
		t.Fatalf("status: got=%d want=%d", rr.Code, http.StatusUnauthorized)
	}
}

func TestAPIKeyCookieMiddlewareSetsCookieOnWebRequests(t *testing.T) {
	h := NewAPIKeyCookieMiddleware("secret-token")(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	}))

	webReq := httptest.NewRequest(http.MethodGet, "/", nil)
	webRR := httptest.NewRecorder()
	h.ServeHTTP(webRR, webReq)
	if webRR.Code != http.StatusNoContent {
		t.Fatalf("status: got=%d want=%d", webRR.Code, http.StatusNoContent)
	}
	if cookie := webRR.Header().Get("Set-Cookie"); cookie == "" {
		t.Fatalf("expected auth cookie on web request")
	}
	resp := webRR.Result()
	defer func() { _ = resp.Body.Close() }()
	cookies := resp.Cookies()
	if len(cookies) != 1 {
		t.Fatalf("cookie count: got=%d want=1", len(cookies))
	}
	if cookies[0].Name != APIKeyCookieName {
		t.Fatalf("cookie name: got=%q want=%q", cookies[0].Name, APIKeyCookieName)
	}
	if cookies[0].Value != NewAPIAuth(APIAuthConfig{APIKey: "secret-token"}).cookieValue {
		t.Fatalf("unexpected cookie value")
	}

	apiReq := httptest.NewRequest(http.MethodGet, "/api/live", nil)
	apiRR := httptest.NewRecorder()
	h.ServeHTTP(apiRR, apiReq)
	if apiRR.Header().Get("Set-Cookie") != "" {
		t.Fatalf("did not expect auth cookie to be set on api request")
	}
}

func TestAPIAuthMiddlewareDisabledWithoutToken(t *testing.T) {
	h := NewAPIAuthMiddleware("")(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	}))

	req := httptest.NewRequest(http.MethodGet, "/api/live", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)

	if rr.Code != http.StatusNoContent {
		t.Fatalf("status: got=%d want=%d", rr.Code, http.StatusNoContent)
	}
}

// withAPISecurity mirrors the production middleware chain in
// `cmd/imgsearch.withAPISecurity` so chained tests exercise the real order:
// API auth first, then cookie mint on the response.
func withAPISecurity(apiKey string, next http.Handler) http.Handler {
	h := NewAPIAuthMiddleware(apiKey)(next)
	h = NewAPIKeyCookieMiddleware(apiKey)(h)
	return h
}

// TestAPISecurityChainMintsCookieOnWebAndAcceptsItOnAPI is the regression
// test for issue #054: anyone who can reach the UI is intentionally trusted
// to use the API. A non-API request mints the auth cookie, and a subsequent
// same-origin API call carrying that cookie is accepted.
func TestAPISecurityChainMintsCookieOnWebAndAcceptsItOnAPI(t *testing.T) {
	h := withAPISecurity("secret-token", http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))

	webReq := httptest.NewRequest(http.MethodGet, "/", nil)
	webRR := httptest.NewRecorder()
	h.ServeHTTP(webRR, webReq)
	if webRR.Code != http.StatusOK {
		t.Fatalf("web status: got=%d want=%d", webRR.Code, http.StatusOK)
	}
	webResp := webRR.Result()
	defer func() { _ = webResp.Body.Close() }()
	webCookies := webResp.Cookies()
	if len(webCookies) != 1 {
		t.Fatalf("expected one cookie on web response, got %d", len(webCookies))
	}
	if webCookies[0].Name != APIKeyCookieName {
		t.Fatalf("web cookie name: got=%q want=%q", webCookies[0].Name, APIKeyCookieName)
	}

	apiReq := httptest.NewRequest(http.MethodGet, "/api/live", nil)
	apiReq.AddCookie(webCookies[0])
	apiRR := httptest.NewRecorder()
	h.ServeHTTP(apiRR, apiReq)
	if apiRR.Code != http.StatusOK {
		t.Fatalf("api status with cookie: got=%d want=%d body=%s", apiRR.Code, http.StatusOK, apiRR.Body.String())
	}
}

// TestAPISecurityChainAcceptsAPIHeaderAuthIndependentlyOfCookies ensures the
// API-header path (X-Imgsearch-API-Key / Authorization: Bearer) keeps working
// for scripts and importers that don't carry browser cookies.
func TestAPISecurityChainAcceptsAPIHeaderAuthIndependentlyOfCookies(t *testing.T) {
	h := withAPISecurity("secret-token", http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))

	bearerReq := httptest.NewRequest(http.MethodGet, "/api/live", nil)
	bearerReq.Header.Set("Authorization", "Bearer secret-token")
	bearerRR := httptest.NewRecorder()
	h.ServeHTTP(bearerRR, bearerReq)
	if bearerRR.Code != http.StatusOK {
		t.Fatalf("bearer status: got=%d want=%d body=%s", bearerRR.Code, http.StatusOK, bearerRR.Body.String())
	}

	headerReq := httptest.NewRequest(http.MethodGet, "/api/live", nil)
	headerReq.Header.Set(APIKeyHeaderName, "secret-token")
	headerRR := httptest.NewRecorder()
	h.ServeHTTP(headerRR, headerReq)
	if headerRR.Code != http.StatusOK {
		t.Fatalf("header status: got=%d want=%d body=%s", headerRR.Code, http.StatusOK, headerRR.Body.String())
	}
}

func TestAPIAuthMiddlewareGuardsMediaRoutes(t *testing.T) {
	h := NewAPIAuthMiddleware("secret-token")(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	}))

	for _, path := range []string{"/media/images/abc", "/media/videos/abc", "/media/images/", "/media"} {
		anon := httptest.NewRequest(http.MethodGet, path, nil)
		anonRR := httptest.NewRecorder()
		h.ServeHTTP(anonRR, anon)
		if anonRR.Code != http.StatusUnauthorized {
			t.Fatalf("%s anonymous status: got=%d want=%d", path, anonRR.Code, http.StatusUnauthorized)
		}
	}

	withHeader := httptest.NewRequest(http.MethodGet, "/media/images/abc", nil)
	withHeader.Header.Set(APIKeyHeaderName, "secret-token")
	headerRR := httptest.NewRecorder()
	h.ServeHTTP(headerRR, withHeader)
	if headerRR.Code != http.StatusNoContent {
		t.Fatalf("header status: got=%d want=%d", headerRR.Code, http.StatusNoContent)
	}

	withCookie := httptest.NewRequest(http.MethodGet, "/media/videos/abc", nil)
	withCookie.AddCookie(&http.Cookie{Name: APIKeyCookieName, Value: NewAPIAuth(APIAuthConfig{APIKey: "secret-token"}).cookieValue})
	cookieRR := httptest.NewRecorder()
	h.ServeHTTP(cookieRR, withCookie)
	if cookieRR.Code != http.StatusNoContent {
		t.Fatalf("cookie status: got=%d want=%d", cookieRR.Code, http.StatusNoContent)
	}
}

func TestAPIKeyCookieMiddlewareDoesNotMintCookieOnMediaRequests(t *testing.T) {
	h := NewAPIKeyCookieMiddleware("secret-token")(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	}))

	req := httptest.NewRequest(http.MethodGet, "/media/images/abc", nil)
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)
	if rr.Header().Get("Set-Cookie") != "" {
		t.Fatalf("did not expect auth cookie to be set on media request")
	}
}

type fakeTokens struct{ valid map[string]bool }

func (f fakeTokens) Any() bool               { return len(f.valid) > 0 }
func (f fakeTokens) Valid(token string) bool { return f.valid[token] }

func serveAuth(t *testing.T, auth *APIAuth, path string, prepare func(*http.Request)) *httptest.ResponseRecorder {
	t.Helper()
	h := auth.MintCookie(auth.Require(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	})))
	req := httptest.NewRequest(http.MethodGet, path, nil)
	if prepare != nil {
		prepare(req)
	}
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)
	return rr
}

func TestAPIAuthIsOpenWithoutKeyAndTokens(t *testing.T) {
	auth := NewAPIAuth(APIAuthConfig{Tokens: fakeTokens{}, CookieSecret: "install-secret"})
	if auth.Required() {
		t.Fatalf("no key and no tokens must leave the API open")
	}
	for _, path := range []string{"/api/images", "/media/images/a.jpg"} {
		if rr := serveAuth(t, auth, path, nil); rr.Code != http.StatusNoContent {
			t.Fatalf("%s: got=%d want open access", path, rr.Code)
		}
	}
}

func TestAPIAuthRequiresCredentialOnceATokenExists(t *testing.T) {
	auth := NewAPIAuth(APIAuthConfig{Tokens: fakeTokens{valid: map[string]bool{"imgs_good": true}}, CookieSecret: "install-secret"})
	if !auth.Required() {
		t.Fatalf("a token must turn authentication on")
	}
	if rr := serveAuth(t, auth, "/api/images", nil); rr.Code != http.StatusUnauthorized {
		t.Fatalf("no credential: got=%d want=401", rr.Code)
	}
	if rr := serveAuth(t, auth, "/api/images", func(r *http.Request) { r.Header.Set("Authorization", "Bearer imgs_bad") }); rr.Code != http.StatusUnauthorized {
		t.Fatalf("wrong token: got=%d want=401", rr.Code)
	}
	for name, prepare := range map[string]func(*http.Request){
		"bearer": func(r *http.Request) { r.Header.Set("Authorization", "Bearer imgs_good") },
		"header": func(r *http.Request) { r.Header.Set(APIKeyHeaderName, "imgs_good") },
	} {
		if rr := serveAuth(t, auth, "/api/images", prepare); rr.Code != http.StatusNoContent {
			t.Fatalf("%s token: got=%d want access", name, rr.Code)
		}
	}
}

func TestAPIAuthAcceptsStartupKeyAndTokensTogether(t *testing.T) {
	auth := NewAPIAuth(APIAuthConfig{APIKey: "startup-key", Tokens: fakeTokens{valid: map[string]bool{"imgs_good": true}}, CookieSecret: "install-secret"})
	for _, credential := range []string{"startup-key", "imgs_good"} {
		rr := serveAuth(t, auth, "/api/images", func(r *http.Request) { r.Header.Set(APIKeyHeaderName, credential) })
		if rr.Code != http.StatusNoContent {
			t.Fatalf("%s: got=%d want access", credential, rr.Code)
		}
	}
}

// The browser gets its cookie on every page load, also while the API is open.
// A tab that was open before the first token was created then keeps working.
func TestAPIAuthMintsCookieWhileOpenAndAcceptsItAfterLock(t *testing.T) {
	tokens := fakeTokens{valid: map[string]bool{}}
	auth := NewAPIAuth(APIAuthConfig{Tokens: tokens, CookieSecret: "install-secret"})
	page := serveAuth(t, auth, "/", nil)
	cookies := page.Result().Cookies()
	if len(cookies) != 1 || cookies[0].Name != APIKeyCookieName || !cookies[0].HttpOnly {
		t.Fatalf("page load must mint the auth cookie: %+v", cookies)
	}

	tokens.valid["imgs_new"] = true
	if rr := serveAuth(t, auth, "/api/images", nil); rr.Code != http.StatusUnauthorized {
		t.Fatalf("locked API without cookie: got=%d want=401", rr.Code)
	}
	if rr := serveAuth(t, auth, "/api/images", func(r *http.Request) { r.AddCookie(cookies[0]) }); rr.Code != http.StatusNoContent {
		t.Fatalf("locked API with the page cookie: got=%d want access", rr.Code)
	}
}

func TestAPIAuthCookieDependsOnInstallSecret(t *testing.T) {
	first := NewAPIAuth(APIAuthConfig{APIKey: "startup-key", CookieSecret: "secret-a"})
	second := NewAPIAuth(APIAuthConfig{APIKey: "startup-key", CookieSecret: "secret-b"})
	cookie := serveAuth(t, first, "/", nil).Result().Cookies()[0]
	if rr := serveAuth(t, second, "/api/images", func(r *http.Request) { r.AddCookie(cookie) }); rr.Code != http.StatusUnauthorized {
		t.Fatalf("a cookie from another install must not work: got=%d", rr.Code)
	}
}

// An open API must not let a website that the owner visits drive it from the
// owner's browser. Browsers mark such requests; scripts and agents do not.
func TestAPIAuthRefusesCrossSiteBrowserRequests(t *testing.T) {
	open := NewAPIAuth(APIAuthConfig{Tokens: fakeTokens{}, CookieSecret: "install-secret"})
	locked := NewAPIAuth(APIAuthConfig{Tokens: fakeTokens{valid: map[string]bool{"imgs_good": true}}, CookieSecret: "install-secret"})
	header := func(pairs ...string) func(*http.Request) {
		return func(r *http.Request) {
			for i := 0; i < len(pairs); i += 2 {
				r.Header.Set(pairs[i], pairs[i+1])
			}
		}
	}
	for _, c := range []struct {
		name    string
		auth    *APIAuth
		path    string
		prepare func(*http.Request)
		want    int
	}{
		{"script without browser headers", open, "/api/images", nil, http.StatusNoContent},
		{"the UI itself", open, "/api/images", header("Sec-Fetch-Site", "same-origin", "Origin", "http://example.com"), http.StatusNoContent},
		{"address typed by the user", open, "/media/images/a", header("Sec-Fetch-Site", "none"), http.StatusNoContent},
		{"another website", open, "/api/tokens", header("Sec-Fetch-Site", "cross-site", "Origin", "https://evil.example"), http.StatusForbidden},
		{"another local app on a different port", open, "/api/upload", header("Sec-Fetch-Site", "same-site"), http.StatusForbidden},
		{"image embedded by another website", open, "/media/images/a", header("Sec-Fetch-Site", "cross-site"), http.StatusForbidden},
		{"old browser, foreign Origin", open, "/api/tokens", header("Origin", "https://evil.example"), http.StatusForbidden},
		{"old browser, own Origin", open, "/api/tokens", header("Origin", "http://example.com"), http.StatusNoContent},
		{"cross-site with a guessed credential on an open API", open, "/api/tokens", header("Sec-Fetch-Site", "cross-site", "Authorization", "Bearer nope"), http.StatusForbidden},
		{"cross-site client with a real token", locked, "/api/images", header("Sec-Fetch-Site", "cross-site", "Authorization", "Bearer imgs_good"), http.StatusNoContent},
		{"pages outside the API are not affected", open, "/", header("Sec-Fetch-Site", "cross-site"), http.StatusNoContent},
	} {
		if rr := serveAuth(t, c.auth, c.path, c.prepare); rr.Code != c.want {
			t.Fatalf("%s: got=%d want=%d", c.name, rr.Code, c.want)
		}
	}
}

// Only the UI document hands out the cookie. Other open paths, such as the
// health check or the API reference, must not turn into a credential.
func TestAPIAuthMintsCookieOnlyOnTheUIDocument(t *testing.T) {
	auth := NewAPIAuth(APIAuthConfig{Tokens: fakeTokens{}, CookieSecret: "install-secret"})
	if cookies := serveAuth(t, auth, "/", nil).Result().Cookies(); len(cookies) != 1 {
		t.Fatalf("the UI document must mint the cookie: %+v", cookies)
	}
	for _, path := range []string{"/healthz", "/llms.txt", "/assets/app.js", "/favicon.ico", "/nope"} {
		if cookies := serveAuth(t, auth, path, nil).Result().Cookies(); len(cookies) != 0 {
			t.Fatalf("%s must not mint a cookie: %+v", path, cookies)
		}
	}
}

// A new startup key makes the cookies of the old key invalid.
func TestAPIAuthCookieFollowsStartupKey(t *testing.T) {
	old := NewAPIAuth(APIAuthConfig{APIKey: "old-key", CookieSecret: "install-secret"})
	current := NewAPIAuth(APIAuthConfig{APIKey: "new-key", CookieSecret: "install-secret"})
	cookie := serveAuth(t, old, "/", nil).Result().Cookies()[0]
	if rr := serveAuth(t, current, "/api/images", func(r *http.Request) { r.AddCookie(cookie) }); rr.Code != http.StatusUnauthorized {
		t.Fatalf("a cookie from before the key change must not work: got=%d", rr.Code)
	}
}
