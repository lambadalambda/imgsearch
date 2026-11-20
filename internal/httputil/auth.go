package httputil

import (
	"crypto/hmac"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"net/http"
	"strings"
)

const (
	APIKeyHeaderName = "X-Imgsearch-API-Key"
	APIKeyCookieName = "imgsearch_api_key"
	apiKeyCookieSalt = "imgsearch-api-cookie-v1"
)

// TokenVerifier is the set of API tokens that the owner created in Settings.
type TokenVerifier interface {
	// Any reports whether at least one token exists.
	Any() bool
	// Valid reports whether token is one of them.
	Valid(token string) bool
}

// APIAuthConfig describes who may use /api and /media.
//
// With no APIKey and no tokens the API is open. An APIKey (set at startup) or
// any token makes a credential necessary: the key, a token, or the cookie
// that every page load of the UI receives.
type APIAuthConfig struct {
	APIKey string
	Tokens TokenVerifier
	// CookieSecret signs the browser cookie. If empty, APIKey is used; with
	// neither, no cookie is minted.
	CookieSecret string
}

type APIAuth struct {
	apiKey      string
	tokens      TokenVerifier
	cookieValue string
}

func NewAPIAuth(cfg APIAuthConfig) *APIAuth {
	apiKey := strings.TrimSpace(cfg.APIKey)
	secret := strings.TrimSpace(cfg.CookieSecret)
	if secret == "" {
		secret = apiKey
	}
	auth := &APIAuth{apiKey: apiKey, tokens: cfg.Tokens}
	if secret != "" {
		auth.cookieValue = apiKeyCookieValue(secret)
	}
	return auth
}

// Required reports whether requests need a credential now. It can change
// while the server runs, when the first token is created or the last deleted.
func (a *APIAuth) Required() bool {
	return a.apiKey != "" || (a.tokens != nil && a.tokens.Any())
}

// Require guards the protected paths.
func (a *APIAuth) Require(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !isProtectedPath(r.URL.Path) || !a.Required() || a.authorized(r) {
			next.ServeHTTP(w, r)
			return
		}
		WriteJSONError(w, http.StatusUnauthorized, "unauthorized")
	})
}

func (a *APIAuth) authorized(r *http.Request) bool {
	if token := requestAPIKeyToken(r); token != "" {
		if secureTokenEqual(token, a.apiKey) || (a.tokens != nil && a.tokens.Valid(token)) {
			return true
		}
	}
	return secureTokenEqual(requestAPIKeyCookieToken(r), a.cookieValue)
}

// MintCookie gives every page load of the UI the auth cookie. It does this
// also while the API is open, so an open browser tab keeps working when the
// first token is created.
func (a *APIAuth) MintCookie(next http.Handler) http.Handler {
	if a.cookieValue == "" {
		return next
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !isProtectedPath(r.URL.Path) {
			http.SetCookie(w, &http.Cookie{
				Name:     APIKeyCookieName,
				Value:    a.cookieValue,
				Path:     "/",
				HttpOnly: true,
				SameSite: http.SameSiteStrictMode,
				Secure:   r.TLS != nil,
			})
		}
		next.ServeHTTP(w, r)
	})
}

// NewAPIAuthMiddleware guards the protected paths with a startup key only.
// An empty key leaves them open.
func NewAPIAuthMiddleware(apiKey string) func(http.Handler) http.Handler {
	return NewAPIAuth(APIAuthConfig{APIKey: apiKey}).Require
}

// NewAPIKeyCookieMiddleware mints the cookie for a startup key only.
func NewAPIKeyCookieMiddleware(apiKey string) func(http.Handler) http.Handler {
	return NewAPIAuth(APIAuthConfig{APIKey: apiKey}).MintCookie
}

func requestAPIKeyToken(r *http.Request) string {
	authorization := strings.TrimSpace(r.Header.Get("Authorization"))
	if strings.HasPrefix(strings.ToLower(authorization), "bearer ") {
		bearerToken := strings.TrimSpace(authorization[len("Bearer "):])
		if bearerToken != "" {
			return bearerToken
		}
	}

	headerToken := strings.TrimSpace(r.Header.Get(APIKeyHeaderName))
	if headerToken != "" {
		return headerToken
	}

	return ""
}

func requestAPIKeyCookieToken(r *http.Request) string {
	if cookie, err := r.Cookie(APIKeyCookieName); err == nil {
		return strings.TrimSpace(cookie.Value)
	}
	return ""
}

func apiKeyCookieValue(apiKey string) string {
	mac := hmac.New(sha256.New, []byte(apiKey))
	_, _ = mac.Write([]byte(apiKeyCookieSalt))
	return base64.RawURLEncoding.EncodeToString(mac.Sum(nil))
}

func secureTokenEqual(token string, expected string) bool {
	if strings.TrimSpace(token) == "" || strings.TrimSpace(expected) == "" {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(token), []byte(expected)) == 1
}

// isProtectedPath reports whether a request path requires API key or cookie
// auth. Both the JSON API and the stored media files sit behind the same
// trust boundary; only the UI shell and its static assets are open, because
// loading them is what mints the auth cookie for browsers.
func isProtectedPath(path string) bool {
	return hasPathPrefix(path, "/api") || hasPathPrefix(path, "/media")
}

func hasPathPrefix(path string, prefix string) bool {
	return path == prefix || strings.HasPrefix(path, prefix+"/")
}
