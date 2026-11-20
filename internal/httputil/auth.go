package httputil

import (
	"crypto/hmac"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"net/http"
	"net/url"
	"strings"
)

const (
	APIKeyHeaderName = "X-Imgsearch-API-Key"
	APIKeyCookieName = "imgsearch_api_key"
	apiKeyCookieSalt = "imgsearch-api-cookie-v1"
	// uiDocumentPath is the only path that serves the UI shell.
	uiDocumentPath = "/"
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
		// The key is part of the signed value, so a new startup key makes
		// the cookies of the old key invalid.
		auth.cookieValue = apiKeyCookieValue(secret + "\x00" + apiKey)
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
		if !isProtectedPath(r.URL.Path) {
			next.ServeHTTP(w, r)
			return
		}
		// A request that a browser sends for another website is refused, also
		// while the API is open: otherwise any page that the owner visits could
		// upload, start jobs or create tokens on this server. A client that
		// sends a valid key or token chose to make the request and may pass.
		if isCrossSiteBrowserRequest(r) && !a.hasValidHeaderCredential(r) {
			WriteJSONError(w, http.StatusForbidden, "cross-site request refused")
			return
		}
		if !a.Required() || a.authorized(r) {
			next.ServeHTTP(w, r)
			return
		}
		WriteJSONError(w, http.StatusUnauthorized, "unauthorized")
	})
}

func (a *APIAuth) hasValidHeaderCredential(r *http.Request) bool {
	token := requestAPIKeyToken(r)
	if token == "" {
		return false
	}
	return secureTokenEqual(token, a.apiKey) || (a.tokens != nil && a.tokens.Valid(token))
}

func (a *APIAuth) authorized(r *http.Request) bool {
	return a.hasValidHeaderCredential(r) || secureTokenEqual(requestAPIKeyCookieToken(r), a.cookieValue)
}

// isCrossSiteBrowserRequest reports whether a browser sent the request on
// behalf of a page from another origin. Current browsers say so in
// Sec-Fetch-Site; for older ones the Origin header is compared with the
// Host. Scripts, agents and curl send neither header.
func isCrossSiteBrowserRequest(r *http.Request) bool {
	if site := strings.ToLower(strings.TrimSpace(r.Header.Get("Sec-Fetch-Site"))); site != "" {
		// "none" is a navigation that the user started, for example a typed address.
		return site != "same-origin" && site != "none"
	}
	origin := strings.TrimSpace(r.Header.Get("Origin"))
	if origin == "" {
		return false
	}
	parsed, err := url.Parse(origin)
	return err != nil || !strings.EqualFold(parsed.Host, r.Host)
}

// MintCookie gives every load of the UI document the auth cookie. It does
// this also while the API is open, so an open browser tab keeps working when
// the first token is created. Other open paths (health check, API reference,
// assets) do not hand out the cookie.
func (a *APIAuth) MintCookie(next http.Handler) http.Handler {
	if a.cookieValue == "" {
		return next
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == uiDocumentPath {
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
