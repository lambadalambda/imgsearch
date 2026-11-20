package apitokens

import (
	"encoding/json"
	"errors"
	"net/http"

	"imgsearch/internal/httputil"
)

const maxCreateBodyBytes = 4 << 10

// Handler serves the token endpoints for the Settings page.
type Handler struct {
	Store *Store
	// EnvKey is true when an API key was set at startup. Authentication is
	// then required also without tokens.
	EnvKey bool
}

type listResponse struct {
	Tokens       []Token `json:"tokens"`
	AuthRequired bool    `json:"auth_required"`
	EnvKey       bool    `json:"env_key"`
}

type createResponse struct {
	// Value is the full token. Only this response contains it.
	Value string `json:"token"`
	Token
}

// NewHandler serves GET and POST /api/tokens and DELETE /api/tokens/{id}.
func NewHandler(cfg *Handler) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/tokens", cfg.handleCollection)
	mux.HandleFunc("/api/tokens/", cfg.handleItem)
	return mux
}

func (h *Handler) ready(w http.ResponseWriter) bool {
	if h == nil || h.Store == nil {
		httputil.WriteJSONError(w, http.StatusServiceUnavailable, "token backend unavailable")
		return false
	}
	return true
}

func (h *Handler) handleCollection(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		if !h.ready(w) {
			return
		}
		tokens, err := h.Store.List(r.Context())
		if err != nil {
			httputil.WriteJSONError(w, http.StatusInternalServerError, "list tokens failed")
			return
		}
		httputil.WriteJSON(w, http.StatusOK, listResponse{Tokens: tokens, AuthRequired: h.EnvKey || h.Store.Any(), EnvKey: h.EnvKey})
	case http.MethodPost:
		if !h.ready(w) {
			return
		}
		var req struct {
			Name string `json:"name"`
		}
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxCreateBodyBytes)).Decode(&req); err != nil {
			httputil.WriteJSONError(w, http.StatusBadRequest, "request body must be JSON with a name")
			return
		}
		plain, token, err := h.Store.Create(r.Context(), req.Name)
		if errors.Is(err, ErrInvalidName) {
			httputil.WriteJSONError(w, http.StatusBadRequest, "name must have 1 to 100 characters")
			return
		}
		if err != nil {
			httputil.WriteJSONError(w, http.StatusInternalServerError, "create token failed")
			return
		}
		httputil.WriteJSON(w, http.StatusCreated, createResponse{Value: plain, Token: token})
	default:
		httputil.WriteMethodNotAllowed(w, http.MethodGet, http.MethodPost)
	}
}

func (h *Handler) handleItem(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodDelete {
		httputil.WriteMethodNotAllowed(w, http.MethodDelete)
		return
	}
	if !h.ready(w) {
		return
	}
	id, err := httputil.ParseItemIDPath(r.URL.Path, "/api/tokens/")
	if err != nil || id <= 0 {
		httputil.WriteJSONError(w, http.StatusBadRequest, "invalid token id")
		return
	}
	switch err := h.Store.Delete(r.Context(), id); {
	case errors.Is(err, ErrNotFound):
		httputil.WriteJSONError(w, http.StatusNotFound, "token not found")
	case err != nil:
		httputil.WriteJSONError(w, http.StatusInternalServerError, "delete token failed")
	default:
		w.WriteHeader(http.StatusNoContent)
	}
}
