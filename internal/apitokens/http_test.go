package apitokens

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func do(t *testing.T, h http.Handler, method, path, body string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)
	return rr
}

func TestTokenEndpointsCreateListAndDelete(t *testing.T) {
	store, _ := newTestStore(t)
	h := NewHandler(&Handler{Store: store})

	var list struct {
		Tokens       []Token `json:"tokens"`
		AuthRequired bool    `json:"auth_required"`
		EnvKey       bool    `json:"env_key"`
	}
	rr := do(t, h, http.MethodGet, "/api/tokens", "")
	if rr.Code != http.StatusOK || json.Unmarshal(rr.Body.Bytes(), &list) != nil {
		t.Fatalf("list: code=%d body=%s", rr.Code, rr.Body.String())
	}
	if list.Tokens == nil || len(list.Tokens) != 0 || list.AuthRequired || list.EnvKey {
		t.Fatalf("a new library lists no tokens and an open API: %s", rr.Body.String())
	}

	var created struct {
		Token string `json:"token"`
		ID    int64  `json:"id"`
		Name  string `json:"name"`
		Hint  string `json:"hint"`
	}
	rr = do(t, h, http.MethodPost, "/api/tokens", `{"name":"agent"}`)
	if rr.Code != http.StatusCreated || json.Unmarshal(rr.Body.Bytes(), &created) != nil {
		t.Fatalf("create: code=%d body=%s", rr.Code, rr.Body.String())
	}
	if !store.Valid(created.Token) || created.Name != "agent" || created.Hint == "" {
		t.Fatalf("create must return a working token once: %+v", created)
	}

	rr = do(t, h, http.MethodGet, "/api/tokens", "")
	if strings.Contains(rr.Body.String(), created.Token) {
		t.Fatalf("the list must never show a token")
	}
	_ = json.Unmarshal(rr.Body.Bytes(), &list)
	if len(list.Tokens) != 1 || !list.AuthRequired {
		t.Fatalf("after create: %s", rr.Body.String())
	}

	if rr = do(t, h, http.MethodDelete, "/api/tokens/"+itoa(created.ID), ""); rr.Code != http.StatusNoContent {
		t.Fatalf("delete: code=%d body=%s", rr.Code, rr.Body.String())
	}
	if store.Valid(created.Token) {
		t.Fatalf("a deleted token must stop working")
	}
	if rr = do(t, h, http.MethodDelete, "/api/tokens/"+itoa(created.ID), ""); rr.Code != http.StatusNotFound {
		t.Fatalf("delete again: code=%d", rr.Code)
	}
}

func TestTokenEndpointsRejectBadInput(t *testing.T) {
	store, _ := newTestStore(t)
	h := NewHandler(&Handler{Store: store, EnvKey: true})
	for name, c := range map[string]struct {
		method, path, body string
		want               int
	}{
		"blank name":   {http.MethodPost, "/api/tokens", `{"name":"  "}`, http.StatusBadRequest},
		"not json":     {http.MethodPost, "/api/tokens", `name=agent`, http.StatusBadRequest},
		"bad id":       {http.MethodDelete, "/api/tokens/abc", "", http.StatusBadRequest},
		"wrong method": {http.MethodPut, "/api/tokens", "", http.StatusMethodNotAllowed},
		"get one":      {http.MethodGet, "/api/tokens/1", "", http.StatusMethodNotAllowed},
	} {
		if rr := do(t, h, c.method, c.path, c.body); rr.Code != c.want {
			t.Fatalf("%s: got=%d want=%d body=%s", name, rr.Code, c.want, rr.Body.String())
		}
	}
	rr := do(t, h, http.MethodGet, "/api/tokens", "")
	if !strings.Contains(rr.Body.String(), `"auth_required":true`) || !strings.Contains(rr.Body.String(), `"env_key":true`) {
		t.Fatalf("a startup key makes authentication required without tokens: %s", rr.Body.String())
	}
}

func TestTokenEndpointsNeedAStore(t *testing.T) {
	if rr := do(t, NewHandler(&Handler{}), http.MethodGet, "/api/tokens", ""); rr.Code != http.StatusServiceUnavailable {
		t.Fatalf("no store: got=%d", rr.Code)
	}
}

func itoa(v int64) string {
	b, _ := json.Marshal(v)
	return string(b)
}
