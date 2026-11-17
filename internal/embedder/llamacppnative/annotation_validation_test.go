//go:build cgo

package llamacppnative

import (
	"testing"

	"imgsearch/internal/annotation"
)

func TestNativeAnnotationValidatesPrimaryAndRetry(t *testing.T) {
	for _, blank := range []string{"", `{}`, `null`, `{"error":"model unavailable"}`, `{"description":"  ","tags":["tag"]}`} {
		for _, validRetry := range []bool{false, true} {
			retry := blank
			name := blank + "/blank_retry"
			if validRetry {
				retry = `{"description":" A legacy description. ","tags":["Cat"]}`
				name = blank + "/valid_retry"
			}
			t.Run(name, func(t *testing.T) {
				calls := 0
				result, raw, err := describeAndTagImageWithGenerator(annotation.ImageRequest("", nil), func(attempt, system, user, schema string, maxTokens int) (string, error) {
					calls++
					if calls == 1 {
						return blank, nil
					}
					return retry, nil
				})
				if calls != 2 {
					t.Fatalf("generation calls=%d, want primary and retry", calls)
				}
				if raw != retry {
					t.Errorf("raw=%q want retry=%q", raw, retry)
				}
				if !validRetry {
					if err == nil {
						t.Fatal("empty primary and retry accepted")
					}
					if result.Title != "" || result.Description != "" || len(result.Tags) != 0 {
						t.Errorf("failed annotation returned content: %+v", result)
					}
					return
				}
				if err != nil {
					t.Fatal(err)
				}
				if result.Title != "A legacy description." || result.Summary != result.Title || result.Description != result.Title || result.FullDescription != result.Title || len(result.Tags) != 1 || result.Tags[0] != "cat" {
					t.Fatalf("retry annotation not normalized: %+v", result)
				}
			})
		}
	}
}

func TestNativeAnnotationRejectsEmptyRetryAfterInvalidJSON(t *testing.T) {
	for _, raw := range []string{`{}`, `null`, `{"error":"model unavailable"}`} {
		t.Run(raw, func(t *testing.T) {
			_, _, err := describeAndTagImageWithGenerator(annotation.ImageRequest("", nil), func(attempt, system, user, schema string, maxTokens int) (string, error) {
				if attempt == "primary" {
					return "not JSON", nil
				}
				return raw, nil
			})
			if err == nil {
				t.Fatalf("accepted empty retry: %s", raw)
			}
		})
	}
}
