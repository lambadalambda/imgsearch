package catalog

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestPinnedCatalog(t *testing.T) {
	models := Models()
	if len(models) != 74 {
		t.Fatalf("models = %d, want 74", len(models))
	}
	seen := map[string]bool{}
	for _, m := range models {
		if seen[m.ID] {
			t.Fatalf("duplicate %q", m.ID)
		}
		seen[m.ID] = true
		if got, ok := ModelByID(m.ID); !ok || !reflect.DeepEqual(got, m) {
			t.Fatalf("lookup %q = %+v, %v", m.ID, got, ok)
		}
	}
	files, err := filepath.Glob("../../../deps/transcribe.cpp/catalog/*.json")
	if err != nil {
		t.Fatal(err)
	}
	if len(files) == 0 {
		t.Log("pinned upstream unavailable; checked embedded catalog only")
		return
	}
	count := 0
	for _, file := range files {
		data, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		var record struct {
			Variant          string   `json:"variant"`
			Family           string   `json:"family"`
			Languages        []string `json:"languages"`
			LongFormStrategy string   `json:"long_form_strategy"`
			Name             string   `json:"display_name"`
			Repo             string   `json:"published_repo"`
			Capabilities     struct {
				Transcribe struct {
					Supported bool `json:"supported"`
				} `json:"transcribe"`
			} `json:"capabilities"`
			Downloads []struct {
				Quant    string `json:"quant"`
				Filename string `json:"filename"`
				Size     int64  `json:"size_bytes"`
			} `json:"downloads"`
		}
		if err := json.Unmarshal(data, &record); err != nil {
			t.Fatal(err)
		}
		m, ok := ModelByID(record.Variant)
		if !record.Capabilities.Transcribe.Supported {
			if ok {
				t.Errorf("non-ASR %q is included", record.Variant)
			}
			continue
		}
		count++
		if !ok {
			t.Errorf("missing %q", record.Variant)
			continue
		}
		matched := false
		for _, d := range record.Downloads {
			if d.Quant == "Q8_0" {
				matched = true
				want := Model{ID: record.Variant, Name: record.Name, Family: record.Family, Languages: record.Languages, LongFormStrategy: record.LongFormStrategy, FileName: d.Filename, SizeBytes: d.Size, URL: "https://huggingface.co/" + record.Repo + "/resolve/main/" + d.Filename}
				if !reflect.DeepEqual(m, want) {
					t.Errorf("%s = %+v, want %+v", m.ID, m, want)
				}
			}
		}
		if !matched {
			t.Errorf("%q has no Q8_0 download", record.Variant)
		}
	}
	if count != len(models) {
		t.Fatalf("upstream ASR count = %d, embedded = %d", count, len(models))
	}
}

func TestModelsAreIndependent(t *testing.T) {
	models := Models()
	id := models[0].ID
	models[0].ID = "changed"
	language := models[0].Languages[0]
	models[0].Languages[0] = "changed"
	lookup, _ := ModelByID(id)
	if lookup.Languages[0] != language {
		t.Fatal("Models changed catalog languages")
	}
	lookup.Languages[0] = "changed"
	again, _ := ModelByID(id)
	if again.Languages[0] != language {
		t.Fatal("ModelByID changed catalog languages")
	}
	if got := Models()[0].ID; got != id {
		t.Fatalf("catalog changed to %q", got)
	}
	if _, ok := ModelByID("unknown"); ok {
		t.Fatal("unknown model accepted")
	}
}
