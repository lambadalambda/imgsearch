// Package catalog provides the pinned transcribe.cpp transcription models.
package catalog

import (
	_ "embed"
	"encoding/json"
)

//go:generate go run ./generate -source ../../../deps/transcribe.cpp/catalog -output models.json

// Model describes an upstream Q8_0 GGUF download.
type Model struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	SizeBytes int64  `json:"size_bytes"`
	FileName  string `json:"filename,omitempty"`
	URL       string `json:"url,omitempty"`
}

//go:embed models.json
var projection []byte

var models = func() []Model {
	var models []Model
	if err := json.Unmarshal(projection, &models); err != nil {
		panic(err)
	}
	return models
}()

// Models returns an independent copy of the catalog, sorted by upstream variant.
func Models() []Model { return append([]Model(nil), models...) }

// ModelByID finds an exact upstream variant.
func ModelByID(id string) (Model, bool) {
	for _, m := range models {
		if m.ID == id {
			return m, true
		}
	}
	return Model{}, false
}
