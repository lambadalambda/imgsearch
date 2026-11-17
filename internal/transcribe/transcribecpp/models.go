package transcribecpp

import "imgsearch/internal/transcribe/catalog"

// Model is a supported upstream Q8_0 GGUF. Downloads are deferred until a job uses it.
type Model struct {
	ID, FileName, URL string
}

func ModelByID(id string) (Model, bool) {
	m, ok := catalog.ModelByID(id)
	return Model{ID: m.ID, FileName: m.FileName, URL: m.URL}, ok
}
