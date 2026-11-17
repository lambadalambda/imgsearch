package transcribecpp

// Model is a supported upstream Q8_0 GGUF. URLs and file names come from the
// pinned upstream docs/models cards. Downloads are deferred until a job uses it.
type Model struct {
	ID, FileName, URL string
}

func ModelByID(id string) (Model, bool) {
	var repo, filename string
	switch id {
	case "whisper-tiny", "whisper-small", "parakeet-tdt-0.6b-v3":
		repo, filename = id+"-gguf", id+"-Q8_0.gguf"
	case "qwen3-asr-0.6b":
		repo, filename = "Qwen3-ASR-0.6B-gguf", "Qwen3-ASR-0.6B-Q8_0.gguf"
	default:
		return Model{}, false
	}
	return Model{ID: id, FileName: filename, URL: "https://huggingface.co/handy-computer/" + repo + "/resolve/main/" + filename}, true
}
