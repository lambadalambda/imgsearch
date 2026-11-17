package transcribe

import (
	"context"
	"errors"
)

// ErrUnavailable means the selected backend cannot currently transcribe.
var ErrUnavailable = errors.New("video transcriber is unavailable")

// Available checks optional live availability. Legacy transcribers are available.
func Available(ctx context.Context, t VideoTranscriber) (bool, error) {
	if t == nil {
		return false, nil
	}
	if a, ok := t.(interface {
		Available(context.Context) (bool, error)
	}); ok {
		return a.Available(ctx)
	}
	return true, nil
}
