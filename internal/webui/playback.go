package webui

import (
	"context"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

func playbackHandler(videos, cache string) http.HandlerFunc {
	valid := regexp.MustCompile(`^[0-9a-f]{64}\.mp4$`)
	// Serialize cache misses, not range requests for completed files.
	encoder := make(chan struct{}, 1)
	return func(w http.ResponseWriter, r *http.Request) {
		name := r.PathValue("name")
		if !valid.MatchString(name) {
			http.NotFound(w, r)
			return
		}
		src := filepath.Join(videos, strings.TrimSuffix(name, ".mp4"))
		dst := filepath.Join(cache, name)
		if info, err := os.Lstat(src); err != nil || !info.Mode().IsRegular() || sniffStoredVideoContentType(src) != "video/webm" {
			http.NotFound(w, r)
			return
		}
		if _, err := os.Stat(dst); os.IsNotExist(err) {
			ctx, cancel := context.WithTimeout(r.Context(), 50*time.Second)
			defer cancel()
			select {
			case encoder <- struct{}{}:
			case <-ctx.Done():
				http.Error(w, "Encoder busy", 503)
				return
			}
			err := ensureMP4(ctx, src, dst)
			<-encoder
			if err != nil {
				http.Error(w, "Cannot convert video", 500)
				return
			}
		}
		http.ServeFile(w, r, dst)
	}
}

func ensureMP4(ctx context.Context, src, dst string) error {
	// Another request may have created the file while we waited.
	if _, err := os.Stat(dst); err == nil {
		return nil
	}
	dir := filepath.Dir(dst)
	if err := os.MkdirAll(dir, 0700); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, "*.mp4")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if err := tmp.Close(); err != nil {
		return err
	}
	cmd := exec.CommandContext(ctx, "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "matroska", "-i", src,
		"-map", "0:v:0", "-map", "0:a:0?", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
		"-c:v", "libx264", "-preset", "veryfast", "-threads", "2", "-c:a", "aac", "-ac", "2", "-movflags", "+faststart", tmp.Name())
	if err := cmd.Run(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), dst)
}
