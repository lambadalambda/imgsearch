package webui

import (
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestPlayback(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip(err)
	}
	root := t.TempDir()
	name := strings.Repeat("a", 64)
	dir := filepath.Join(root, "videos")
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	src := filepath.Join(dir, name)
	if out, err := exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=64x64:duration=0.2", "-c:v", "libvpx-vp9", "-f", "webm", src).CombinedOutput(); err != nil {
		t.Fatalf("%v: %s", err, out)
	}
	h := NewHandler(root)
	get := func() *httptest.ResponseRecorder {
		req := httptest.NewRequest("GET", "/media/playback/"+name+".mp4", nil)
		req.Header.Set("Range", "bytes=4-7")
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		return w
	}
	for i := 0; i < 2; i++ {
		w := get()
		if w.Code != 206 || w.Body.String() != "ftyp" || w.Header().Get("Content-Type") != "video/mp4" {
			t.Fatal(w.Code, w.Body.String())
		}
		t.Setenv("PATH", "")
	}
	if err := os.Remove(src); err != nil {
		t.Fatal(err)
	}
	if w := get(); w.Code != 404 {
		t.Fatal(w.Code)
	}
}
