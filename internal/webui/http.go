package webui

import (
	"bytes"
	"embed"
	"io/fs"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"strings"
	"time"
)

//go:embed all:atelier/dist
var atelierFiles embed.FS

// llmsText is the HTTP API reference for LLM agents, served at /llms.txt.
// It is outside /api, so an agent can read it before it has a token.
//
//go:embed llms.txt
var llmsText []byte

const atelierMissingMessage = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>imgsearch</title>
<style>
  body { font: 16px/1.55 -apple-system, "Inter", system-ui, sans-serif; background: #faf7f2; color: #1f1c17; margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 24px; }
  main { max-width: 540px; }
  h1 { font: 600 28px/1.15 "Iowan Old Style", "Source Serif Pro", Georgia, serif; margin: 0 0 12px; letter-spacing: -0.012em; }
  p { margin: 0 0 12px; color: #6c645a; }
  code { background: #fff; border: 1px solid #e7e0d2; border-radius: 6px; padding: 1px 6px; font: 13px/1 ui-monospace, "SF Mono", Menlo, monospace; }
</style>
</head>
<body>
  <main>
    <h1>Atelier frontend not built yet</h1>
    <p>Run <code>cd frontend &amp;&amp; npm install &amp;&amp; npm run build</code> (or <code>mise run build:frontend</code>) to populate <code>internal/webui/atelier/dist</code>.</p>
  </main>
</body>
</html>
`

// NewHandler serves the Atelier SPA at "/", with a build-help placeholder
// for source-only development when the embedded dist is empty.
func NewHandler(dataDir string) http.Handler {
	if dataDir == "" {
		dataDir = "."
	}

	atelierAssets, err := fs.Sub(atelierFiles, "atelier/dist")
	if err != nil {
		panic("webui atelier assets unavailable: " + err.Error())
	}
	atelierIndex, hasAtelier := readAtelierIndex(atelierAssets)

	imagesRoot := filepath.Join(dataDir, "images")
	videosRoot := filepath.Join(dataDir, "videos")
	mediaMux := http.NewServeMux()
	mediaMux.Handle("/images/", http.StripPrefix("/images/", mediaFileServer(imagesRoot, nil)))
	mediaMux.Handle("/videos/", http.StripPrefix("/videos/", mediaFileServer(videosRoot, sniffStoredVideoContentType)))
	mediaMux.Handle("GET /playback/{name}", playbackHandler(videosRoot, filepath.Join(dataDir, "playback-cache")))
	// Register the bare subtree paths too so ServeMux does not answer them with
	// a redirect to the directory URL.
	mediaMux.Handle("/images", http.NotFoundHandler())
	mediaMux.Handle("/videos", http.NotFoundHandler())

	mux := http.NewServeMux()
	mux.Handle("/media/", http.StripPrefix("/media", mediaMux))
	mux.Handle("/media", http.NotFoundHandler())

	// Atelier SPA at /. Vite emits files into dist/assets/, so we serve the
	// embedded FS at its root and let the URL path resolve to assets/* inside.
	mux.Handle("/assets/", http.FileServer(http.FS(atelierAssets)))
	mux.HandleFunc("/favicon.ico", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFileFS(w, r, atelierAssets, "favicon.ico")
	})
	mux.HandleFunc("/llms.txt", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/markdown; charset=utf-8")
		http.ServeContent(w, r, "", time.Time{}, bytes.NewReader(llmsText))
	})
	mux.HandleFunc("/", atelierIndexHandler(atelierIndex, hasAtelier))

	return mux
}

func readAtelierIndex(atelierAssets fs.FS) ([]byte, bool) {
	data, err := fs.ReadFile(atelierAssets, "index.html")
	if err != nil {
		return []byte(atelierMissingMessage), false
	}
	return data, true
}

func atelierIndexHandler(index []byte, _ bool) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		// Query-string routing needs the shell only at the exact root.
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			w.Header().Set("Allow", "GET, HEAD")
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(index)
	}
}

// mediaFileServer serves regular files below root and answers 404 for
// anything else, including directories, so stored media is never listed.
// contentType, when set, is given the resolved file path and may return a
// Content-Type to force for it.
func mediaFileServer(root string, contentType func(fullPath string) string) http.Handler {
	files := http.FileServer(http.Dir(root))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fullPath := filepath.Join(root, filepath.FromSlash(strings.TrimPrefix(path.Clean("/"+r.URL.Path), "/")))
		info, err := os.Stat(fullPath)
		if err != nil || !info.Mode().IsRegular() {
			http.NotFound(w, r)
			return
		}

		if contentType != nil {
			if ct := contentType(fullPath); ct != "" {
				w.Header().Set("Content-Type", ct)
			}
		}

		files.ServeHTTP(w, r)
	})
}

func sniffStoredVideoContentType(fullPath string) string {
	file, err := os.Open(fullPath)
	if err != nil {
		return ""
	}
	defer file.Close()

	var header [512]byte
	n, _ := file.Read(header[:])
	if n <= 0 {
		return ""
	}

	return sniffVideoContentType(header[:n])
}

func sniffVideoContentType(header []byte) string {
	if len(header) >= 12 && bytes.Equal(header[4:8], []byte("ftyp")) {
		if string(header[8:12]) == "qt  " {
			return "video/quicktime"
		}
		return "video/mp4"
	}

	if len(header) >= 4 && bytes.Equal(header[:4], []byte{0x1a, 0x45, 0xdf, 0xa3}) {
		if bytes.Contains(header, []byte("webm")) {
			return "video/webm"
		}
		if bytes.Contains(header, []byte("matroska")) {
			return "video/x-matroska"
		}
	}

	return ""
}
