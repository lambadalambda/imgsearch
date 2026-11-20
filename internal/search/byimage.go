package search

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"mime/multipart"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"imgsearch/internal/httputil"
	"imgsearch/internal/vectorindex"
)

// MaxQueryImageBytes bounds the combined image bytes in a query upload.
const MaxQueryImageBytes int64 = 64 << 20

// handleByImageSearch blends one to eight uploaded files or stored image IDs
// with optional text and negative references. Results use the "similar" shape.
func (h *Handler) handleByImageSearch(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	if r.Method != http.MethodPost {
		httputil.WriteMethodNotAllowed(w, http.MethodPost)
		return
	}
	if h == nil || h.DB == nil || h.Index == nil || h.Embedder == nil {
		httputil.WriteJSONError(w, http.StatusServiceUnavailable, "service unavailable")
		return
	}
	includeNSFW := httputil.ParseIncludeNSFWQuery(r)
	limit := httputil.ParseLimitQuery(r, 20)

	r.Body = http.MaxBytesReader(w, r.Body, MaxQueryImageBytes+(1<<20))
	defer func() {
		if r.MultipartForm != nil {
			_ = r.MultipartForm.RemoveAll()
		}
	}()
	if err := r.ParseMultipartForm(8 << 20); err != nil {
		var maxBytesErr *http.MaxBytesError
		if errors.As(err, &maxBytesErr) {
			httputil.WriteJSONError(w, http.StatusRequestEntityTooLarge, fmt.Sprintf("query image exceeds the %d MiB limit", MaxQueryImageBytes>>20))
			return
		}
		httputil.WriteJSONError(w, http.StatusBadRequest, "invalid multipart upload")
		return
	}
	files := r.MultipartForm.File["file"]
	ids := r.MultipartForm.Value["image_id"]
	negativeFiles := r.MultipartForm.File["negative_file"]
	negativeIDs := r.MultipartForm.Value["negative_image_id"]
	text := strings.TrimSpace(r.PostForm.Get("text"))
	if count := len(files) + len(ids) + len(negativeFiles) + len(negativeIDs); count < 1 || count > 8 {
		httputil.WriteJSONError(w, http.StatusBadRequest, "send one to eight positive or negative files or image_id references")
		return
	}
	if len(files)+len(ids) == 0 && text == "" {
		httputil.WriteJSONError(w, http.StatusBadRequest, "send a positive image reference or nonblank text")
		return
	}
	var total int64
	for _, headers := range r.MultipartForm.File {
		for _, file := range headers {
			total += file.Size
		}
	}
	if total > MaxQueryImageBytes {
		httputil.WriteJSONError(w, http.StatusRequestEntityTooLarge, fmt.Sprintf("query images exceed the %d MiB limit", MaxQueryImageBytes>>20))
		return
	}

	// APPROXIMATION: equal text/image group weight is a neutral default; best balance for this embedding model/library is not yet calibrated.
	textWeight := 0.5
	if weights, ok := r.MultipartForm.Value["text_weight"]; ok {
		var err error
		if len(weights) != 1 {
			httputil.WriteJSONError(w, http.StatusBadRequest, "invalid text_weight")
			return
		}
		textWeight, err = strconv.ParseFloat(weights[0], 64)
		if err != nil || math.IsNaN(textWeight) || math.IsInf(textWeight, 0) || textWeight < 0 || textWeight > 1 {
			httputil.WriteJSONError(w, http.StatusBadRequest, "text_weight must be a finite number from 0 to 1")
			return
		}
	}
	imageIDs := make([]int64, 0, len(ids))
	seen := make(map[int64]bool, len(ids))
	for _, raw := range append(append([]string(nil), ids...), negativeIDs...) {
		id, err := strconv.ParseInt(raw, 10, 64)
		if err != nil || id <= 0 {
			httputil.WriteJSONError(w, http.StatusBadRequest, "image_id must be a positive integer")
			return
		}
		if seen[id] {
			httputil.WriteJSONError(w, http.StatusBadRequest, "duplicate image_id")
			return
		}
		seen[id] = true
		imageIDs = append(imageIDs, id)
	}
	var stored, negativeStored [][]float32
	var excluded []SearchResult
	for i, id := range imageIDs {
		anchor, err := h.similarSearchAnchor(r.Context(), id, includeNSFW)
		if err != nil {
			httputil.WriteJSONError(w, http.StatusInternalServerError, "reference enrich failed")
			return
		}
		if anchor == nil {
			httputil.WriteJSONError(w, http.StatusNotFound, "image reference not found")
			return
		}
		vec, err := h.loadImageEmbeddingVector(r.Context(), id)
		if errors.Is(err, vectorindex.ErrNotFound) {
			httputil.WriteJSONError(w, http.StatusConflict, fmt.Sprintf("image %d has no embedding for the active model; index it with the active model before using it in a blend", id))
			return
		}
		if err != nil {
			httputil.WriteJSONError(w, http.StatusInternalServerError, "reference embedding load failed")
			return
		}
		if i < len(ids) {
			stored = append(stored, vec)
		} else {
			negativeStored = append(negativeStored, vec)
			excluded = append(excluded, *anchor)
		}
	}
	vec, err := h.embedImageQuery(r.Context(), files, stored, text, textWeight)
	if err == nil && len(negativeFiles)+len(negativeIDs) > 0 {
		var negative []float32
		negative, err = h.embedImageQuery(r.Context(), negativeFiles, negativeStored, "", 0)
		if err == nil {
			vec, err = subtractNegativeImageQuery(vec, negative)
		}
	}
	if err != nil {
		if errors.Is(err, errUnsupportedQueryImage) {
			httputil.WriteJSONError(w, http.StatusBadRequest, "unsupported image format")
			return
		}
		httputil.WriteJSONError(w, http.StatusInternalServerError, "query embedding failed")
		return
	}

	searchLimit := limit
	if !includeNSFW {
		searchLimit = limit * 8
		if searchLimit > 200 {
			searchLimit = 200
		}
	}
	if len(excluded) > 0 {
		// Video references can remove many frame hits, not just one candidate.
		searchLimit += len(excluded)
		for _, reference := range excluded {
			if reference.MediaType == "video" {
				searchLimit += reference.FrameCount
			}
		}
		searchLimit = min(searchLimit, 200)
	}
	indexDebug := vectorindex.SearchDebug{}
	searchCtx := vectorindex.WithSearchDebug(r.Context(), &indexDebug)
	var results []SearchResult
	for {
		hits, err := h.Index.Search(searchCtx, h.ModelID, vec, searchLimit)
		if err != nil {
			httputil.WriteJSONError(w, http.StatusInternalServerError, "search failed")
			return
		}
		results, err = h.enrich(r.Context(), hits, includeNSFW)
		if err != nil {
			httputil.WriteJSONError(w, http.StatusInternalServerError, "result enrich failed")
			return
		}
		for _, reference := range excluded {
			results = filterSimilarSearchAnchor(results, reference.ImageID, &reference)
		}
		// Hidden items, avoided references and per-video collapse remove hits.
		// Widen until the page is full or the index has no more matches.
		if len(results) >= limit || len(hits) < searchLimit {
			break
		}
		searchLimit *= 2
	}
	if len(results) > limit {
		results = results[:limit]
	}
	httputil.WriteJSON(w, http.StatusOK, SearchResponse{Results: results, Total: int64(len(results)), Debug: buildSearchDebugResponse(start, indexDebug)})
}

// embedImageQuery keeps the single-image/no-text vector unchanged for existing
// callers. Blends give each image equal influence, independent of its norm.
func (h *Handler) embedImageQuery(ctx context.Context, files []*multipart.FileHeader, stored [][]float32, text string, textWeight float64) ([]float32, error) {
	var group []float64
	vectors := stored
	for _, file := range files {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		path, err := h.spoolQueryImage(file)
		if err != nil {
			return nil, err
		}
		defer os.Remove(path)
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		vec, err := h.Embedder.EmbedImage(ctx, path)
		if err != nil {
			return nil, err
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		vectors = append(vectors, vec)
	}
	for _, vec := range vectors {
		unit, err := normalizedImageQueryVector(vec)
		if err != nil {
			return nil, err
		}
		if group == nil {
			group = make([]float64, len(unit))
		}
		if len(unit) != len(group) {
			return nil, errors.New("image embedding dimensions differ")
		}
		for i, value := range unit {
			group[i] += value / float64(len(vectors))
		}
	}
	if len(vectors) == 1 && text == "" {
		return vectors[0], nil
	}
	if len(vectors) > 0 || text == "" {
		if err := normalizeImageQueryVector(group); err != nil {
			return nil, err
		}
	}
	if text != "" {
		vec, err := h.Embedder.EmbedText(ctx, text)
		if err != nil {
			return nil, err
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		unit, err := normalizedImageQueryVector(vec)
		if err != nil {
			return nil, err
		}
		if len(vectors) == 0 {
			group = make([]float64, len(unit))
			textWeight = 1
		}
		if len(unit) != len(group) {
			return nil, errors.New("image and text embedding dimensions differ")
		}
		for i := range group {
			group[i] = group[i]*(1-textWeight) + unit[i]*textWeight
		}
		if err := normalizeImageQueryVector(group); err != nil {
			return nil, err
		}
	}
	result := make([]float32, len(group))
	for i, value := range group {
		result[i] = float32(value)
	}
	return result, nil
}

// subtractNegativeImageQuery applies a unit negative group to a unit positive query.
func subtractNegativeImageQuery(positive, negative []float32) ([]float32, error) {
	query, err := normalizedImageQueryVector(positive)
	if err != nil {
		return nil, err
	}
	avoided, err := normalizedImageQueryVector(negative)
	if err != nil {
		return nil, err
	}
	if len(query) != len(avoided) {
		return nil, errors.New("positive and negative embedding dimensions differ")
	}
	// APPROXIMATION: fixed 0.5 negative weight; what strength works best for this model/library remains an open calibration question.
	for i := range query {
		query[i] -= 0.5 * avoided[i]
	}
	if err := normalizeImageQueryVector(query); err != nil {
		return nil, err
	}
	result := make([]float32, len(query))
	for i, value := range query {
		result[i] = float32(value)
	}
	return result, nil
}

func normalizedImageQueryVector(vec []float32) ([]float64, error) {
	unit := make([]float64, len(vec))
	for i, value := range vec {
		unit[i] = float64(value)
	}
	if err := normalizeImageQueryVector(unit); err != nil {
		return nil, err
	}
	return unit, nil
}

func normalizeImageQueryVector(vec []float64) error {
	var squaredNorm float64
	for _, value := range vec {
		squaredNorm += value * value
	}
	if squaredNorm == 0 || math.IsNaN(squaredNorm) || math.IsInf(squaredNorm, 0) {
		return errors.New("embedding must be finite and nonzero")
	}
	norm := math.Sqrt(squaredNorm)
	for i := range vec {
		vec[i] /= norm
	}
	return nil
}

var errUnsupportedQueryImage = errors.New("unsupported query image")

// spoolQueryImage writes the uploaded part to a temp file under the data
// dir (the embedder reads paths) after checking it is an image.
func (h *Handler) spoolQueryImage(header *multipart.FileHeader) (string, error) {
	part, err := header.Open()
	if err != nil {
		return "", err
	}
	defer func() { _ = part.Close() }()

	head := make([]byte, 512)
	n, _ := io.ReadFull(part, head)
	if !isSupportedQueryImage(head[:n]) {
		return "", errUnsupportedQueryImage
	}
	tmpDir := filepath.Join(h.DataDir, "tmp")
	if err := os.MkdirAll(tmpDir, 0o755); err != nil {
		return "", err
	}
	tmp, err := os.CreateTemp(tmpDir, "query-*")
	if err != nil {
		return "", err
	}
	if _, err := tmp.Write(head[:n]); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmp.Name())
		return "", err
	}
	if _, err := io.Copy(tmp, part); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmp.Name())
		return "", err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmp.Name())
		return "", err
	}
	return tmp.Name(), nil
}

func isSupportedQueryImage(head []byte) bool {
	mime := http.DetectContentType(head)
	switch mime {
	case "image/jpeg", "image/png", "image/webp", "image/gif":
		return true
	}
	// AVIF is not sniffed by net/http; recognise the ISO BMFF brand.
	return len(head) >= 12 && string(head[4:8]) == "ftyp" && strings.HasPrefix(string(head[8:12]), "avif")
}
