# Blend search

Blend search combines Use images, Avoid images and optional text into one query. It uses the current embedding model and existing index. No reindexing is needed.

## Use

Select, paste or drop up to eight images in the search bar. The first single-image selection starts a search immediately; an initial multi-image selection waits for Search Blend. Add steering text, such as "outdoors at night", and adjust the Images/Text balance. Select Apply Blend after changing references, text or balance.

Use **Add to Blend** on a result card or under **More** in its Lightbox to select a library reference. Use **Avoid in Blend** to steer away from an unwanted result. Each reference has a Use/Avoid control, including uploaded images. Changing a stored reference's role moves it to that role; it does not add a second copy.

Video references use the displayed search-match frame, or the preview frame in Library. They show "Uses this video frame". Blend does not use the whole clip, audio or transcript.

Keep browsing to add references. Selection does not run a search or discard steering text or other draft edits. An Avoid selection from a text search keeps that text as the positive basis. From a Similar search, it keeps the anchor image. In Library, add a Use image or steering text before submitting an Avoid-only draft. Library references and external files can be combined, up to eight references across both roles.

Blend searches for shared traits. It is not a union of separate image searches or an image-editing instruction. References with very different subjects can produce a weak middle ground. Start with a few related images and change one part of the query at a time.

Explicitly avoided library images and videos are removed from results. Avoid also changes the query's visual direction, but does not guarantee exclusion of other similar content.

The initial balance is 50% Use images and 50% text when both are present. This is a starting point, not a measured best setting for the library. Without text, only Use images form the positive basis. Without Use images, steering text forms the positive basis.

## API and vector calculation

`POST /api/search/by-image` accepts multipart form data:

- `file`: Use image parts, repeating the same field name.
- `image_id`: IDs of stored Use images or video frames, repeating the same field name.
- `negative_file`: Avoid image parts, repeating the same field name.
- `negative_image_id`: IDs of stored Avoid images or video frames, repeating the same field name.
- `text`: optional steering text.
- `text_weight`: a finite number from 0 to 1, default 0.5.

Supply one to eight references in total, with at least one Use reference or nonblank text. Do not repeat a stored ID within or across roles. Library references use their stored embeddings for the active model; originals are not downloaded, uploaded or embedded again. Missing/deleted or hidden references return 404. A visible reference without an embedding for the active model returns 409. No reference is silently dropped.

The existing `limit` and `include_nsfw` query parameters and response shape remain unchanged. The combined image upload limit is 64 MiB across both roles. Query files are temporary, are removed after processing, and do not create library records.

Let `unit(v)` divide a vector by its length:

```text
images   = unit(mean(unit(use_image_embedding_i)))
positive = unit((1 - text_weight) * images + text_weight * unit(text_embedding))
avoid    = unit(mean(unit(avoid_image_embedding_i)))
query    = unit(positive - 0.5 * avoid)
```

If only one positive group is present, it supplies the positive direction without the balance factor. Without Avoid references, the query uses the positive direction. The existing one-image, no-text, no-Avoid request keeps its original vector path. Incompatible dimensions, non-finite vectors and vectors with no usable direction are errors, not empty successful results.

All terms use the current model's embedding space. Images have equal weight within each role. Adding another reference does not increase its group's strength. The fixed Avoid strength of 0.5 is an approximation; it has not been calibrated against library relevance.

## Session limits

Reference files stay in browser memory for the draft and latest submitted query. Browsing Library does not discard the draft. Library references keep an image ID and preview URL, not another copy of the original file. Browser history can restore a retained submitted query, but a reload falls back to Library. No references or image data are saved in the URL.

Per-image weights, "match any reference" searches and saved query collections are outside this version.
