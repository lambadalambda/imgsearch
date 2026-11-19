# Blend search

Blend search combines reference images and optional text into one query. It uses the current embedding model and existing index. No reindexing is needed.

## Use

Select, paste or drop up to eight images in the search bar. The first single-image selection starts a search immediately; an initial multi-image selection waits for Search Blend. Add steering text, such as "outdoors at night", and adjust the Images/Text balance. Images have equal weight within the image group. Select Apply Blend after changing references, text or balance.

Use **Add to Blend** on an image card or under **More** in its Lightbox to select an image already in the library. Keep browsing to add more references. Selection does not run a search or discard steering text or other draft edits; select Search Blend or Apply Blend when ready. Library images and external files can be combined, up to eight references in total.

This searches for shared traits. It is not a union of separate image searches, an exact filter or an image-editing instruction. References with very different subjects can produce a weak middle ground. Start with a few related images and change one part of the query at a time.

The initial balance is 50% images and 50% text when text is present. This is a neutral starting point, not a measured best setting for the library. Without text, only the images contribute.

## API and vector calculation

`POST /api/search/by-image` accepts multipart form data:

- `file`: external image parts, repeating the same field name.
- `image_id`: positive IDs of existing library images, repeating the same field name. Do not repeat an ID.
- `text`: optional steering text.
- `text_weight`: a finite number from 0 to 1, default 0.5.

Supply one to eight references in total, in any mix of files and library IDs. Library references use their stored embeddings for the active model; originals are not downloaded, uploaded or embedded again. Missing/deleted or hidden references return 404. A visible image without an embedding for the active model returns 409. No reference is silently dropped.

The existing `limit` and `include_nsfw` query parameters and response shape remain unchanged. The combined image upload limit is 64 MiB. Query files are temporary, are removed after processing, and do not create library records.

Let `unit(v)` divide a vector by its length:

```text
images = unit(mean(unit(image_embedding_i)))
query  = unit((1 - text_weight) * images + text_weight * unit(text_embedding))
```

Without text, the query uses only the image group. The existing one-image, no-text request keeps its original vector path. Incompatible dimensions, non-finite vectors and vectors with no usable direction are errors, not empty successful results.

All terms use the current model's embedding space. Adding another image does not increase the image group's weight relative to text. At the slider endpoints, one group has no influence on the search direction.

## Session limits

Reference files stay in browser memory for the draft and latest submitted query. Browsing Library does not discard the draft. Library references keep an image ID and preview URL, not another copy of the original file. Browser history can restore a retained submitted query, but a reload falls back to Library. No references or image data are saved in the URL.

Negative references, per-image weights, "match any reference" searches and saved query collections are outside this version.
