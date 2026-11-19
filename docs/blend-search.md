# Blend search

Blend search combines reference images and optional text into one query. It uses the current embedding model and existing index. No reindexing is needed.

## Use

Select, paste or drop up to eight images in the search bar. The first single-image selection starts a search immediately; an initial multi-image selection waits for Search Blend. Add steering text, such as "outdoors at night", and adjust the Images/Text balance. Images have equal weight within the image group. Select Apply Blend after changing references, text or balance.

This searches for shared traits. It is not a union of separate image searches, an exact filter or an image-editing instruction. References with very different subjects can produce a weak middle ground. Start with a few related images and change one part of the query at a time.

The initial balance is 50% images and 50% text when text is present. This is a neutral starting point, not a measured best setting for the library. Without text, only the images contribute.

## API and vector calculation

`POST /api/search/by-image` accepts multipart form data:

- `file`: one to eight image parts, repeating the same field name.
- `text`: optional steering text.
- `text_weight`: a finite number from 0 to 1, default 0.5.

The existing `limit` and `include_nsfw` query parameters and response shape remain unchanged. The combined image upload limit is 64 MiB. Query files are temporary, are removed after processing, and do not create library records.

Let `unit(v)` divide a vector by its length:

```text
images = unit(mean(unit(image_embedding_i)))
query  = unit((1 - text_weight) * images + text_weight * unit(text_embedding))
```

Without text, the query uses only the image group. The existing one-image, no-text request keeps its original vector path. Incompatible dimensions, non-finite vectors and vectors with no usable direction are errors, not empty successful results.

All terms use the current model's embedding space. Adding another image does not increase the image group's weight relative to text. At the slider endpoints, one group has no influence on the search direction.

## Session limits

Reference files stay in browser memory for the current query. Browser history can restore a retained query, but a reload cannot recover the files and falls back to Library. No references or image data are saved in the URL.

Negative references, per-image weights, "match any reference" searches and saved query collections are outside this version.
