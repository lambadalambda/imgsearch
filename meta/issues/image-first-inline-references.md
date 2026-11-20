# Put Blend references in the search field as More/Less like this

## Summary

The Blend draft panel is about 508 px tall and pushes results below the fold. Show references as small thumbnails in the search field. Part of [Simplify Atelier browsing and Blend composition](simplify-atelier-browsing-and-blend-composition.md). Reference: [combined mockup](../../docs/mockups/image-first/combined.html).

## Requirements

- Add to Blend / Avoid in Blend become More like this / Less like this on tiles and in the panel.
- Unapplied references are marked as pending. Update results applies them; Discard restores the applied query.
- Steering text is the search text. The Images/Text balance shows only when both are present.
- Keep file, paste and drop references, the 8-reference and 64 MiB limits, role changes and the video-frame note.
- Browser Back and Forward step through applied searches as they do now.

## Acceptance Criteria

- Adding references never moves the results or runs a search before Update results.
- The space above the results does not grow when references are present.
- The request sent to /api/search/by-image is unchanged for the same references, text and balance.
