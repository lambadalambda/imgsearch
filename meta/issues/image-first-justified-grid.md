# Show results as an image-only justified grid

## Summary

Result cards carry a title, description and tags, so about six items fit in a 1440 × 900 window. Replace the masonry of cards with justified rows of images. Part of [Simplify Atelier browsing and Blend composition](simplify-atelier-browsing-and-blend-composition.md). Reference: [combined mockup](../../docs/mockups/image-first/combined.html).

## Requirements

- Tiles show only the image, with match score, duration, annotation state and NSFW badges.
- Hover or keyboard focus shows the tile actions: More like this, Less like this, Similar, Save, Feed and the More menu.
- A thumbnail size control changes the row height and is remembered on the device.
- Phones use smaller rows; tile actions that need hover are available after opening the item.

## Acceptance Criteria

- About 25 or more items are visible in the first screen at 1440 × 900 with the default size.
- Every action a card has today is still reachable by mouse and keyboard.
- Load more, loading and empty states still work.
