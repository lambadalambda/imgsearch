# Show item details in a docked panel with similar items

## Summary

The Lightbox is a modal that hides the results. Show details in a panel docked beside the grid, and list similar items in it. Part of [Simplify Atelier browsing and Blend composition](simplify-atelier-browsing-and-blend-composition.md). Reference: [combined mockup](../../docs/mockups/image-first/combined.html).

## Requirements

- Desktop: the panel docks on the right and the grid stays usable. Phone: the panel covers the screen.
- Order: media, title, summary, actions, description, tags, similar items, transcript, file details.
- Descriptions are long: show four lines with Show all, and remember the choice.
- Similar items open in the panel and keep a path; the grid query does not change. Show all in grid runs Find similar.
- Keep edit, save to collection, NSFW flag, re-annotate, delete, open original, video playback and a full-screen view.

## Acceptance Criteria

- Arrow keys move through the results with the panel open; Escape closes it.
- Delete confirmation still owns its target and blocks navigation.
- Actions stay visible without scrolling past a long description.
