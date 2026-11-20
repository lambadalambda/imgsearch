# Simplify Atelier browsing and Blend composition

## Summary

The [Atelier audit](../../docs/reviews/atelier-redesign/audit.html) found that cards compete with their media and the Blend editor pushes source results below the viewport. Search, tags and Similar also change scope in different ways.

## Scope

Use the [four prototypes](../../docs/reviews/atelier-redesign/index.html) to choose a browsing and query layout before implementing it. Astra recommends Field Folio for browsing and the Blend Bench tray during query composition. Keep media management and search capabilities available. A second set, the [image-first mockups](../../docs/mockups/image-first/index.html) (Sheet, Refine, Trail), is clickable and uses realistic sample media. Upload retry is tracked separately in [Offer Retry failed in the Upload modal](offer-upload-retry-failed.md).

## Acceptance criteria

- Keep media and primary browsing actions easy to see and operate on desktop and phones.
- Collect Use and Avoid references without losing source results or changing the applied query. Apply and Discard have distinct, visible effects.
- Show which query and filters are active. Back restores the source scope without losing the draft.
- Check keyboard, desktop, and phone flows without removing current media or search actions.

## Chosen design

The [combined mockup](../../docs/mockups/image-first/combined.html) was chosen on 2026-11-20: Sheet's grid and docked panel, Refine's More/Less references, and similar items in the panel. Work packages:

- [Image-only justified grid](image-first-justified-grid.md)
- [One top bar and icon rail](image-first-compact-shell.md)
- [Docked details panel with similar items](image-first-details-panel.md)
- [References in the search field](image-first-inline-references.md)
