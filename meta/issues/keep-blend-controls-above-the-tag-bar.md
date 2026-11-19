# Keep Blend controls above the tag bar when scrolling

## Summary

In the live library-image Blend rollout, the Browse tags bar covered part of Search Blend in a short desktop window after selecting reference cards. Scrolling to the page top made the button usable.

## Context

At 1280×577 with scrollY 239, Search Blend occupied y=432–476 and `nav#browse-tags` occupied y=411–459. Browser hit testing reported the button covered by the navigation. Two selected library references plus steering text searched successfully after scrolling up. A 390×844 draft-retention check passed without horizontal overflow.

## Requirements

- Keep Blend actions reachable while scrolling with the tag bar visible.
- Preserve tag navigation and the bounded Blend panel on desktop and mobile.

## Acceptance Criteria

- Add a browser regression for a short desktop viewport with a populated Blend draft and scrolled results.
- Search Blend/Apply Blend can be clicked without scrolling to the page top, and still submits the selected references.

## Notes

Found during deployment of `7f56404`. No UI fix was included in the deployment request. Check the SearchBar and QuickRow stacking and scroll behavior before changing layout.
