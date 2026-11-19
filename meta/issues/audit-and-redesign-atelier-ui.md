# Audit and redesign the Atelier UI

## Summary

Review the current Atelier interface across desktop and mobile. Identify confusing flows, inconsistent patterns and visual hierarchy problems, then show four different ways to organize the same functionality.

## Acceptance criteria

- Written audit covers all major surfaces, with reproducible examples, priorities and recommendations. Distinguish browser observations from source-only findings.
- Four distinct responsive HTML prototypes cover the existing user-facing functionality. Include a coverage map and explain each concept's trade-offs.
- Prototypes use sample data. No production UI, data or settings change.

## Result

- [Audit and four interactive prototypes](../../docs/reviews/atelier-redesign/index.html).
- All four prototypes passed Chromium checks at 1440 × 900 and 390 × 844. The 11 focused workflow checks also passed. Production was reviewed read-only.
- The separate [browsing and Blend issue](simplify-atelier-browsing-and-blend-composition.md) tracks the main implementation proposal. The audit records the other work and links related issues.
