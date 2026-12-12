# Automatic WebM playback fallback

## Summary
An iPhone with Lockdown Mode cannot play a VP9/Opus WebM. The cause is not confirmed.

## Acceptance Criteria
- Details and Feed try MP4 on unsupported playback without changing the original.
- Convert WebM on demand, reuse output and support byte ranges.
- Verify playback on the affected iPhone.
