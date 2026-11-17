# Make release checksum files portable

## Priority

P2

## Summary

The published checksum file contains the build runner's absolute archive path. Verification from a download directory tries to open that path instead of the downloaded archive.

## Requirements

- Generate the checksum from the output directory with the archive basename.
- Keep the published archive and checksum naming unchanged.

## Acceptance Criteria

- Move an archive and its checksum to another directory, make the original path unavailable, and verify successfully with the supported checksum checker.
- Test the delivered checksum format rather than only matching script source strings.

## Notes

`scripts/package_release.sh:354–357`. A local probe using the same absolute-path checksum command failed after relocation. This is separate from the existing release verification-gate issue.

Found in [the application quality audit](../../docs/reviews/2026-11-17-app-quality-audit.md).

## Resolution

The checksum helper runs from the archive directory and writes its basename. The relocation verification passes with the original directory unavailable.
