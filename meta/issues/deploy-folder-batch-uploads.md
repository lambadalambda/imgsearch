# Deploy folder/batch uploads to the home instance

## Summary

Deploy the Atelier upload work (arbitrary selection size, whole folders, retry
of failed rows, cancellation) to the existing home `imgsearch` service on NAS
CT107, together with the commits already on `master` since the last deploy
(WeMM default model pairing, CI libvips EXIF build).

## Requirements

- Follow the Obsidian LXC deployment workflow (commit-specific release,
  rollback artifacts, SQLite snapshot, service-user preflight).
- No configuration, model or data changes: the service unit's flags stay as
  they are.

## Acceptance Criteria

- [x] Service healthy and serving `rolling-20261020-7c78393`.
- [x] Public UI serves the new upload dialog (matching asset hash).
- [x] Queue clean, Vulkan offload unchanged, rollback path recorded.

## Outcome — 2026-10-20

Deployed `7c78393958ada987e0ce34a394cec2665925bd79` as
`/opt/imgsearch/releases/7c78393-vulkan` at 07:40Z, replacing
`178fa71-vulkan`. The release covers 14 commits: the upload dialog work
(`50cb99d`, `f3d8709`, `d8c8f31`, `7c78393`), WeMM default model pairing
(`b24469f`), and the CI libvips EXIF fix (`3d983c3`) plus docs.

- Gates: local `mise run test:full` (Go, scripts, Atelier smoke, duplicates UI),
  `npm run check` (0 errors/warnings), `git diff --check`, frontend dist
  manifests byte-identical to the CT copy (4 files, `index-Bb-gFWa7.js`
  SHA256 `25eb6e14…`), release tree built from an incremental bundle with the
  unchanged llama.cpp pin `5343f4502` (Vulkan build tree copied from the
  previous release), sqlite-vector copied, CT107 Go build, `-version`, clean
  `ldd` (no `not found`), group/permission fix, and service-user probes
  (binary and release not writable by `imgsearch`, sqlite-vector loadable as
  `imgsearch`). Independent review of the cutover script; all blockers applied
  (HTTP readiness poll, failure trap with rollback text, detached execution,
  backups taken before the stop).
- Startup: `matrix cores: KHR_coopmat`, `using device Vulkan0`, `offloaded
  25/25 layers to GPU`, `CLIP using Vulkan0`; annotation backend unchanged
  (OpenAI-compatible at `192.168.1.198:13305`); transcription still disabled.
  No re-embed (embedding model and dimensions unchanged), queue
  `pending=0 done=5158 failed=0 missing=0`, 0 restarts, `/healthz` 200.
- Public checks: `https://imgsearch.home.heldscal.la/` 200, served asset
  `assets/index-Bb-gFWa7.js` (SHA256 `25eb6e14…`, matching the local build),
  bundle contains the new "Choose a folder" / "ready to retry" strings; authed
  `GET /api/images?limit=1` returns data; anonymous `/media/images/` 401.

### Rollback artifacts (stamp `20261020T074029Z`)

- Binary: `/opt/imgsearch/bin/imgsearch.backup-20261020T074029Z`
- Unit file: `/root/imgsearch.service.before-7c78393-vulkan-20261020T074029Z`
- Prior link: `/opt/imgsearch/releases/current-before-7c78393-vulkan-20261020T074029Z`
  → `178fa71-vulkan`
- Integrity-checked SQLite snapshot (mode 0600):
  `/var/lib/imgsearch/data/imgsearch.sqlite.before-7c78393-vulkan-20261020T074029Z`
- Cutover log: `/root/cutover-7c78393.log` in CT107.

Normal rollback restores the binary and the `current` link only; the schema did
not change, so keep the live database. Restoring the snapshot requires removing
`imgsearch.sqlite-wal`/`-shm` first. Keep the older release trees: copied native
libraries carry RUNPATHs into them (`1f8a123-vulkan`).

## Notes

- `/etc/imgsearch.env` sets `LD_LIBRARY_PATH=/opt/imgsearch/current/deps/llama.cpp/build/bin:…`,
  so the effective `libggml-{cpu,vulkan}` follows `current` while `ldd` resolves
  them from `1f8a123-vulkan`. Both are byte-identical today; worth pinning
  explicitly in a follow-up rather than relying on that.

## Related Files

- `/Users/lainsoykaf/Documents/Obsidian Vault/opencode/workflows/imgsearch-lxc-deployment.md`
- `meta/issues/upload-arbitrary-batches-and-folders.md`
