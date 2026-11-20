# Open the API by default and manage API tokens in Settings

## Summary

Scripts and LLM agents needed a startup key to use the API, and the key could only be set with a flag or an environment variable. The owner asked for an open API by default, tokens that can be set in Settings, and an API reference for LLM agents linked from Settings (2026-11-20).

## Requirements

- With no startup key and no token, `/api/*` and `/media/*` need no credential.
- Settings has an API access section: status, create a token (shown once), list and delete tokens.
- A token or a startup key makes a credential necessary. The UI keeps working through its cookie.
- `/llms.txt` serves an API reference for LLM agents and stays open.

## Acceptance Criteria

- A new library answers API requests without a credential.
- After the first token is created, a request without a credential gets 401; the token, the startup key and the UI cookie give access; a browser tab that was open before keeps working.
- Deleting the last token opens the API again, unless a startup key is set.
- The database stores only token hashes.

## Notes

- This reverses a guard from [054](054-harden-ui-api-cookie-auth.md): a non-loopback bind without a key now starts with a warning. The built-in development key is removed.
- The cookie model from 054 is unchanged, so tokens do not protect against a client that loads the UI first. A reverse proxy with authentication is still the way to protect an exposed instance.
- Security review 2026-11-20, fixed: cross-site browser requests to `/api` and `/media` are refused (an open API on localhost was reachable from any website through the owner's browser); the stored remote annotation key is used only for the stored base URL; the cookie is minted only on `/` and includes the startup key in its signature.
- Security review, open: no `Host` check (DNS rebinding against a loopback instance), no way to revoke the UI cookie except a new startup key, and the remote annotation test and model list still send requests to a caller-chosen URL (without the stored key).
- `internal/webui/llms.txt` is hand-maintained. Update it when an endpoint changes.
