# Shared deployment (optional)

For local use, follow the root [README](../README.md). The templates in
[`deploy/`](../deploy/) are optional examples for a persistent shared service.

Build the frontend with `./drugminer build`, serve `frontend/dist` through an
HTTPS reverse proxy, and run the API on an internal address. Proxy `/api/` to
the API, stripping that prefix once and preserving streamed responses.

Replace the template paths, service user, interpreter and domain. Set
`DRUGMINER_PUBLIC_DEPLOYMENT=true`, `FRONTEND_BASE_URL` and the allowed CORS
origins in your private `config/.env`; keep the generated signing secret private.
Validate the Web server configuration before reloading it.

The templates assume deployment at `/`. Subpath hosting requires coordinated
changes to frontend routing, asset paths and API URLs and is not preconfigured.
Preserve `data/` and `runtime/` when updating; keep generated state and secrets
outside Git.
