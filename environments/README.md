# Environment recipes

See `../docs/INSTALL.md` and `../docs/RESOURCES.md` for the supported commands.
`requirements/` contains the reference Python 3.9 scientific/API dependencies.
`specs/` contains separate environment recipes for optional tools.

No installed Conda environment, observed host export, or `node_modules` tree is
included. Use a regular `frontend/node_modules` created by `npm ci`.
Set `DRUGMINER_PYTHON`, `BOLTZ2_PYTHON`, `XDOCK_PYTHON`, or `DRUGMINER_NODE` to
explicit interpreter paths where required. Keep those host paths outside Git.
