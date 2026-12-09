# DrugMiner frontend

Use Node >=24.14.1 and `npm ci` in this directory. From the project root,
`./drugminer frontend` starts development and `./drugminer build` creates `dist`.
The default development API proxy is `http://localhost:8001`; override it with
`VITE_API_PROXY_TARGET` if needed. See `../docs/INSTALL.md` for the complete setup.

Tutorial video recordings are optional and are not distributed. To enable the
video section, supply the five `DrugMiner-*.mp4` files referenced by
`src/components/UserGuide.jsx` under `public/videos/`, then build with
`VITE_TUTORIAL_VIDEOS=true`. Do not enable it without those files. Text tutorials
remain available in the source-only build.
