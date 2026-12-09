# Third-party notices

## Included adapted code

`backend/ouroboros/` derives from
https://github.com/Wang-Lin-boop/Ouroboros and contains the DrugMiner deployment's
adapted scientific runtime. Its upstream license is MIT, copyright (c) 2025
ZhangLab. The full existing notice is retained in the root `LICENSE` and in
`licenses/Ouroboros-MIT.txt`. Related Ouroboros diagrams in `frontend/public/images`
retain their upstream attribution. These components are not presented as original
DrugMiner model architectures.

No exact upstream commit is claimed for the locally adapted snapshot. The
distribution's source manifest identifies its concrete file content. See the
official repository for the model and paper citation.

## Separately installed dependencies

- Boltz: https://github.com/jwohlwend/boltz (upstream code/weight terms apply).
- AutoDock Vina: https://github.com/forlilab/AutoDock-Vina.
- Ketcher: https://github.com/epam/ketcher; resolved through the frontend lockfile.
- Mol*: https://github.com/molstar/molstar; resolved through the frontend lockfile.
- Python/JavaScript dependencies retain their own licenses. Their installed
  packages, rather than vendored dependency trees, supply their license files.

XDock is an optional integration. The inspected local distribution declares
`Proprietary`; its source, examples and results are excluded. No redistribution
rights or public download are implied. Obtain permission/a licensed distribution
before installing or separately releasing it.

Downloaded weights, datasets and commercial compound catalogs are not covered
by DrugMiner's license merely because DrugMiner can load them.
