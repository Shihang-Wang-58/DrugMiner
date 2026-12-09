# Models, data and external tools

Links were checked on 2026-12-09. No large asset is included in this source
archive, and installation commands below are explicit opt-in downloads.
The machine-readable inventory is `resources/downloads.json`.

## Ouroboros M1c base model

- Official code: https://github.com/Wang-Lin-boop/Ouroboros
- Official download page: https://zhanggroup.org/Ouroboros/
- M1c ZIP linked by the official repository:
  https://aideepmed.com/Ouroboros/Ouroboros_M1c.zip
- Alternate official host:
  https://zhanggroup.org/Ouroboros/Ouroboros_M1c.zip

Both ZIP endpoints returned HTTP 200 to HEAD requests, reporting 818,505,259
bytes (about 781 MiB). A bounded range read inspected the ZIP directory without
downloading the weights. Its files are at the ZIP root, so extract directly
into `weights/ouroboros/Ouroboros_M1c/`:

```bash
curl --fail --location --retry 3 --continue-at - \
  https://aideepmed.com/Ouroboros/Ouroboros_M1c.zip \
  --output /tmp/DrugMiner-Ouroboros_M1c.zip
mkdir -p weights/ouroboros/Ouroboros_M1c
unzip -n /tmp/DrugMiner-Ouroboros_M1c.zip -d weights/ouroboros/Ouroboros_M1c
```

The inspected archive contains `MolEncoder.pt`, `Pooling.pt`, `Generator.pt`,
`encoder_config.json`, `pooling_config.json`, `generator_config.json`,
`vocabularies.json`, `feat_stat.csv`, and `feat_stat.png`.

The adapted Ouroboros Python code is already included in `backend/ouroboros`;
do not replace it with the latest upstream source without compatibility testing.
`resources/reference-weights.sha256` records the original DrugMiner deployment's
base-file fingerprints. After downloading, run `sha256sum -c` on that file from
the project root to compare against the reference deployment. These are local
reference fingerprints, not upstream-published checksums; a mismatch indicates
a changed resource requiring compatibility review, not a verified equivalent.

### Caco2 and other property predictors

The M1c base ZIP does **not** include Caco2 or any of the other trained predictors
in the private server deployment. No verified public download for those exact
predictors is supplied in this release.

For a separately obtained compatible predictor, place the following in
`weights/ouroboros/Ouroboros_M1c/<predictor-name>/`:

```text
Decoder.pt
Projector.pt
model_config.json
predictor.json
```

Alternatively, train a predictor from your own data. DrugMiner's user QSAR
workflow is also available, but its output is not automatically an interchangeable
Ouroboros `Decoder.pt`/`Projector.pt` property navigator. Consult the relevant
training code before converting formats. The property-prediction and guided
generation options depend on what is actually installed.

## Boltz2 (optional)

- Code and installation: https://github.com/jwohlwend/boltz
- Weight distribution: https://huggingface.co/boltz-community/boltz-2
- Reference version: tag `v2.2.0`, commit
  `ac1c8582d61a728bee899451ff95e6e93be8922a` (verified via GitHub API).

From the DrugMiner root:

```bash
git clone --branch v2.2.0 --depth 1 https://github.com/jwohlwend/boltz.git external/boltz
conda create -n boltz2 -c conda-forge python=3.12 pip
conda activate boltz2
python -m pip install torch==2.7.1 numpy==1.26.4 rdkit==2025.3.3
python -m pip install -e ./external/boltz
export BOLTZ2_PYTHON="$CONDA_PREFIX/bin/python"
python scripts/prepare_boltz.py
```

The last command downloads missing checkpoints and the CCD ligand archive using
the upstream downloader. Checkpoints are placed under `weights/boltz`, with
relative cache links; the ligand archive and extracted dictionary stay under
`cache/boltz`. Expect several GB of downloads and additional extracted space.
Existing resources are reused. Network and upstream availability are required.

## Docking tools

AutoDock Vina official releases:
https://github.com/forlilab/AutoDock-Vina/releases

The verified `v1.2.7` Linux assets include x86_64 and aarch64 builds. Choose the
matching architecture, install the executable as `external/vina/vina` (or set
`VINA_PATH` to its absolute path), and check `vina --version`. Input preparation
also needs the dependencies required by the chosen workflow.

The bundled adapter for XDock is retained, but the external XDock tree is not
redistributed: its local `pyproject.toml` declares `license = "Proprietary"` and
no authorized public source URL was established. A licensed installation can be
connected through `XDOCK_HOME` and `XDOCK_PYTHON`. XDock-specific features remain
unavailable until that installation exists. Boltz, Vina, GNINA, Smina, P2Rank,
MODELLER and other external tools retain their own distribution requirements.

## Compound libraries and QSAR data

Supply CSV files under `data/datasets/compound_library/`; the API discovers CSV
library names dynamically. Use `SMILES` plus an identifier column such as `ID`,
and select the matching column in the workflow. The five-molecule example is a
format demonstration only, with no bioactivity labels.

Public sources include https://www.ebi.ac.uk/chembl/ and
https://pubchem.ncbi.nlm.nih.gov/. Obtain commercial catalogs directly from their
suppliers under the applicable terms. MCE, Specs, private SAR tables, trained
user models and PARP1 screening results are not redistributed here. Reproducing
scientific results requires the exact data snapshot, preprocessing, seeds and
model versions; installing the platform alone does not provide that evidence.
