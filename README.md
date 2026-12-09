<p align="center">
  <img src="docs/assets/drugminer-logo.png" width="220" alt="DrugMiner logo">
</p>

<h1 align="center">DrugMiner</h1>
<p align="center"><strong>From research questions to molecular discovery workflows.</strong></p>
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white" alt="Python 3.9">
  <img src="https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black" alt="React 18">
  <img src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-7C3AED" alt="MIT license"></a>
</p>
<p align="center">
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-connect-your-llm">LLM configuration</a> ·
  <a href="#-models-and-data">Models & data</a> ·
  <a href="docs/INSTALL.md">Installation notes</a>
</p>

DrugMiner is a locally deployable platform for **LLM-assisted drug discovery**.
Describe a research task in natural language, connect your own LLM API, and use
the Agent to coordinate scientific tools. The same tools are available through
a web interface for inspecting molecules, running calculations, and reviewing results.

## ✨ What you can do

- **Research targets and evidence** — search literature and retrieve records from
  ChEMBL, PubChem, UniProt, PDB and other scientific services.
- **Build and screen** — curate molecular data, train QSAR models, search compound
  libraries and compare molecular similarity.
- **Generate and prioritize molecules** — use Ouroboros representations and
  generation, optional property predictors, docking and Boltz2 affinity prediction.
- **Inspect and iterate** — edit structures with Ketcher, view poses with Mol*,
  track jobs, revisit conversations and export results.
- **Extend your workflows** — access tools through the API and MCP interfaces.

```mermaid
flowchart LR
    Q[Research question] --> A[DrugMiner Agent]
    A --> R[Literature & databases]
    A --> S[QSAR & screening]
    A --> M[Generation & docking]
    R --> O[Evidence, molecules & results]
    S --> O
    M --> O
    O --> H[Review & refine]
    H --> A
```

## 🚀 Quick start

**Requirements:** Linux, Conda and Node.js **>=24.14.1**. The reference scientific
environment uses Python 3.9 with CUDA 12.1 packages. A compatible NVIDIA GPU is
recommended for model inference; weights are downloaded separately.

From the downloaded or cloned `DrugMiner` directory:

```bash
conda create -n drugminer -c conda-forge python=3.9 pip=24.3 -y
conda activate drugminer
python -m pip install -r environments/requirements/scientific-cu121.txt \
  -r environments/requirements/agent.txt -r environments/requirements/queue.txt
python -m pip install matplotlib==3.9.4 seaborn==0.13.2 openbabel-wheel==3.1.1.22

./drugminer init --example-library
cd frontend
npm ci
cd ..
```

### 🔑 Connect your LLM

Edit these three settings in **`config/.env`**:

```dotenv
OPENAI_API_KEY=your-api-key
OPENAI_BASE_URL=https://your-provider.example/v1
OPENAI_MODEL=your-model-name
```

Use your provider's key, API endpoint and model name. The endpoint should support
the OpenAI-compatible chat API and tool calling. These settings are shared by
the chat Agent and research planner. Restart the backend after changing them.

### Open DrugMiner

Start the backend:

```bash
conda activate drugminer
./drugminer api --host 127.0.0.1 --port 8001
```

In another terminal, start the frontend:

```bash
./drugminer frontend --host 127.0.0.1 --port 3000
```

Open **http://127.0.0.1:3000** to start exploring.
For a first check, open **Molecule Analysis** and enter `CCO`, or ask the Agent
to find literature on a target of interest. Research API access requires an
internet connection; model-based tools also need their corresponding resources.

## 🧬 Models and data

Download only the resources needed for your workflows:

| Resource | Used for | Get it / place it |
| --- | --- | --- |
| Ouroboros M1c | Molecular representations and generation | [Official download](https://aideepmed.com/Ouroboros/Ouroboros_M1c.zip) → `weights/ouroboros/Ouroboros_M1c/` |
| Property predictors | Property prediction and guided generation | Add a compatible trained predictor below the M1c directory |
| Boltz2 | Structure and affinity prediction | [Upstream project](https://github.com/jwohlwend/boltz); [setup steps](docs/RESOURCES.md#boltz2-optional) |
| Vina | Molecular docking | [Official releases](https://github.com/forlilab/AutoDock-Vina/releases) |
| Compound libraries | Screening your molecules | Put CSV files in `data/datasets/compound_library/` |

The M1c download contains the **base model**, not Caco2 or other property
predictors. A tiny input-format example is included; model weights and large
datasets are kept outside the source repository. See [resource setup](docs/RESOURCES.md)
for download commands, expected files and optional integrations.

## 📁 Project structure

```text
DrugMiner/
├── backend/        # API, Agent, MCP, scientific adapters and tests
├── frontend/       # Web interface
├── scripts/        # Setup and runtime helpers
├── config/         # Local configuration template
├── environments/   # Dependency recipes
├── docs/           # Installation and resource guides
├── examples/       # Small example inputs
├── weights/        # Downloaded model weights
├── data/           # Your datasets and application data
└── drugminer       # Unified launch command
```

## 🙏 Acknowledgments

DrugMiner integrates [Ouroboros](https://github.com/Wang-Lin-boop/Ouroboros),
[Boltz](https://github.com/jwohlwend/boltz),
[AutoDock Vina](https://github.com/forlilab/AutoDock-Vina),
[Ketcher](https://github.com/epam/ketcher),
[Mol*](https://github.com/molstar/molstar), and public scientific data services.
Adapted upstream code retains its original attribution.

## 📄 License

[MIT](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for integrated
components. External models, software and datasets retain their own terms.
