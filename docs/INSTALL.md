# Local installation notes

The root [README](../README.md#-quick-start) contains the complete local quick
start. Configure your LLM in `config/.env`.

## Common checks

```bash
./drugminer check
./drugminer doctor --profile core --strict
```

Run the doctor after starting the API.
Without model weights, core tools can start while `/health/ready` reports that
models are missing. Install the resources required by your workflow, then run:

```bash
./drugminer check --runtime
./drugminer doctor --profile ouroboros --strict
```

`./drugminer check --hash` compares the source with the packaged snapshot; it
will report intentional edits too. Custom resource locations are checked by
the doctor after loading your configuration.

## Environment selection

The launcher discovers the `drugminer` Conda environment. To select a different
interpreter, activate it and set `DRUGMINER_PYTHON` to its Python executable.
Use one RDKit installation, not both `rdkit` and `rdkit-pypi`.

Boltz2 uses a separate Python 3.12 environment. See [resources](RESOURCES.md).
MCP and other optional SDKs may require a newer Python environment than the
reference scientific stack; install the dependencies needed by the selected
interface and tools in a compatible environment.

## Production build

```bash
./drugminer build
./drugminer check --require-build
./drugminer preview --host 127.0.0.1 --port 3000
```

For a persistent shared service, see [deployment notes](DEPLOYMENT.md).
Local accounts and saved work live under `data/` and `runtime/`; preserve these
directories when updating your source checkout.
