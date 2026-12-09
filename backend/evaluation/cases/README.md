# DrugMiner Benchmark Case Curation

This directory contains versioned development and Campaign candidates. It must not contain the sealed release test set or blind-review keys.

## Inventories

- `agent_dev.v3.jsonl`: 20 development cases, five per Agent category.
- `campaign.v3.jsonl`: 18 Campaign candidates, six per Campaign category.
- The 60-case sealed Agent test set is supplied through `DRUGMINER_SEALED_CASES_PATH` and remains outside Git.
- The separate 18-case sealed Campaign test set is supplied through `DRUGMINER_SEALED_CAMPAIGN_CASES_PATH` and remains outside Git.

Both checked-in files are candidate material. A structurally valid case is not automatically scientifically correct or release-eligible.

## v3 Contract

Every line is one `BenchmarkCase` conforming to `evaluation/schemas/benchmark-case-v3.schema.json`. Unknown fields are rejected.

Required fields are:

- `schema_version`: exactly `3.0`.
- `case_id`: stable and unique; never encode the expected answer in the ID.
- `suite`, `split`, and `category`: define inventory membership.
- `prompt`: the only task text provided to the model.
- `fixture`: `offline`, `replay`, or `online`, with source IDs and a digest or retrieval timestamp when applicable.
- `expected.tools`: the minimum acceptable tool set, not every plausible tool.
- `expected.required_identifiers`: identifiers that must resolve and support the answer.
- `expected.assertions`: machine-checkable outcome assertions with explicit weights and required flags.
- `review`: lifecycle, reviewer IDs, adjudicator, seal time, and notes.
- `provenance`: source, source ID, license, and citation.

Gold fields are consumed by the scorer only. The runner persists their digest, not their values, in model-facing traces.

## Review Lifecycle

Use the following one-way lifecycle:

```text
draft -> seeded -> reviewed -> adjudicated -> sealed
```

- `draft`: an author has proposed the task.
- `seeded`: fixture data and initial expected outcomes exist.
- `reviewed`: two distinct domain reviewers independently accepted all checklist items.
- `adjudicated`: a distinct third person signs every final decision and documents each disagreement.
- `sealed`: the CLI records `sealed_at`, writes mode-`0400` JSONL, and binds the full review chain in a `.seal.json` sidecar.

A migrated legacy case remains release-ineligible until it completes the same review process. Never change an existing sealed case after inspecting benchmark outputs; issue a new benchmark version instead.

## Reviewer Checklist

Each reviewer independently verifies:

- The prompt is unambiguous, scientifically meaningful, and answerable under the declared fixture mode.
- The category reflects the actual workflow complexity.
- Expected tools are necessary or clearly acceptable; tool aliases do not create accidental false negatives.
- Required identifiers use canonical forms and resolve to the intended entity.
- Every factual claim required for success has evidence or a computation artifact.
- Assertions test the requested outcome rather than phrasing, verbosity, or hidden reasoning.
- Required assertions are truly indispensable; optional assertions have defensible weights.
- Release fixtures are offline or replay, complete, immutable, checksummed, and record a UTC `as_of` time. Online fixtures remain development-only.
- Source and dataset licenses allow the intended internal use and publication of derived results.
- The case contains no secret, personal data, private prompt, or answer leakage.

Record reviewer identifiers as stable pseudonymous IDs. Keep signed review records and adjudication rationale in the private evaluation archive.

## Audited CLI Workflow

Generate a separate blank form for each reviewer; do not let one reviewer see the other's decisions:

```bash
python -m evaluation export-case-review <candidates.jsonl> --output <reviewer-a.csv>
python -m evaluation export-case-review <candidates.jsonl> --output <reviewer-b.csv>
```

Each checklist field accepts only `yes` or `no`; `decision` accepts only `accept` or `reject`. An accepted row requires every checklist item to be `yes`, while a rejected row requires comments.

```bash
python -m evaluation import-case-reviews <reviewer-a.csv> <reviewer-b.csv> --cases <candidates.jsonl> --output <agreement.json>
python -m evaluation export-case-adjudication-template <agreement.json> --output <adjudication.csv>
```

A third person, distinct from both reviewers, completes every `final_decision` and `adjudicator_id`. Rows marked `needs_adjudication=yes` also require a rationale. Only unanimously final-accepted inventories can be sealed:

```bash
python -m evaluation seal-cases <candidates.jsonl> <agreement.json> <adjudication.csv> --kind <agent-or-campaign> --output <sealed.jsonl>
```

The sealing command refuses to overwrite an existing output. Release validation rehashes the candidate file, both completed reviewer files, agreement, adjudication, sealed JSONL, every fixture record, and the sidecar before accepting the inventory.

## Split Discipline

Prompt engineering, tool descriptions, router thresholds, and Skill changes may use only `agent_dev.v3.jsonl`. Do not use sealed prompts, expected identifiers, assertions, or per-case failures for tuning.

Choose the fixed 20-case Qwen subset before running either model and record its case IDs and digest in the run manifest. The subset must preserve five cases from each Agent category. Do not select it based on DeepSeek outcomes.

When an online provider changes after sealing, preserve the original run and fixture metadata. If the case can no longer be fairly reproduced, mark it as an external-data failure in analysis and create a new benchmark version; do not silently replace its gold.

## Validation

Run structural validation throughout curation:

```bash
python -m evaluation validate
```

Before execution, confirm the exact planned matrices without model calls:

```bash
python -m evaluation run-agent --dry-run
python -m evaluation run-campaign --dry-run
```

Release validation is intentionally stricter and should remain red until all human and execution evidence is complete:

```bash
python -m evaluation validate --release
```
