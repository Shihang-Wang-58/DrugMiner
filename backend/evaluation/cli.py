"""Single command-line entry point for DrugMiner evaluation v3."""

import argparse
import json
from pathlib import Path

from evaluation.agent_runner import VARIANTS as AGENT_VARIANTS
from evaluation.agent_runner import run_matrix
from evaluation.case_review import (
    export_case_adjudication_template,
    export_case_review,
    import_case_reviews,
    seal_cases,
)
from evaluation.campaign_runner import VARIANTS as CAMPAIGN_VARIANTS
from evaluation.campaign_runner import load_campaign_cases, run_campaign_matrix
from evaluation.contracts import (
    load_benchmark_cases,
    write_jsonl,
)
from evaluation.docking import score_manifest, select_cases
from evaluation.external import prepare_suite
from evaluation.labbench import (
    LABBENCH2_TAGS,
    labbench2_readiness,
    run_labbench2,
)
from evaluation.qsar import run_qsar
from evaluation.reliability import run_reliability
from evaluation.reporting import summarize_results
from evaluation.review import (
    apply_adjudication,
    export_adjudication_template,
    export_blind_pack,
    import_reviews,
)
from evaluation.smdd import (
    install_smdd_dataset,
    run_smdd_lite,
    smdd_readiness,
)


def _json(payload):
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _seeds(value: str, parser: argparse.ArgumentParser):
    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError:
        parser.error("seeds must be comma-separated integers")
    if not values:
        parser.error("seeds must contain at least one integer")
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m evaluation",
        description="DrugMiner evaluation v3 control plane",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate")
    validate.add_argument("--release", action="store_true")

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument(
        "suite",
        choices=("labbench2", "smdd_lite", "tdc_admet", "posebusters"),
    )
    prepare.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation/external_data"),
    )
    prepare.add_argument("--dry-run", action="store_true")

    status = subparsers.add_parser("external-status")
    status.add_argument(
        "suite",
        choices=("all", "labbench2", "smdd_lite"),
        default="all",
        nargs="?",
    )
    status.add_argument("--profile")
    status.add_argument(
        "--external-root",
        type=Path,
        default=Path("evaluation/external_data"),
    )

    migrate = subparsers.add_parser("migrate-cases")
    migrate.add_argument("source", type=Path)
    migrate.add_argument("--gold", type=Path)
    migrate.add_argument("--kind", choices=("agent", "campaign"), default="agent")
    migrate.add_argument("--output", type=Path, required=True)
    migrate.add_argument("--overwrite", action="store_true")

    case_review = subparsers.add_parser("export-case-review")
    case_review.add_argument("cases", type=Path)
    case_review.add_argument("--output", type=Path, required=True)

    case_reviews = subparsers.add_parser("import-case-reviews")
    case_reviews.add_argument("reviewer_a", type=Path)
    case_reviews.add_argument("reviewer_b", type=Path)
    case_reviews.add_argument("--cases", type=Path, required=True)
    case_reviews.add_argument("--output", type=Path, required=True)

    case_adjudication = subparsers.add_parser(
        "export-case-adjudication-template"
    )
    case_adjudication.add_argument("agreement", type=Path)
    case_adjudication.add_argument("--output", type=Path, required=True)

    seal = subparsers.add_parser("seal-cases")
    seal.add_argument("cases", type=Path)
    seal.add_argument("agreement", type=Path)
    seal.add_argument("adjudication", type=Path)
    seal.add_argument("--kind", choices=("agent", "campaign"), required=True)
    seal.add_argument("--output", type=Path, required=True)
    seal.add_argument("--manifest-output", type=Path)

    agent = subparsers.add_parser("run-agent")
    agent.add_argument(
        "--cases",
        type=Path,
        default=Path("evaluation/cases/agent_dev.v3.jsonl"),
    )
    agent.add_argument("--gold", type=Path)
    agent.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/results/agent-dev.jsonl"),
    )
    agent.add_argument("--profile")
    agent.add_argument("--variant", action="append", choices=AGENT_VARIANTS)
    agent.add_argument("--repeats", type=int, default=3)
    agent.add_argument("--seeds", default="1207,2026,3407")
    agent.add_argument("--temperature", type=float)
    agent.add_argument("--limit", type=int)
    agent.add_argument("--dry-run", action="store_true")
    agent_output = agent.add_mutually_exclusive_group()
    agent_output.add_argument("--resume", action="store_true")
    agent_output.add_argument("--overwrite", action="store_true")

    summary = subparsers.add_parser("summarize")
    summary.add_argument("results", type=Path)
    summary.add_argument("--output", type=Path)
    summary.add_argument("--bootstrap-seed", type=int, default=2026)
    summary.add_argument("--bootstrap-samples", type=int, default=10000)

    campaign = subparsers.add_parser("run-campaign")
    campaign.add_argument(
        "--cases",
        type=Path,
        default=Path("evaluation/cases/campaign.v3.jsonl"),
    )
    campaign.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/results/campaign.jsonl"),
    )
    campaign.add_argument("--profile")
    campaign.add_argument(
        "--critic",
        choices=("both", "enabled", "disabled"),
        default="both",
    )
    campaign.add_argument("--repeats", type=int, default=1)
    campaign.add_argument("--seeds", default="2026")
    campaign.add_argument("--database", type=Path)
    campaign_selection = campaign.add_mutually_exclusive_group()
    campaign_selection.add_argument("--limit", type=int, default=0)
    campaign_selection.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="Run only this exact case ID; repeat to select multiple cases.",
    )
    campaign.add_argument("--dry-run", action="store_true")
    campaign_output = campaign.add_mutually_exclusive_group()
    campaign_output.add_argument("--resume", action="store_true")
    campaign_output.add_argument("--overwrite", action="store_true")

    lab = subparsers.add_parser("run-labbench2")
    lab.add_argument(
        "--prepared-root",
        type=Path,
        default=Path("evaluation/external_data/labbench2"),
    )
    lab.add_argument("--tag", choices=LABBENCH2_TAGS, required=True)
    lab.add_argument(
        "--variant",
        choices=AGENT_VARIANTS,
        default="react_routed_skill",
    )
    lab.add_argument("--profile")
    lab.add_argument("--output", type=Path)
    lab.add_argument("--seed", type=int, default=2026)
    lab.add_argument("--parallel", type=int, default=1)
    lab.add_argument("--limit", type=int, default=0)
    lab.add_argument("--dry-run", action="store_true")
    lab.add_argument("--overwrite", action="store_true")

    smdd_install = subparsers.add_parser("install-smdd-data")
    smdd_install.add_argument("archive", type=Path)
    smdd_install.add_argument(
        "--prepared-root",
        type=Path,
        default=Path("evaluation/external_data/smdd_lite"),
    )

    smdd = subparsers.add_parser("run-smdd-lite")
    smdd.add_argument(
        "--prepared-root",
        type=Path,
        default=Path("evaluation/external_data/smdd_lite"),
    )
    smdd.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/results/smdd-lite.json"),
    )
    smdd.add_argument("--run-name", required=True)
    smdd.add_argument("--profile")
    smdd.add_argument("--seed", type=int, default=2026)
    smdd.add_argument("--gpus", default="0,1,2,3")
    smdd.add_argument("--workers", type=int)
    smdd.add_argument("--dry-run", action="store_true")

    reliability = subparsers.add_parser("run-reliability")
    reliability.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/results/reliability.json"),
    )
    reliability.add_argument(
        "--runtime-root",
        type=Path,
        default=Path("evaluation/results/reliability-runtime"),
    )
    reliability.add_argument("--with-rq", action="store_true")
    reliability.add_argument("--redis-url")

    blind = subparsers.add_parser("export-blind-review")
    blind.add_argument("results", type=Path)
    blind.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/reviews/campaign-blind.csv"),
    )
    blind.add_argument(
        "--key-output",
        type=Path,
        default=Path("evaluation/private/review-keys/campaign.key.json"),
    )
    blind.add_argument("--seed", type=int, default=2026)

    reviews = subparsers.add_parser("import-reviews")
    reviews.add_argument("reviewer_a", type=Path)
    reviews.add_argument("reviewer_b", type=Path)
    reviews.add_argument("--key", type=Path, required=True)
    reviews.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/reviews/agreement.json"),
    )

    adjudication_template = subparsers.add_parser(
        "export-adjudication-template"
    )
    adjudication_template.add_argument("agreement", type=Path)
    adjudication_template.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/reviews/adjudication.csv"),
    )

    adjudicate = subparsers.add_parser("apply-adjudication")
    adjudicate.add_argument("agreement", type=Path)
    adjudicate.add_argument("adjudication", type=Path)
    adjudicate.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/reviews/adjudicated.json"),
    )

    qsar = subparsers.add_parser("run-qsar")
    qsar.add_argument("--dataset-dir", type=Path, required=True)
    qsar.add_argument("--prefix", required=True)
    qsar.add_argument(
        "--baseline",
        choices=("Ouroboros_M1c", "ECFP4_RF", "ECFP4_XGBoost"),
        required=True,
    )
    qsar.add_argument(
        "--task-type",
        choices=("regression", "classification"),
        required=True,
    )
    qsar.add_argument("--seed", type=int, default=1207)
    qsar.add_argument("--epochs", type=int, default=120)
    qsar.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation/results/qsar"),
    )
    qsar.add_argument("--dry-run", action="store_true")

    select = subparsers.add_parser("select-docking")
    select.add_argument("--source", type=Path, required=True)
    select.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/docking_cases.csv"),
    )
    select.add_argument("--count", type=int, default=50)
    select.add_argument("--seed", type=int, default=2026)

    docking = subparsers.add_parser("score-docking")
    docking.add_argument(
        "--manifest",
        type=Path,
        default=Path("evaluation/docking_cases.csv"),
    )
    docking.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/results/docking.json"),
    )
    docking.add_argument("--threshold", type=float, default=2.0)
    docking.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "validate":
        from scripts.validate_evaluation import validate_inventory

        payload = validate_inventory(release=args.release)
        _json(payload)
        return 0 if payload["ok"] else 1

    if args.command == "prepare":
        _json(prepare_suite(args.suite, args.output_dir, args.dry_run))
    elif args.command == "external-status":
        payload = {}
        if args.suite in {"all", "labbench2"}:
            payload["labbench2"] = labbench2_readiness(
                args.external_root / "labbench2",
                args.profile,
            )
        if args.suite in {"all", "smdd_lite"}:
            payload["smdd_lite"] = smdd_readiness(
                args.external_root / "smdd_lite",
                args.profile,
            )
        _json(payload)
    elif args.command == "migrate-cases":
        if args.output.exists() and not args.overwrite:
            raise FileExistsError(
                "Migration output exists; use --overwrite: %s" % args.output
            )
        cases = (
            load_campaign_cases(args.source)
            if args.kind == "campaign"
            else load_benchmark_cases(args.source, args.gold)
        )
        write_jsonl(args.output, [case.to_dict() for case in cases])
        _json({
            "schema_version": "3.0",
            "kind": args.kind,
            "cases": len(cases),
            "output": str(args.output),
            "release_eligible": False,
        })
    elif args.command == "export-case-review":
        _json(export_case_review(args.cases, args.output))
    elif args.command == "import-case-reviews":
        _json(
            import_case_reviews(
                args.reviewer_a,
                args.reviewer_b,
                args.cases,
                args.output,
            )
        )
    elif args.command == "export-case-adjudication-template":
        _json(
            export_case_adjudication_template(
                args.agreement,
                args.output,
            )
        )
    elif args.command == "seal-cases":
        _json(
            seal_cases(
                args.cases,
                args.agreement,
                args.adjudication,
                args.output,
                kind=args.kind,
                manifest_path=args.manifest_output,
            )
        )
    elif args.command == "run-agent":
        seeds = _seeds(args.seeds, parser)
        _json(
            run_matrix(
                args.cases,
                args.gold,
                args.output,
                variants=args.variant or AGENT_VARIANTS,
                repeats=args.repeats,
                seeds=seeds,
                temperature=args.temperature,
                model_profile_id=args.profile,
                limit=args.limit,
                dry_run=args.dry_run,
                resume=args.resume,
                overwrite=args.overwrite,
            )
        )
    elif args.command == "run-campaign":
        modes = {
            "both": (True, False),
            "enabled": (True,),
            "disabled": (False,),
        }[args.critic]
        _json(
            run_campaign_matrix(
                args.cases,
                args.output,
                modes,
                repeats=args.repeats,
                limit=args.limit,
                dry_run=args.dry_run,
                resume=args.resume,
                overwrite=args.overwrite,
                model_profile_id=args.profile,
                seeds=_seeds(args.seeds, parser),
                database_path=args.database,
                case_ids=args.case_id,
            )
        )
    elif args.command == "run-labbench2":
        output = args.output or Path(
            "evaluation/results/labbench2/%s.json" % args.tag
        )
        _json(
            run_labbench2(
                args.prepared_root,
                args.tag,
                args.variant,
                output,
                model_profile_id=args.profile,
                seed=args.seed,
                parallel=args.parallel,
                limit=args.limit,
                dry_run=args.dry_run,
                overwrite=args.overwrite,
            )
        )
    elif args.command == "install-smdd-data":
        _json(install_smdd_dataset(args.prepared_root, args.archive))
    elif args.command == "run-smdd-lite":
        _json(
            run_smdd_lite(
                args.prepared_root,
                args.output,
                args.run_name,
                model_profile_id=args.profile,
                seed=args.seed,
                gpus=args.gpus,
                workers=args.workers,
                dry_run=args.dry_run,
            )
        )
    elif args.command == "run-reliability":
        _json(
            run_reliability(
                args.output,
                args.runtime_root,
                with_rq=args.with_rq,
                redis_url=args.redis_url,
            )
        )
    elif args.command == "summarize":
        _json(
            summarize_results(
                args.results,
                args.output,
                bootstrap_seed=args.bootstrap_seed,
                bootstrap_samples=args.bootstrap_samples,
            )
        )
    elif args.command == "export-blind-review":
        _json(
            export_blind_pack(
                args.results,
                args.output,
                args.key_output,
                args.seed,
            )
        )
    elif args.command == "import-reviews":
        _json(
            import_reviews(
                args.reviewer_a,
                args.reviewer_b,
                args.key,
                args.output,
            )
        )
    elif args.command == "export-adjudication-template":
        _json(
            export_adjudication_template(args.agreement, args.output)
        )
    elif args.command == "apply-adjudication":
        _json(
            apply_adjudication(
                args.agreement,
                args.adjudication,
                args.output,
            )
        )
    elif args.command == "run-qsar":
        result = run_qsar(
            args.dataset_dir,
            args.prefix,
            args.baseline,
            args.task_type,
            args.seed,
            args.output_dir,
            epochs=args.epochs,
            dry_run=args.dry_run,
        )
        predictions = result.pop("predictions", None)
        if predictions is not None:
            result["prediction_rows"] = len(predictions)
        _json(result)
    elif args.command == "select-docking":
        _json(select_cases(args.source, args.output, args.count, args.seed))
    elif args.command == "score-docking":
        _json(
            score_manifest(
                args.manifest,
                args.output,
                args.threshold,
                args.dry_run,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
