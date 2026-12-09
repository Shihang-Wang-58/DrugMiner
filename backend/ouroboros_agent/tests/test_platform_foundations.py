"""Regression tests for durable-job, evidence, audit, and provenance foundations."""

import json
import os
import subprocess
import sys
from pathlib import Path

from ouroboros_agent.core.provenance import build_manifest, file_sha256, write_manifest
from ouroboros_agent.core.research_providers import (
    ChEMBLProvider,
    ClinicalTrialsProvider,
    OpenTargetsProvider,
    PubChemProvider,
    RCSBProvider,
    UniProtProvider,
)

ROOT = Path(__file__).resolve().parents[2]


def _run_isolated(script: str, tmp_path: Path):
    env = os.environ.copy()
    env["DRUGMINER_DB_PATH"] = str(tmp_path / "drugminer.sqlite3")
    env["DRUGMINER_QUEUE_BACKEND"] = "local"
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_local_queue_completion_persists_metadata(tmp_path):
    payload = _run_isolated(
        """
import json, time
from ouroboros_agent.core.job_manager import JobType, job_manager
from ouroboros_agent.core.task_queue import task_queue
job = job_manager.create_job(JobType.OTHER.value, queue_name='cpu', max_retries=1)
task_queue.enqueue(job.id, 'system.noop', {'duration': 0.05, 'echo': 'ok'}, queue_name='cpu')
for _ in range(100):
    current = job_manager.get_job(job.id)
    if current.status in {'completed', 'failed', 'cancelled'}:
        break
    time.sleep(0.02)
print(json.dumps({'status': current.status, 'attempt': current.attempt, 'task': current.task_name, 'result': current.result, 'backend': current.backend_job_id}))
""",
        tmp_path,
    )
    assert payload["status"] == "completed"
    assert payload["attempt"] == 1
    assert payload["task"] == "system.noop"
    assert payload["result"]["echo"] == "ok"
    assert payload["backend"].startswith("local:")


def test_local_queue_transient_failure_retries_once(tmp_path):
    payload = _run_isolated(
        """
import json, time
from ouroboros_agent.core.job_manager import JobType, job_manager
from ouroboros_agent.core.task_queue import task_queue
job = job_manager.create_job(JobType.OTHER.value, queue_name='cpu', max_retries=1)
task_queue.enqueue(job.id, 'system.noop', {'fail_mode': 'transient'}, queue_name='cpu')
for _ in range(150):
    current = job_manager.get_job(job.id)
    if current.status == 'failed' and current.attempt >= 2:
        break
    time.sleep(0.02)
print(json.dumps({'status': current.status, 'attempt': current.attempt, 'retry_count': current.retry_count}))
""",
        tmp_path,
    )
    assert payload == {"status": "failed", "attempt": 2, "retry_count": 1}


def test_local_queue_running_job_can_cancel(tmp_path):
    payload = _run_isolated(
        """
import json, time
from ouroboros_agent.core.job_manager import JobType, job_manager
from ouroboros_agent.core.task_queue import task_queue
job = job_manager.create_job(JobType.OTHER.value, queue_name='cpu')
task_queue.enqueue(job.id, 'system.noop', {'duration': 2}, queue_name='cpu')
time.sleep(0.1)
task_queue.cancel(job.id)
for _ in range(100):
    current = job_manager.get_job(job.id)
    if current.status == 'cancelled':
        break
    time.sleep(0.02)
print(json.dumps({'status': current.status, 'cancel_requested': current.cancel_requested}))
""",
        tmp_path,
    )
    assert payload == {"status": "cancelled", "cancel_requested": True}


def test_stale_local_pending_job_is_reconciled(tmp_path):
    payload = _run_isolated(
        """
import json
from ouroboros_agent.core.job_manager import JobType, job_manager
job = job_manager.create_job(JobType.MODEL_TRAINING.value, queue_name='gpu')
job.queued_at = '2020-01-01T00:00:00+08:00'
job.updated_at = job.queued_at
job_manager._save_job(job)
count = job_manager.reconcile_stale_jobs(stale_seconds=30)
current = job_manager.get_job(job.id)
print(json.dumps({'count': count, 'status': current.status}))
""",
        tmp_path,
    )
    assert payload == {"count": 1, "status": "failed"}


def test_audit_metadata_is_redacted(tmp_path):
    payload = _run_isolated(
        """
import json
from ouroboros_agent.core.audit import list_audit_events, record_audit_event
record_audit_event(action='test', resource_type='job', metadata={'token': 'secret', 'count': 2})
print(json.dumps(list_audit_events(limit=1)[0]))
""",
        tmp_path,
    )
    assert payload["metadata"]["token"] == "[redacted]"
    assert payload["metadata"]["count"] == 2


def test_uniprot_normalization(monkeypatch):
    provider = UniProtProvider()
    monkeypatch.setattr(provider, "_request", lambda *args, **kwargs: {
        "data": {"results": [{
            "primaryAccession": "P00533",
            "uniProtkbId": "EGFR_HUMAN",
            "proteinDescription": {"recommendedName": {"fullName": {"value": "Epidermal growth factor receptor"}}},
            "genes": [{"geneName": {"value": "EGFR"}}],
            "organism": {"scientificName": "Homo sapiens"},
            "sequence": {"length": 1210, "value": "M" * 10},
            "uniProtKBCrossReferences": [{"database": "PDB", "id": "1M17"}],
        }]},
        "provenance": {"provider": "UniProt", "cache_hit": False},
    })
    result = provider.search("EGFR", 1)
    assert result["records"][0]["accession"] == "P00533"
    assert result["records"][0]["pdb_ids"] == ["1M17"]


def test_provider_normalizers_without_network(monkeypatch):
    rcsb = RCSBProvider()
    monkeypatch.setattr(rcsb, "_request", lambda *args, **kwargs: {
        "data": {"struct": {"title": "Example"}, "exptl": [{"method": "X-RAY DIFFRACTION"}], "rcsb_entry_info": {"resolution_combined": [1.8]}},
        "provenance": {"provider": "RCSB PDB"},
    })
    assert rcsb.entry("1m17")["record"]["resolution_angstrom"] == 1.8

    chembl = ChEMBLProvider()
    monkeypatch.setattr(chembl, "_request", lambda *args, **kwargs: {
        "data": {"activities": [{"molecule_chembl_id": "CHEMBL1", "target_chembl_id": "CHEMBL203", "standard_value": "1.5", "standard_units": "uM"}]},
        "provenance": {"provider": "ChEMBL"},
    })
    assert chembl.activities("CHEMBL203")["records"][0]["standard_value_nm"] == 1500.0

    pubchem = PubChemProvider()
    monkeypatch.setattr(pubchem, "_request", lambda *args, **kwargs: {
        "data": {"PropertyTable": {"Properties": [{"CID": 2244, "ConnectivitySMILES": "CC(=O)OC1=CC=CC=C1C(=O)O"}]}},
        "provenance": {"provider": "PubChem"},
    })
    assert pubchem.compound("aspirin")["records"][0]["cid"] == 2244

    open_targets = OpenTargetsProvider()
    monkeypatch.setattr(open_targets, "_request", lambda *args, **kwargs: {
        "data": {"data": {"search": {"total": 1, "hits": [{"id": "ENSG00000146648", "entity": "target", "name": "EGFR", "description": "receptor"}]}}},
        "provenance": {"provider": "Open Targets"},
    })
    assert open_targets.search("EGFR")["records"][0]["id"] == "ENSG00000146648"

    trials = ClinicalTrialsProvider()
    monkeypatch.setattr(trials, "_request", lambda *args, **kwargs: {
        "data": {"studies": [{"protocolSection": {
            "identificationModule": {"nctId": "NCT00000001", "briefTitle": "Example trial"},
            "statusModule": {"overallStatus": "RECRUITING"},
            "designModule": {"studyType": "INTERVENTIONAL", "phases": ["PHASE2"]},
            "conditionsModule": {"conditions": ["Cancer"]},
            "armsInterventionsModule": {"interventions": [{"name": "Example drug"}]},
        }}]},
        "provenance": {"provider": "ClinicalTrials.gov"},
    })
    assert trials.search("cancer")["records"][0]["nct_id"] == "NCT00000001"


def test_target_disambiguation_prefers_reviewed_exact_human_records(monkeypatch):
    uniprot = UniProtProvider()
    monkeypatch.setattr(uniprot, "_request", lambda *args, **kwargs: {
        "data": {"results": [
            {"primaryAccession": "C9JYS6", "entryType": "UniProtKB unreviewed (TrEMBL)", "genes": [{"geneName": {"value": "EGFR"}}], "organism": {"scientificName": "Homo sapiens"}},
            {"primaryAccession": "P00533", "entryType": "UniProtKB reviewed (Swiss-Prot)", "genes": [{"geneName": {"value": "EGFR"}}], "organism": {"scientificName": "Homo sapiens"}},
        ]},
        "provenance": {"provider": "UniProt"},
    })
    assert uniprot.search("EGFR", 1)["records"][0]["accession"] == "P00533"

    chembl = ChEMBLProvider()
    monkeypatch.setattr(chembl, "_request", lambda *args, **kwargs: {
        "data": {"targets": [
            {"target_chembl_id": "CHEMBL1824", "pref_name": "ERBB2", "target_type": "SINGLE PROTEIN", "organism": "Homo sapiens", "target_components": [{"accession": "P04626", "target_component_synonyms": [{"component_synonym": "ERBB2"}]}]},
            {"target_chembl_id": "CHEMBL203", "pref_name": "Epidermal growth factor receptor", "target_type": "SINGLE PROTEIN", "organism": "Homo sapiens", "target_components": [{"accession": "P00533", "target_component_synonyms": [{"component_synonym": "EGFR"}]}]},
        ]},
        "provenance": {"provider": "ChEMBL"},
    })
    assert chembl.search_targets("EGFR", 1)["records"][0]["target_chembl_id"] == "CHEMBL203"


def test_provider_tools_are_registered():
    from ouroboros_agent.tools.scientific_tools import register_scientific_tools
    from ouroboros_agent.tools.tooling import get_tool_spec
    register_scientific_tools()
    for name in ("get_protein_sequence", "search_chembl", "search_pubchem", "get_pdb_structure", "search_pdb_by_uniprot", "get_chembl_activities", "search_open_targets", "search_clinical_trials"):
        assert get_tool_spec(name) is not None


def test_tool_router_selects_structure_tools():
    from ouroboros_agent.core.tool_router import route_tool_specs

    names = {spec.name for spec in route_tool_specs("Find an experimental PDB structure for human EGFR", top_k=8)}
    assert "get_pdb_structure" in names or "search_pdb_by_uniprot" in names


def test_campaign_state_machine_reaches_both_review_gates(tmp_path):
    payload = _run_isolated(
        """
import json, uuid
from ouroboros_agent.core import campaign_engine
from ouroboros_agent.core.auth_storage import get_connection, now_iso
from ouroboros_agent.core.campaign_store import create_campaign, create_run, get_campaign, get_run, update_run
from ouroboros_agent.core.job_manager import JobType, job_manager

user_id = str(uuid.uuid4())
with get_connection() as conn:
    conn.execute("INSERT INTO users (id,email,name,password_hash,role,is_verified,created_at,updated_at) VALUES (?,?,?,?, 'user',1,?,?)", (user_id,'campaign@example.com','Campaign','x',now_iso(),now_iso()))
campaign = create_campaign(user_id, 'EGFR evidence campaign', 'Build a traceable EGFR evidence and candidate plan', disease='cancer', targets=['EGFR'], config={'campaign_type': 'hypothesis_discovery', 'review_policy': 'strict', 'hypothesis_limit': 3})
run = create_run(campaign['id'], user_id, 'test-model', {**campaign['config'], 'revision_count': 0})
job1 = job_manager.create_job(JobType.RESEARCH_CAMPAIGN.value, user_id=user_id, enforce_quota=False)
first = campaign_engine.advance_campaign_task(job1.id, {'run_id': run['id']})

campaign_engine.collect_evidence = lambda campaign: {'records': [{'citation_id': 'UNIPROT:P00533', 'source': 'UniProt', 'title': 'EGFR', 'url': 'https://example.test', 'claim': 'record', 'evidence_type': 'protein'}], 'warnings': [], 'providers': {}}
campaign_engine.generate_hypotheses = lambda campaign, evidence, feedback='': {'generation_mode': 'test', 'prompt_version': 'test', 'hypotheses': [{'statement': 'Hypothesis %d' % i, 'rationale': 'Rationale', 'evidence_ids': ['UNIPROT:P00533'], 'counter_evidence_ids': [], 'predictions': ['Prediction'], 'test_plan': ['Test'], 'uncertainty': 'Known limitation'} for i in range(1,4)]}
campaign_engine.review_hypotheses = lambda hypotheses, evidence: [{'hypothesis_index': i, 'scores': {'evidence_support': 3, 'counter_evidence': 1, 'novelty': 1, 'plausibility': 2, 'falsifiability': 3, 'computational_feasibility': 3}, 'verdict': 'review', 'summary': 'test'} for i in range(3)]
update_run(run['id'], status='pending', stage='evidence')
job2 = job_manager.create_job(JobType.RESEARCH_CAMPAIGN.value, user_id=user_id, enforce_quota=False)
second = campaign_engine.advance_campaign_task(job2.id, {'run_id': run['id']})

campaign_engine.build_report = lambda campaign, run, job_id: {'report': 'ok', 'manifest': {'schema_version': 'test'}, 'artifacts': []}
update_run(run['id'], status='pending', stage='executing')
job3 = job_manager.create_job(JobType.RESEARCH_CAMPAIGN.value, user_id=user_id, enforce_quota=False)
third = campaign_engine.advance_campaign_task(job3.id, {'run_id': run['id']})
print(json.dumps({'first': first['stage'], 'second': second['stage'], 'third': third['status'], 'campaign': get_campaign(campaign['id'])['status'], 'run': get_run(run['id'])['status']}))
""",
        tmp_path,
    )
    assert payload == {
        "first": "scope_review",
        "second": "plan_review",
        "third": "complete",
        "campaign": "complete",
        "run": "complete",
    }


def test_adaptive_campaign_config_and_five_hypotheses(tmp_path):
    payload = _run_isolated(
        """
import json, uuid
from ouroboros_agent.core.auth_storage import get_connection, now_iso
from ouroboros_agent.core.campaign_store import create_campaign, create_run, replace_hypotheses

user_id = str(uuid.uuid4())
with get_connection() as conn:
    conn.execute("INSERT INTO users (id,email,name,password_hash,role,is_verified,created_at,updated_at) VALUES (?,?,?,?, 'user',1,?,?)", (user_id,'adaptive@example.com','Adaptive','x',now_iso(),now_iso()))
campaign = create_campaign(user_id, 'Adaptive hypotheses', 'Generate a bounded set of evidence-linked hypotheses', config={'campaign_type': 'hypothesis_discovery', 'review_policy': 'automatic', 'hypothesis_limit': 9, 'max_tool_calls': 'bad'})
run = create_run(campaign['id'], user_id, 'test-model', campaign['config'])
items = [{'statement': 'Hypothesis %d' % i, 'rationale': 'Rationale'} for i in range(1, 7)]
saved = replace_hypotheses(run['id'], items)
print(json.dumps({'campaign_type': campaign['campaign_type'], 'review_policy': campaign['review_policy'], 'hypothesis_limit': campaign['hypothesis_limit'], 'max_tool_calls': campaign['config']['max_tool_calls'], 'saved': len(saved), 'prompt_version': run['prompt_version']}))
""",
        tmp_path,
    )
    assert payload == {
        "campaign_type": "hypothesis_discovery",
        "review_policy": "automatic",
        "hypothesis_limit": 5,
        "max_tool_calls": 20,
        "saved": 5,
        "prompt_version": "campaign-v2",
    }


def test_evidence_and_candidate_campaign_templates_complete_without_routine_gates(tmp_path):
    payload = _run_isolated(
        """
import json, uuid
from ouroboros_agent.core import campaign_engine
from ouroboros_agent.core.auth_storage import get_connection, now_iso
from ouroboros_agent.core.campaign_store import create_campaign, create_run, get_run, get_stage_output
from ouroboros_agent.core.job_manager import JobType, job_manager

user_id = str(uuid.uuid4())
with get_connection() as conn:
    conn.execute("INSERT INTO users (id,email,name,password_hash,role,is_verified,created_at,updated_at) VALUES (?,?,?,?, 'user',1,?,?)", (user_id,'templates@example.com','Templates','x',now_iso(),now_iso()))
campaign_engine.collect_evidence = lambda campaign: {'records': [], 'warnings': [], 'providers': {}}
campaign_engine.build_report = lambda campaign, run, job_id: {'report': 'ok', 'manifest': {'schema_version': 'test'}, 'artifacts': []}

evidence = create_campaign(user_id, 'Evidence template', 'Create a bounded evidence inventory and synthesis', config={'campaign_type': 'evidence_review', 'review_policy': 'standard'})
evidence_run = create_run(evidence['id'], user_id, 'test-model', evidence['config'])
evidence_job = job_manager.create_job(JobType.RESEARCH_CAMPAIGN.value, user_id=user_id, enforce_quota=False)
evidence_result = campaign_engine.advance_campaign_task(evidence_job.id, {'run_id': evidence_run['id']})

candidate = create_campaign(user_id, 'Candidate template', 'Triage a bounded prespecified candidate set without scalar ranking', config={'campaign_type': 'candidate_triage', 'review_policy': 'automatic'}, constraints={'candidate_smiles': []})
candidate_run = create_run(candidate['id'], user_id, 'test-model', candidate['config'])
candidate_job = job_manager.create_job(JobType.RESEARCH_CAMPAIGN.value, user_id=user_id, enforce_quota=False)
candidate_result = campaign_engine.advance_campaign_task(candidate_job.id, {'run_id': candidate_run['id']})

print(json.dumps({
    'evidence': evidence_result['status'],
    'evidence_stage': get_run(evidence_run['id'])['current_stage'],
    'synthesis_saved': get_stage_output(evidence_run['id'], 'synthesis') is not None,
    'candidate': candidate_result['status'],
    'candidate_stage': get_run(candidate_run['id'])['current_stage'],
    'triage_saved': get_stage_output(candidate_run['id'], 'candidate_triage') is not None,
}))
""",
        tmp_path,
    )
    assert payload == {
        "evidence": "complete",
        "evidence_stage": "complete",
        "synthesis_saved": True,
        "candidate": "complete",
        "candidate_stage": "complete",
        "triage_saved": True,
    }


def test_campaign_failure_is_persisted_and_archived_campaign_cannot_restart(tmp_path):
    payload = _run_isolated(
        """
import json, uuid
from ouroboros_agent.core import campaign_engine
from ouroboros_agent.core.auth_storage import get_connection, now_iso
from ouroboros_agent.core.campaign_store import archive_campaign, create_campaign, create_run, get_campaign, get_run, update_run
from ouroboros_agent.core.job_manager import JobType, job_manager

user_id = str(uuid.uuid4())
with get_connection() as conn:
    conn.execute("INSERT INTO users (id,email,name,password_hash,role,is_verified,created_at,updated_at) VALUES (?,?,?,?, 'user',1,?,?)", (user_id,'campaign-failure@example.com','Campaign failure','x',now_iso(),now_iso()))
campaign = create_campaign(user_id, 'Failure recovery campaign', 'Verify Campaign state after a provider failure', targets=['EGFR'])
run = create_run(campaign['id'], user_id, 'test-model', {'revision_count': 0})
update_run(run['id'], status='pending', stage='evidence')
job = job_manager.create_job(JobType.RESEARCH_CAMPAIGN.value, user_id=user_id, enforce_quota=False)
campaign_engine.collect_evidence = lambda campaign: (_ for _ in ()).throw(RuntimeError('provider unavailable'))
try:
    campaign_engine.advance_campaign_task(job.id, {'run_id': run['id']})
except RuntimeError:
    pass
failed_run = get_run(run['id'])
failed_campaign = get_campaign(campaign['id'])
next_run = create_run(campaign['id'], user_id, 'test-model', {'revision_count': 0})

archived = create_campaign(user_id, 'Archived campaign', 'Verify archived campaigns remain immutable')
archive_campaign(archived['id'], user_id)
archived_blocked = False
try:
    create_run(archived['id'], user_id, 'test-model', {})
except ValueError:
    archived_blocked = True
print(json.dumps({'run_status': failed_run['status'], 'stage': failed_run['current_stage'], 'campaign_status': failed_campaign['status'], 'next_version': next_run['version'], 'archived_blocked': archived_blocked}))
""",
        tmp_path,
    )
    assert payload == {
        "run_status": "failed",
        "stage": "evidence",
        "campaign_status": "failed",
        "next_version": 2,
        "archived_blocked": True,
    }


def test_manifest_records_output_checksum(tmp_path):
    output = tmp_path / "result.csv"
    output.write_text("SMILES,score\nCCO,1\n", encoding="utf-8")
    manifest = build_manifest(artifact_type="test", job_id="job-1", random_seed=42)
    manifest_path = write_manifest(tmp_path / "result.manifest.json", manifest, output)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["outputs"][0]["sha256"] == file_sha256(output)


def test_rq_enqueue_uses_supported_timeout_keyword(monkeypatch):
    from types import SimpleNamespace

    import ouroboros_agent.core.task_queue as task_queue_module

    captured = {}

    class FakeQueue:
        def enqueue_call(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(id="rq:test")

    job = SimpleNamespace(
        queue_name="standard",
        timeout_seconds=60,
        max_retries=0,
    )
    monkeypatch.setattr(
        task_queue_module.job_manager,
        "get_job",
        lambda job_id: job,
    )
    monkeypatch.setattr(
        task_queue_module.job_manager,
        "set_queue_metadata",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        task_queue_module.job_manager,
        "set_backend_job_id",
        lambda *args, **kwargs: None,
    )
    queue = task_queue_module.TaskQueue("rq")
    monkeypatch.setattr(queue, "_rq_queue", lambda name: FakeQueue())

    backend_id = queue.enqueue(
        "job-1",
        "system.noop",
        {},
        timeout_seconds=42,
    )

    assert backend_id == "rq:test"
    assert captured["timeout"] == 42
    assert ":" not in captured["job_id"]
    assert "job_timeout" not in captured
