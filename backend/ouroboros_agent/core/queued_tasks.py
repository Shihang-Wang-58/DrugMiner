"""Small built-in queued tasks used for diagnostics and reliability tests."""

import time
from typing import Any, Dict

from ouroboros_agent.core.job_manager import job_manager
from ouroboros_agent.core.task_queue import NonRetryableTaskError


def noop_task(job_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    duration = max(0.0, min(float(payload.get("duration", 0.0)), 30.0))
    fail_mode = str(payload.get("fail_mode", "")).lower()
    steps = max(1, int(duration * 5))
    for index in range(steps):
        if job_manager.is_cancel_requested(job_id):
            return {"status": "cancelled", "job_id": job_id}
        if duration:
            time.sleep(duration / steps)
        job_manager.update_job(
            job_id,
            progress=min(90.0, 10.0 + (index + 1) * 80.0 / steps),
        )
    if fail_mode == "validation":
        raise NonRetryableTaskError("Requested validation failure")
    if fail_mode == "transient":
        raise RuntimeError("Requested transient failure")
    if fail_mode == "transient_once":
        current = job_manager.get_job(job_id)
        if current and int(current.attempt or 0) <= 1:
            raise RuntimeError("Requested one-time transient failure")

    output: Dict[str, Any] = {
        "status": "success",
        "job_id": job_id,
        "echo": payload.get("echo"),
    }
    artifact_text = payload.get("artifact_text")
    if artifact_text is not None:
        from ouroboros_agent.core.result_storage import result_storage

        result = result_storage.store_result(
            job_id,
            str(artifact_text),
            filename="reliability-artifact.txt",
            content_type="text/plain",
        )
        output["artifact_id"] = result.id
    return output
