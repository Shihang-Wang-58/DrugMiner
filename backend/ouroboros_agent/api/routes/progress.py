"""
API routes for real-time progress tracking via Server-Sent Events.
"""

import json
import uuid
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from typing import Optional
from pydantic import BaseModel, Field

from ouroboros_agent.core.progress import progress_tracker, TaskStage


router = APIRouter(prefix="/progress", tags=["Progress"])


class CreateTaskRequest(BaseModel):
    """Request to create a task for progress tracking."""
    description: str = Field(..., description="Task description")


class TaskInfoResponse(BaseModel):
    """Task information response."""
    task_id: str
    stage: str
    progress: float
    message: str
    started_at: str
    updated_at: str
    details: dict = Field(default_factory=dict)
    error: Optional[str] = None


@router.post(
    "/task",
    response_model=TaskInfoResponse,
    summary="Create Progress Task",
    description="Create a new task for progress tracking. Returns a task_id for SSE subscription."
)
async def create_progress_task(request: CreateTaskRequest):
    """Create a new progress tracking task."""
    task_id = str(uuid.uuid4())[:8]
    task = progress_tracker.create_task(task_id, request.description)
    info = progress_tracker.get_progress(task_id)
    
    return TaskInfoResponse(**info.to_dict())


@router.get(
    "/task/{task_id}",
    response_model=TaskInfoResponse,
    summary="Get Task Progress",
    description="Get current progress for a task."
)
async def get_task_progress(task_id: str):
    """Get current task progress."""
    info = progress_tracker.get_progress(task_id)
    if not info:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    
    return TaskInfoResponse(**info.to_dict())


@router.get(
    "/stream/{task_id}",
    summary="Stream Task Progress (SSE)",
    description="""
    Subscribe to real-time progress updates via Server-Sent Events.
    
    Connect to this endpoint using EventSource in JavaScript:
    ```javascript
    const source = new EventSource('/progress/stream/task-id');
    source.onmessage = (event) => {
        const progress = JSON.parse(event.data);
        console.log(progress);
    };
    ```
    """
)
async def stream_progress(task_id: str):
    """Stream task progress via SSE."""
    info = progress_tracker.get_progress(task_id)
    if not info:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    
    async def event_generator():
        async for update in progress_tracker.subscribe(task_id):
            if update.get("heartbeat"):
                yield f": heartbeat\n\n"
            else:
                data = json.dumps(update)
                yield f"data: {data}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@router.delete(
    "/task/{task_id}",
    summary="Cleanup Task",
    description="Remove a completed task from progress tracker."
)
async def cleanup_task(task_id: str):
    """Cleanup a completed task."""
    progress_tracker.cleanup(task_id)
    return {"message": f"Task {task_id} cleaned up"}


@router.get(
    "/stages",
    summary="Get Task Stages",
    description="Get all possible task stages."
)
async def get_stages():
    """Get all task stages."""
    return {"stages": [s.value for s in TaskStage]}
