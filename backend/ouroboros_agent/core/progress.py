"""
Progress tracking for long-running tasks with SSE support.
"""

import asyncio
import json
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Any, Optional, List, Callable, AsyncGenerator
from enum import Enum


class TaskStage(str, Enum):
    """Task execution stages."""
    QUEUED = "queued"
    LOADING_MODEL = "loading_model"
    PROCESSING = "processing"
    GENERATING = "generating"
    POST_PROCESSING = "post_processing"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ProgressInfo:
    """Progress information for a task."""
    task_id: str
    stage: str
    progress: float  # 0-100
    message: str
    started_at: str
    updated_at: str
    details: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "stage": self.stage,
            "progress": self.progress,
            "message": self.message,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "details": self.details,
            "error": self.error
        }


class ProgressTracker:
    """
    Thread-safe progress tracker for long-running tasks.
    
    Usage:
        tracker = progress_tracker.create_task("task-123", "Chemical Exploration")
        tracker.update(10, "Loading model...")
        tracker.update(50, "Generating molecules...", {"step": 100, "total": 200})
        tracker.complete("Generated 50 molecules")
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if hasattr(self, '_initialized'):
            return
        self._initialized = True
        self._tasks: Dict[str, ProgressInfo] = {}
        self._subscribers: Dict[str, List[asyncio.Queue]] = {}
        self._lock = threading.Lock()
    
    def create_task(self, task_id: str, description: str) -> 'TaskProgress':
        """Create a new task for tracking."""
        now = datetime.now().isoformat()
        info = ProgressInfo(
            task_id=task_id,
            stage=TaskStage.QUEUED.value,
            progress=0,
            message=description,
            started_at=now,
            updated_at=now
        )
        with self._lock:
            self._tasks[task_id] = info
            self._subscribers[task_id] = []
        
        return TaskProgress(self, task_id)
    
    def update(self, task_id: str, progress: float, message: str, 
               stage: Optional[str] = None, details: Optional[Dict] = None):
        """Update task progress."""
        with self._lock:
            if task_id not in self._tasks:
                return
            
            info = self._tasks[task_id]
            info.progress = progress
            info.message = message
            info.updated_at = datetime.now().isoformat()
            if stage:
                info.stage = stage
            if details:
                info.details.update(details)
            
            # Notify subscribers
            self._notify(task_id)
    
    def complete(self, task_id: str, message: str = "Completed"):
        """Mark task as completed."""
        with self._lock:
            if task_id not in self._tasks:
                return
            
            info = self._tasks[task_id]
            info.progress = 100
            info.stage = TaskStage.COMPLETED.value
            info.message = message
            info.updated_at = datetime.now().isoformat()
            self._notify(task_id)
    
    def fail(self, task_id: str, error: str):
        """Mark task as failed."""
        with self._lock:
            if task_id not in self._tasks:
                return
            
            info = self._tasks[task_id]
            info.stage = TaskStage.FAILED.value
            info.error = error
            info.message = f"Failed: {error}"
            info.updated_at = datetime.now().isoformat()
            self._notify(task_id)
    
    # Alias for backwards compatibility
    def fail_task(self, task_id: str, error: str):
        """Alias for fail()."""
        return self.fail(task_id, error)
    
    def complete_task(self, task_id: str, result: Any = None):
        """Alias for complete()."""
        return self.complete(task_id, result)
    
    def get_progress(self, task_id: str) -> Optional[ProgressInfo]:
        """Get current progress for a task."""
        return self._tasks.get(task_id)
    
    def _notify(self, task_id: str):
        """Notify all subscribers of a progress update."""
        if task_id in self._subscribers:
            info = self._tasks[task_id]
            for queue in self._subscribers[task_id]:
                try:
                    queue.put_nowait(info.to_dict())
                except asyncio.QueueFull:
                    pass
    
    async def subscribe(self, task_id: str) -> AsyncGenerator[Dict[str, Any], None]:
        """Subscribe to progress updates for a task."""
        queue: asyncio.Queue = asyncio.Queue(maxsize=100)
        
        with self._lock:
            if task_id not in self._subscribers:
                self._subscribers[task_id] = []
            self._subscribers[task_id].append(queue)
            
            # Send current state immediately
            if task_id in self._tasks:
                yield self._tasks[task_id].to_dict()
        
        try:
            while True:
                try:
                    data = await asyncio.wait_for(queue.get(), timeout=30)
                    yield data
                    
                    # Stop if completed or failed
                    if data.get("stage") in [TaskStage.COMPLETED.value, TaskStage.FAILED.value]:
                        break
                except asyncio.TimeoutError:
                    # Send heartbeat
                    yield {"heartbeat": True, "task_id": task_id}
        finally:
            with self._lock:
                if task_id in self._subscribers:
                    self._subscribers[task_id].remove(queue)
    
    def cleanup(self, task_id: str):
        """Clean up completed task."""
        with self._lock:
            self._tasks.pop(task_id, None)
            self._subscribers.pop(task_id, None)


class TaskProgress:
    """Helper class for updating task progress."""
    
    def __init__(self, tracker: ProgressTracker, task_id: str):
        self._tracker = tracker
        self._task_id = task_id
    
    @property
    def task_id(self) -> str:
        return self._task_id
    
    def update(self, progress: float, message: str, 
               stage: Optional[str] = None, details: Optional[Dict] = None):
        """Update progress."""
        self._tracker.update(self._task_id, progress, message, stage, details)
    
    def loading_model(self, message: str = "Loading model..."):
        """Mark as loading model."""
        self._tracker.update(self._task_id, 10, message, TaskStage.LOADING_MODEL.value)
    
    def processing(self, progress: float, message: str, **details):
        """Mark as processing."""
        self._tracker.update(self._task_id, progress, message, TaskStage.PROCESSING.value, details)
    
    def generating(self, step: int, total_steps: int, message: Optional[str] = None):
        """Update generation progress."""
        progress = 10 + (step / total_steps) * 80  # 10-90%
        msg = message or f"Generating... Step {step}/{total_steps}"
        self._tracker.update(
            self._task_id, progress, msg, 
            TaskStage.GENERATING.value, 
            {"step": step, "total_steps": total_steps}
        )
    
    def finalizing(self, message: str = "Finalizing results..."):
        """Mark as finalizing."""
        self._tracker.update(self._task_id, 95, message, TaskStage.FINALIZING.value)
    
    def complete(self, message: str = "Completed"):
        """Mark as completed."""
        self._tracker.complete(self._task_id, message)
    
    def fail(self, error: str):
        """Mark as failed."""
        self._tracker.fail(self._task_id, error)


# Global instance
progress_tracker = ProgressTracker()
