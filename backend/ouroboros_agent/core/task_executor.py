"""
Background task executor for long-running tasks.

This module provides a thread pool for executing tasks in the background,
allowing the API to return immediately while tasks run asynchronously.
"""

import threading
import concurrent.futures
from typing import Callable, Any, Optional, Dict
from functools import wraps
import logging
import traceback
from datetime import datetime
import asyncio

logger = logging.getLogger(__name__)


class TaskExecutor:
    """
    Thread pool executor for background tasks.
    
    This allows long-running tasks (like molecule generation, similarity search)
    to run in the background without blocking the API.
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, max_workers: int = 8):
        """
        Initialize the task executor.
        
        Args:
            max_workers: Maximum number of concurrent tasks (default: 8)
        """
        if self._initialized:
            return
        
        self._max_workers = max_workers
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="TaskExecutor"
        )
        self._futures: Dict[str, concurrent.futures.Future] = {}
        self._initialized = True
        
        logger.info(f"🚀 TaskExecutor initialized with {max_workers} workers")
    
    def submit(self, job_id: str, func: Callable, *args, **kwargs) -> concurrent.futures.Future:
        """
        Submit a task for background execution.
        
        Args:
            job_id: Job ID for tracking
            func: Function to execute
            *args, **kwargs: Arguments to pass to the function
            
        Returns:
            Future object for the task
        """
        future = self._executor.submit(func, *args, **kwargs)
        self._futures[job_id] = future
        
        # Add callback to clean up and update job status
        def on_complete(f):
            try:
                result = f.result()
                logger.debug(f"Task {job_id} completed successfully")
            except Exception as e:
                logger.error(f"Task {job_id} failed: {e}")
            finally:
                # Clean up future reference
                self._futures.pop(job_id, None)
        
        future.add_done_callback(on_complete)
        
        logger.info(f"📋 Task {job_id} submitted to executor")
        return future
    
    def submit_async(self, job_id: str, func: Callable, *args, **kwargs):
        """
        Submit a task and return immediately (fire-and-forget).
        
        This is for endpoints that want to return a job ID immediately
        while the task runs in background.
        """
        def wrapper():
            from ouroboros_agent.core.job_manager import job_manager, JobStatus
            try:
                job_manager.update_job(job_id, status=JobStatus.RUNNING.value, progress=5.0)
                result = func(*args, **kwargs)
                job_manager.complete_job(job_id, result=result)
                return result
            except Exception as e:
                logger.error(f"Background task {job_id} failed: {e}")
                logger.error(traceback.format_exc())
                job_manager.fail_job(job_id, str(e))
                raise
        
        return self.submit(job_id, wrapper)
    
    def get_future(self, job_id: str) -> Optional[concurrent.futures.Future]:
        """Get the future for a job."""
        return self._futures.get(job_id)
    
    def is_running(self, job_id: str) -> bool:
        """Check if a task is still running."""
        future = self._futures.get(job_id)
        if future:
            return future.running() or not future.done()
        return False
    
    def cancel(self, job_id: str) -> bool:
        """
        Attempt to cancel a task.
        
        Returns:
            True if cancelled, False if already running/completed
        """
        future = self._futures.get(job_id)
        if future:
            cancelled = future.cancel()
            if cancelled:
                self._futures.pop(job_id, None)
            return cancelled
        return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get executor statistics."""
        return {
            "max_workers": self._max_workers,
            "active_tasks": len([f for f in self._futures.values() if f.running()]),
            "pending_tasks": len([f for f in self._futures.values() if not f.done() and not f.running()]),
            "total_tracked": len(self._futures)
        }
    
    def shutdown(self, wait: bool = True):
        """Shutdown the executor."""
        logger.info("🛑 Shutting down TaskExecutor...")
        self._executor.shutdown(wait=wait)


def run_in_background(job_manager_update: bool = True):
    """
    Decorator to run a function in background thread.
    
    Use this to wrap long-running API endpoint handlers so they
    return immediately while the actual work runs in background.
    
    Example:
        @run_in_background()
        def generate_molecules(job_id, params):
            # Long running task
            pass
    """
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(job_id: str, *args, **kwargs):
            from ouroboros_agent.core.job_manager import job_manager, JobStatus
            
            def task_wrapper():
                try:
                    # Update job status to running
                    if job_manager_update:
                        job_manager.update_job(job_id, status=JobStatus.RUNNING.value, progress=5.0)
                    
                    # Execute the actual function
                    result = func(job_id, *args, **kwargs)
                    
                    # Mark as complete
                    if job_manager_update:
                        job_manager.complete_job(job_id, result=result)
                    
                    return result
                    
                except Exception as e:
                    logger.error(f"Background task {job_id} failed: {e}")
                    logger.error(traceback.format_exc())
                    
                    if job_manager_update:
                        job_manager.fail_job(job_id, str(e))
                    
                    raise
            
            # Submit to executor
            executor = TaskExecutor()
            return executor.submit(job_id, task_wrapper)
        
        return wrapper
    return decorator


async def run_sync_in_thread(func: Callable, *args, **kwargs):
    """
    Run a synchronous function in a thread pool without blocking the event loop.
    
    This allows long-running sync code to run without blocking other requests.
    """
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lambda: func(*args, **kwargs))


# Singleton instance
task_executor = TaskExecutor()
