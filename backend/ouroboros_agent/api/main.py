"""
FastAPI application for Ouroboros Agent.

This module provides the main FastAPI application that exposes
Ouroboros functionality as RESTful APIs for LLM Agent integration.
"""

import os
import sys
import warnings
from pathlib import Path
from typing import List, Optional
from contextlib import asynccontextmanager

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    # Try to find .env in different locations
    current_file = Path(__file__).resolve()
    quiet_env_log = os.getenv("DRUGMINER_QUIET_ENV_LOG", "true").lower() == "true"
    if not quiet_env_log:
        print(f"📍 Current file: {current_file}")
    
    # current_file = ouroboros_agent/api/main.py
    # parent = api/, parent.parent = ouroboros_agent/, parent.parent.parent = Ouroboros/ or OB_Agent/
    env_paths = [
        Path(os.environ["DRUGMINER_ENV_FILE"]) if os.getenv("DRUGMINER_ENV_FILE") else current_file.parents[3] / "config" / ".env",
        current_file.parent.parent.parent / ".env",  # ouroboros_agent/api/main.py -> Ouroboros/.env (local)
        current_file.parent.parent.parent.parent / ".env",  # OB_Agent/.env (if Ouroboros subdir exists)
        current_file.parent.parent / ".env",  # ouroboros_agent/.env
        Path.cwd() / ".env",  # Current working directory
        Path.cwd() / "Ouroboros" / ".env",  # CWD/Ouroboros/.env
        current_file.parent / ".env",  # api/.env
    ]
    
    env_loaded = False
    for env_path in env_paths:
        if not quiet_env_log:
            print(f"🔍 Checking for .env at: {env_path} (exists: {env_path.exists()})")
        if env_path.exists():
            # Read .env content to verify
            try:
                with open(env_path, 'r') as f:
                    content = f.read()
                    has_mail = 'MAIL_USERNAME' in content or 'SMTP_USERNAME' in content
                    if not quiet_env_log:
                        print(f"📄 .env has MAIL config: {has_mail}")
            except:
                pass
            
            # systemd, Docker, and shell environment values must take precedence.
            load_dotenv(env_path, override=False)
            if not quiet_env_log:
                print(f"✅ Loaded environment from: {env_path}")
            # Verify loading (check both MAIL_* and SMTP_* prefixes)
            mail_user = os.getenv("MAIL_USERNAME", "") or os.getenv("SMTP_USERNAME", "")
            mail_pass = os.getenv("MAIL_PASSWORD", "") or os.getenv("SMTP_PASSWORD", "")
            if not quiet_env_log:
                print(f"📧 Email credentials loaded: {'Yes' if mail_user and mail_pass else 'No (check .env file)'}")
                if mail_user:
                    print("📧 Email user configured")
                else:
                    print("📧 Email username not configured")
            env_loaded = True
            break
    
    if not env_loaded:
        if not quiet_env_log:
            print("⚠️ No .env file found in any expected location")
            print(f"   Current file: {current_file}")
            print(f"   Current working directory: {Path.cwd()}")
        
except ImportError:
    print("⚠️ python-dotenv not installed, using system environment variables")

# Suppress RDKit deprecation warnings
warnings.filterwarnings("ignore", message=".*DEPRECATION.*MorganGenerator.*")
warnings.filterwarnings("ignore", message=".*DEPRECATION WARNING.*")
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Suppress RDKit's C++ level warnings (only if rdkit is installed)
try:
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
except ImportError:
    pass

import logging
import json
from datetime import datetime
import torch
from ouroboros_agent.core.filesystem import ensure_private_directory, prepare_private_file
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

# 确保日志目录存在
ensure_private_directory("logs")
prepare_private_file("logs/api_requests.log")

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('logs/api_requests.log', mode='a', encoding='utf-8')
    ]
)
logger = logging.getLogger("ouroboros_api")

# Add ouroboros to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "ouroboros"))

from ouroboros_agent.api.routes import (
    auth_router,
    screening_router,
    modeling_router,
    generation_router,
    utils_router,
    agent_router,
    affinity_router,
    email_router,
    jobs_router,
    progress_router,
    docking_router,
    results_router,
    admin_router,
    research_router,
    structures_router,
    campaigns_router,
)
from ouroboros_agent.api.schemas import HealthCheckResponse
from ouroboros_agent.config import get_config, init_config
from ouroboros_agent.core.auth import assert_secure_auth_config, get_current_user, require_admin
from ouroboros_agent import __version__




def _parse_cors_origins() -> List[str]:
    raw = os.getenv("DRUGMINER_CORS_ORIGINS", "").strip()
    if raw:
        return [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    if os.getenv("DRUGMINER_PUBLIC_DEPLOYMENT", "false").lower() == "true":
        return []  # Set DRUGMINER_CORS_ORIGINS for your deployment.
    return ["*"]


def _body_logging_enabled() -> bool:
    return os.getenv("DRUGMINER_LOG_REQUEST_BODY", "false").lower() == "true"


def _redact_log_value(key: str, value):
    sensitive_tokens = (
        "password", "token", "secret", "authorization", "pdb_content",
        "protein", "sequence", "smiles_list", "rows", "ligands", "targets",
    )
    key_l = str(key).lower()
    if any(token in key_l for token in sensitive_tokens):
        if isinstance(value, list):
            return f"[redacted list: {len(value)} items]"
        if isinstance(value, dict):
            return "[redacted object]"
        if value is None:
            return None
        return "[redacted]"
    if isinstance(value, str) and len(value) > 200:
        return value[:200] + "...(truncated)"
    if isinstance(value, list) and len(value) > 10:
        return value[:10] + ["...(truncated)"]
    return value

def get_client_ip(request: Request) -> str:
    """
    获取客户端真实 IP 地址。
    
    支持通过代理（如 Nginx）转发的请求：
    - 优先使用 X-Forwarded-For（多层代理时取第一个IP）
    - 其次使用 X-Real-IP
    - 最后使用直接连接的 client.host
    
    Args:
        request: FastAPI Request 对象
        
    Returns:
        客户端 IP 地址字符串
    """
    x_forwarded_for = request.headers.get("X-Forwarded-For")
    if x_forwarded_for:
        # X-Forwarded-For 格式: "client, proxy1, proxy2"
        return x_forwarded_for.split(",")[0].strip()
    
    x_real_ip = request.headers.get("X-Real-IP")
    if x_real_ip:
        return x_real_ip.strip()
    
    return request.client.host if request.client else "unknown"


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """中间件：记录所有 API 请求的输入"""
    
    async def dispatch(self, request: Request, call_next):
        # 记录请求开始时间
        start_time = datetime.now()
        
        # 获取请求信息
        method = request.method
        path = request.url.path
        client_ip = get_client_ip(request)
        
        # 对于 POST/PUT/PATCH 请求，尝试获取请求体
        body = None
        if _body_logging_enabled() and method in ["POST", "PUT", "PATCH"]:
            try:
                body_bytes = await request.body()
                if body_bytes:
                    try:
                        body = json.loads(body_bytes.decode('utf-8'))
                        # 截断过长的 SMILES 或数据
                        if isinstance(body, dict):
                            body_log = {}
                            for k, v in body.items():
                                body_log[k] = _redact_log_value(k, v)
                            body = body_log
                    except json.JSONDecodeError:
                        body = "(non-JSON body)"
            except Exception:
                body = "(could not read body)"
        
        # 记录请求日志
        logger.info(f"📥 REQUEST: {method} {path} from {client_ip}")
        if body:
            logger.info(f"   BODY: {json.dumps(body, ensure_ascii=False, default=str)}")
        
        # 处理请求
        response = await call_next(request)
        
        # 计算处理时间
        process_time = (datetime.now() - start_time).total_seconds()
        
        # 记录响应日志
        logger.info(f"📤 RESPONSE: {method} {path} - {response.status_code} ({process_time:.2f}s)")
        
        return response


def get_available_models() -> List[str]:
    """Get list of available Ouroboros models."""
    config = get_config()
    models = []
    
    if config.models_dir.exists():
        for item in config.models_dir.iterdir():
            if item.is_dir() and (item / "MolEncoder.pt").exists():
                models.append(item.name)
    
    return models


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    print(f"🐍 Ouroboros Agent v{__version__} starting...")
    print(f"🔧 GPU available: {torch.cuda.is_available()}")
    
    # Auto-select best GPU
    if torch.cuda.is_available():
        try:
            from ouroboros_agent.core.gpu_utils import select_best_gpu, get_gpu_memory_info
            gpu_info = get_gpu_memory_info()
            for gpu in gpu_info:
                print(f"   GPU {gpu['gpu_id']} ({gpu['name']}): "
                      f"{gpu['free_gb']:.1f}GB free / {gpu['total_gb']:.1f}GB total")
            best_gpu = select_best_gpu()
            if best_gpu is not None:
                torch.cuda.set_device(best_gpu)
                print(f"✅ Auto-selected GPU {best_gpu}")
        except Exception as e:
            print(f"⚠️ GPU auto-selection failed: {e}")
    
    config = get_config()
    print(f"📁 Models directory: {config.models_dir}")
    print(f"📁 Datasets directory: {config.datasets_dir}")
    
    models = get_available_models()
    print(f"🤖 Available models: {models}")
    try:
        from ouroboros_agent.core.job_manager import job_manager
        stale_seconds = int(os.getenv("DRUGMINER_JOB_STALE_SECONDS", "300"))
        reconciled = job_manager.reconcile_stale_jobs(stale_seconds=stale_seconds)
        if reconciled:
            logger.warning("Reconciled %d stale running jobs", reconciled)
    except Exception as exc:
        logger.warning("Job reconciliation failed: %s", exc)

    yield
    
    # Shutdown
    print("👋 Ouroboros Agent shutting down...")


def create_app(
    ouroboros_root: Optional[str] = None,
    models_dir: Optional[str] = None,
    datasets_dir: Optional[str] = None,
    default_model: str = "Ouroboros_M1c",
    enable_cors: bool = True,
    cors_origins: List[str] = None
) -> FastAPI:
    """
    Create and configure the FastAPI application.
    
    Args:
        ouroboros_root: Root directory of Ouroboros installation.
        models_dir: Directory containing Ouroboros models.
        datasets_dir: Directory containing datasets.
        default_model: Default model to use.
        enable_cors: Whether to enable CORS middleware.
        cors_origins: List of allowed CORS origins.
    
    Returns:
        Configured FastAPI application.
    """
    # Initialize configuration
    init_config(
        ouroboros_root=ouroboros_root,
        models_dir=models_dir,
        datasets_dir=datasets_dir,
        default_model=default_model
    )
    assert_secure_auth_config()
    
    # Create app
    app = FastAPI(
        title="Ouroboros Agent API",
        description="""
# Ouroboros Agent API

API service for Ouroboros molecular modeling and generation.

## Features

- **Virtual Screening**: PharmProfiler-based ligand similarity screening
- **Property Modeling**: Train QSAR/ADMET prediction models
- **Molecular Generation**: Chemical exploration, migration, and fusion

## For LLM Agents

This API is designed for integration with LLM agents for automated
drug discovery workflows. Each endpoint returns structured JSON
responses suitable for agent processing.

## Links

- [Ouroboros Paper](https://doi.org/10.1101/2025.03.18.643899)
- [GitHub Repository](https://github.com/Wang-Lin-boop/Ouroboros)
        """,
        version=__version__,
        lifespan=lifespan,
        docs_url=None if os.getenv("DRUGMINER_DISABLE_DOCS", "false").lower() == "true" else "/docs",
        redoc_url=None if os.getenv("DRUGMINER_DISABLE_DOCS", "false").lower() == "true" else "/redoc"
    )
    
    # Add CORS middleware
    if enable_cors:
        origins = cors_origins or _parse_cors_origins()
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    
    # Add request logging middleware
    app.add_middleware(RequestLoggingMiddleware)
    
    # Include routers. Public pages can call health/root/auth; computational APIs require login.
    protected = [Depends(get_current_user)]
    app.include_router(auth_router)
    app.include_router(screening_router, dependencies=protected)
    app.include_router(modeling_router, dependencies=protected)
    app.include_router(generation_router, dependencies=protected)
    app.include_router(utils_router, dependencies=protected)
    app.include_router(agent_router)
    app.include_router(affinity_router, dependencies=protected)
    app.include_router(email_router, dependencies=protected)
    app.include_router(jobs_router)
    app.include_router(progress_router, dependencies=protected)
    app.include_router(docking_router, dependencies=protected)
    app.include_router(results_router)
    app.include_router(admin_router)
    app.include_router(research_router, dependencies=protected)
    app.include_router(structures_router, dependencies=protected)
    app.include_router(campaigns_router)
    
    @app.get("/health/live", tags=["Health"], summary="Liveness Check")
    async def health_live():
        return {"status": "ok", "version": __version__}

    @app.get("/health/ready", tags=["Health"], summary="Readiness Check")
    async def health_ready():
        checks = {}
        try:
            from ouroboros_agent.core.auth_storage import get_connection
            with get_connection() as conn:
                checks["sqlite"] = conn.execute("SELECT 1").fetchone()[0] == 1
        except Exception as exc:
            checks["sqlite"] = False
            checks["sqlite_error"] = str(exc)
        checks["models"] = bool(get_available_models())
        try:
            from ouroboros_agent.core.task_queue import task_queue
            queue_status = task_queue.stats()
            checks["queue"] = queue_status.get("redis") != "error"
            checks["queue_backend"] = queue_status.get("backend")
        except Exception as exc:
            checks["queue"] = False
            checks["queue_error"] = str(exc)
        ready = all(checks.get(name, False) for name in ("sqlite", "models", "queue"))
        if not ready:
            raise HTTPException(status_code=503, detail={"status": "not_ready", "checks": checks})
        return {"status": "ready", "version": __version__, "checks": checks}

    @app.get(
        "/health",
        response_model=HealthCheckResponse,
        tags=["Health"],
        summary="Compatibility Health Check",
    )
    async def health_check():
        return HealthCheckResponse(
            status="ok",
            version=__version__,
            gpu_available=torch.cuda.is_available(),
            models_available=get_available_models(),
            boltz2_available=False,
        )

    @app.get("/health/dependencies", tags=["Health"], summary="Dependency Check (Admin Only)")
    async def health_dependencies(user: dict = Depends(get_current_user)):
        require_admin(user)
        dependencies = {"gpu_available": torch.cuda.is_available(), "models": get_available_models()}
        try:
            from ouroboros_agent.core.boltz_affinity import check_boltz_installation
            dependencies["boltz2"] = check_boltz_installation()
        except Exception as exc:
            dependencies["boltz2"] = {"installed": False, "error": str(exc)}
        xdock_home = Path(os.getenv("XDOCK_HOME", str(Path(__file__).resolve().parents[3] / "external" / "xdock")))
        dependencies["xdock"] = {
            "installed": (xdock_home / "run_pipeline.py").exists(),
            "home": str(xdock_home),
            "python": os.getenv("XDOCK_PYTHON", sys.executable),
        }
        from ouroboros_agent.core.task_queue import task_queue
        dependencies["queue"] = task_queue.stats()
        return {"status": "ok", "version": __version__, "dependencies": dependencies}

    @app.get(
        "/gpu/status",
        tags=["Health"],
        summary="GPU Status",
        description="Get detailed GPU memory status for all available GPUs."
    )
    async def gpu_status():
        """Get GPU status and memory info."""
        if not torch.cuda.is_available():
            return {
                "cuda_available": False,
                "gpus": [],
                "recommended_gpu": None
            }
        
        try:
            from ouroboros_agent.core.gpu_utils import get_gpu_memory_info, select_best_gpu
            gpu_info = get_gpu_memory_info()
            best_gpu = select_best_gpu()
            
            return {
                "cuda_available": True,
                "gpu_count": len(gpu_info),
                "gpus": gpu_info,
                "recommended_gpu": best_gpu,
                "current_device": torch.cuda.current_device()
            }
        except Exception as e:
            return {
                "cuda_available": True,
                "error": str(e),
                "gpus": []
            }
    
    @app.get(
        "/",
        tags=["Health"],
        summary="Root",
        description="API root endpoint."
    )
    async def root():
        """Root endpoint."""
        return {
            "name": "Ouroboros Agent API",
            "version": __version__,
            "docs": "/docs",
            "health": "/health"
        }
    
    return app


# Default application instance
app = create_app()


def run_server():
    """Console entry point for the DrugMiner API."""
    import uvicorn
    host = os.environ.get("OUROBOROS_HOST", "0.0.0.0")
    port = int(os.environ.get("OUROBOROS_PORT", os.environ.get("API_PORT", "8000")))
    reload_enabled = os.environ.get("OUROBOROS_RELOAD", "false").lower() == "true"
    uvicorn.run(
        "ouroboros_agent.api.main:app",
        host=host,
        port=port,
        reload=reload_enabled,
    )


if __name__ == "__main__":
    run_server()
