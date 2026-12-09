"""
API routes module.
"""

from fastapi import Request

from ouroboros_agent.api.routes.auth import router as auth_router
from ouroboros_agent.api.routes.screening import router as screening_router
from ouroboros_agent.api.routes.modeling import router as modeling_router
from ouroboros_agent.api.routes.generation import router as generation_router
from ouroboros_agent.api.routes.utils import router as utils_router
from ouroboros_agent.api.routes.agent import router as agent_router
from ouroboros_agent.api.routes.affinity import router as affinity_router
from ouroboros_agent.api.routes.email import router as email_router
from ouroboros_agent.api.routes.jobs import router as jobs_router
from ouroboros_agent.api.routes.progress import router as progress_router
from ouroboros_agent.api.routes.docking import router as docking_router
from ouroboros_agent.api.routes.results import router as results_router
from ouroboros_agent.api.routes.admin import router as admin_router
from ouroboros_agent.api.routes.research import router as research_router
from ouroboros_agent.api.routes.structures import router as structures_router
from ouroboros_agent.api.routes.campaigns import router as campaigns_router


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


__all__ = [
    "auth_router",
    "screening_router",
    "modeling_router", 
    "generation_router",
    "utils_router",
    "agent_router",
    "affinity_router",
    "email_router",
    "jobs_router",
    "progress_router",
    "docking_router",
    "results_router",
    "admin_router",
    "research_router",
    "structures_router",
    "campaigns_router",
    "get_client_ip"
]
