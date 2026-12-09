"""Packaging metadata for the DrugMiner Agent service."""

from pathlib import Path
from setuptools import find_packages, setup

README = Path(__file__).with_name("README.md")
LONG_DESCRIPTION = README.read_text(encoding="utf-8") if README.exists() else ""

CORE = [
    "fastapi>=0.124,<0.125",
    "uvicorn>=0.38,<0.39",
    "pydantic>=2.11,<3",
    "requests>=2.32,<3",
    "python-dotenv>=1.2,<2",
    "python-multipart>=0.0.20,<0.1",
    "email-validator>=2.3,<3",
    "jsonschema>=4.25,<5",
]

setup(
    name="ouroboros-agent",
    version="0.2.0",
    description="Multi-user DrugMiner API and evidence-aware Agent for Ouroboros",
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    packages=find_packages(include=["ouroboros_agent", "ouroboros_agent.*"]),
    python_requires=">=3.9,<3.12",
    install_requires=CORE,
    extras_require={
        "queue": ["redis==5.2.1", "rq==2.1.0"],
        "openai": ["openai>=2.9,<3"],
        "anthropic": ["anthropic>=0.40,<1"],
        "mcp": ["mcp>=1,<2"],
        "dev": ["pytest>=8.3,<9", "pytest-asyncio>=0.24,<1", "httpx>=0.28,<0.29"],
    },
    entry_points={
        "console_scripts": [
            "drugminer-serve=ouroboros_agent.api.main:run_server",
            "drugminer-worker=ouroboros_agent.worker:main",
            "ouroboros-mcp=ouroboros_agent.mcp.server:run_mcp_server",
        ]
    },
    include_package_data=True,
    package_data={"ouroboros_agent": ["README.md", "mcp/claude_desktop_config.json"]},
)
