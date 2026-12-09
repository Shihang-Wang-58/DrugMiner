"""
Configuration management for Ouroboros Agent.
"""

import os
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field


@dataclass
class OuroborosConfig:
    """Configuration for Ouroboros Agent."""
    
    # Base paths
    ouroboros_root: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    
    # Model paths
    models_dir: Optional[Path] = None
    datasets_dir: Optional[Path] = None
    ouroboros_app: Optional[Path] = None
    
    # Default model
    default_model: str = "Ouroboros_M1c"
    
    # Runtime settings
    batch_size: int = 128
    random_seed: int = 1207
    
    def __post_init__(self):
        """Initialize paths after dataclass creation."""
        if self.models_dir is None:
            self.models_dir = Path(os.getenv("OUROBOROS_MODELS_DIR", str(self.ouroboros_root / "models"))).expanduser().resolve()
        if self.datasets_dir is None:
            self.datasets_dir = Path(os.getenv("OUROBOROS_DATASETS_DIR", str(self.ouroboros_root / "datasets"))).expanduser().resolve()
        if self.ouroboros_app is None:
            self.ouroboros_app = self.ouroboros_root / "ouroboros"
    
    def get_model_path(self, model_name: Optional[str] = None) -> Path:
        """Get full path to a model directory."""
        model_name = model_name or self.default_model
        return self.models_dir / model_name
    
    def validate_model_exists(self, model_name: Optional[str] = None) -> bool:
        """Check if the model directory exists."""
        model_path = self.get_model_path(model_name)
        required_files = ["MolEncoder.pt", "Generator.pt", "Pooling.pt"]
        return all((model_path / f).exists() for f in required_files)


# Global configuration instance
_config: Optional[OuroborosConfig] = None


def get_config() -> OuroborosConfig:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = OuroborosConfig()
    return _config


def set_config(config: OuroborosConfig) -> None:
    """Set the global configuration instance."""
    global _config
    _config = config


def init_config(
    ouroboros_root: Optional[str] = None,
    models_dir: Optional[str] = None,
    datasets_dir: Optional[str] = None,
    default_model: str = "Ouroboros_M1c"
) -> OuroborosConfig:
    """Initialize configuration with custom paths."""
    config = OuroborosConfig(
        ouroboros_root=Path(ouroboros_root) if ouroboros_root else Path(__file__).parent.parent,
        models_dir=Path(models_dir) if models_dir else None,
        datasets_dir=Path(datasets_dir) if datasets_dir else None,
        default_model=default_model
    )
    set_config(config)
    return config
