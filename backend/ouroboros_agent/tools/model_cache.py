"""
Model Cache - Singleton model loading and caching for Ouroboros.

This module provides efficient model management by:
1. Loading models only once and caching them
2. Providing thread-safe access to loaded models
3. Supporting model preloading for faster first inference

Usage:
    >>> from ouroboros_agent.tools.model_cache import ModelCache
    >>> cache = ModelCache.get_instance()
    >>> encoder = cache.get_encoder("Ouroboros_M1c")
"""

import threading
import logging
from pathlib import Path
from typing import Dict, Optional, Any, Tuple

logger = logging.getLogger(__name__)


class ModelCache:
    """
    Singleton cache for Ouroboros models.
    
    Ensures each model is loaded only once and provides
    thread-safe access to the loaded models.
    """
    
    _instance: Optional["ModelCache"] = None
    _lock = threading.Lock()
    
    def __init__(self):
        """Initialize the cache (should be called via get_instance)."""
        self._models: Dict[str, Any] = {}
        self._encoders: Dict[str, Any] = {}
        self._generators: Dict[str, Any] = {}
        self._qsar_models: Dict[str, Dict[str, Any]] = {}
        self._model_lock = threading.Lock()
    
    @classmethod
    def get_instance(cls) -> "ModelCache":
        """
        Get the singleton ModelCache instance.
        
        Returns:
            The singleton ModelCache instance.
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance
    
    def get_encoder(self, model_path: str) -> Any:
        """
        Get a cached GeminiMol encoder or load it.
        
        Args:
            model_path: Path to the model directory.
        
        Returns:
            Loaded GeminiMol model.
        """
        model_path = str(Path(model_path).resolve())
        
        if model_path not in self._encoders:
            with self._model_lock:
                if model_path not in self._encoders:
                    logger.info(f"Loading encoder from {model_path}")
                    from ouroboros.model.GeminiMol import GeminiMol
                    encoder = GeminiMol(model_path)
                    self._encoders[model_path] = encoder
                    logger.info(f"Encoder loaded successfully")
        
        return self._encoders[model_path]
    
    def get_generator(self, model_path: str) -> Any:
        """
        Get a cached Ouroboros generator or load it.
        
        Args:
            model_path: Path to the model directory.
        
        Returns:
            Loaded Ouroboros model.
        """
        model_path = str(Path(model_path).resolve())
        
        if model_path not in self._generators:
            with self._model_lock:
                if model_path not in self._generators:
                    logger.info(f"Loading generator from {model_path}")
                    from ouroboros.model.Ouroboros import Ouroboros
                    generator = Ouroboros(model_path, as_encoder=False)
                    self._generators[model_path] = generator
                    logger.info(f"Generator loaded successfully")
        
        return self._generators[model_path]
    
    def get_ouroboros(self, model_path: str, as_encoder: bool = True) -> Any:
        """
        Get a cached Ouroboros model or load it.
        
        Args:
            model_path: Path to the model directory.
            as_encoder: If True, load in encoder mode only.
        
        Returns:
            Loaded Ouroboros model.
        """
        if as_encoder:
            return self.get_encoder(model_path)
        else:
            return self.get_generator(model_path)
    
    def get_qsar_model(
        self,
        model_path: str,
        property_name: str
    ) -> Optional[Any]:
        """
        Get a cached QSAR model for a specific property.
        
        Args:
            model_path: Path to the base model directory.
            property_name: Name of the property.
        
        Returns:
            Loaded QSAR model or None if not found.
        """
        model_path = str(Path(model_path).resolve())
        cache_key = f"{model_path}:{property_name}"
        
        if cache_key not in self._qsar_models:
            with self._model_lock:
                if cache_key not in self._qsar_models:
                    # Try to load the QSAR model
                    qsar_path = Path(model_path) / f"test_{property_name}"
                    if qsar_path.exists():
                        logger.info(f"Loading QSAR model: {property_name}")
                        try:
                            from ouroboros.PropPredictor import PropPredictor
                            predictor = PropPredictor(str(qsar_path))
                            self._qsar_models[cache_key] = predictor
                            logger.info(f"QSAR model loaded: {property_name}")
                        except Exception as e:
                            logger.warning(f"Failed to load QSAR model: {e}")
                            self._qsar_models[cache_key] = None
                    else:
                        self._qsar_models[cache_key] = None
        
        return self._qsar_models.get(cache_key)
    
    def list_cached_models(self) -> Dict[str, list]:
        """
        List all cached models.
        
        Returns:
            Dictionary with model types and their cached paths.
        """
        return {
            "encoders": list(self._encoders.keys()),
            "generators": list(self._generators.keys()),
            "qsar_models": list(self._qsar_models.keys())
        }
    
    def preload_model(self, model_path: str, load_generator: bool = False) -> bool:
        """
        Preload a model into the cache.
        
        Args:
            model_path: Path to the model directory.
            load_generator: If True, also load the generator.
        
        Returns:
            True if successful.
        """
        try:
            self.get_encoder(model_path)
            if load_generator:
                self.get_generator(model_path)
            return True
        except Exception as e:
            logger.error(f"Failed to preload model: {e}")
            return False
    
    def clear_cache(self):
        """Clear all cached models (frees memory)."""
        with self._model_lock:
            self._encoders.clear()
            self._generators.clear()
            self._qsar_models.clear()
            self._models.clear()
        logger.info("Model cache cleared")
    
    def get_memory_usage(self) -> Dict[str, int]:
        """
        Estimate memory usage of cached models.
        
        Returns:
            Dictionary with memory estimates in bytes.
        """
        import sys
        
        return {
            "encoders": sum(sys.getsizeof(m) for m in self._encoders.values()),
            "generators": sum(sys.getsizeof(m) for m in self._generators.values()),
            "qsar_models": sum(sys.getsizeof(m) for m in self._qsar_models.values()),
        }


# Convenience functions
def get_cached_encoder(model_path: str) -> Any:
    """Get a cached encoder."""
    return ModelCache.get_instance().get_encoder(model_path)


def get_cached_generator(model_path: str) -> Any:
    """Get a cached generator."""
    return ModelCache.get_instance().get_generator(model_path)


def preload_models(model_path: str, load_generator: bool = False) -> bool:
    """Preload models into cache."""
    return ModelCache.get_instance().preload_model(model_path, load_generator)


def clear_model_cache():
    """Clear the model cache."""
    ModelCache.get_instance().clear_cache()


# =============================================================================
# FastAPI integration
# =============================================================================

def create_model_cache_lifespan():
    """
    Create a FastAPI lifespan context manager for model preloading.
    
    Usage in FastAPI:
        >>> from ouroboros_agent.tools.model_cache import create_model_cache_lifespan
        >>> app = FastAPI(lifespan=create_model_cache_lifespan())
    """
    from contextlib import asynccontextmanager
    from ouroboros_agent.config import get_config
    
    @asynccontextmanager
    async def lifespan(app):
        # Startup: optionally preload models
        config = get_config()
        logger.info("Warming up model cache...")
        # Uncomment to preload default model on startup:
        # preload_models(str(config.get_model_path(config.default_model)))
        
        yield
        
        # Shutdown: clear cache
        clear_model_cache()
    
    return lifespan


# =============================================================================
# CLI model cache commands
# =============================================================================

def cache_status():
    """Print cache status for CLI."""
    cache = ModelCache.get_instance()
    cached = cache.list_cached_models()
    
    print("Model Cache Status:")
    print(f"  Encoders: {len(cached['encoders'])}")
    for path in cached['encoders']:
        print(f"    - {path}")
    
    print(f"  Generators: {len(cached['generators'])}")
    for path in cached['generators']:
        print(f"    - {path}")
    
    print(f"  QSAR Models: {len(cached['qsar_models'])}")
    for key in cached['qsar_models']:
        print(f"    - {key}")
