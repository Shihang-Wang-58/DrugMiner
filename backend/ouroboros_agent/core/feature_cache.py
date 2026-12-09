"""
Feature cache system for molecular fingerprints and embeddings.

This module pre-computes and caches molecular features (fingerprints, Ouroboros embeddings)
for compound libraries to speed up similarity searches.
"""

import os
import pickle
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import logging
import threading

logger = logging.getLogger(__name__)


class FeatureCache:
    """
    Cache for molecular fingerprints and embeddings.
    
    Features are stored as:
    - cache/{library_name}_{fingerprint_type}.pkl
    
    Each cache file contains:
    - smiles_list: List of SMILES strings
    - features: numpy array of features
    - metadata: dict with creation time, version, etc.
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
    
    def __init__(self):
        if self._initialized:
            return
        
        from ouroboros_agent.config import get_config
        config = get_config()
        
        self.cache_dir = config.datasets_dir / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # In-memory cache for fast access
        self._memory_cache: Dict[str, Dict] = {}
        
        # Libraries configuration
        self.library_paths = {
            "MolGlueDB": config.datasets_dir / "compound_library" / "MolGlueDB.csv",
            "diversity_smiles": config.datasets_dir / "Generator" / "diversity_smiles.csv",
            "macrocycles_smiles": config.datasets_dir / "Generator" / "macrocycles_smiles.csv",
            "commercial": config.datasets_dir / "commercial.csv",
        }
        
        self._initialized = True
        logger.info(f"📦 FeatureCache initialized. Cache dir: {self.cache_dir}")
    
    def _get_cache_path(self, library: str, feature_type: str) -> Path:
        """Get cache file path for a library and feature type."""
        return self.cache_dir / f"{library}_{feature_type}.pkl"
    
    def _get_cache_key(self, library: str, feature_type: str) -> str:
        """Get memory cache key."""
        return f"{library}_{feature_type}"
    
    def has_cache(self, library: str, feature_type: str) -> bool:
        """Check if cache exists for library and feature type."""
        # Check memory first
        cache_key = self._get_cache_key(library, feature_type)
        if cache_key in self._memory_cache:
            return True
        
        # Check disk
        cache_path = self._get_cache_path(library, feature_type)
        return cache_path.exists()
    
    def get_cache(self, library: str, feature_type: str) -> Optional[Dict]:
        """
        Get cached features for a library.
        
        Returns:
            Dict with 'smiles_list', 'features', 'metadata' or None
        """
        cache_key = self._get_cache_key(library, feature_type)
        
        # Check memory cache first
        if cache_key in self._memory_cache:
            logger.debug(f"📦 Cache hit (memory): {cache_key}")
            return self._memory_cache[cache_key]
        
        # Load from disk
        cache_path = self._get_cache_path(library, feature_type)
        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    data = pickle.load(f)
                
                # Store in memory for faster future access
                self._memory_cache[cache_key] = data
                logger.info(f"📦 Cache loaded from disk: {cache_key} ({len(data['smiles_list'])} molecules)")
                return data
            except Exception as e:
                logger.error(f"Failed to load cache {cache_path}: {e}")
                return None
        
        return None
    
    def save_cache(self, library: str, feature_type: str, 
                   smiles_list: List[str], features: np.ndarray,
                   metadata: Optional[Dict] = None):
        """Save features to cache."""
        cache_key = self._get_cache_key(library, feature_type)
        cache_path = self._get_cache_path(library, feature_type)
        
        if metadata is None:
            metadata = {}
        
        metadata.update({
            'created_at': datetime.now().isoformat(),
            'num_molecules': len(smiles_list),
            'feature_dim': features.shape[1] if len(features.shape) > 1 else features.shape[0],
            'feature_type': feature_type,
            'library': library
        })
        
        data = {
            'smiles_list': smiles_list,
            'features': features,
            'metadata': metadata
        }
        
        # Save to disk
        with open(cache_path, 'wb') as f:
            pickle.dump(data, f)
        
        # Update memory cache
        self._memory_cache[cache_key] = data
        
        logger.info(f"📦 Cache saved: {cache_key} ({len(smiles_list)} molecules, {features.shape})")
    
    def compute_morgan_fingerprints(self, smiles_list: List[str], 
                                    radius: int = 2, n_bits: int = 2048) -> Tuple[List[str], np.ndarray]:
        """
        Compute Morgan fingerprints for a list of SMILES.
        
        Returns:
            Tuple of (valid_smiles_list, fingerprint_array)
        """
        from rdkit import Chem
        from rdkit.Chem import AllChem
        
        valid_smiles = []
        fingerprints = []
        
        for smiles in smiles_list:
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol:
                    canonical = Chem.MolToSmiles(mol)
                    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
                    fp_arr = np.zeros(n_bits)
                    fp.GetOnBitAtoms()
                    for i in fp.GetOnBits():
                        fp_arr[i] = 1
                    valid_smiles.append(canonical)
                    fingerprints.append(fp_arr)
            except Exception as e:
                continue
        
        return valid_smiles, np.array(fingerprints) if fingerprints else np.array([])
    
    def compute_ouroboros_embeddings(self, smiles_list: List[str], 
                                     model_path: Optional[str] = None,
                                     batch_size: int = 128) -> Tuple[List[str], np.ndarray]:
        """
        Compute Ouroboros embeddings for a list of SMILES.
        
        Returns:
            Tuple of (valid_smiles_list, embedding_array)
        """
        import sys
        from rdkit import Chem
        
        if model_path is None:
            from ouroboros_agent.config import get_config
            config = get_config()
            model_path = str(config.get_model_path())
        
        # Add ouroboros to path
        sys.path.insert(0, str(Path(model_path).parent.parent / "ouroboros"))
        
        from model.Ouroboros import Ouroboros
        
        # Validate and canonicalize SMILES
        valid_smiles = []
        for smiles in smiles_list:
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol:
                    valid_smiles.append(Chem.MolToSmiles(mol))
            except:
                continue
        
        if not valid_smiles:
            return [], np.array([])
        
        # Create Ouroboros model
        ouroboros_model = Ouroboros(
            model_name=model_path,
            batch_size=batch_size,
            predictor_info={},
            driver=None,
            mol4seed=True,
            driver_params={}
        )
        
        # Encode in batches
        all_embeddings = []
        for i in range(0, len(valid_smiles), batch_size):
            batch = valid_smiles[i:i+batch_size]
            embeddings = ouroboros_model.encode(batch)
            
            # Convert to numpy
            if hasattr(embeddings, 'detach'):
                embeddings = embeddings.detach().cpu().numpy()
            elif hasattr(embeddings, 'cpu'):
                embeddings = embeddings.cpu().numpy()
            
            all_embeddings.append(embeddings)
            logger.debug(f"Encoded batch {i//batch_size + 1}/{(len(valid_smiles) + batch_size - 1)//batch_size}")
            
            # Clear CUDA cache periodically to avoid OOM
            if (i // batch_size) % 10 == 0:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        return valid_smiles, np.vstack(all_embeddings) if all_embeddings else np.array([])
    
    def precompute_library(self, library: str, feature_types: List[str] = None,
                           force: bool = False) -> Dict[str, bool]:
        """
        Pre-compute features for a library.
        
        Args:
            library: Library name (e.g., "MolGlueDB", "commercial")
            feature_types: List of feature types to compute (default: ["morgan", "ouroboros"])
            force: Force recompute even if cache exists
            
        Returns:
            Dict mapping feature_type to success status
        """
        if feature_types is None:
            feature_types = ["morgan", "ouroboros"]
        
        if library not in self.library_paths:
            logger.error(f"Unknown library: {library}")
            return {ft: False for ft in feature_types}
        
        library_path = self.library_paths[library]
        if not library_path.exists():
            logger.error(f"Library file not found: {library_path}")
            return {ft: False for ft in feature_types}
        
        # Load library SMILES
        df = pd.read_csv(library_path)
        smiles_col = None
        for col in ['SMILES', 'smiles', 'Smiles', 'canonical_smiles']:
            if col in df.columns:
                smiles_col = col
                break
        if smiles_col is None:
            smiles_col = df.columns[0]
        
        smiles_list = df[smiles_col].dropna().astype(str).tolist()
        logger.info(f"📚 Library {library}: {len(smiles_list)} molecules")
        
        results = {}
        
        for feature_type in feature_types:
            if not force and self.has_cache(library, feature_type):
                logger.info(f"✅ Cache exists for {library}_{feature_type}, skipping")
                results[feature_type] = True
                continue
            
            try:
                logger.info(f"🔄 Computing {feature_type} features for {library}...")
                
                if feature_type == "morgan":
                    valid_smiles, features = self.compute_morgan_fingerprints(smiles_list)
                elif feature_type == "ouroboros":
                    valid_smiles, features = self.compute_ouroboros_embeddings(smiles_list)
                else:
                    logger.warning(f"Unknown feature type: {feature_type}")
                    results[feature_type] = False
                    continue
                
                if len(valid_smiles) > 0:
                    self.save_cache(library, feature_type, valid_smiles, features)
                    results[feature_type] = True
                else:
                    results[feature_type] = False
                    
            except Exception as e:
                logger.error(f"Failed to compute {feature_type} for {library}: {e}")
                results[feature_type] = False
        
        return results
    
    def precompute_all_libraries(self, feature_types: List[str] = None,
                                  force: bool = False) -> Dict[str, Dict[str, bool]]:
        """Pre-compute features for all libraries."""
        results = {}
        for library in self.library_paths.keys():
            results[library] = self.precompute_library(library, feature_types, force)
        return results
    
    def similarity_search_cached(self, query_smiles: str, library: str,
                                  feature_type: str = "morgan", top_k: int = 10) -> Dict:
        """
        Perform similarity search using cached features.
        
        This is much faster than computing features on the fly.
        """
        from rdkit import Chem
        import numpy as np
        
        # Validate query
        mol = Chem.MolFromSmiles(query_smiles)
        if mol is None:
            return {"error": f"Invalid query SMILES: {query_smiles}"}
        
        query_canonical = Chem.MolToSmiles(mol)
        
        # Get cached features
        cache_data = self.get_cache(library, feature_type)
        if cache_data is None:
            # Try to compute on the fly
            logger.warning(f"No cache for {library}_{feature_type}, computing on the fly...")
            success = self.precompute_library(library, [feature_type])
            if not success.get(feature_type):
                return {"error": f"Failed to compute features for {library}"}
            cache_data = self.get_cache(library, feature_type)
        
        smiles_list = cache_data['smiles_list']
        features = cache_data['features']
        
        # Compute query feature
        if feature_type == "morgan":
            _, query_features = self.compute_morgan_fingerprints([query_canonical])
            if len(query_features) == 0:
                return {"error": "Failed to compute query fingerprint"}
            query_vec = query_features[0]
            
            # Tanimoto similarity for binary fingerprints
            # Tanimoto = |A ∩ B| / |A ∪ B| = sum(A*B) / (sum(A) + sum(B) - sum(A*B))
            intersection = np.sum(features * query_vec, axis=1)
            union = np.sum(features, axis=1) + np.sum(query_vec) - intersection
            similarities = intersection / np.maximum(union, 1e-10)
            
        elif feature_type == "ouroboros":
            _, query_features = self.compute_ouroboros_embeddings([query_canonical])
            if len(query_features) == 0:
                return {"error": "Failed to compute query embedding"}
            query_vec = query_features[0]
            
            # Cosine similarity for continuous embeddings
            query_norm = np.linalg.norm(query_vec)
            feature_norms = np.linalg.norm(features, axis=1)
            similarities = np.dot(features, query_vec) / (feature_norms * query_norm + 1e-10)
        else:
            return {"error": f"Unknown feature type: {feature_type}"}
        
        # Get top K
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for i, idx in enumerate(top_indices):
            results.append({
                "smiles": smiles_list[idx],
                "similarity": float(similarities[idx]),
                "rank": i + 1
            })
        
        return {
            "query_smiles": query_canonical,
            "library": library,
            "feature_type": feature_type,
            "total_molecules": len(smiles_list),
            "results": results,
            "cached": True
        }
    
    def get_cache_stats(self) -> Dict:
        """Get statistics about cached data."""
        stats = {
            "cache_dir": str(self.cache_dir),
            "memory_cached": list(self._memory_cache.keys()),
            "disk_cached": [],
            "libraries": {}
        }
        
        for cache_file in self.cache_dir.glob("*.pkl"):
            stats["disk_cached"].append(cache_file.stem)
        
        for library in self.library_paths.keys():
            lib_stats = {
                "path": str(self.library_paths[library]),
                "exists": self.library_paths[library].exists(),
                "cached_features": []
            }
            for feature_type in ["morgan", "ouroboros"]:
                if self.has_cache(library, feature_type):
                    lib_stats["cached_features"].append(feature_type)
            stats["libraries"][library] = lib_stats
        
        return stats


# Singleton instance
feature_cache = FeatureCache()
