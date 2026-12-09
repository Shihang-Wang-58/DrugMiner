"""
Example: Direct API usage with requests.

This example shows how to call the Ouroboros Agent REST API directly.
"""

import json
import requests
from typing import Dict, Any, Optional


class OuroborosClient:
    """Simple client for Ouroboros Agent API."""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        Initialize the client.
        
        Args:
            base_url: Base URL of the Ouroboros API server.
        """
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})
    
    def _post(self, endpoint: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Make a POST request."""
        url = f"{self.base_url}{endpoint}"
        response = self.session.post(url, json=data)
        response.raise_for_status()
        return response.json()
    
    def _get(self, endpoint: str) -> Dict[str, Any]:
        """Make a GET request."""
        url = f"{self.base_url}{endpoint}"
        response = self.session.get(url)
        response.raise_for_status()
        return response.json()
    
    # =========================================================================
    # Health & Info
    # =========================================================================
    
    def health_check(self) -> Dict[str, Any]:
        """Check API health status."""
        return self._get("/health")
    
    # =========================================================================
    # Utility Functions
    # =========================================================================
    
    def validate_smiles(self, smiles: str) -> Dict[str, Any]:
        """
        Validate a SMILES string.
        
        Args:
            smiles: SMILES string to validate.
        
        Returns:
            Dict with validity status and molecular info.
        """
        return self._post("/utils/validate-smiles", {"smiles": smiles})
    
    def partition_dataset(
        self,
        dataset_path: str,
        output_prefix: str,
        smiles_column: str = "SMILES",
        label_column: str = "Label",
        test_ratio: float = 0.3,
        method: str = "skeleton"
    ) -> Dict[str, Any]:
        """Partition a dataset into train/valid/test splits."""
        return self._post("/utils/partition-dataset", {
            "dataset_path": dataset_path,
            "output_prefix": output_prefix,
            "smiles_column": smiles_column,
            "label_column": label_column,
            "test_ratio": test_ratio,
            "method": method
        })
    
    # =========================================================================
    # Virtual Screening
    # =========================================================================
    
    def virtual_screening(
        self,
        compound_library_path: str,
        profile_path: str,
        job_name: str = "screening",
        keep_top: int = 1000
    ) -> Dict[str, Any]:
        """Perform virtual screening."""
        return self._post("/screening/pharm-profiler", {
            "compound_library_path": compound_library_path,
            "profile_path": profile_path,
            "job_name": job_name,
            "keep_top": keep_top
        })
    
    # =========================================================================
    # Property Prediction
    # =========================================================================
    
    def predict_properties(
        self,
        dataset_path: str,
        properties: Optional[list] = None
    ) -> Dict[str, Any]:
        """Predict molecular properties."""
        data = {"dataset_path": dataset_path}
        if properties:
            data["properties"] = properties
        return self._post("/modeling/predict", data)
    
    def train_model(
        self,
        dataset_prefix: str,
        predictor_name: str,
        metric: str = "SPEARMANR"
    ) -> Dict[str, Any]:
        """Train a property prediction model."""
        return self._post("/modeling/train", {
            "dataset_prefix": dataset_prefix,
            "predictor_name": predictor_name,
            "metric": metric
        })
    
    # =========================================================================
    # Molecular Generation
    # =========================================================================
    
    def check_reconstruction(self, smiles: str) -> Dict[str, Any]:
        """Check molecule reconstruction quality."""
        return self._post("/generation/check", {"smiles": smiles})
    
    def explore(
        self,
        start_smiles: str,
        mode: str = "scaffold_hopping",
        job_name: str = "exploration",
        replica_num: int = 10,
        steps: int = 600
    ) -> Dict[str, Any]:
        """Explore chemical space from a starting molecule."""
        return self._post("/generation/exploration", {
            "start_smiles": start_smiles,
            "mode": mode,
            "job_name": job_name,
            "replica_num": replica_num,
            "steps": steps
        })
    
    def migrate(
        self,
        ref_smiles: str,
        start_smiles: Optional[str] = None,
        job_name: str = "migration"
    ) -> Dict[str, Any]:
        """Perform chemical migration."""
        data = {
            "ref_smiles": ref_smiles,
            "job_name": job_name
        }
        if start_smiles:
            data["start_smiles"] = start_smiles
        return self._post("/generation/migration", data)
    
    def fuse(
        self,
        probe_dataset_path: str,
        fusion_targets: list,
        job_name: str = "fusion"
    ) -> Dict[str, Any]:
        """Perform chemical fusion."""
        return self._post("/generation/fusion", {
            "probe_dataset_path": probe_dataset_path,
            "fusion_targets": fusion_targets,
            "job_name": job_name
        })


def main():
    """Example usage of the client."""
    
    # Create client
    client = OuroborosClient("http://localhost:8000")
    
    print("=" * 60)
    print("Ouroboros API Client Example")
    print("=" * 60)
    
    # Health check
    print("\n📊 Health Check:")
    try:
        health = client.health_check()
        print(json.dumps(health, indent=2))
    except requests.exceptions.ConnectionError:
        print("❌ Server not running. Start with: python -m ouroboros_agent.api.main")
        return
    
    # Validate SMILES
    print("\n🔬 Validating SMILES:")
    
    test_molecules = [
        ("Ethanol", "CCO"),
        ("Benzene", "c1ccccc1"),
        ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
        ("Invalid", "not_a_smiles"),
    ]
    
    for name, smiles in test_molecules:
        result = client.validate_smiles(smiles)
        status = "✅" if result.get("valid") else "❌"
        print(f"  {status} {name} ({smiles}): MW={result.get('mol_weight', 'N/A')}")
    
    print("\n" + "=" * 60)
    print("✨ API is working correctly!")
    print("=" * 60)


if __name__ == "__main__":
    main()
