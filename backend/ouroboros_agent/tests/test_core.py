"""
Tests for Ouroboros Agent core functionality.
"""

import pytest
import json
from pathlib import Path


class TestValidateSmiles:
    """Tests for SMILES validation."""
    
    def test_valid_smiles_ethanol(self):
        """Test validation of ethanol SMILES."""
        from ouroboros_agent.core.utils import validate_smiles
        
        result = validate_smiles("CCO")
        
        assert result["valid"] is True
        assert result["canonical_smiles"] == "CCO"
        assert result["mol_weight"] is not None
        assert result["mol_weight"] > 0
        assert result["num_atoms"] == 3
        assert result["error"] is None
    
    def test_valid_smiles_benzene(self):
        """Test validation of benzene SMILES."""
        from ouroboros_agent.core.utils import validate_smiles
        
        result = validate_smiles("c1ccccc1")
        
        assert result["valid"] is True
        assert result["canonical_smiles"] == "c1ccccc1"
        assert result["num_atoms"] == 6
    
    def test_invalid_smiles(self):
        """Test validation of invalid SMILES."""
        from ouroboros_agent.core.utils import validate_smiles
        
        result = validate_smiles("not_valid_smiles")
        
        assert result["valid"] is False
        assert result["canonical_smiles"] is None
        assert result["error"] is not None
    
    def test_empty_smiles(self):
        """Test validation of empty SMILES."""
        from ouroboros_agent.core.utils import validate_smiles
        
        result = validate_smiles("")
        
        assert result["valid"] is False


class TestBatchValidateSmiles:
    """Tests for batch SMILES validation."""
    
    def test_batch_validation(self):
        """Test batch validation of multiple SMILES."""
        from ouroboros_agent.core.utils import batch_validate_smiles
        
        smiles_list = ["CCO", "c1ccccc1", "invalid", "CC(=O)O"]
        result = batch_validate_smiles(smiles_list)
        
        assert result["valid_count"] == 3
        assert result["invalid_count"] == 1
        assert len(result["valid"]) == 3
        assert len(result["invalid"]) == 1
    
    def test_empty_list(self):
        """Test validation of empty list."""
        from ouroboros_agent.core.utils import batch_validate_smiles
        
        result = batch_validate_smiles([])
        
        assert result["valid_count"] == 0
        assert result["invalid_count"] == 0


class TestOpenAITools:
    """Tests for OpenAI tool definitions."""
    
    def test_get_openai_tools(self):
        """Test getting OpenAI tool definitions."""
        from ouroboros_agent.tools.openai_tools import get_openai_tools
        
        tools = get_openai_tools()
        
        assert isinstance(tools, list)
        assert len(tools) > 0
        
        # Check tool structure
        for tool in tools:
            assert "type" in tool
            assert tool["type"] == "function"
            assert "function" in tool
            assert "name" in tool["function"]
            assert "description" in tool["function"]
            assert "parameters" in tool["function"]
    
    def test_get_tool_by_name(self):
        """Test getting a specific tool by name."""
        from ouroboros_agent.tools.openai_tools import get_tool_by_name
        
        tool = get_tool_by_name("validate_smiles")
        
        assert tool is not None
        assert tool["function"]["name"] == "validate_smiles"
    
    def test_get_tool_by_name_not_found(self):
        """Test getting a non-existent tool."""
        from ouroboros_agent.tools.openai_tools import get_tool_by_name
        
        tool = get_tool_by_name("non_existent_tool")
        
        assert tool is None
    
    def test_get_anthropic_tools(self):
        """Test getting tools in Anthropic format."""
        from ouroboros_agent.tools.openai_tools import get_anthropic_tools
        
        tools = get_anthropic_tools()
        
        assert isinstance(tools, list)
        assert len(tools) > 0
        
        # Check Anthropic format
        for tool in tools:
            assert "name" in tool
            assert "description" in tool
            assert "input_schema" in tool
            # Should not have "type" wrapper
            assert "type" not in tool


class TestConfig:
    """Tests for configuration management."""
    
    def test_get_config(self):
        """Test getting configuration."""
        from ouroboros_agent.config import get_config
        
        config = get_config()
        
        assert config is not None
        assert config.default_model == "Ouroboros_M1c"
        assert config.batch_size == 128
    
    def test_get_model_path(self):
        """Test getting model path."""
        from ouroboros_agent.config import get_config
        
        config = get_config()
        model_path = config.get_model_path("Ouroboros_M1c")
        
        assert isinstance(model_path, Path)
        assert "Ouroboros_M1c" in str(model_path)


class TestAPISchemas:
    """Tests for API schemas."""
    
    def test_screening_request(self):
        """Test ScreeningRequest schema."""
        from ouroboros_agent.api.schemas import ScreeningRequest
        
        request = ScreeningRequest(
            compound_library_path="/path/to/library.csv",
            profile_path="/path/to/profile.csv"
        )
        
        assert request.model_name == "Ouroboros_M1c"
        assert request.keep_top == 1000
        assert request.flooding == 0.5
    
    def test_exploration_request(self):
        """Test ExplorationRequest schema."""
        from ouroboros_agent.api.schemas import ExplorationRequest
        
        request = ExplorationRequest(
            start_smiles="CCO"
        )
        
        assert request.mode.value == "scaffold_hopping"
        assert request.replica_num == 10
        assert request.steps == 600


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
