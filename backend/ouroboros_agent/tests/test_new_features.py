"""
Tests for new features added to Ouroboros Agent.
"""

import pytest
import json


class TestToolExecutor:
    """Tests for the unified tool executor."""
    
    def test_executor_list_tools(self):
        """Test listing available tools."""
        from ouroboros_agent.tools import ToolExecutor
        
        executor = ToolExecutor()
        tools = executor.list_tools()
        
        assert isinstance(tools, list)
        assert len(tools) > 0
        assert "validate_smiles" in tools
        assert "calculate_similarity" in tools
    
    def test_execute_tool(self):
        """Test executing a tool."""
        from ouroboros_agent.tools import execute_tool
        
        result = execute_tool("validate_smiles", {"smiles": "CCO"})
        
        assert result["valid"] is True
        assert result["canonical_smiles"] == "CCO"
    
    def test_execute_tool_as_json(self):
        """Test executing a tool with JSON output."""
        from ouroboros_agent.tools import ToolExecutor
        
        executor = ToolExecutor()
        result = executor.execute("validate_smiles", {"smiles": "CCO"}, as_json=True)
        
        assert isinstance(result, str)
        parsed = json.loads(result)
        assert parsed["valid"] is True
    
    def test_execute_unknown_tool(self):
        """Test executing an unknown tool."""
        from ouroboros_agent.tools import ToolExecutor
        
        executor = ToolExecutor()
        
        with pytest.raises(ValueError) as exc:
            executor.execute("unknown_tool", {})
        
        assert "Unknown tool" in str(exc.value)


class TestSimilarityFunctions:
    """Tests for similarity calculation functions."""
    
    def test_calculate_similarity(self):
        """Test basic similarity calculation."""
        from ouroboros_agent.core.screening import calculate_similarity
        
        result = calculate_similarity("CCO", "CCCO")
        
        assert result.get("error") is None
        assert 0 <= result["similarity"] <= 1
        assert result["fingerprint"] == "morgan"
    
    def test_batch_similarity(self):
        """Test batch similarity calculation."""
        from ouroboros_agent.core.screening import batch_similarity
        
        result = batch_similarity(
            query_smiles="CCO",
            target_smiles_list=["CCCO", "c1ccccc1", "CC(=O)O"],
            top_k=3
        )
        
        assert result["valid_targets"] == 3
        assert len(result["top_matches"]) == 3
        # Results should be sorted by similarity
        sims = [m["similarity"] for m in result["top_matches"]]
        assert sims == sorted(sims, reverse=True)
    
    def test_similarity_matrix(self):
        """Test similarity matrix calculation."""
        from ouroboros_agent.core.screening import similarity_matrix
        
        result = similarity_matrix(["CCO", "CCCO", "c1ccccc1"])
        
        assert result["num_molecules"] == 3
        assert len(result["matrix"]) == 3
        assert len(result["matrix"][0]) == 3
        # Diagonal should be 1.0
        for i in range(3):
            assert result["matrix"][i][i] == 1.0
        # Statistics should exist
        assert "mean_similarity" in result["statistics"]
    
    def test_diversity_analysis(self):
        """Test diversity analysis."""
        from ouroboros_agent.core.screening import diversity_analysis
        
        result = diversity_analysis(
            ["CCO", "CCCO", "CCCCO", "c1ccccc1"],
            cluster_threshold=0.4
        )
        
        assert result["num_molecules"] == 4
        assert result["num_clusters"] > 0
        assert 0 <= result["diversity_score"] <= 1


class TestCLI:
    """Tests for CLI interface."""
    
    def test_cli_parser_creation(self):
        """Test CLI parser creation."""
        from ouroboros_agent.cli import create_parser
        
        parser = create_parser()
        assert parser is not None
    
    def test_cli_help(self):
        """Test CLI help works."""
        from ouroboros_agent.cli import create_parser
        import io
        import sys
        
        parser = create_parser()
        # Just verify we can get help text
        help_text = parser.format_help()
        assert "validate" in help_text
        assert "similarity" in help_text
        assert "serve" in help_text


class TestModelCache:
    """Tests for model cache."""
    
    def test_cache_singleton(self):
        """Test cache is singleton."""
        from ouroboros_agent.tools import ModelCache
        
        cache1 = ModelCache.get_instance()
        cache2 = ModelCache.get_instance()
        
        assert cache1 is cache2
    
    def test_list_cached_models(self):
        """Test listing cached models."""
        from ouroboros_agent.tools import ModelCache
        
        cache = ModelCache.get_instance()
        cached = cache.list_cached_models()
        
        assert "encoders" in cached
        assert "generators" in cached
        assert "qsar_models" in cached


class TestOpenAIToolsIntegration:
    """Tests for OpenAI tools integration helpers."""
    
    def test_handle_openai_tool_call(self):
        """Test handling OpenAI tool call format."""
        from ouroboros_agent.tools import handle_openai_tool_call
        
        tool_call = {
            "id": "call_test123",
            "function": {
                "name": "validate_smiles",
                "arguments": '{"smiles": "CCO"}'
            }
        }
        
        response = handle_openai_tool_call(tool_call)
        
        assert response["tool_call_id"] == "call_test123"
        assert "content" in response
        
        content = json.loads(response["content"])
        assert content["valid"] is True
    
    def test_handle_anthropic_tool_use(self):
        """Test handling Anthropic tool use format."""
        from ouroboros_agent.tools import handle_anthropic_tool_use
        
        tool_use = {
            "type": "tool_use",
            "id": "toolu_test456",
            "name": "validate_smiles",
            "input": {"smiles": "CCO"}
        }
        
        response = handle_anthropic_tool_use(tool_use)
        
        assert response["type"] == "tool_result"
        assert response["tool_use_id"] == "toolu_test456"


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
