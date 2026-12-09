"""
Anthropic Claude-based Ouroboros Agent.

This module provides a complete agent that uses Anthropic's Claude models
with tool use to interact with Ouroboros tools.
"""

import json
import os
from typing import Dict, List, Any, Optional, Generator

from ouroboros_agent.agent.prompts import get_system_prompt
from ouroboros_agent.tools.openai_tools import get_anthropic_tools
from ouroboros_agent.tools.executor import execute_tool


class OuroborosAnthropicAgent:
    """
    Anthropic Claude-based agent for drug discovery using Ouroboros tools.
    
    Example:
        >>> from ouroboros_agent.agent import OuroborosAnthropicAgent
        >>> agent = OuroborosAnthropicAgent(api_key="sk-ant-...")
        >>> response = agent.chat("Is CCO a valid molecule?")
        >>> print(response)
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-sonnet-4-20250514",
        language: str = "en",
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        max_tool_calls: int = 10
    ):
        """
        Initialize the Anthropic agent.
        
        Args:
            api_key: Anthropic API key. If None, uses ANTHROPIC_API_KEY env var.
            model: Model to use (claude-sonnet-4-20250514, claude-3-opus, etc.)
            language: System prompt language ("en" or "cn")
            system_prompt: Custom system prompt (overrides language setting)
            temperature: Sampling temperature (0-1)
            max_tokens: Maximum tokens in response
            max_tool_calls: Maximum tool calls per conversation turn
        """
        try:
            from anthropic import Anthropic
        except ImportError:
            raise ImportError("Anthropic package not installed. Run: pip install anthropic")
        
        # Get API key
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Anthropic API key required. Set ANTHROPIC_API_KEY or pass api_key.")
        
        self.client = Anthropic(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_tool_calls = max_tool_calls
        
        # Get system prompt and tools
        self.system_prompt = system_prompt or get_system_prompt(language=language)
        self.tools = get_anthropic_tools()
        
        # Conversation history (Anthropic format)
        self.messages: List[Dict[str, Any]] = []
    
    def chat(self, user_message: str) -> str:
        """
        Send a message and get a response.
        
        Args:
            user_message: The user's message
        
        Returns:
            Assistant's response text
        """
        # Add user message
        self.messages.append({"role": "user", "content": user_message})
        
        return self._chat_with_tools()
    
    def _chat_with_tools(self) -> str:
        """Chat with tool use loop."""
        tool_call_count = 0
        
        while tool_call_count < self.max_tool_calls:
            # Call the API
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=self.system_prompt,
                tools=self.tools,
                messages=self.messages,
                temperature=self.temperature
            )
            
            # Check stop reason
            if response.stop_reason == "tool_use":
                # Process tool use blocks
                assistant_content = response.content
                self.messages.append({"role": "assistant", "content": assistant_content})
                
                # Execute tools and collect results
                tool_results = []
                for block in assistant_content:
                    if block.type == "tool_use":
                        tool_call_count += 1
                        result = self._execute_tool_use(block)
                        tool_results.append(result)
                
                # Add tool results
                self.messages.append({
                    "role": "user",
                    "content": tool_results
                })
            else:
                # End turn, extract text response
                text_content = ""
                for block in response.content:
                    if hasattr(block, "text"):
                        text_content += block.text
                
                self.messages.append({
                    "role": "assistant",
                    "content": response.content
                })
                return text_content
        
        # Max tool calls reached, get final response without tools
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system_prompt,
            messages=self.messages,
            temperature=self.temperature
        )
        
        text_content = ""
        for block in response.content:
            if hasattr(block, "text"):
                text_content += block.text
        
        self.messages.append({"role": "assistant", "content": response.content})
        return text_content
    
    def _execute_tool_use(self, tool_use_block) -> Dict[str, Any]:
        """Execute a tool use block and return the result."""
        tool_name = tool_use_block.name
        tool_input = tool_use_block.input
        tool_use_id = tool_use_block.id
        
        try:
            result = execute_tool(tool_name, tool_input)
            content = json.dumps(result, indent=2, ensure_ascii=False)
        except Exception as e:
            content = json.dumps({"error": str(e)})
        
        return {
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "content": content
        }
    
    def reset(self):
        """Reset conversation history."""
        self.messages = []
    
    def get_history(self) -> List[Dict[str, Any]]:
        """Get conversation history."""
        return self.messages.copy()


def create_anthropic_agent(
    api_key: Optional[str] = None,
    model: str = "claude-sonnet-4-20250514",
    language: str = "en"
) -> OuroborosAnthropicAgent:
    """
    Create an Anthropic Claude-based Ouroboros agent.
    
    Args:
        api_key: Anthropic API key (or set ANTHROPIC_API_KEY env var)
        model: Model name
        language: Prompt language ("en" or "cn")
    
    Returns:
        Configured OuroborosAnthropicAgent
    
    Example:
        >>> agent = create_anthropic_agent()
        >>> print(agent.chat("验证这个分子: CCO"))
    """
    return OuroborosAnthropicAgent(
        api_key=api_key,
        model=model,
        language=language
    )
