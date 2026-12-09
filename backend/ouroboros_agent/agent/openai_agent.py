"""
OpenAI-based Ouroboros Agent.

This module provides a complete agent that uses OpenAI's GPT models
with function calling to interact with Ouroboros tools.
"""

import json
import os
from typing import Dict, List, Any, Optional, Generator

from ouroboros_agent.agent.prompts import get_system_prompt
from ouroboros_agent.tools.openai_tools import get_openai_tools
from ouroboros_agent.tools.executor import execute_tool


class OuroborosOpenAIAgent:
    """
    OpenAI-based agent for drug discovery using Ouroboros tools.
    
    Example:
        >>> from ouroboros_agent.agent import OuroborosOpenAIAgent
        >>> agent = OuroborosOpenAIAgent(api_key="sk-...")
        >>> response = agent.chat("Is CCO a valid molecule?")
        >>> print(response)
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o",
        base_url: Optional[str] = None,
        language: str = "en",
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tool_calls: int = 10
    ):
        """
        Initialize the OpenAI agent.
        
        Args:
            api_key: OpenAI API key. If None, uses OPENAI_API_KEY env var.
            model: Model to use (gpt-4o, gpt-4-turbo, gpt-3.5-turbo, etc.)
            base_url: Optional custom API base URL (for Azure, proxies, etc.)
            language: System prompt language ("en" or "cn")
            system_prompt: Custom system prompt (overrides language setting)
            temperature: Sampling temperature (0-1)
            max_tool_calls: Maximum tool calls per conversation turn
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("OpenAI package not installed. Run: pip install openai")
        
        # Get API key
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY or pass api_key.")
        
        # Initialize client
        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        
        self.client = OpenAI(**client_kwargs)
        self.model = model
        self.temperature = temperature
        self.max_tool_calls = max_tool_calls
        
        # Get system prompt and tools
        self.system_prompt = system_prompt or get_system_prompt(language=language)
        self.tools = get_openai_tools()
        
        # Conversation history
        self.messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt}
        ]
    
    def chat(self, user_message: str, stream: bool = False) -> str:
        """
        Send a message and get a response.
        
        Args:
            user_message: The user's message
            stream: If True, return a generator for streaming
        
        Returns:
            Assistant's response text
        """
        # Add user message
        self.messages.append({"role": "user", "content": user_message})
        
        if stream:
            return self._chat_stream()
        else:
            return self._chat_sync()
    
    def _chat_sync(self) -> str:
        """Synchronous chat with tool calling loop."""
        tool_call_count = 0
        
        while tool_call_count < self.max_tool_calls:
            # Call the API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=self.tools,
                tool_choice="auto",
                temperature=self.temperature
            )
            
            assistant_message = response.choices[0].message
            
            # Check if there are tool calls
            if assistant_message.tool_calls:
                # Add assistant message with tool calls
                self.messages.append(assistant_message.model_dump())
                
                # Execute each tool call
                for tool_call in assistant_message.tool_calls:
                    tool_call_count += 1
                    result = self._execute_tool_call(tool_call)
                    
                    # Add tool result to messages
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result
                    })
            else:
                # No tool calls, return the response
                content = assistant_message.content or ""
                self.messages.append({"role": "assistant", "content": content})
                return content
        
        # Max tool calls reached, get final response
        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
            temperature=self.temperature
        )
        content = response.choices[0].message.content or ""
        self.messages.append({"role": "assistant", "content": content})
        return content
    
    def _chat_stream(self) -> Generator[str, None, None]:
        """Streaming chat (simplified, no tool calls in stream)."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
            tools=self.tools,
            tool_choice="auto",
            temperature=self.temperature,
            stream=True
        )
        
        full_content = ""
        for chunk in response:
            if chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                full_content += content
                yield content
        
        self.messages.append({"role": "assistant", "content": full_content})
    
    def _execute_tool_call(self, tool_call) -> str:
        """Execute a tool call and return the result."""
        function_name = tool_call.function.name
        
        try:
            arguments = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError:
            return json.dumps({"error": f"Invalid JSON arguments: {tool_call.function.arguments}"})
        
        try:
            result = execute_tool(function_name, arguments)
            return json.dumps(result, indent=2, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"error": str(e)})
    
    def reset(self):
        """Reset conversation history."""
        self.messages = [
            {"role": "system", "content": self.system_prompt}
        ]
    
    def get_history(self) -> List[Dict[str, Any]]:
        """Get conversation history."""
        return self.messages.copy()


def create_openai_agent(
    api_key: Optional[str] = None,
    model: str = "gpt-4o",
    base_url: Optional[str] = None,
    language: str = "en"
) -> OuroborosOpenAIAgent:
    """
    Create an OpenAI-based Ouroboros agent.
    
    Args:
        api_key: OpenAI API key (or set OPENAI_API_KEY env var)
        model: Model name (gpt-4o, gpt-4-turbo, etc.)
        base_url: Custom API base URL
        language: Prompt language ("en" or "cn")
    
    Returns:
        Configured OuroborosOpenAIAgent
    
    Example:
        >>> agent = create_openai_agent(model="gpt-4o")
        >>> print(agent.chat("验证这个分子: CCO"))
    """
    return OuroborosOpenAIAgent(
        api_key=api_key,
        model=model,
        base_url=base_url,
        language=language
    )


# =============================================================================
# Convenience functions for quick usage
# =============================================================================

def quick_chat(
    message: str,
    api_key: Optional[str] = None,
    model: str = "gpt-4o"
) -> str:
    """
    Quick one-shot chat without maintaining conversation state.
    
    Args:
        message: User message
        api_key: OpenAI API key
        model: Model name
    
    Returns:
        Assistant response
    
    Example:
        >>> response = quick_chat("Is CCO a valid SMILES?")
        >>> print(response)
    """
    agent = OuroborosOpenAIAgent(api_key=api_key, model=model)
    return agent.chat(message)
