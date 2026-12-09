"""
Ouroboros Agent - LLM-powered drug discovery assistant.

This module provides ready-to-use LLM agents with system prompts
for drug discovery workflows.
"""

from ouroboros_agent.agent.prompts import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_CN,
    get_system_prompt
)
from ouroboros_agent.agent.openai_agent import (
    OuroborosOpenAIAgent,
    create_openai_agent
)
from ouroboros_agent.agent.anthropic_agent import (
    OuroborosAnthropicAgent,
    create_anthropic_agent
)
from ouroboros_agent.agent.react_agent import (
    ReActAgent,
    create_react_agent,
    ConversationMemory
)

__all__ = [
    "SYSTEM_PROMPT",
    "SYSTEM_PROMPT_CN",
    "get_system_prompt",
    "OuroborosOpenAIAgent",
    "create_openai_agent",
    "OuroborosAnthropicAgent",
    "create_anthropic_agent",
    "ReActAgent",
    "create_react_agent",
    "ConversationMemory",
]
