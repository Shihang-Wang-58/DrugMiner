"""
Example: Using Ouroboros Agent with LangChain.

This example shows how to create a LangChain agent with Ouroboros tools.
"""

import json
from typing import Optional

# Check if LangChain is available
try:
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_core.messages import HumanMessage, AIMessage
    from langchain.agents import AgentExecutor, create_openai_tools_agent
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    print("LangChain not installed. Run: pip install langchain langchain-core langchain-openai")

try:
    from langchain_openai import ChatOpenAI
    LANGCHAIN_OPENAI_AVAILABLE = True
except ImportError:
    LANGCHAIN_OPENAI_AVAILABLE = False

from ouroboros_agent.tools.langchain_tools import get_langchain_tools, ValidateSmilesTool
from ouroboros_agent.core.utils import validate_smiles


def create_ouroboros_agent(
    model: str = "gpt-4",
    api_key: Optional[str] = None,
    temperature: float = 0
):
    """
    Create a LangChain agent with Ouroboros tools.
    
    Args:
        model: OpenAI model to use.
        api_key: OpenAI API key. If None, uses OPENAI_API_KEY env var.
        temperature: Model temperature (0 = deterministic).
    
    Returns:
        AgentExecutor instance.
    
    Example:
        >>> agent = create_ouroboros_agent()
        >>> result = agent.invoke({"input": "Is CCO a valid SMILES?"})
        >>> print(result["output"])
    """
    if not LANGCHAIN_AVAILABLE:
        raise ImportError("LangChain not installed. Run: pip install langchain langchain-core")
    if not LANGCHAIN_OPENAI_AVAILABLE:
        raise ImportError("langchain-openai not installed. Run: pip install langchain-openai")
    
    # Create LLM
    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        temperature=temperature
    )
    
    # Get Ouroboros tools
    tools = get_langchain_tools()
    
    # Create prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert drug discovery assistant with access to Ouroboros molecular modeling tools.

Your capabilities include:
1. **SMILES Validation**: Check if molecular structures are valid
2. **Property Prediction**: Predict solubility, lipophilicity, synthetic accessibility
3. **Virtual Screening**: Find similar molecules in compound libraries
4. **Molecular Generation**: 
   - Scaffold hopping: Generate diverse analogs
   - Chemical migration: Create molecules between two endpoints
   - Chemical fusion: Design multi-target compounds

Best practices:
- Always validate SMILES before using them in complex operations
- Use scaffold_hopping mode for diverse analog generation
- Use directional_scaffold_hopping when optimizing specific properties

Be concise and provide actionable insights."""),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    
    # Create agent
    agent = create_openai_tools_agent(llm, tools, prompt)
    
    # Create executor
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True
    )
    
    return executor


def simple_tool_usage():
    """
    Demonstrate simple tool usage without LLM.
    """
    print("=" * 60)
    print("Simple Tool Usage (No LLM Required)")
    print("=" * 60)
    
    # Create tool instance
    validate_tool = ValidateSmilesTool()
    
    # Use the tool
    result = validate_tool.invoke({"smiles": "CCO"})
    print(f"\nValidating 'CCO':")
    print(result)
    
    result = validate_tool.invoke({"smiles": "c1ccccc1"})
    print(f"\nValidating benzene 'c1ccccc1':")
    print(result)
    
    result = validate_tool.invoke({"smiles": "invalid"})
    print(f"\nValidating 'invalid':")
    print(result)


def agent_workflow_example(api_key: Optional[str] = None):
    """
    Demonstrate a complete drug discovery workflow using the agent.
    """
    if not LANGCHAIN_AVAILABLE or not LANGCHAIN_OPENAI_AVAILABLE:
        print("LangChain with OpenAI not available. Skipping agent example.")
        return
    
    print("\n" + "=" * 60)
    print("Agent Workflow Example")
    print("=" * 60)
    
    try:
        agent = create_ouroboros_agent(api_key=api_key)
        
        # Example workflow
        queries = [
            "Is this a valid drug-like molecule: CC(=O)Oc1ccccc1C(=O)O (aspirin)?",
            "What's the molecular weight of ethanol (CCO)?",
        ]
        
        for query in queries:
            print(f"\n📝 Query: {query}")
            print("-" * 40)
            result = agent.invoke({"input": query})
            print(f"🤖 Response: {result['output']}")
            
    except Exception as e:
        print(f"Note: Set OPENAI_API_KEY to run agent examples. Error: {e}")


# Example usage
if __name__ == "__main__":
    # Always works - no API key needed
    simple_tool_usage()
    
    # Requires OpenAI API key
    agent_workflow_example()
