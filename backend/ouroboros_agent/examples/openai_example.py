"""
Example: Using Ouroboros Agent with OpenAI GPT.

This example shows how to use Ouroboros tools with OpenAI's function calling API.
"""

import json
from typing import Dict, Any

# Check if OpenAI is available
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("OpenAI not installed. Run: pip install openai")

from ouroboros_agent.tools.openai_tools import get_openai_tools
from ouroboros_agent.core.utils import validate_smiles, batch_validate_smiles
from ouroboros_agent.core.generation import chemical_exploration
from ouroboros_agent.config import get_config


def execute_tool_call(tool_name: str, arguments: Dict[str, Any]) -> str:
    """
    Execute a tool call and return the result as JSON string.
    
    This function maps tool names to actual function calls.
    """
    config = get_config()
    
    if tool_name == "validate_smiles":
        result = validate_smiles(arguments["smiles"])
    elif tool_name == "batch_validate_smiles":
        result = batch_validate_smiles(arguments["smiles_list"])
    elif tool_name == "chemical_exploration":
        model_name = arguments.get("model_name", "Ouroboros_M1c")
        result = chemical_exploration(
            start_smiles=arguments["start_smiles"],
            model_path=str(config.get_model_path(model_name)),
            job_name=arguments.get("job_name", "exploration"),
            mode=arguments.get("mode", "scaffold_hopping"),
            navigator_properties=arguments.get("navigator_properties"),
            replica_num=arguments.get("replica_num", 10),
            steps=arguments.get("steps", 600),
            temperature=arguments.get("temperature", 0.6)
        )
    else:
        result = {"error": f"Unknown tool: {tool_name}"}
    
    return json.dumps(result, indent=2)


def chat_with_tools(user_message: str, api_key: str = None) -> str:
    """
    Chat with GPT using Ouroboros tools.
    
    Args:
        user_message: The user's message/question.
        api_key: OpenAI API key. If None, uses OPENAI_API_KEY env var.
    
    Returns:
        The assistant's response.
    
    Example:
        >>> response = chat_with_tools("Is CCO a valid molecule?")
        >>> print(response)
    """
    if not OPENAI_AVAILABLE:
        return "OpenAI package not installed. Run: pip install openai"
    
    client = OpenAI(api_key=api_key) if api_key else OpenAI()
    tools = get_openai_tools()
    
    messages = [
        {
            "role": "system",
            "content": """You are a helpful drug discovery assistant with access to Ouroboros molecular modeling tools.
            
You can:
- Validate SMILES strings
- Predict molecular properties
- Generate novel molecules through exploration, migration, or fusion
- Perform virtual screening

Always validate SMILES before using them in other operations."""
        },
        {"role": "user", "content": user_message}
    ]
    
    # First API call
    response = client.chat.completions.create(
        model="gpt-4",
        messages=messages,
        tools=tools,
        tool_choice="auto"
    )
    
    assistant_message = response.choices[0].message
    
    # Check if the model wants to use tools
    if assistant_message.tool_calls:
        messages.append(assistant_message)
        
        # Execute each tool call
        for tool_call in assistant_message.tool_calls:
            function_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            
            print(f"Calling tool: {function_name}")
            print(f"Arguments: {json.dumps(arguments, indent=2)}")
            
            result = execute_tool_call(function_name, arguments)
            
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })
        
        # Get final response
        final_response = client.chat.completions.create(
            model="gpt-4",
            messages=messages
        )
        
        return final_response.choices[0].message.content
    
    return assistant_message.content


# Example usage
if __name__ == "__main__":
    # Example 1: Simple SMILES validation
    print("=" * 60)
    print("Example 1: SMILES Validation")
    print("=" * 60)
    
    result = validate_smiles("CCO")
    print(f"Validating 'CCO': {json.dumps(result, indent=2)}")
    
    # Example 2: Using tools with chat (requires OpenAI API key)
    if OPENAI_AVAILABLE:
        print("\n" + "=" * 60)
        print("Example 2: Chat with Tools (requires OPENAI_API_KEY)")
        print("=" * 60)
        
        try:
            response = chat_with_tools(
                "Can you check if these are valid molecules: CCO, c1ccccc1, invalid_smiles?"
            )
            print(f"Response: {response}")
        except Exception as e:
            print(f"Note: Set OPENAI_API_KEY to run this example. Error: {e}")
