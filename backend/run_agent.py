#!/usr/bin/env python
"""
Ouroboros Agent Runner - Example scripts for running the agent.

Usage:
    # 1. Set your API key as environment variable:
    #    Windows: set DEEPSEEK_API_KEY=sk-your-key
    #    Linux/Mac: export DEEPSEEK_API_KEY=sk-your-key
    
    # 2. Run the agent:
    #    python run_agent.py --mode interactive --provider deepseek
    
    # Or directly with API key:
    #    python run_agent.py --mode interactive --provider deepseek --api-key sk-your-key
    
    # ReAct Agent with report generation:
    #    python run_agent.py --mode react --provider deepseek

Supported providers:
    - deepseek: DeepSeek API (recommended, cost-effective)
    - openai: OpenAI GPT-4o
    - anthropic: Claude Sonnet

For Web UI:
    python -m ouroboros_agent.cli web --port 7860
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional

# Add Ouroboros to path
sys.path.insert(0, str(Path(__file__).parent))


def demo_deepseek(api_key: Optional[str] = None):
    """
    Demo: Using DeepSeek API.
    
    DeepSeek is a cost-effective alternative to OpenAI GPT-4.
    API: https://platform.deepseek.com/
    """
    from ouroboros_agent.agent import create_openai_agent
    
    # Get API key
    key = api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        print("❌ Please set DEEPSEEK_API_KEY environment variable")
        print("   Windows: set DEEPSEEK_API_KEY=sk-your-key")
        print("   Linux/Mac: export DEEPSEEK_API_KEY=sk-your-key")
        return
    
    # Create agent with DeepSeek
    agent = create_openai_agent(
        api_key=key,
        model="deepseek-chat",  # or "deepseek-coder" for code tasks
        base_url="https://api.deepseek.com/v1",
        language="cn"  # Chinese system prompt
    )
    
    print("🧬 Ouroboros Agent (DeepSeek)")
    print("=" * 40)
    
    # Test queries
    test_queries = [
        "帮我验证这个分子: CCO",
        "计算阿司匹林和布洛芬的相似度",
    ]
    
    for query in test_queries:
        print(f"\n用户: {query}")
        response = agent.chat(query)
        print(f"Agent: {response}")


def demo_openai(api_key: Optional[str] = None):
    """Demo: Using OpenAI GPT-4o."""
    from ouroboros_agent.agent import create_openai_agent
    
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        print("❌ Please set OPENAI_API_KEY environment variable")
        return
    
    agent = create_openai_agent(
        api_key=key,
        model="gpt-4o",
        language="cn"
    )
    
    print("🧬 Ouroboros Agent (OpenAI GPT-4o)")
    print("=" * 40)
    
    response = agent.chat("帮我验证这个分子: CCO")
    print(f"Agent: {response}")


def demo_anthropic(api_key: Optional[str] = None):
    """Demo: Using Anthropic Claude."""
    from ouroboros_agent.agent import create_anthropic_agent
    
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        print("❌ Please set ANTHROPIC_API_KEY environment variable")
        return
    
    agent = create_anthropic_agent(
        api_key=key,
        model="claude-sonnet-4-20250514",
        language="cn"
    )
    
    print("🧬 Ouroboros Agent (Claude)")
    print("=" * 40)
    
    response = agent.chat("帮我验证这个分子: CCO")
    print(f"Agent: {response}")


def interactive_session(provider: str = "deepseek", api_key: Optional[str] = None):
    """
    Start an interactive chat session.
    
    Args:
        provider: LLM provider (deepseek, openai, anthropic)
        api_key: API key (or use environment variable)
    """
    # Determine provider and create agent
    if provider == "deepseek":
        from ouroboros_agent.agent import create_openai_agent
        
        key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            print("❌ Please set DEEPSEEK_API_KEY environment variable")
            print("   Or use: python run_agent.py --api-key sk-your-key")
            return
        
        agent = create_openai_agent(
            api_key=key,
            model="deepseek-chat",
            base_url="https://api.deepseek.com/v1",
            language="cn"
        )
        model_name = "DeepSeek Chat"
        
    elif provider == "openai":
        from ouroboros_agent.agent import create_openai_agent
        
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            print("❌ Please set OPENAI_API_KEY environment variable")
            return
        
        agent = create_openai_agent(
            api_key=key,
            model="gpt-4o",
            language="cn"
        )
        model_name = "GPT-4o"
        
    elif provider == "anthropic":
        from ouroboros_agent.agent import create_anthropic_agent
        
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            print("❌ Please set ANTHROPIC_API_KEY environment variable")
            return
        
        agent = create_anthropic_agent(
            api_key=key,
            model="claude-sonnet-4-20250514",
            language="cn"
        )
        model_name = "Claude Sonnet"
    else:
        print(f"❌ Unknown provider: {provider}")
        return
    
    # Print header
    print("\n" + "=" * 60)
    print(f"🧬 Ouroboros Agent - {model_name}")
    print("=" * 60)
    print("AI 驱动的药物发现助手")
    print("")
    print("功能:")
    print("  • 分子验证: '验证 CCO'")
    print("  • 相似度计算: '计算 CC(=O)Oc1ccccc1C(=O)O 和 CC(C)Cc1ccc(cc1)C(C)C(=O)O 的相似度'")
    print("  • 分子生成: '帮我设计类似阿司匹林的分子'")
    print("  • 性质预测: '预测这个分子的溶解度'")
    print("")
    print("输入 'quit' 或 'exit' 退出")
    print("=" * 60)
    
    # Chat loop
    while True:
        try:
            user_input = input("\n🧑 你: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ["quit", "exit", "q", "退出"]:
                print("\n👋 再见！")
                break
            
            print("\n🤔 思考中...")
            response = agent.chat(user_input)
            print(f"\n🤖 Agent: {response}")
            
        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break
        except Exception as e:
            print(f"\n❌ 错误: {e}")


def react_session(provider: str = "deepseek", api_key: Optional[str] = None):
    """
    Start a ReAct agent session with report generation.
    
    Features:
    - Structured Thought/Action/Observation/Answer format
    - Conversation memory tracking
    - Experiment report generation
    
    Args:
        provider: LLM provider (deepseek, openai)
        api_key: API key (or use environment variable)
    """
    from ouroboros_agent.agent import create_react_agent
    
    # Get API key and configure
    if provider == "deepseek":
        key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            print("❌ Please set DEEPSEEK_API_KEY environment variable")
            return
        
        agent = create_react_agent(
            api_key=key,
            model="deepseek-chat",
            base_url="https://api.deepseek.com/v1",
            language="cn"
        )
        model_name = "DeepSeek Chat (ReAct)"
        
    elif provider == "openai":
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            print("❌ Please set OPENAI_API_KEY environment variable")
            return
        
        agent = create_react_agent(
            api_key=key,
            model="gpt-4o",
            language="cn"
        )
        model_name = "GPT-4o (ReAct)"
    else:
        print(f"❌ ReAct mode only supports deepseek and openai providers")
        return
    
    # Print header
    print("\n" + "=" * 60)
    print(f"🧬 Ouroboros ReAct Agent - {model_name}")
    print("=" * 60)
    print("AI 驱动的药物发现助手 (ReAct 模式)")
    print("")
    print("特性:")
    print("  • 结构化推理: Thought → Action → Observation → Answer")
    print("  • 对话记忆: 自动跟踪所有实验结果")
    print("  • 报告生成: 输入 'report' 生成实验报告")
    print("")
    print("命令:")
    print("  • 'report' - 生成实验报告")
    print("  • 'project <名称>' - 设置项目名称")
    print("  • 'reset' - 重置对话")
    print("  • 'quit' - 退出")
    print("=" * 60)
    
    # Chat loop
    while True:
        try:
            user_input = input("\n🧑 你: ").strip()
            
            if not user_input:
                continue
            
            # Special commands
            if user_input.lower() in ["quit", "exit", "q", "退出"]:
                print("\n👋 再见！")
                break
            
            if user_input.lower() == "report":
                print("\n📊 生成实验报告...")
                report = agent.generate_report()
                print("\n" + "=" * 60)
                print(report)
                print("=" * 60)
                
                # Ask if want to save
                save = input("\n保存报告? (y/n): ").strip().lower()
                if save == "y":
                    filename = f"report_{Path(__file__).parent.name}.md"
                    with open(filename, "w", encoding="utf-8") as f:
                        f.write(report)
                    print(f"✅ 报告已保存: {filename}")
                continue
            
            if user_input.lower().startswith("project "):
                name = user_input[8:].strip()
                agent.set_project(name)
                print(f"✅ 项目名称已设置: {name}")
                continue
            
            if user_input.lower() == "reset":
                agent.reset()
                print("✅ 对话已重置")
                continue
            
            print("\n🤔 思考中...")
            response = agent.chat(user_input)
            print(f"\n🤖 Agent:\n{response}")
            
        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break
        except Exception as e:
            print(f"\n❌ 错误: {e}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Ouroboros Agent Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive session with DeepSeek (recommended)
  python run_agent.py --mode interactive --provider deepseek
  
  # ReAct mode with report generation
  python run_agent.py --mode react --provider deepseek
  
  # With API key directly
  python run_agent.py --mode interactive --api-key sk-your-key
  
  # Demo mode
  python run_agent.py --mode demo --provider deepseek
  
  # Using OpenAI
  python run_agent.py --provider openai --api-key sk-...
  
Environment Variables:
  DEEPSEEK_API_KEY  - DeepSeek API key
  OPENAI_API_KEY    - OpenAI API key  
  ANTHROPIC_API_KEY - Anthropic API key
"""
    )
    
    parser.add_argument(
        "--mode",
        choices=["demo", "interactive", "react"],
        default="interactive",
        help="Run mode: demo, interactive, or react (default: interactive)"
    )
    
    parser.add_argument(
        "--provider",
        choices=["deepseek", "openai", "anthropic"],
        default="deepseek",
        help="LLM provider (default: deepseek)"
    )
    
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key (or use environment variable)"
    )
    
    args = parser.parse_args()
    
    if args.mode == "demo":
        if args.provider == "deepseek":
            demo_deepseek(args.api_key)
        elif args.provider == "openai":
            demo_openai(args.api_key)
        elif args.provider == "anthropic":
            demo_anthropic(args.api_key)
    elif args.mode == "react":
        react_session(args.provider, args.api_key)
    else:
        interactive_session(args.provider, args.api_key)


if __name__ == "__main__":
    main()
