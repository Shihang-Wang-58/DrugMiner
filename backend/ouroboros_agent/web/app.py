"""
Ouroboros Agent Web UI - Gradio-based chat interface.

Provides a user-friendly web interface for researchers to interact with
Ouroboros Agent without needing to write code.
"""

import os
import json
from datetime import datetime
from typing import List, Tuple, Optional

try:
    import gradio as gr
    GRADIO_AVAILABLE = True
except ImportError:
    GRADIO_AVAILABLE = False

from ouroboros_agent.agent.prompts import get_system_prompt
from ouroboros_agent.tools.openai_tools import get_openai_tools
from ouroboros_agent.tools.executor import execute_tool
from ouroboros_agent.core.report import ReportGenerator


class WebAgent:
    """Web-based agent that maintains conversation state with memory and reporting."""
    
    def __init__(self):
        self.client = None
        self.model = None
        self.tools = get_openai_tools()
        self.system_prompt = get_system_prompt(language="cn")
        
        # Memory and tracking
        self.conversation_history = []
        self.experiment_results = {
            "validation": [],
            "similarity": [],
            "properties": [],
            "generation": [],
            "screening": []
        }
        self.project_name = "Ouroboros 实验报告"
    
    def configure(
        self,
        provider: str,
        api_key: str,
        model: str,
        base_url: Optional[str] = None
    ):
        """Configure the LLM client."""
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("请安装 openai: pip install openai")
        
        # Set up client based on provider
        if provider == "OpenAI":
            self.client = OpenAI(api_key=api_key)
            self.model = model or "gpt-4o"
        elif provider == "DeepSeek":
            self.client = OpenAI(
                api_key=api_key,
                base_url="https://api.deepseek.com/v1"
            )
            self.model = model or "deepseek-chat"
        elif provider == "自定义":
            if not base_url:
                raise ValueError("自定义提供商需要填写 Base URL")
            self.client = OpenAI(api_key=api_key, base_url=base_url)
            self.model = model
        else:
            raise ValueError(f"未知的提供商: {provider}")
        
        return f"✅ 已配置 {provider} ({self.model})"
    
    def chat(
        self,
        message: str,
        history: List[dict]
    ) -> Tuple[str, List[dict]]:
        """Process a chat message."""
        if not self.client:
            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": "❌ 请先配置 API Key"})
            return "", history
        
        # Build messages from history for API call
        messages = [{"role": "system", "content": self.system_prompt}]
        for msg in history:
            messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": message})
        
        # Add user message to history
        history.append({"role": "user", "content": message})
        self.conversation_history.append({"role": "user", "content": message, "timestamp": datetime.now().isoformat()})
        
        try:
            # Call LLM with tools
            response = self._call_with_tools(messages)
            history.append({"role": "assistant", "content": response})
            self.conversation_history.append({"role": "assistant", "content": response, "timestamp": datetime.now().isoformat()})
            return "", history
        except Exception as e:
            error_msg = f"❌ 错误: {str(e)}"
            history.append({"role": "assistant", "content": error_msg})
            return "", history
    
    def _call_with_tools(self, messages: List[dict], max_calls: int = 10) -> str:
        """Call LLM with tool execution loop."""
        for _ in range(max_calls):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.tools,
                tool_choice="auto",
                temperature=0.7
            )
            
            assistant_message = response.choices[0].message
            
            if assistant_message.tool_calls:
                messages.append(assistant_message.model_dump())
                
                for tool_call in assistant_message.tool_calls:
                    result = self._execute_tool(tool_call)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result
                    })
            else:
                return assistant_message.content or ""
        
        # Final response without tools
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7
        )
        return response.choices[0].message.content or ""
    
    def _execute_tool(self, tool_call) -> str:
        """Execute a tool call and track results."""
        try:
            args = json.loads(tool_call.function.arguments)
            result = execute_tool(tool_call.function.name, args)
            
            # Track results for report
            tool_name = tool_call.function.name
            if tool_name == "validate_smiles":
                self.experiment_results["validation"].append(result)
            elif tool_name in ["calculate_similarity", "calculate_similarity_ouroboros"]:
                self.experiment_results["similarity"].append(result)
            elif tool_name == "predict_properties":
                self.experiment_results["properties"].append(result)
            elif tool_name in ["chemical_exploration", "chemical_migration", "chemical_fusion"]:
                self.experiment_results["generation"].append(result)
            elif tool_name == "pharm_profiler_screening":
                self.experiment_results["screening"].append(result)
            
            return json.dumps(result, indent=2, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"error": str(e)})
    
    def generate_report(self) -> str:
        """Generate experiment report from tracked results."""
        generator = ReportGenerator(title=self.project_name)
        
        if self.experiment_results["validation"]:
            generator.add_molecule_validation(self.experiment_results["validation"])
        
        if self.experiment_results["similarity"]:
            generator.add_similarity_analysis(self.experiment_results["similarity"])
        
        if self.experiment_results["properties"]:
            generator.add_property_prediction({"predictions": self.experiment_results["properties"]})
        
        for gen_result in self.experiment_results["generation"]:
            generator.add_generation_results(gen_result)
        
        for screen_result in self.experiment_results["screening"]:
            generator.add_screening_results(screen_result)
        
        generator.add_conversation_log(self.conversation_history)
        
        return generator.generate()
    
    def set_project_name(self, name: str):
        """Set project name for reports."""
        self.project_name = name
    
    def clear_history(self):
        """Clear all history and results."""
        self.conversation_history = []
        self.experiment_results = {k: [] for k in self.experiment_results}


# Global agent instance
_agent = WebAgent()


def configure_api(provider: str, api_key: str, model: str, base_url: str):
    """Configure API settings."""
    if not api_key:
        return "❌ 请输入 API Key"
    try:
        result = _agent.configure(
            provider=provider,
            api_key=api_key,
            model=model if model else None,
            base_url=base_url if base_url else None
        )
        return result
    except Exception as e:
        return f"❌ 配置失败: {str(e)}"


def chat_response(message: str, history: List[dict]):
    """Handle chat messages."""
    if history is None:
        history = []
    return _agent.chat(message, history)


def clear_history():
    """Clear chat history."""
    _agent.clear_history()
    return []


def generate_report():
    """Generate experiment report."""
    try:
        report = _agent.generate_report()
        return report
    except Exception as e:
        return f"❌ 生成报告失败: {str(e)}"


def update_project_name(name: str):
    """Update project name."""
    _agent.set_project_name(name)
    return f"✅ 项目名称已更新: {name}"


def create_web_ui():
    """Create the Gradio web interface."""
    if not GRADIO_AVAILABLE:
        raise ImportError("请安装 gradio: pip install gradio")
    
    with gr.Blocks(title="Ouroboros Agent") as demo:
        
        # Header
        gr.Markdown("""
        # 🧬 Ouroboros Agent
        ### AI 驱动的药物发现助手
        
        支持分子验证、相似性计算、虚拟筛选、性质预测、分子生成等功能。
        """)
        
        with gr.Tabs():
            # Tab 1: Chat
            with gr.Tab("💬 对话"):
                with gr.Row():
                    # Left column - Configuration
                    with gr.Column(scale=1):
                        gr.Markdown("### ⚙️ 配置")
                        
                        provider = gr.Dropdown(
                            choices=["DeepSeek", "OpenAI", "自定义"],
                            value="DeepSeek",
                            label="LLM 提供商"
                        )
                        
                        api_key = gr.Textbox(
                            label="API Key",
                            type="password",
                            placeholder="sk-..."
                        )
                        
                        model = gr.Textbox(
                            label="模型名称 (可选)",
                            placeholder="deepseek-chat / gpt-4o",
                            value=""
                        )
                        
                        base_url = gr.Textbox(
                            label="Base URL (自定义时填写)",
                            placeholder="https://api.example.com/v1",
                            visible=True
                        )
                        
                        config_btn = gr.Button("🔗 连接", variant="primary")
                        config_status = gr.Textbox(
                            label="状态",
                            interactive=False,
                            value="未连接"
                        )
                        
                        config_btn.click(
                            configure_api,
                            inputs=[provider, api_key, model, base_url],
                            outputs=config_status
                        )
                        
                        gr.Markdown("---")
                        gr.Markdown("""
                        ### 💡 使用提示
                        
                        **分子验证:**
                        - "验证这个SMILES: CCO"
                        
                        **相似性计算:**
                        - "阿司匹林和布洛芬的相似度?"
                        
                        **分子生成:**
                        - "设计类似阿司匹林的分子"
                        
                        **虚拟筛选:**
                        - "在数据集中筛选相似分子"
                        """)
                    
                    # Right column - Chat
                    with gr.Column(scale=2):
                        chatbot = gr.Chatbot(
                            label="对话",
                            height=500,
                            show_label=False
                        )
                        
                        with gr.Row():
                            msg = gr.Textbox(
                                label="输入消息",
                                placeholder="输入你的问题，例如：验证这个分子 CCO",
                                scale=4,
                                show_label=False
                            )
                            submit_btn = gr.Button("发送", variant="primary", scale=1)
                        
                        with gr.Row():
                            clear_btn = gr.Button("🗑️ 清空对话")
                            
                        # Event handlers
                        submit_btn.click(
                            chat_response,
                            inputs=[msg, chatbot],
                            outputs=[msg, chatbot]
                        )
                        
                        msg.submit(
                            chat_response,
                            inputs=[msg, chatbot],
                            outputs=[msg, chatbot]
                        )
                        
                        clear_btn.click(
                            clear_history,
                            outputs=chatbot
                        )
            
            # Tab 2: Report
            with gr.Tab("📊 实验报告"):
                gr.Markdown("""
                ### 实验报告生成
                
                基于对话中的分子分析、相似性计算、筛选等操作，自动生成结构化的研究报告。
                """)
                
                with gr.Row():
                    project_name = gr.Textbox(
                        label="项目名称",
                        value="Ouroboros 实验报告",
                        placeholder="输入项目名称"
                    )
                    update_name_btn = gr.Button("更新名称")
                    name_status = gr.Textbox(label="状态", interactive=False, value="")
                
                update_name_btn.click(
                    update_project_name,
                    inputs=[project_name],
                    outputs=[name_status]
                )
                
                generate_btn = gr.Button("📝 生成报告", variant="primary")
                
                report_output = gr.Markdown(
                    label="报告预览",
                    value="*点击「生成报告」按钮查看报告*"
                )
                
                generate_btn.click(
                    generate_report,
                    outputs=report_output
                )
                
                gr.Markdown("""
                ---
                **提示**: 报告内容来自于对话中的工具调用结果。请先在「对话」标签页中进行分子分析操作。
                """)
            
            # Tab 3: Help
            with gr.Tab("❓ 帮助"):
                gr.Markdown("""
                ## 使用说明
                
                ### 1. 配置 API
                
                1. 选择 LLM 提供商 (推荐 DeepSeek)
                2. 输入 API Key
                3. 点击「连接」按钮
                
                ### 2. 开始对话
                
                支持的操作:
                
                | 功能 | 示例 |
                |------|------|
                | 验证分子 | "验证 SMILES: CC(=O)Oc1ccccc1C(=O)O" |
                | 相似性计算 | "阿司匹林和布洛芬的相似度是多少?" |
                | 性质预测 | "预测这个分子的溶解度" |
                | 分子生成 | "设计一个类似阿司匹林的新分子" |
                | 虚拟筛选 | "从数据集中筛选与参考分子相似的化合物" |
                
                ### 3. 生成报告
                
                在「实验报告」标签页中:
                1. 设置项目名称
                2. 点击「生成报告」
                3. 报告将包含所有对话中的分析结果
                
                ### 4. 常用 SMILES 示例
                
                - 阿司匹林: `CC(=O)Oc1ccccc1C(=O)O`
                - 布洛芬: `CC(C)Cc1ccc(cc1)C(C)C(=O)O`
                - 对乙酰氨基酚: `CC(=O)Nc1ccc(O)cc1`
                - 乙醇: `CCO`
                - 咖啡因: `Cn1cnc2c1c(=O)n(c(=O)n2C)C`
                
                ### 5. 关于 ReAct 模式
                
                Agent 使用 ReAct (推理+行动) 框架:
                1. **Thought** - 分析问题
                2. **Action** - 调用工具
                3. **Observation** - 观察结果
                4. **Answer** - 给出答案
                
                对于需要计算的问题，Agent 会自动调用相应工具，而不是猜测结果。
                """)
        
        # Footer
        gr.Markdown("""
        ---
        **Ouroboros Agent** | [GitHub](https://github.com/Wang-Lin-boop/Ouroboros) | 
        基于 Ouroboros 分子建模工具包
        """)
    
    return demo


def run_web_ui(
    host: str = "0.0.0.0",
    port: int = 7860,
    share: bool = False
):
    """
    Run the web UI.
    
    Args:
        host: Host to bind to
        port: Port to bind to
        share: Create a public Gradio link
    """
    demo = create_web_ui()
    demo.launch(
        server_name=host,
        server_port=port,
        share=share
    )


if __name__ == "__main__":
    run_web_ui()
