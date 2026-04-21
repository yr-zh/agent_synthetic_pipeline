"""
Agent Runner
实现完整的 ReAct / Function Calling 执行循环
在真实 MCP Server 上运行，获取真实轨迹
"""
import json
from typing import List, Dict, Any, Optional

from pipeline.mcp_client import MCPClient, Tool
from pipeline.llm_client import LLMClient
from pipeline.trajectory_recorder import TrajectoryRecorder, Trajectory, Turn


DEFAULT_SYSTEM_PROMPT = """你是一个智能助手，可以使用工具帮助用户完成任务。

当需要使用工具时，请严格按以下格式输出：
1. 先说明你的思考过程（Thought）
2. 然后调用工具（Tool Call）

请根据工具返回的结果，决定下一步行动。如果任务已完成，直接回复用户。
"""


class AgentRunner:
    """
    Agent 执行器
    
    Usage:
        runner = AgentRunner(llm_client, mcp_client)
        trajectory = await runner.run(
            user_query="查一下北京天气",
            scenario_id="weather_query",
            category="single_tool",
            max_turns=5
        )
    """
    
    def __init__(
        self,
        llm_client: LLMClient,
        mcp_client: MCPClient,
        system_prompt: Optional[str] = None,
        recorder: Optional[TrajectoryRecorder] = None,
    ):
        self.llm = llm_client
        self.mcp = mcp_client
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.recorder = recorder or TrajectoryRecorder()
    
    def _build_system_prompt(self, tools: List[Tool]) -> str:
        """构造包含工具描述的系统提示词"""
        tool_descriptions = []
        for tool in tools:
            schema_str = json.dumps(tool.input_schema, ensure_ascii=False, indent=2)
            tool_descriptions.append(
                f"工具名称: {tool.name}\n"
                f"描述: {tool.description}\n"
                f"参数Schema: {schema_str}"
            )
        
        tools_text = "\n\n---\n\n".join(tool_descriptions)
        
        return (
            f"{self.system_prompt}\n\n"
            f"你可以使用以下工具:\n\n"
            f"{tools_text}\n\n"
            f"请根据用户需求，决定是否需要调用工具。"
        )
    
    def _build_llm_messages(
        self,
        user_query: str,
        history: List[Dict[str, Any]],
        system_prompt: str,
    ) -> List[Dict[str, Any]]:
        """构造发送给 LLM 的消息列表"""
        messages = [{"role": "system", "content": system_prompt}]
        messages.append({"role": "user", "content": user_query})
        messages.extend(history)
        return messages
    
    async def run(
        self,
        user_query: str,
        scenario_id: str = "unknown",
        category: str = "unknown",
        max_turns: int = 10,
    ) -> Trajectory:
        """
        执行完整的 Agent 循环
        
        Returns:
            Trajectory: 包含完整思考-行动-观察链的轨迹
        """
        # 1. 获取可用工具
        tools = await self.mcp.list_tools()
        tool_dict = {t.name: t for t in tools}
        available_tools = [t.name for t in tools]
        
        # 2. 创建轨迹记录
        system_prompt = self._build_system_prompt(tools)
        trajectory = self.recorder.create(
            scenario_id=scenario_id,
            category=category,
            user_query=user_query,
            system_prompt=system_prompt,
            available_tools=available_tools,
        )
        
        # 3. 初始化对话历史
        history: List[Dict[str, Any]] = []
        turn_number = 0
        
        try:
            while turn_number < max_turns:
                turn_number += 1
                
                # 构造消息
                messages = self._build_llm_messages(
                    user_query, history, system_prompt
                )
                
                # 调用 LLM
                llm_tools = [t.to_dict() for t in tools]
                response = await self.llm.chat(
                    messages=messages,
                    tools=llm_tools,
                    tool_choice="auto",
                )
                
                content = response.get("content")
                tool_calls = response.get("tool_calls")
                finish_reason = response.get("finish_reason")
                
                # 情况 A：直接回复（无工具调用）
                if not tool_calls:
                    self.recorder.add_turn(trajectory, Turn(
                        turn_number=turn_number,
                        role="assistant",
                        content=content,
                        thought=content,  # 直接回复时，content 就是思考+回答
                    ))
                    self.recorder.finalize(
                        trajectory,
                        final_answer=content,
                        success=True,
                    )
                    return trajectory
                
                # 情况 B：需要调用工具
                # 提取 thought（简单策略：把 content 当作 thought）
                thought = content or f"需要调用工具: {', '.join(tc['function']['name'] for tc in tool_calls)}"
                
                self.recorder.add_turn(trajectory, Turn(
                    turn_number=turn_number,
                    role="assistant",
                    content=content,
                    thought=thought,
                    tool_calls=tool_calls,
                ))
                
                # 执行每个工具调用
                for tc in tool_calls:
                    func_name = tc["function"]["name"]
                    func_args_str = tc["function"]["arguments"]
                    call_id = tc["id"]
                    
                    # 解析参数
                    try:
                        func_args = json.loads(func_args_str)
                    except json.JSONDecodeError:
                        func_args = {}
                    
                    # 验证工具存在
                    if func_name not in tool_dict:
                        observation = {
                            "error": f"工具 '{func_name}' 不存在"
                        }
                    else:
                        # 调用真实 MCP Server
                        try:
                            observation = await self.mcp.call_tool(
                                func_name, func_args
                            )
                        except Exception as e:
                            observation = {
                                "error": str(e),
                                "tool_name": func_name,
                                "arguments": func_args,
                            }
                    
                    # 记录 tool 返回
                    self.recorder.add_turn(trajectory, Turn(
                        turn_number=turn_number,
                        role="tool",
                        tool_call_id=call_id,
                        observation=observation,
                    ))
                    
                    # 追加到 LLM 历史
                    history.append({
                        "role": "assistant",
                        "content": content,
                        "tool_calls": [tc],
                    })
                    history.append({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(observation, ensure_ascii=False),
                    })
                
                # 检查是否达到终止条件
                if finish_reason == "stop":
                    break
            
            # 达到最大轮次仍未完成
            self.recorder.finalize(
                trajectory,
                final_answer="达到最大交互轮次限制",
                success=False,
                error_message=f"超过最大轮次限制 ({max_turns})",
            )
            
        except Exception as e:
            self.recorder.finalize(
                trajectory,
                success=False,
                error_message=str(e),
            )
        
        return trajectory
