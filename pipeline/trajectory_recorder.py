"""
轨迹记录器
将 Agent 执行过程记录为结构化的 trajectory 数据
"""
import json
import uuid
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime


@dataclass
class Turn:
    """单轮交互记录"""
    turn_number: int
    role: str  # "assistant" | "tool"
    content: Optional[str] = None
    thought: Optional[str] = None  # assistant 的推理过程
    tool_calls: Optional[List[dict]] = None  # assistant 的工具调用
    tool_call_id: Optional[str] = None  # tool 响应对应的 call_id
    observation: Optional[dict] = None  # tool 返回的原始结果
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class Trajectory:
    """完整轨迹"""
    trajectory_id: str
    scenario_id: str
    category: str
    user_query: str
    system_prompt: str
    available_tools: List[str]
    turns: List[Turn] = field(default_factory=list)
    final_answer: Optional[str] = None
    success: bool = True
    error_message: Optional[str] = None
    total_turns: int = 0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> dict:
        """转换为可序列化的字典"""
        result = asdict(self)
        # 清理 None 值，减少存储
        result["turns"] = [
            {k: v for k, v in asdict(t).items() if v is not None}
            for t in self.turns
        ]
        return result
    
    def to_training_format(self) -> List[Dict[str, Any]]:
        """
        转换为标准的对话训练格式（OpenAI messages 格式）
        """
        messages = [{"role": "system", "content": self.system_prompt}]
        messages.append({"role": "user", "content": self.user_query})
        
        for turn in self.turns:
            if turn.role == "assistant":
                msg = {"role": "assistant", "content": turn.content}
                if turn.tool_calls:
                    msg["tool_calls"] = turn.tool_calls
                messages.append(msg)
            elif turn.role == "tool":
                messages.append({
                    "role": "tool",
                    "tool_call_id": turn.tool_call_id,
                    "content": json.dumps(turn.observation, ensure_ascii=False) if turn.observation else ""
                })
        
        # 最终回复
        if self.final_answer:
            messages.append({"role": "assistant", "content": self.final_answer})
        
        return messages


class TrajectoryRecorder:
    """轨迹记录管理"""
    
    def __init__(self):
        self.trajectories: List[Trajectory] = []
    
    def create(
        self,
        scenario_id: str,
        category: str,
        user_query: str,
        system_prompt: str,
        available_tools: List[str],
    ) -> Trajectory:
        """创建新的轨迹记录"""
        traj = Trajectory(
            trajectory_id=f"traj_{uuid.uuid4().hex[:12]}",
            scenario_id=scenario_id,
            category=category,
            user_query=user_query,
            system_prompt=system_prompt,
            available_tools=available_tools,
        )
        self.trajectories.append(traj)
        return traj
    
    def add_turn(self, trajectory: Trajectory, turn: Turn):
        """向轨迹添加一轮交互"""
        trajectory.turns.append(turn)
        trajectory.total_turns = len(trajectory.turns)
    
    def finalize(
        self,
        trajectory: Trajectory,
        final_answer: Optional[str] = None,
        success: bool = True,
        error_message: Optional[str] = None,
    ):
        """结束轨迹记录"""
        trajectory.final_answer = final_answer
        trajectory.success = success
        trajectory.error_message = error_message
        trajectory.total_turns = len(trajectory.turns)
    
    def save_all(self, filepath: str):
        """保存所有轨迹为 JSONL"""
        with open(filepath, "w", encoding="utf-8") as f:
            for traj in self.trajectories:
                f.write(json.dumps(traj.to_dict(), ensure_ascii=False) + "\n")
    
    def save_training_data(self, filepath: str):
        """保存为训练格式 JSONL"""
        with open(filepath, "w", encoding="utf-8") as f:
            for traj in self.trajectories:
                if not traj.success:
                    continue  # 可选：跳过失败的轨迹
                sample = {
                    "id": traj.trajectory_id,
                    "scenario_id": traj.scenario_id,
                    "category": traj.category,
                    "messages": traj.to_training_format(),
                    "tools": traj.available_tools,
                }
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    
    def get_statistics(self) -> dict:
        """统计信息"""
        from collections import Counter
        
        categories = Counter(t.category for t in self.trajectories)
        total_turns = sum(t.total_turns for t in self.trajectories)
        success_count = sum(1 for t in self.trajectories if t.success)
        
        return {
            "total_trajectories": len(self.trajectories),
            "success": success_count,
            "failed": len(self.trajectories) - success_count,
            "avg_turns": round(total_turns / len(self.trajectories), 2) if self.trajectories else 0,
            "categories": dict(categories),
        }
