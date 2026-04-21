"""
基础数据校验器
确保合成的对话数据格式正确、逻辑合理
"""
import json
from typing import List, Dict, Any


class DataValidator:
    def __init__(self, valid_tools: set):
        self.valid_tools = valid_tools
    
    def validate(self, sample: dict) -> tuple[bool, str]:
        """
        返回 (是否通过, 错误原因)
        """
        try:
            self._validate_basic_structure(sample)
            self._validate_conversation_turns(sample)
            self._validate_tool_calls(sample)
            self._validate_tool_results(sample)
            return True, ""
        except AssertionError as e:
            return False, str(e)
    
    def _validate_basic_structure(self, sample: dict):
        assert "conversation" in sample, "缺少 conversation 字段"
        assert isinstance(sample["conversation"], list), "conversation 必须是列表"
        assert len(sample["conversation"]) > 0, "conversation 不能为空"
        assert sample["conversation"][0]["role"] == "user", "对话必须以 user 开始"
    
    def _validate_conversation_turns(self, sample: dict):
        """校验对话轮次的基本规则"""
        conv = sample["conversation"]
        
        # 检查是否有 assistant 消息
        assistant_msgs = [m for m in conv if m["role"] == "assistant"]
        if len(assistant_msgs) == 0:
            # 拒答场景可以没有 assistant 消息，但通常应该有
            pass
    
    def _validate_tool_calls(self, sample: dict):
        """校验工具调用的合法性"""
        conv = sample["conversation"]
        
        for msg in conv:
            if msg["role"] != "assistant":
                continue
            
            tool_calls = msg.get("tool_calls", [])
            if not tool_calls:
                continue
            
            for tc in tool_calls:
                # 检查工具名
                func_name = tc.get("function", {}).get("name", "")
                assert func_name in self.valid_tools, f"调用了未定义的工具: {func_name}"
                
                # 检查参数是否为合法 JSON
                args_str = tc.get("function", {}).get("arguments", "")
                if args_str:
                    try:
                        args = json.loads(args_str)
                        assert isinstance(args, dict), "参数必须是对象"
                    except json.JSONDecodeError:
                        assert False, f"工具参数不是合法 JSON: {args_str[:50]}"
                
                # 检查 call_id
                assert tc.get("id"), "tool_call 必须有 id"
                assert tc.get("type") == "function", "tool_call type 必须是 function"
    
    def _validate_tool_results(self, sample: dict):
        """校验工具返回消息的对应关系"""
        conv = sample["conversation"]
        
        # 收集所有 tool_call_id
        call_ids = set()
        for msg in conv:
            if msg["role"] == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    call_ids.add(tc["id"])
        
        # 检查 tool 消息的 call_id 是否都合法
        for msg in conv:
            if msg["role"] == "tool":
                tc_id = msg.get("tool_call_id")
                assert tc_id, "tool 消息必须有 tool_call_id"
                assert tc_id in call_ids, f"tool_call_id {tc_id} 没有对应的 tool_calls"
    
    def batch_validate(self, dataset: List[dict]) -> Dict[str, Any]:
        """批量校验，返回统计信息"""
        results = {
            "total": len(dataset),
            "passed": 0,
            "failed": 0,
            "errors": {}
        }
        
        for item in dataset:
            ok, reason = self.validate(item)
            if ok:
                results["passed"] += 1
            else:
                results["failed"] += 1
                error_key = reason[:50]  # 截取前50字符作为分类
                results["errors"][error_key] = results["errors"].get(error_key, 0) + 1
        
        return results
