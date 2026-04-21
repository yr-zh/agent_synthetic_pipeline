"""
LLM Client
支持 OpenAI 兼容 API（包括自定义 base_url 的模型）
"""
import os
from typing import List, Dict, Any, Optional

from openai import AsyncOpenAI


class LLMClient:
    """
    封装 OpenAI 兼容的 Chat Completion API
    
    配置优先级：
    1. 构造函数传入的参数
    2. 环境变量（OPENAI_API_KEY, OPENAI_BASE_URL, MODEL_NAME）
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.model = model or os.getenv("MODEL_NAME", "gpt-4o-mini")
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        if not self.api_key:
            raise ValueError(
                "未设置 API Key。请通过参数传入 api_key，或设置环境变量 OPENAI_API_KEY"
            )
        
        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )
    
    async def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict]] = None,
        tool_choice: Optional[str] = "auto",
    ) -> Dict[str, Any]:
        """
        发送聊天请求
        
        Returns:
            {
                "content": str | None,
                "tool_calls": List[dict] | None,
                "raw_response": ChatCompletion
            }
        """
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
        
        response = await self.client.chat.completions.create(**kwargs)
        
        choice = response.choices[0]
        message = choice.message
        
        return {
            "content": message.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                }
                for tc in (message.tool_calls or [])
            ] or None,
            "raw_response": response,
            "finish_reason": choice.finish_reason,
        }
