"""
MCP SSE Client
通过 Server-Sent Events 与 MCP Server 通信
"""
import json
import uuid
import asyncio
from typing import List, Dict, Any, Optional

import httpx


class MCPClientError(Exception):
    pass


class Tool:
    """MCP Tool 定义"""
    def __init__(self, name: str, description: str, input_schema: dict):
        self.name = name
        self.description = description
        self.input_schema = input_schema
    
    def to_dict(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema
            }
        }
    
    def __repr__(self):
        return f"Tool(name={self.name})"


class MCPClient:
    """
    MCP SSE Client
    
    Usage:
        client = MCPClient("http://localhost:3000/sse")
        await client.connect()
        tools = await client.list_tools()
        result = await client.call_tool("search_email", {"keyword": "预算"})
        await client.close()
    """
    
    def __init__(self, base_url: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.http_client = httpx.AsyncClient(timeout=timeout)
        self.message_endpoint: Optional[str] = None
        self._session_id: Optional[str] = None
        self._pending_requests: Dict[str, asyncio.Future] = {}
        self._sse_task: Optional[asyncio.Task] = None
        self._connected = False
    
    async def connect(self):
        """
        连接 SSE endpoint，获取 message endpoint
        """
        try:
            # SSE 连接：获取 session 和 message endpoint
            async with self.http_client.stream(
                "GET", 
                f"{self.base_url}/sse",
                headers={"Accept": "text/event-stream"}
            ) as response:
                response.raise_for_status()
                
                # 读取第一条 event，获取 endpoint
                async for line in response.aiter_lines():
                    if line.startswith("event: endpoint"):
                        # 下一行是 data
                        pass
                    elif line.startswith("data:"):
                        data = line[5:].strip()
                        if data.startswith("http") or data.startswith("/"):
                            self.message_endpoint = data if data.startswith("http") else f"{self.base_url}{data}"
                            break
                        elif "endpoint" in data.lower():
                            try:
                                parsed = json.loads(data)
                                ep = parsed.get("endpoint", parsed.get("uri", ""))
                                if ep:
                                    self.message_endpoint = ep if ep.startswith("http") else f"{self.base_url}{ep}"
                                    break
                            except json.JSONDecodeError:
                                pass
                
                if not self.message_endpoint:
                    self.message_endpoint = f"{self.base_url}/messages"
                
                self._connected = True
                # 启动后台任务持续读取 SSE
                self._sse_task = asyncio.create_task(self._read_sse_loop())
                
        except Exception as e:
            raise MCPClientError(f"连接 MCP Server 失败: {e}")
    
    async def _read_sse_loop(self):
        """后台读取 SSE 事件，处理 server 端推送"""
        try:
            async with self.http_client.stream(
                "GET",
                f"{self.base_url}/sse",
                headers={"Accept": "text/event-stream"}
            ) as response:
                async for line in response.aiter_lines():
                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                        try:
                            data = json.loads(data_str)
                            if "id" in data and data["id"] in self._pending_requests:
                                future = self._pending_requests.pop(data["id"])
                                if not future.done():
                                    future.set_result(data)
                        except json.JSONDecodeError:
                            pass
        except asyncio.CancelledError:
            pass
        except Exception:
            pass
    
    async def _send_request(self, method: str, params: dict = None) -> dict:
        """发送 JSON-RPC 请求并通过 SSE 接收响应"""
        if not self._connected:
            raise MCPClientError("未连接到 MCP Server，请先调用 connect()")
        
        request_id = str(uuid.uuid4())
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params or {}
        }
        
        # 创建 Future 等待响应
        future = asyncio.get_event_loop().create_future()
        self._pending_requests[request_id] = future
        
        try:
            # 通过 POST 发送请求到 message endpoint
            response = await self.http_client.post(
                self.message_endpoint,
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            response.raise_for_status()
            
            # 等待 SSE 返回结果（带超时）
            result = await asyncio.wait_for(future, timeout=self.timeout)
            
            if "error" in result:
                raise MCPClientError(f"MCP 错误: {result['error']}")
            
            return result.get("result", {})
            
        except asyncio.TimeoutError:
            self._pending_requests.pop(request_id, None)
            raise MCPClientError(f"请求 {method} 超时")
        except Exception as e:
            self._pending_requests.pop(request_id, None)
            raise MCPClientError(f"请求 {method} 失败: {e}")
    
    async def list_tools(self) -> List[Tool]:
        """获取 MCP Server 上的所有工具"""
        result = await self._send_request("tools/list")
        tools_data = result.get("tools", [])
        
        tools = []
        for t in tools_data:
            tools.append(Tool(
                name=t["name"],
                description=t.get("description", ""),
                input_schema=t.get("inputSchema", {})
            ))
        return tools
    
    async def call_tool(self, name: str, arguments: dict) -> dict:
        """调用指定工具"""
        result = await self._send_request(
            "tools/call",
            {"name": name, "arguments": arguments}
        )
        return result
    
    async def close(self):
        """关闭连接"""
        self._connected = False
        if self._sse_task:
            self._sse_task.cancel()
            try:
                await self._sse_task
            except asyncio.CancelledError:
                pass
        await self.http_client.aclose()
    
    async def __aenter__(self):
        await self.connect()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
