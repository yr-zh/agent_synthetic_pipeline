#!/usr/bin/env python3
"""
Agent 工具调用数据合成 Pipeline - 真实 MCP 执行版
Usage:
    # 方式1：环境变量
    export MCP_SSE_URL="http://localhost:3000/sse"
    export OPENAI_API_KEY="sk-xxx"
    export OPENAI_BASE_URL="https://api.openai.com/v1"
    export MODEL_NAME="gpt-4o-mini"
    python run.py --samples 10

    # 方式2：命令行参数
    python run.py --samples 10 --mcp-url http://localhost:3000/sse --api-key sk-xxx
"""

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path

import yaml
from jinja2 import Template

from config import TEMPLATES_DIR, DEFAULT_OUTPUT_FILE
from pipeline.mcp_client import MCPClient
from pipeline.llm_client import LLMClient
from pipeline.agent_runner import AgentRunner
from pipeline.trajectory_recorder import TrajectoryRecorder


def load_scenarios() -> list:
    """加载场景模板"""
    scenarios_file = Path(TEMPLATES_DIR) / "scenarios.yaml"
    with open(scenarios_file, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if data else []


def sample_variables(sampler_config: dict) -> dict:
    """采样变量值"""
    variables = {}
    for key, value in sampler_config.items():
        if isinstance(value, list):
            variables[key] = random.choice(value)
        else:
            variables[key] = value
    return variables


def render_template(template_str: str, variables: dict) -> str:
    """渲染模板"""
    t = Template(template_str, trim_blocks=True, lstrip_blocks=True)
    result = t.render(**variables)
    result = " ".join(result.split())
    return result.strip()


def generate_user_query(scenario: dict) -> tuple[str, dict]:
    """根据场景生成用户 query 和变量"""
    variables = sample_variables(scenario.get("variable_sampler", {}))
    user_templates = scenario.get("user_templates", [""])
    user_template = random.choice(user_templates)
    user_query = render_template(user_template, variables)
    return user_query, variables


async def main():
    parser = argparse.ArgumentParser(description="Agent 真实轨迹合成 Pipeline")
    parser.add_argument("--samples", type=int, default=10, help="每个模板生成的样本数")
    parser.add_argument("--output-dir", type=str, default="output", help="输出目录")
    parser.add_argument("--mcp-url", type=str, default=os.getenv("MCP_SSE_URL", ""), help="MCP SSE URL")
    parser.add_argument("--api-key", type=str, default=os.getenv("OPENAI_API_KEY", ""), help="LLM API Key")
    parser.add_argument("--base-url", type=str, default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"), help="LLM Base URL")
    parser.add_argument("--model", type=str, default=os.getenv("MODEL_NAME", "gpt-4o-mini"), help="模型名称")
    parser.add_argument("--max-turns", type=int, default=10, help="Agent 最大交互轮次")
    parser.add_argument("--dry-run", action="store_true", help="仅生成 query，不连接 MCP")
    args = parser.parse_args()
    
    print("=" * 60)
    print("🚀 Agent 真实轨迹合成 Pipeline (MCP 版)")
    print("=" * 60)
    
    # 参数检查
    if not args.dry_run:
        if not args.mcp_url:
            print("❌ 错误: 请设置 --mcp-url 或环境变量 MCP_SSE_URL")
            sys.exit(1)
        if not args.api_key:
            print("❌ 错误: 请设置 --api-key 或环境变量 OPENAI_API_KEY")
            sys.exit(1)
    
    # 加载场景
    print("\n📦 加载场景模板...")
    scenarios = load_scenarios()
    print(f"   场景模板数: {len(scenarios)}")
    
    # Dry Run 模式：只生成 query，不执行
    if args.dry_run:
        print("\n🔍 Dry Run 模式（仅生成 query，不连接 MCP）:\n")
        for scenario in scenarios[:3]:
            for i in range(min(2, args.samples)):
                query, vars = generate_user_query(scenario)
                print(f"  [{scenario['id']}] {query}")
        print(f"\n... 共 {len(scenarios)} 个场景，每个 {args.samples} 条")
        return
    
    # 初始化组件
    print(f"\n🔌 连接 MCP Server: {args.mcp_url}")
    print(f"🧠 LLM 模型: {args.model}")
    
    mcp_client = MCPClient(args.mcp_url)
    llm_client = LLMClient(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
    )
    recorder = TrajectoryRecorder()
    runner = AgentRunner(
        llm_client=llm_client,
        mcp_client=mcp_client,
        recorder=recorder,
    )
    
    try:
        # 连接 MCP
        await mcp_client.connect()
        tools = await mcp_client.list_tools()
        print(f"   发现 {len(tools)} 个工具: {[t.name for t in tools]}")
        
        # 执行每个场景
        print(f"\n🔨 开始执行（每个场景 {args.samples} 条，最大 {args.max_turns} 轮）...\n")
        
        total = len(scenarios) * args.samples
        completed = 0
        
        for scenario in scenarios:
            sid = scenario["id"]
            print(f"  📋 场景 [{sid}] ({scenario.get('description', '')})")
            
            for i in range(args.samples):
                completed += 1
                query, variables = generate_user_query(scenario)
                
                try:
                    trajectory = await runner.run(
                        user_query=query,
                        scenario_id=sid,
                        category=scenario.get("category", "unknown"),
                        max_turns=args.max_turns,
                    )
                    
                    status = "✅" if trajectory.success else "⚠️"
                    turns = trajectory.total_turns
                    print(f"    {status} [{completed}/{total}] {query[:40]}... ({turns} 轮)")
                    
                except Exception as e:
                    print(f"    ❌ [{completed}/{total}] {query[:40]}... 错误: {e}")
                    continue
        
        # 保存结果
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存原始轨迹
        traj_path = output_dir / "trajectories.jsonl"
        recorder.save_all(str(traj_path))
        
        # 保存训练格式
        train_path = output_dir / "training_data.jsonl"
        recorder.save_training_data(str(train_path))
        
        # 打印统计
        stats = recorder.get_statistics()
        print(f"\n{'=' * 60}")
        print("📊 执行完成:")
        print(f"   总轨迹数: {stats['total_trajectories']}")
        print(f"   成功: {stats['success']} | 失败: {stats['failed']}")
        print(f"   平均轮次: {stats['avg_turns']}")
        print(f"   场景分布:")
        for cat, count in stats['categories'].items():
            print(f"     - {cat}: {count}")
        print(f"\n💾 输出文件:")
        print(f"   原始轨迹: {traj_path}")
        print(f"   训练数据: {train_path}")
        
        # 打印示例
        if recorder.trajectories:
            sample = recorder.trajectories[0]
            print(f"\n📝 示例轨迹:")
            print(f"   ID: {sample.trajectory_id}")
            print(f"   Query: {sample.user_query}")
            print(f"   轮次: {sample.total_turns}")
            for turn in sample.turns[:4]:
                role_icon = "🤖" if turn.role == "assistant" else "🔧"
                detail = turn.tool_calls[0]['function']['name'] if turn.tool_calls else (turn.observation and str(turn.observation)[:50])
                print(f"   {role_icon} {turn.role}: {detail}")
        
    finally:
        await mcp_client.close()
    
    print("\n✨ 完成!")


if __name__ == "__main__":
    asyncio.run(main())
