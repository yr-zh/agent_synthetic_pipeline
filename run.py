#!/usr/bin/env python3
"""
Agent 工具调用数据合成 Pipeline - 入口脚本
Usage:
    python run.py --samples 50 --output output/synthetic_data.jsonl
"""

import argparse
import json
import random
import sys
import uuid
from pathlib import Path

import yaml
from jinja2 import Template

from config import SCHEMAS_DIR, TEMPLATES_DIR, DEFAULT_OUTPUT_FILE
from pipeline.mock import mock_tool_result
from pipeline.validator import DataValidator


def load_tools() -> dict:
    """加载工具定义，返回 {tool_name: tool_schema} 字典"""
    tools_file = Path(SCHEMAS_DIR) / "tools.json"
    with open(tools_file, "r", encoding="utf-8") as f:
        tools_list = json.load(f)
    return {tool["name"]: tool for tool in tools_list}


def load_scenarios() -> list:
    """加载场景模板"""
    scenarios_file = Path(TEMPLATES_DIR) / "scenarios.yaml"
    with open(scenarios_file, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if data else []


def sample_variables(sampler_config: dict) -> dict:
    """
    根据 sampler 配置采样变量值
    支持列表直接采样，或 lambda（这里简化为列表）
    """
    variables = {}
    for key, value in sampler_config.items():
        if isinstance(value, list):
            variables[key] = random.choice(value)
        elif isinstance(value, str):
            # 尝试作为 jinja2 模板渲染（用于变量间的依赖）
            variables[key] = value
        else:
            variables[key] = value
    return variables


def render_template(template_str: str, variables: dict) -> str:
    """使用 Jinja2 渲染模板，并清理空值相关的 artifacts"""
    t = Template(template_str, trim_blocks=True, lstrip_blocks=True)
    result = t.render(**variables)
    # 清理多余的空格
    result = " ".join(result.split())
    return result.strip()


def build_conversation(scenario: dict, variables: dict) -> list:
    """
    根据场景和变量构建完整对话
    返回 OpenAI 格式的消息列表
    """
    conversation = []
    
    # 1. 生成用户 query（从多个模板中随机选一个）
    user_templates = scenario.get("user_templates", [""])
    user_template = random.choice(user_templates)
    user_query = render_template(user_template, variables)
    
    conversation.append({
        "role": "user",
        "content": user_query
    })
    
    # 2. 获取调用链
    call_graph = scenario.get("call_graph", [])
    
    if not call_graph:
        # 拒答场景：没有工具调用，直接 assistant 回复
        summary = render_template(scenario.get("assistant_summary", ""), variables)
        conversation.append({
            "role": "assistant",
            "content": summary
        })
        return conversation
    
    # 3. 逐轮执行工具调用
    for step in call_graph:
        tool_name = step["tool"]
        
        # 渲染参数（跳过空值）
        raw_params = step.get("params", {})
        params = {}
        for k, v in raw_params.items():
            rendered = render_template(v, variables)
            if rendered.strip():  # 只保留非空参数
                params[k] = rendered
        
        # 生成 call_id
        call_id = f"call_{uuid.uuid4().hex[:8]}"
        
        # Assistant 发起工具调用
        conversation.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": json.dumps(params, ensure_ascii=False)
                }
            }]
        })
        
        # Mock 工具返回
        mock_result = mock_tool_result(tool_name, params)
        conversation.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(mock_result, ensure_ascii=False)
        })
    
    # 4. Assistant 最终总结
    summary = render_template(scenario.get("assistant_summary", "已完成操作。"), variables)
    conversation.append({
        "role": "assistant",
        "content": summary
    })
    
    return conversation


def generate_sample(scenario: dict) -> dict:
    """根据单个场景模板生成一条数据"""
    # 采样变量
    variables = sample_variables(scenario.get("variable_sampler", {}))
    
    # 构建对话
    conversation = build_conversation(scenario, variables)
    
    return {
        "id": f"syn_{uuid.uuid4().hex[:12]}",
        "scenario_id": scenario["id"],
        "category": scenario.get("category", "unknown"),
        "description": scenario.get("description", ""),
        "tools": scenario.get("tools", []),
        "variables": variables,
        "conversation": conversation
    }


def generate_dataset(scenarios: list, samples_per_template: int) -> list:
    """批量生成数据集"""
    dataset = []
    
    for scenario in scenarios:
        scenario_id = scenario.get("id", "unknown")
        print(f"  生成场景 [{scenario_id}] x {samples_per_template} 条...")
        
        for i in range(samples_per_template):
            try:
                sample = generate_sample(scenario)
                dataset.append(sample)
            except Exception as e:
                print(f"    ⚠️  第 {i+1} 条生成失败: {e}")
                continue
    
    return dataset


def save_dataset(dataset: list, output_path: str):
    """保存为 JSONL 格式"""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    print(f"\n✅ 数据集已保存: {output_file}")
    print(f"   共 {len(dataset)} 条样本")


def print_statistics(dataset: list):
    """打印数据集统计信息"""
    from collections import Counter
    
    categories = Counter([d["category"] for d in dataset])
    tools_usage = Counter()
    for d in dataset:
        for t in d.get("tools", []):
            tools_usage[t] += 1
    
    print("\n📊 数据统计:")
    print(f"   总样本数: {len(dataset)}")
    print(f"   场景分类:")
    for cat, count in categories.most_common():
        print(f"     - {cat}: {count}")
    print(f"   工具使用:")
    for tool, count in tools_usage.most_common():
        print(f"     - {tool}: {count}")


def main():
    parser = argparse.ArgumentParser(description="Agent 工具调用数据合成 Pipeline")
    parser.add_argument("--samples", type=int, default=50, help="每个模板生成的样本数")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_FILE, help="输出文件路径")
    parser.add_argument("--validate", action="store_true", default=True, help="是否进行数据校验")
    args = parser.parse_args()
    
    print("=" * 50)
    print("🚀 Agent 工具调用数据合成 Pipeline (MVP)")
    print("=" * 50)
    
    # 1. 加载配置
    print("\n📦 加载工具定义和场景模板...")
    tools = load_tools()
    scenarios = load_scenarios()
    print(f"   工具数: {len(tools)}")
    print(f"   场景模板数: {len(scenarios)}")
    
    # 2. 生成数据
    print(f"\n🔨 开始生成数据 (每个模板 {args.samples} 条)...")
    dataset = generate_dataset(scenarios, args.samples)
    
    # 3. 数据校验
    if args.validate:
        print("\n🔍 进行数据校验...")
        validator = DataValidator(set(tools.keys()))
        stats = validator.batch_validate(dataset)
        
        print(f"   校验通过: {stats['passed']} / {stats['total']}")
        if stats['failed'] > 0:
            print(f"   校验失败: {stats['failed']}")
            print(f"   错误分布:")
            for err, count in stats['errors'].items():
                print(f"     - {err}: {count}")
        
        # 过滤掉失败样本
        dataset = [d for d in dataset if validator.validate(d)[0]]
    
    # 4. 保存和统计
    save_dataset(dataset, args.output)
    print_statistics(dataset)
    
    # 5. 打印示例
    if dataset:
        print("\n📝 样本示例:")
        sample = dataset[0]
        print(f"   ID: {sample['id']}")
        print(f"   场景: {sample['scenario_id']}")
        print(f"   分类: {sample['category']}")
        print(f"   对话轮数: {len(sample['conversation'])}")
        print(f"   用户首句: {sample['conversation'][0]['content'][:60]}...")
    
    print("\n✨ 完成!")


if __name__ == "__main__":
    main()
