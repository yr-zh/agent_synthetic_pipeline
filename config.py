"""
全局配置
"""
import os

# 路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCHEMAS_DIR = os.path.join(BASE_DIR, "schemas")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# 默认输出文件
DEFAULT_OUTPUT_FILE = os.path.join(OUTPUT_DIR, "synthetic_data.jsonl")

# 生成配置
DEFAULT_SAMPLES_PER_TEMPLATE = 50  # 每个模板生成多少条
MAX_RETRIES = 3  # 渲染失败重试次数

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)
