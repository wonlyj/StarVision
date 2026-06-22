"""
统一评测入口

用法:
  python scripts/evaluate.py --module change_detection --dataset LEVIR-MCI
  python scripts/evaluate.py --module all --dataset all
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description="星瀚智算 统一评测脚本")
    parser.add_argument("--module", type=str, required=True,
                        help="模块名 或 'all'")
    parser.add_argument("--dataset", type=str, default="all",
                        help="数据集名 或 'all'")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                        help="配置文件路径")
    args = parser.parse_args()

    # TODO: 队员A 实现
    # 1. 加载配置
    # 2. 加载模块
    # 3. 加载数据集
    # 4. 运行评测
    # 5. 输出报告

    print(f"[Evaluate] Module: {args.module}, Dataset: {args.dataset}")


if __name__ == "__main__":
    main()
