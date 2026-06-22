"""
统一训练入口

用法:
  python scripts/train_module.py --module change_detection
  python scripts/train_module.py --module image_captioning --precision 8bit
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description="星瀚智算 统一训练脚本")
    parser.add_argument("--module", type=str, required=True,
                        help="模块名")
    parser.add_argument("--config", type=str, default=None,
                        help="模块配置文件路径（可选）")
    parser.add_argument("--precision", type=str, default="8bit",
                        choices=["fp16", "8bit", "4bit"],
                        help="训练精度（MLLM模块用8bit，独立模块用fp16）")
    args = parser.parse_args()

    # TODO: 队员A 实现 — 根据模块类型分发到对应训练脚本
    print(f"[Train] Module: {args.module}, Precision: {args.precision}")
    print(f"[Train] 详见 docs/training-guide.md")


if __name__ == "__main__":
    main()
