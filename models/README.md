# 基座模型获取说明

> Qwen2-VL-2B-Instruct  
> 2.1B 参数 | FP16 ~4.2GB | INT4 ~1.5GB (推理部署用)

---

## ⚠️ 模型权重不在 Git 仓库中

原因：4.2GB 超过 GitHub 文件大小限制，且 Git LFS 免费带宽有限。

## 获取方式

### 方式A：从 ModelScope 下载（推荐，国内满速）

```bash
pip install modelscope
python -c "
from modelscope import snapshot_download
model_dir = snapshot_download('qwen/Qwen2-VL-2B-Instruct', cache_dir='./models')
print(f'Done: {model_dir}')
"
```

### 方式B：从 HuggingFace 下载（需要网络代理）

```bash
pip install huggingface_hub
huggingface-cli download Qwen/Qwen2-VL-2B-Instruct --local-dir ./models/Qwen2-VL-2B-Instruct
```

### 方式C：团队互传（U盘/移动硬盘）

将以下文件夹整体复制到本项目的 `models/` 目录下：

```
models/Qwen2-VL-2B-Instruct/
├── model-00001-of-00002.safetensors   (3.8 GB)
├── model-00002-of-00002.safetensors   (410 MB)
├── model.safetensors.index.json        (56 KB)
├── config.json
├── generation_config.json
├── preprocessor_config.json
├── tokenizer.json                     (6.8 MB)
├── tokenizer_config.json
├── vocab.json                         (2.7 MB)
├── merges.txt                         (1.6 MB)
├── chat_template.json
├── configuration.json
├── LICENSE
└── README.md
```

---

## 放置位置

下载/复制完成后，模型文件夹应位于：

```
StarVision/models/Qwen2-VL-2B-Instruct/
```

`.gitignore` 已配置忽略 `*.safetensors`、`*.bin` 等权重文件，无需担心误提交。

## 训练时引用

```python
model = Qwen2VLForConditionalGeneration.from_pretrained(
    "models/Qwen2-VL-2B-Instruct",  # 本地相对路径
    ...
)
```
