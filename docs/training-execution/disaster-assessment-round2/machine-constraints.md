# Machine constraints

Use one NVIDIA RTX 4090 with at least 24 GB VRAM. CUDA must be visible to PyTorch and the device must support BF16 before R0 starts. The base model and input data must be local; the runner uses `local_files_only` and does not permit downloads.

Preinstall a compatible Python environment with PyTorch, Transformers, PEFT, bitsandbytes, Pillow, NumPy, and PyYAML. The worker must be able to run the converter, event splitter, cached-token heads training, QLoRA, and offline evaluator without network installation.

Mount `DATA_ROOT`, `RSCC_JSONL`, `BASE_MODEL`, and `LICENSE_APPROVAL_FILE` read-only. `RUN_OUTPUT_DIR` must be writable, have sufficient room for token caches and checkpoints, and be outside the source checkout. Keep the source checkout clean: no Git command, source edit, package installation, or model-weight write is permitted on the training machine.
