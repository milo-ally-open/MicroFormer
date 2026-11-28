# TensorRT-LLM 环境配置（1.3.0）



## 1. 本机环境与 Toolkit 状态

| 项目 | 当前状态 |
| --- | --- |
| TensorRT-LLM 环境 |  `trtllm-1.3.0`，Python 3.12 |
| PyTorch / TorchVision | 2.14.0+cu132 / 0.29.2+cu132，安装在独立 TRT-LLM 环境 |



## 2. 检查 Toolkit 和驱动



```bash
export CUDA_HOME=/usr/local/cuda-13.4
export PATH="$CUDA_HOME/bin:$PATH"

nvcc --version # 13.4
nvidia-smi # CUDA13.4
```



## 3. 为 TensorRT-LLM 创建独立 Python 环境

不要覆盖现有 `inference` 环境：它使用 torch 2.14.1+cu126，而 TensorRT-LLM 1.3.0 要求 torch 不高于 2.14.0，并推荐 cu132。

```bash
conda create -n trtllm-1.3.0 python=3.12 -y
conda activate trtllm-1.3.0

export CUDA_HOME=/usr/local/cuda-13.4
export PATH="$CUDA_HOME/bin:$PATH"

python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.14.0 torchvision --index-url https://download.pytorch.org/whl/cu132
python -m pip install --only-binary=tensorrt_llm --extra-index-url https://pypi.nvidia.com tensorrt_llm==1.3.0
```

NVIDIA 的安装指南指定 CUDA Toolkit 13.4，并推荐 PyTorch 2.14.0 cu132。TensorRT-LLM 1.3.0 包元数据将 torch 版本限制在 2.14.0 及以下，因此不要把当前 2.14.1+cu126 环境直接拿来安装。

## 4. 安装后的快速检查

```bash
export CUDA_HOME=/usr/local/cuda-13.4
export PYTHONPATH="$PWD/src"
HWLOC_COMPONENTS=-gl python -c "import torch, tensorrt_llm; print('torch:', torch.__version__, 'CUDA:', torch.version.cuda); print('TRT-LLM:', tensorrt_llm.__version__); print('GPU available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```




## 参考

- [TensorRT-LLM 1.3.0 Linux 安装指南](https://nvidia.github.io/TensorRT-LLM/1.3.0/installation/installation-guide.html)
- [TensorRT-LLM 1.3.0 发布说明](https://nvidia.github.io/TensorRT-LLM/1.3.0/release-notes.html)
- [TensorRT-LLM 1.3.0 PyPI 包元数据](https://pypi.org/pypi/tensorrt_llm/1.3.0/json)

- [CUDA 13.4 Linux 安装指南](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-installation-guide-linux/index.html)

| 统计口径        | Transformers | TensorRT | 对比结果                  |
| --------------- | ------------ | -------- | ------------------------- |
| 前向计时        | 661 ms       | 457 ms   | TensorRT 约快 **1.45 倍** |
| 最新 trace 区间 | 455.5 ms     | 346.9 ms | TensorRT 约快 **1.31 倍** |
