# Mage-VL-4B 模型包

| 项目 | 当前值 |
| --- | --- |
| Hugging Face 仓库 | `sahilchachra/Mage-VL-AWQ` |
| 固定 revision | `701f798e3b8410aaa1568715f6a08af09174ea1f` |
| API model ID | `mage-vl-4b` |
| 推理后端 | TensorRT-LLM 1.3.0 PyTorch backend |
| 权重量化 | AWQ W4A16 (`compressed-tensors`) |
| 本地权重 | `model.yml` 中的 `model.path` |

## 模型包边界

- `configuration_mage_vl.py` 显式定义 checkpoint 的 Mage 视觉配置、Qwen3 文本子配置及多模态 token 配置。
- `modular_mage_vl.py` 从固定 checkpoint 源码整理视觉 embedding、RoPE、attention、encoder、patch merger、StreamMind gate 和完整 Transformers 模型组装；Mamba 作为可选组件延迟加载。
- `modeling_mage_vl.py` 集中放置 TRT-LLM 模型注册、Qwen3 文本运行时组装、Mage 视觉模块接入及压缩 INT4 权重映射；视觉类和 patch-position 逻辑来自本地 modular 文件，不再动态从 checkpoint 导入模型代码。
- `processing_mage_vl.py` 复用 TRT-LLM Qwen3-VL 的多模态请求处理，并注册本地 `MageVLConfig`；外部 Processor 继续复用 checkpoint 的聊天模板与图像预处理。
- `model.yml` 是本地 checkpoint、TRT provider、KV/cache 限制和受限主存下的权重加载并发配置入口。
- `example.py` 展示如何直接用 `tensorrt_llm.LLM` 调用模型；默认文本输入，取消注释图片路径即可测试图片问答。

模型不生成 TensorRT engine 文件；这里运行的是 TensorRT-LLM PyTorch backend。checkpoint 原始 `config.json` 和 safetensors 不需要转换。TensorRT-LLM 1.3 不能直接解析此仓库的 `compressed-tensors` 量化元数据，因此 checkpoint 目录需带标准 `hf_quant_config.json`，声明等价的 AWQ W4A16 与 group size 128。Transformers 依赖固定为 5.5.4。

## 环境配置与运行

推荐使用 Python 3.12，并在 CUDA 版 PyTorch 与 TensorRT-LLM 环境中，从仓库根目录安装 Mage-VL 依赖：

```bash
python -m pip install -e "src/microformer[trtllm,mage-vl-4b]"
```

该 extra 固定 Transformers 5.5.4、Accelerate 1.16.0 和 `compressed-tensors` 0.20.1；TensorRT-LLM 固定为 1.3.0。若 CUDA Toolkit 未处于系统默认路径，再按当前环境设置 `CUDA_HOME`。

安装完成后，从仓库根目录运行：

```bash
HWLOC_COMPONENTS=-gl python -m microformer.launcher validate --model mage-vl-4b
HWLOC_COMPONENTS=-gl python -m microformer.models.mage_vl_4b.example
```

`example.py` 顶部可调整本地 checkpoint、生成长度、输入长度、KV cache 和图片路径。WSL 主存限制较小时，脚本会把 TRT-LLM 权重加载 worker 限为 1，以避免并发解包量化权重时耗尽主存。
