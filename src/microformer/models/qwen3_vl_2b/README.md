# Qwen3-VL-2B 模型包

| 项目 | 当前值 |
| --- | --- |
| Hugging Face 仓库 | `Qwen/Qwen3-VL-2B-Instruct` |
| 固定 revision | `89644892e4d85e24eaac8bacfd4f463576704203` |
| API model ID | `qwen3-vl-2b` |
| TRT-LLM 策略 | 原生模型支持 |
| 本地权重 | `model.yml` 中的 `model.path` |

## 环境配置

在已准备好 CUDA 版 PyTorch 的 Python 环境中，从仓库根目录安装 Qwen3-VL 与 TRT-LLM 依赖：

```bash
python -m pip install -e "src/microformer[trtllm,qwen3-vl-2b]"
```

`trtllm` 固定 TensorRT-LLM 1.3.0；`qwen3-vl-2b` 固定 Transformers 5.5.4。启动命令前缀中的 `HWLOC_COMPONENTS=-gl` 仅作用于该次进程，避免 MPI 探测加载不需要的 hwloc 组件。

## 标准模型文件

- `configuration_qwen3_vl.py` 明确实现 Qwen3-VL 的视觉、文本和顶层配置类。
- `modular_qwen3_vl.py` 按 Transformers 5.5.4 的官方 modular 源拆解视觉 patch/attention/merger、文本 rotary/attention/decoder、视觉特征注入和模型组装；共同算子继续从 Transformers 组件继承或导入。
- `modeling_qwen3_vl.py` 从本地 modular 模块导出模型类，作为本包模型入口。
- `processing_qwen3_vl.py` 复用官方 Processor，并将 MicroFormer 文本/图片消息转成 TRT-LLM 输入。
- `model.yml` 声明 checkpoint、后端、生成默认值和 Processor 工厂。
- `example.py` 展示外部调用方用 TensorRT-LLM `LLM` 与 `SamplingParams` 流式生成。

TensorRT-LLM 仍按 manifest 的 native 模式执行其内置 PyTorch 实现；本地建模文件用于显式呈现并维护 Transformers 侧的模型结构，不会暗示 TRT-LLM 自动执行这些本地类。模型与 Processor 的 Transformers 依赖固定为 5.5.4，与 modular 源码保持一致。

从仓库根目录运行外部调用示例：

```bash
HWLOC_COMPONENTS=-gl python -m microformer.models.qwen3_vl_2b.example
```

启动 MicroFormer API：

```bash
HWLOC_COMPONENTS=-gl microformer validate --model qwen3-vl-2b
HWLOC_COMPONENTS=-gl microformer serve --model qwen3-vl-2b
```
