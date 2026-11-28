# MicroFormer TensorRT-LLM 接入与运行教程

本文介绍如何在 MicroFormer 中使用 TensorRT-LLM PyTorch backend，包括项目边界、环境准备、模型配置、直接示例、API 启动、profile 查看，以及为新模型编写 TRT-LLM 适配的样板。

> 本教程中的 TRT-LLM 自定义模型接口以 1.3.0 PyTorch backend 文档为参考。安装前请按 NVIDIA 官方兼容矩阵选择适配当前操作系统、GPU 驱动、CUDA Toolkit 和 PyTorch 的版本；示例中的路径均为需要替换的占位值。

## 1. MicroFormer 如何调用 TensorRT-LLM

项目按三层组织：

```text
调用方 → api/ → model.yml 选择的 backend → 推理运行时
                    ↑                         │
              models/<model>/        本教程：TensorRT-LLM PyTorch backend
```

- **API 层**处理 HTTP/OpenAI 风格请求、校验、错误响应和流式输出。
- **Backend 层**负责具体运行时生命周期、请求参数转换、流式增量映射和清理；本教程聚焦 TensorRT-LLM PyTorch backend。
- **模型包**按 Transformers 的习惯组织配置、模型计算/组装和模型专属输入处理。模型包不另写调度器、批处理器或 KV cache 管理器。

当前使用 TRT-LLM 的 PyTorch backend，不会在首次启动时构建序列化 TensorRT `.engine` 文件。调度、批处理和 KV cache 由 TRT-LLM 管理；本地模型实现只在 TRT-LLM 原生支持不足时提供必要的兼容实现。

仓库的关键位置：

```text
src/microformer/
├── api/                         # FastAPI、请求契约和序列化
├── backends/
│   └── tensorrt_llm.py           # 本教程说明的 TensorRT-LLM 后端
└── models/
    └── <model_package>/
        ├── model.yml
        ├── configuration_<model>.py
        ├── modular_<model>.py
        ├── modeling_<model>.py
        ├── processing_<model>.py
        ├── README.md
        └── example.py
```

单个模型包保持扁平。不要为模型增加 `engine/`、`runtime/`、`layers/`、`components/`、`trtllm/` 或 `weight_mapping.py` 子目录；确有模型专属计算或权重适配时，放进该模型的 `modeling_<model>.py`。

## 2. 准备运行环境

先根据 NVIDIA 官方安装指南准备 TensorRT-LLM、PyTorch、CUDA Toolkit 和兼容的 GPU 驱动。这里的命令使用占位路径，按目标环境修改；本节不指定唯一安装矩阵。

进入仓库根目录并启用环境：

```bash
cd /path/to/MicroFormer
conda activate trtllm-env  # 替换为已安装 TRT-LLM 的环境名

export CUDA_HOME=/path/to/cuda-toolkit
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$PWD/src"
```

确保启动 MicroFormer 的 shell 使用了目标环境中的 Python、CUDA Toolkit 和 TensorRT-LLM。

查看驱动和 Toolkit：

```bash
nvidia-smi
nvcc --version
python -c "import torch, tensorrt_llm; print('torch:', torch.__version__, 'torch CUDA:', torch.version.cuda); print('TRT-LLM:', tensorrt_llm.__version__); print('GPU available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU')"
```

`nvidia-smi` 显示驱动信息，`nvcc --version` 显示当前 shell 使用的 Toolkit；两者不是同一项版本信息。安装步骤与兼容要求请以 [NVIDIA TensorRT-LLM 安装指南](https://nvidia.github.io/TensorRT-LLM/1.3.0/installation/installation-guide.html) 为准。

安装 MicroFormer 及对应模型的 Python 依赖。TensorRT-LLM 应按官方兼容矩阵安装并固定版本；不要为了安装项目依赖而让 pip 意外升级运行时：

```bash
python -m pip install -e ./src/microformer
# 按目标模型 Processor 或权重量化格式的依赖补装项目定义的可选 extras。
```

## 3. 放置并检查本地 checkpoint

模型权重不随 MicroFormer 安装，也不提交到 Git。当前路径在各模型的 `model.yml` 中配置：

| 模型 ID | checkpoint 路径 | TRT-LLM 模式 |
| --- | --- | --- |
| `<model-id>` | `<local-checkpoint-path>` | `native` 或 `custom` |

checkpoint 目录至少要有 `config.json` 和模型权重。运行以下命令发现模型并检查路径：

```bash
microformer list
# 将 my-model 替换为上一步列出的模型 ID。
microformer validate --model my-model
```

`validate` 只检查 manifest 与本地 checkpoint 文件，不会加载模型权重或启动 GPU 推理。需要更换权重目录时，修改相应模型的 `model.yml` 中 `model.path`；相对路径以仓库根目录为基准。

准备 checkpoint 时，确认模型仓库 revision 与配置、Tokenizer、Processor 和权重文件来自同一版本。

## 4. `model.yml` 中哪些参数控制服务

`model.yml` 是通过 `microformer serve` 启动服务时的配置入口：

- `model.path`：本地 Hugging Face checkpoint。
- `model.trtllm_support`：`native` 表示当前 TRT-LLM 已有该模型的原生实现；`custom` 表示模型包提供了本地 TRT-LLM 适配实现。
- `backend.model_module`：创建 `LLM` 前由 Backend 导入的模型包入口，用于加载必要的本地定义或触发注册。
- `backend.environment`：构造 TRT-LLM runtime 前需要设置的环境变量。
- `backend.options`：传给 TRT-LLM `LLM(...)` 的运行参数，例如 `max_batch_size`、`max_input_len`、`max_seq_len`、`max_num_tokens` 和 `kv_cache_config`。
- `generation`：API 请求未覆盖时使用的默认采样参数。
- `processor_factory` / `processor_options`：模型专属输入处理器及其参数。

`max_input_len`、`max_seq_len`、`max_batch_size`、`max_num_tokens` 和 KV cache 上限应按模型上下文长度、输入模态和目标 GPU 显存选择。它们彼此有关联；修改时应一起核对，不要把一个模型的数值直接复制成通用默认值。

独立 `example.py` 是供 Python 调用方阅读的最小示例，使用脚本顶部的常量，不会自动读取全部 `model.yml` 参数。改服务配置改 YAML；改独立示例的本地路径和 smoke 参数则改对应 `example.py` 顶部常量。

## 5. 跑通单模型 Python 示例

把 `my_model` 替换成模型包目录名，并在脚本顶部配置 checkpoint 和 smoke 参数：

```bash
cd /path/to/MicroFormer
conda activate trtllm-env  # 替换为已安装 TRT-LLM 的环境名
export CUDA_HOME=/path/to/cuda-toolkit
export PYTHONPATH="$PWD/src"
python -m microformer.models.my_model.example
```

示例的 `IMAGE_PATH` 可设为 `None` 以运行文本推理，或设为一张本地图片路径以运行多模态推理：

```python
IMAGE_PATH = None  # 文本输入
# IMAGE_PATH = Path("/path/to/test-image.jpg")  # 取消注释以启用图片输入
```

脚本会在图片路径非空且文件存在时构造多模态请求；路径设为 `None` 时走纯文本。首次运行需要加载 checkpoint 并初始化运行时。图片分辨率、输入长度和并发数应按模型要求与 GPU 显存配置。

## 6. 启动 MicroFormer HTTP API

静态检查通过后，在仓库根目录启动一个模型服务：

```bash
microformer serve --model my-model --host 127.0.0.1 --port 8012
```

进程会在服务生命周期内加载并复用一份 `LLM`。权重加载时终端仍可能显示进度条；只有看到 `Application startup complete` 和 `Uvicorn running on ...` 才表示服务已开始接收请求。

发送一个文本请求：

```bash
curl http://127.0.0.1:8012/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"my-model","messages":[{"role":"user","content":"你好，请用一句话介绍你自己。"}]}'
```

一个服务进程启动时选择一个模型；请求中的 `model` 字段用于模型 ID 校验，不会在运行中的服务内热切换 checkpoint。图片请求使用 OpenAI 风格的多模态 `messages`，由模型包 Processor 转成对应 TRT-LLM 输入。

## 7. 新模型接入与 TRT-LLM 样板

本节按 [TensorRT-LLM 1.3.0 添加新模型指南](https://nvidia.github.io/TensorRT-LLM/1.3.0/models/adding-new-model.html) 整理为 MicroFormer 的包结构和接入方式。先在 [支持模型列表](https://nvidia.github.io/TensorRT-LLM/1.3.0/models/supported-models.html) 核对架构、模态和 checkpoint 格式，再选择以下路径：

- **TRT-LLM 已原生支持**：不在 MicroFormer 中重复实现 TRT 模型类或权重加载。模型包仍按 Transformers 风格维护配置、模块和输入处理；`LLM` 根据 checkpoint 架构选择 TRT-LLM 自带的 PyTorch backend 实现。项目代码不需要从 TRT-LLM 导入另一个完整模型类。
- **TRT-LLM 尚未支持或权重格式不兼容**：在模型包的 `modeling_<model>.py` 以内置的 out-of-tree 方式实现 TRT-LLM PyTorch backend 所需的模型类、注册和权重适配，不修改已安装的 TensorRT-LLM 源码，也不额外创建 `trtllm/` 子目录。

建议保持每个模型目录的结构：

```text
models/my_model/
├── configuration_my_model.py  # checkpoint 配置映射
├── modular_my_model.py        # 模块/算子定义与模型分解
├── modeling_my_model.py       # 模型组装、TRT-LLM provider/注册/权重适配
├── processing_my_model.py     # 模型专属输入预处理
├── model.yml                  # 路径、后端、运行参数、Processor
├── README.md
└── example.py                 # 外部调用示例
```

下面的 `MyModel` 都是占位名称；它们不是某个实际模型，也不能不经适配直接运行。代码展示官方 PyTorch backend 的继承和注册骨架。`...` 表示需要按目标模型的结构和 TRT-LLM 1.3.0 接口补全的计算细节。

### 7.1 配置类：`configuration_my_model.py`

如果 Transformers 已经有与 checkpoint 语义匹配的配置类，直接导入并复用；不要再定义一份字段相同的配置。如果没有，按 checkpoint 的真实字段定义 `PretrainedConfig` 子类：

```python
# 若 Transformers 已有兼容配置类，直接复用其定义，例如：
from transformers import ExistingConfig as MyModelConfig
```

没有兼容配置类时，再按 checkpoint 的真实字段定义 `PretrainedConfig` 子类：

```python
from transformers.configuration_utils import PretrainedConfig


class MyModelConfig(PretrainedConfig):
    model_type = "my_model"

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        vocab_size: int,
        **kwargs,
    ):
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.vocab_size = vocab_size
        super().__init__(**kwargs)
```

实际字段、默认值、嵌套配置和 token ID 必须与该模型的 `config.json` 及计算图相符。配置类负责描述模型结构，不负责实现 forward 计算。

### 7.2 模型定义、TRT 模块和注册：`modeling_my_model.py`

TensorRT-LLM 官方样板以 `Attention`、`DecoderLayer`、`DecoderModel` 和 `DecoderModelForCausalLM` 为 PyTorch backend 的模型接口。新模型的模块需要接收运行时传入的 `AttentionMetadata`，并按 runtime 的 packed token 布局执行计算。下面按官方示例保留完整类关系：

```python
from typing import Optional

import torch
from torch import nn
from tensorrt_llm._torch.attention.backends import AttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_utils import (
    DecoderModel,
    DecoderModelForCausalLM,
    register_auto_model,
)
from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer

from .configuration_my_model import MyModelConfig


class MyAttention(Attention):
    def __init__(
        self,
        model_config: ModelConfig[MyModelConfig],
        layer_idx: Optional[int] = None,
    ):
        # 按 TRT-LLM 1.3.0 Attention 接口初始化本模型所需的参数。
        super().__init__(...)


class MyDecoderLayer(DecoderLayer):
    def __init__(self, model_config: ModelConfig[MyModelConfig], layer_idx: int):
        super().__init__()
        config = model_config.pretrained_config
        self.input_layernorm = ...
        self.self_attn = MyAttention(model_config, layer_idx)
        self.post_attention_layernorm = ...
        self.mlp = ...

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs,
    ):
        # 实现该层的 norm、attention、residual 和 MLP。
        ...


class MyModel(DecoderModel):
    def __init__(self, model_config: ModelConfig[MyModelConfig]):
        super().__init__(model_config)
        config = model_config.pretrained_config
        self.embed_tokens = ...
        self.layers = nn.ModuleList(
            MyDecoderLayer(model_config, layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        )

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: Optional[torch.IntTensor] = None,
        position_ids: Optional[torch.IntTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
    ):
        # 实现 embedding、decoder 层和最终 norm，并遵循 runtime 的输入/输出约定。
        ...


@register_auto_model("MyModelForCausalLM")
class MyModelForCausalLM(DecoderModelForCausalLM[MyModel, MyModelConfig]):
    def __init__(self, model_config: ModelConfig[MyModelConfig]):
        super().__init__(
            MyModel(model_config),
            config=model_config,
            hidden_size=model_config.pretrained_config.hidden_size,
            vocab_size=model_config.pretrained_config.vocab_size,
        )
```

`@register_auto_model()` 中的架构名必须与 checkpoint 配置中的 `architectures` 对应。这里导入的是 TRT-LLM 的 attention、decoder 等运行时接口，用来组装你自己定义的 `MyModel`，不是从 TRT-LLM 导入现成的完整模型。官方样板使用的 `_torch` 模块与 TRT-LLM 版本绑定，升级运行时后应按该版本源码和文档复核接口。适用时可使用 TRT-LLM 的 `Linear`、`Embedding`、`RotaryEmbedding` 和 `RMSNorm`，以接入量化、并行或优化实现；否则先保持结构正确，再逐项替换。

纯 Transformers 模块可以继续放在 `modular_my_model.py`，并由模型组装入口复用。TRT-LLM 专用注册、运行时 wrapper 和权重适配统一留在 `modeling_my_model.py`，不创建模型专属 backend 子目录。若已有 Transformers 实现，应优先复用兼容配置和模块；只有 TRT runtime 接口、计算语义或权重布局确实不兼容时才新增代码。

### 7.3 权重加载：仅在默认加载不匹配时覆写

`DecoderModelForCausalLM` 提供默认 `load_weights`。如果 checkpoint tensor 名称、形状和目标模型参数能直接匹配，就保留默认行为。若必须转换 checkpoint 权重，则在 `MyModelForCausalLM` 中覆写：

```python
# 把这个方法加到上面的 MyModelForCausalLM 类中；只在确有权重差异时覆写。
def load_weights(self, weights: dict):
    # 只转换 checkpoint 与模型参数之间真实存在的命名/布局差异。
    # 例如将分离的 Q/K/V 权重按 TRT 模块要求拼接，再加载到 fused QKV 参数。
    ...
```

不要为“可能需要”而预先复制整套 loader。先比较 checkpoint 的 key/shape 和目标模块参数，再实现最小映射；涉及量化或 tensor parallel 的映射时，优先复用 TRT-LLM 模块提供的加载逻辑。

### 7.4 Out-of-tree 注册和启动

本项目采用 out-of-tree 注册：在 `modeling_my_model.py` 注册类，不修改 `site-packages/tensorrt_llm`。`model.yml` 通过 `backend.model_module` 指定这个模块；MicroFormer backend 会先导入它，再创建 `LLM`：

```yaml
# 以下仅展示 TRT-LLM 接入字段；补齐 model.yml 的其他必填清单字段。
model:
  path: /path/to/huggingface-checkpoint
  trtllm_support: custom

backend:
  name: tensorrt_llm
  model_module: microformer.models.my_model.modeling_my_model
  options:
    checkpoint_format: HF
```

同一注册机制也可以在独立 Python 示例中显式导入，然后创建 TRT-LLM runtime：

```python
from tensorrt_llm import LLM, SamplingParams

import microformer.models.my_model.modeling_my_model  # 注册 out-of-tree 模型


llm = LLM(model="/path/to/huggingface-checkpoint")
outputs = llm.generate(
    "Hello",
    sampling_params=SamplingParams(max_tokens=16, temperature=0.0),
)
print(outputs[0].outputs[0].text)
```

如果模型已被 TRT-LLM 原生支持，不要注册第二份同名实现。多模态自定义模型还需要为图像/视频等输入实现对应 processor 与 TRT-LLM 多模态 encoder/placeholder 接口；decoder-only 样板本身不包含这些模态路径，参阅 [TensorRT-LLM 多模态支持](https://nvidia.github.io/TensorRT-LLM/1.3.0/features/multi-modality.html)。

### 7.5 接入检查顺序

1. 检查 checkpoint 配置、权重 key/shape、Tokenizer、chat template 和 Processor。
2. 确认 TRT-LLM 1.3.0 对架构、模态与权重格式的原生支持情况。
3. 复用 Transformers 中语义兼容的配置类和模型组件；未支持时按真实计算图补齐配置和模块。
4. 原生支持不足时，在 `modeling_<model>.py` 实现 TRT 模型类、out-of-tree 注册及必要的权重映射，并在 `model.yml` 指向它。
5. 先运行 `example.py` 验证文本；多模态模型再验证图片/视频输入；最后检查 API 流式输出与服务资源释放。

## 8. 运行 Profile 并查看结果

`tests/<model_package>/` 下可提供 `transformer_profile.py` 和 `tensorrt_profile.py`。前者以 Transformers 实现作对照，后者通过 TRT-LLM runtime profiler 采集。脚本应先运行一次不计入 trace 的预热，再采集下一次生成；模型加载也应在采集开始前完成。因此 trace 不包含权重加载和首次调用初始化。输出分别写入 `profile/transformer/` 和 `profile/tensorrtllm/`。示例：

```bash
cd /path/to/MicroFormer
export CUDA_HOME=/path/to/cuda-toolkit
export PYTHONPATH="$PWD/src"
python tests/my_model/transformer_profile.py
python tests/my_model/tensorrt_profile.py
```

查看 profile：

```bash
cd /path/to/MicroFormer/tests/my_model
tensorboard --logdir="$PWD/profile" --host=0.0.0.0 --port=6006 --load_fast=false
```

在浏览器打开 `http://localhost:6006/#pytorch_profiler`，选择 `transformer` 或 `tensorrtllm` run。TensorBoard 要安装 `torch-tb-profiler` 插件，且需在启动 TensorBoard 的 Python 环境中安装；若没有 `PYTORCH_PROFILER` 页面，可执行 `python -m pip install torch-tb-profiler` 后重启服务。这个插件已弃用；如遇到插件兼容问题，可直接用 [Perfetto](https://ui.perfetto.dev/) 加载 `.pt.trace.json` 文件。Profile 目录及大体积 trace 已由 `.gitignore` 排除，不会提交到仓库。

## 9. 常见现象

| 现象 | 处理方式 |
| --- | --- |
| `validate` 报 checkpoint 不存在 | 确认 `model.yml` 的 `model.path` 相对于仓库根目录有效，且目录有 `config.json`。 |
| 提示需要本地模型实现 | 当前模型声明了 `custom_required` 或缺少注册 provider；按第 7 节完成 TRT-LLM 自定义模型实现后再启动。 |
| 服务看起来停在启动 | 查看权重加载进度和 GPU 显存；直到 Uvicorn 的运行日志出现前，API 尚未就绪。 |
| GPU OOM | 检查图片像素数、`max_input_len`、`max_seq_len`、`max_batch_size`、`max_num_tokens` 和 `kv_cache_config.max_tokens`，逐项缩小后再测。 |

## 参考

- [TensorRT-LLM 1.3.0 Python LLM API](https://nvidia.github.io/TensorRT-LLM/1.3.0/llm-api/index.html)
- [TensorRT-LLM 1.3.0 添加新模型](https://nvidia.github.io/TensorRT-LLM/1.3.0/models/adding-new-model.html)
- [TensorRT-LLM 1.3.0 支持模型列表](https://nvidia.github.io/TensorRT-LLM/1.3.0/models/supported-models.html)
