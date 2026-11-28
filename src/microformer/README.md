# MicroFormer 服务与 API

MicroFormer 提供统一 HTTP API、模型专属推理后端和模型包。当前生成模型使用 TensorRT-LLM PyTorch backend；SAM3 使用 Torch-TensorRT AOT。项目不维护自建 Engine、Scheduler、Worker 或 KV Cache。

## 请求路径

```text
HTTP 请求 → api/ 路由与输入处理 → backends/<backend>.py → 模型推理运行时
```

| 层 | 位置 | 职责 |
| --- | --- | --- |
| API | `api/` | FastAPI 生命周期、schema、路由、输入输出序列化 |
| Backend | `backends/` | 只放具体运行时适配器；当前包括 `tensorrt_llm.py` 和 `tensorrt.py` |
| 模型包 | `models/<model>/` | Transformers 风格的配置、计算结构、模型组装和专属输入处理 |

单个模型目录保持扁平，只按需包含 `model.yml`、`configuration_<model>.py`、`modular_<model>.py`、`modeling_<model>.py`、`processing_<model>.py`、`README.md` 和 `example.py`。不创建模型私有的层、组件、运行时或配置子目录。原生支持的模型配置、计算模块与 Processor 可以直接复用 Transformers 实现；推理后端由 `model.yml` 声明。模型包不会在运行时静默回退到其他推理后端。

## 服务管理

从仓库根目录执行：

```bash
microformer list
HWLOC_COMPONENTS=-gl microformer validate --model qwen3-vl-2b
HWLOC_COMPONENTS=-gl microformer serve --model qwen3-vl-2b --host 127.0.0.1 --port 8012
```

`validate` 检查 manifest 与本地 checkpoint，不初始化 GPU。服务启动时创建单个 Processor 和对应的运行时，各请求复用它们。checkpoint 路径与后端选项来自对应模型根目录的 `model.yml`。

## 模型接入

1. 先阅读本地 `config.json`、权重键名和 Transformers 官方实现，确认模型拓扑、嵌套配置与输入处理。
2. 在模型根目录维护标准模型文件。配置放入 `configuration_<model>.py`；计算组件和整体组装放入 `modeling_<model>.py`；采用 Modular Converter 时维护 `modular_<model>.py`；模型专属预处理放入 `processing_<model>.py`。
3. 在 `model.yml` 中声明目标推理后端、运行参数和模型专属 Processor；Transformers 代码只作为模型结构或输入处理的复用来源，不替代所选推理后端。
4. 用模型目录的 `example.py` 展示本地端到端推理；对外 HTTP 请求由 `api/` 路由定义，聊天模型使用 OpenAI 风格接口，其他任务可提供专用 API。

Qwen3-VL 和 Mage-VL 均通过 TensorRT-LLM PyTorch backend 推理。Mage-VL 的 TRT 模型适配层复用 checkpoint 中的 Transformers 视觉模型实现与 Processor，并使用 compressed-tensors AWQ 权重。SAM3 通过 Torch-TensorRT AOT 程序执行检测、分割和 tracker 张量计算。模型依赖分别通过模型 README 中列出的 extras 安装。具体步骤见仓库根目录的 [TensorRT-LLM 接入与运行教程](../../TUTORIAL_TRT.md) 和 [模型接入教程](../../TUTORIAL.md)。
