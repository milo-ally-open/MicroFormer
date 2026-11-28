# MicroFormer

## 架构

```text
调用方 ──HTTP/SSE──> API ──> 模型配置的推理后端 ──> TRT-LLM 或 Torch-TensorRT runtime
```

模型包扁平地采用 Transformers 风格组织。模型配置、计算组件与组装、可选 modular 源文件、专属输入处理分别位于 `configuration_<model>.py`、`modeling_<model>.py`、可选的 `modular_<model>.py` 和 `processing_<model>.py`。不在单个模型下创建 layers、components、architecture、profiles、runtime 或 loader 等子目录。

## 本地启动

准备好目标后端依赖和本地模型 checkpoint。MicroFormer 不会下载模型；请确认 `model.yml` 中的 `model.path` 指向本地目录，且目录中存在 `config.json`。

```bash
python -m pip install -e "src/microformer[trtllm,qwen3-vl-2b]"
microformer list
HWLOC_COMPONENTS=-gl microformer validate --model qwen3-vl-2b
HWLOC_COMPONENTS=-gl microformer serve --model qwen3-vl-2b --host 127.0.0.1 --port 8012
```

Mage-VL 的模型适配和输入处理需要额外依赖；推理由 TRT-LLM 执行：

```bash
python -m pip install -e "src/microformer[trtllm,mage-vl-4b]"
HWLOC_COMPONENTS=-gl microformer validate --model mage-vl-4b
HWLOC_COMPONENTS=-gl microformer serve --model mage-vl-4b
```

发送文本请求：

```bash
curl http://127.0.0.1:8012/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-vl-2b","messages":[{"role":"user","content":"你好！"}]}'
```

TensorRT-LLM 的安装方式和版本必须与目标 GPU、CUDA、驱动及 Python 环境匹配；请按官方安装文档配置。

## 文档

- [TensorRT-LLM 接入与运行教程](TUTORIAL_TRT.md)
- [模型接入与验证流程](TUTORIAL.md)
- [本机 TensorRT-LLM 环境配置](TRTLLM_CONFIG.md)
- [Qwen3-VL-2B 模型包](src/microformer/models/qwen3_vl_2b/README.md)
- [Mage-VL-4B 模型包](src/microformer/models/mage_vl_4b/README.md)
- [服务与 API 说明](src/microformer/README.md)
- [SAM3 图像与视频模型包及 API](src/microformer/models/sam3/README.md)
- [文档索引](docs/README.md)
