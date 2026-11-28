# SAM3 模型包

SAM3 使用本地的 `facebook/sam3` 权重。服务通过预先构建的 Torch-TensorRT AOT 程序执行模型张量计算；Transformers 负责兼容权重的图像、文本预处理和结果后处理，也可用于运行原生 Transformers 推理路径。

## 环境配置

在现有 PyTorch 环境中安装匹配的可选依赖：

```bash
python -m pip install -e 'src/microformer[sam3-tensorrt]'
```

该依赖组面向 PyTorch 2.14.x 和对应的 Torch-TensorRT 2.14.x，不会替换或重新安装 PyTorch、CUDA 或显卡驱动。构建前可核对版本：

```bash
python -c 'import torch, torch_tensorrt, tensorrt; print(torch.__version__, torch_tensorrt.__version__, tensorrt.__version__)'
```

## 构建 AOT 程序并启动 API

构建脚本只读取本地权重，并将序列化程序写入 `artifacts/sam3/`：

```bash
HWLOC_COMPONENTS=-gl python scripts/build_sam3.py --model checkpoints/sam3 --output artifacts/sam3
```

构建过程会先输出 Torch-TensorRT 的试运行分区结果，再执行严格的完整 TensorRT 编译。不支持的算子会让构建失败，不会回退到 PyTorch eager 执行。服务启动时只加载已保存的程序，不会编译：

```bash
HWLOC_COMPONENTS=-gl microformer validate --model sam3
HWLOC_COMPONENTS=-gl microformer serve --model sam3
```

## 本地推理示例

`example.py` 是本地端到端推理示例，不调用 HTTP API，也不接收命令行参数。在文件顶部修改 `EXAMPLE_TO_RUN`，可以选择图片文本提示分割、图片点提示分割、图片框提示分割、视频文本检测与跟踪、视频点提示跟踪；设为 `"all"` 会在同一进程中依次运行五种用例。每个示例都展示输入和提示词、处理器预处理、Torch-TensorRT AOT 前向、结果后处理；Transformers 仅负责处理器和视频解码，不执行模型推理。

示例完成后会保存原图与结果并排的 PNG，包含彩色掩码、检测框、分数和类别名，默认写入 `outputs/sam3/`。文本提示任务用提示词作为类别名；点/框提示不包含语义类别，示例中的显示名称由使用者填写。

```bash
PYTHONPATH="$PWD/src" python -m microformer.models.sam3.example
```

## 性能分析

性能分析脚本会先加载模型、预处理输入并执行一次预热，然后采集一次图像前向计算。分析记录写入 `tests/sam3/profile/`，该目录已加入 `.gitignore`。

```bash
PYTHONPATH="$PWD/src" python tests/sam3/transformer_profile.py
PYTHONPATH="$PWD/src" python tests/sam3/tensorrt_profile.py
tensorboard --logdir=tests/sam3/profile
```

## 对外 API 接口

- `POST /v1/image/pcs`：使用文本提示进行开放词汇检测和实例分割；也可附加框提示。
- `POST /v1/image/pcs/batch`：批量处理 1 到 8 张图片，每张图片对应一个文本提示。AOT 程序的输入固定为单张图片，因此 API 会逐张处理。
- `POST /v1/image/pvs`：使用点或框提示进行图片分割。每个框作为独立目标提示；负框会转换成框中心处的负点。
- `POST /v1/video/pcs`：在视频抽取的首帧上按文本检测目标，再通过 SAM3 时序记忆传播目标。
- `/v1/video/pvs/sessions`：创建视频会话、添加点或框提示、传播目标掩码并删除会话。

所有可调请求参数都能在 FastAPI 的 `/docs` 中查看。阈值可在单次请求中覆盖；省略时使用 `model.yml` 中的默认值。成功响应会在 `parameters` 对象中回显本次实际生效的参数。

| 接口 | 可调参数 | 作用 |
| --- | --- | --- |
| `POST /v1/image/pcs` | `text`、`boxes`、`box_labels`、`score_threshold`、`mask_threshold`、`semantic_threshold` | 文本/框提示；分别控制检测置信度、实例掩码二值化、语义掩码二值化 |
| `POST /v1/image/pcs/batch` | `texts`、`boxes`、`box_labels`、`score_threshold`、`mask_threshold`、`semantic_threshold` | 每张图一个文本提示；可为每张图单独附加框提示，阈值在整个批次共享 |
| `POST /v1/image/pvs` | `points`、`point_labels`、`boxes`、`box_labels`、`score_threshold`、`mask_threshold` | 点/框交互分割；控制 tracker 目标分数与掩码阈值 |
| `POST /v1/video/pcs` | `text`、`max_frames`、`score_threshold`、`mask_threshold`、`tracker_mask_threshold` | 首帧文本检测后跨帧跟踪；控制均匀抽帧数量、检测/跟踪分数、首帧检测掩码和后续跟踪掩码 |
| `POST /v1/video/pvs/sessions` | `max_frames`、`score_threshold`、`mask_threshold` | 创建交互跟踪会话，并设定会话默认值 |
| `POST /v1/video/pvs/sessions/{id}/prompts` | `frame_index`、`points`、`point_labels`、`boxes`、`box_labels` | 指定抽样帧上的正/负点或框提示 |
| `POST /v1/video/pvs/sessions/{id}/propagate` | `start_frame`、`end_frame`、`score_threshold`、`mask_threshold` | 指定传播区间；阈值可覆盖会话默认值 |

阈值范围均为 `[0, 1]`。`max_frames` 表示整个视频均匀抽取的帧数，并受 `runtime.max_video_frames` 上限约束。`mask_threshold` 在点/框分割和交互跟踪接口中指 tracker 掩码阈值；文本检测接口中的 `mask_threshold` 指 detector 掩码阈值，视频文本接口另以 `tracker_mask_threshold` 控制后续帧的 tracker 掩码阈值。

例如，调用方可在一次图片请求中覆盖默认值：

```bash
curl -X POST http://127.0.0.1:8012/v1/image/pcs \
  -F 'image=@image.jpg' \
  -F 'text=person' \
  -F 'score_threshold=0.3' \
  -F 'mask_threshold=0.45' \
  -F 'semantic_threshold=0.5'
```

`image_size`、`dtype` 和 AOT 程序形状属于编译产物约束，不能按请求临时更改；这类部署级参数需要修改 `model.yml` 并重新构建 AOT 程序。推理请求暴露的是不触发重编译的提示、阈值和抽帧控制。

图像 PCS 响应包含实例掩码。如果加载的检测器 AOT 程序包含语义投影输出，响应还会包含 `semantic_masks`。旧版三输出程序不包含该输出，会返回 `semantic_masks: null` 并将 `semantic_segmentation_available` 设为 `false`；需要重建检测器程序才能启用语义掩码。掩码采用 `base64-packbits-little` 编码，并携带原图尺寸 `shape`；框使用原图坐标系下的 `xyxy` 格式。

视频 `max_frames` 会在整个视频范围内均匀抽帧，且不超过配置上限。较长视频可提高该值，以缩短跟踪帧之间的时间间隔。视频会话中的 `frame_index` 对应抽帧列表的索引；响应也会给出它在原视频中的帧索引。

AOT 跟踪程序包含上游模型的视觉编码器、提示编码器、掩码解码器、记忆注意力和记忆编码器。API 层用 Python 管理帧选择和每个目标的记忆状态，所有学习到的张量计算都在 TensorRT 中执行。当前导出的状态为每个目标保留一帧空间记忆，以较小的运行时状态换取较少的长时跟踪上下文。

批量 PCS 请求需要重复提交 `images` multipart 字段，并按相同顺序提交 JSON 格式的 `texts` 数组。例如：

```bash
curl -F 'images=@a.jpg' -F 'images=@b.jpg' -F 'texts=["person","car"]' http://127.0.0.1:8012/v1/image/pcs/batch
```
