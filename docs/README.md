# 文档导航

本文按读者任务整理仓库文档，并标明各文档的用途与事实来源。改动代码或配置后，应同步更新描述该行为的文档；不要只改索引而留下内容不一致的操作说明。

## 从哪里开始

| 需求 | 首选文档 | 内容 |
| --- | --- | --- |
| 了解项目并启动服务 | [根 README](../README.md) | 项目边界、已登记模型、安装、启动和文档入口 |
| 配置 TRT-LLM 并运行模型 | [TensorRT-LLM 接入与运行教程](../TUTORIAL_TRT.md) | 环境准备、模型 YAML、Python 示例、API 服务和 profile |
| 使用 SAM3 图像/视频接口 | [SAM3 模型包 README](../src/microformer/models/sam3/README.md) | AOT 构建、本地示例、SAM3 API 和 profile |
| 从 Hugging Face 接入一个新模型 | [新模型接入流程](../TUTORIAL.md) | 固定 revision、下载快照、模型包目录、依赖、配置、TensorRT-LLM Backend 及模型验收 |
| 直接运行 Python 推理 API | [Inference README](../src/microformer/README.md) | FastAPI、模型插件、安装和服务端用法 |
| 查看当前 CI/CD 和 Runner 边界 | [CI/CD 架构与操作说明](Operations/CI_CD_Runner_Architecture_Plan.md) | Python CPU 校验、GitHub Release 制品、手动 GPU 验收及未来共享 Runner 边界 |
| 运行当前模型示例与 profile | [TensorRT-LLM 接入与运行教程](../TUTORIAL_TRT.md) | 模型 smoke 脚本、Transformers/TRT-LLM profile 脚本和 TensorBoard 用法 |

## 设计与接口规格

`Specifications/` 保存架构决策、接口要求和实施记录，供需要理解约束由来或审查变更时使用。

| 子系统 | 设计文档 | 适用范围 |
| --- | --- | --- |
| Inference | [当前 TRT-LLM 接入与运行说明](../TUTORIAL_TRT.md)、[历史实现提案](Specifications/inference/proposal.md)、[历史技术设计](Specifications/inference/design.md)、[接口规格](Specifications/inference/spec.md)、[实施记录](Specifications/inference/tasks.md) | 当前项目由 API、模型专属推理后端和模型包组成；历史规格记录旧 Engine/Processors 路径与当时验收，不作为当前实现要求 |

这些规格包含历史方案和阶段性验收记录。它们解释决策与当时的验证结果，不自动代表当前实现；涉及端口、字段、能力和限制时，先核对当前代码与 YAML。历史测试结果应保留其模型 revision、硬件、配置和采集日期，不要当作当前性能承诺。

## 维护约定

- `README.md` 负责快速识别项目、前置条件和最短启动路径；详细流程放到对应专题文档。
- 操作说明要给出执行目录、命令、配置入口、必需环境变量及成功判据。模型权重、密钥和媒体素材不进入仓库。
- 设计规格记录边界和原因；当前行为以代码与配置为准，测试结果以实际运行证据为准。
- 相对链接优先指向仓库内文件。移动或重命名文档时，检查根 README、专题 README、索引和教程中的引用。
