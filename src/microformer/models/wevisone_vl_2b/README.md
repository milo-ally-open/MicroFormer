# WeVisOne-VL 分析报告

## 1. 研究背景与现有问题

传统视觉模型和视觉语言模型（Vision-Language Model，VLM）各有优势，但在开放语义理解、目标定位和像素级预测之间，仍然存在一定的能力割裂。

不同类型的视觉模型通常针对特定任务进行优化，难以在统一的模型框架下同时实现自然语言理解、开放词汇定位、实例分割和精细抠图。

当前研究关注的核心问题是：

> 能不能让一个模型同时具备开放语义理解、目标定位、实例分割和精细抠图能力？

## 2. 相关工作

### 2.1 典型视觉模型与能力边界

| 模型类型 | 优势 | 局限 |
| --- | --- | --- |
| YOLO / DETR | 检测效率高，目标定位能力强，适合实时检测场景 | 传统闭集检测模型依赖预定义类别，开放语义表达和复杂自然语言指代能力有限 |
| Grounding DINO | 支持开放词汇检测，可以通过文本描述定位目标 | 主要输出 Bounding Box，不直接提供高质量的像素级 Mask 或 Alpha Matte |
| SAM / SAM2 | 具有较强的通用目标分割能力，可以生成高质量 Mask | 通常需要点、框或已有 Mask 等 Prompt，语义目标选择往往需要额外的定位模型 |
| Qwen3-VL | 具有较强的视觉语义理解、自然语言交互和复杂指令理解能力 | 主要通过离散 Token 表达预测结果，不擅长直接生成高精度、全分辨率的像素级结果 |

### 2.2 多模型串联方案

从实际应用来看，这些模型往往需要组合使用。

例如，完成一个自然语言驱动的目标抠图任务，传统方案可能需要：

1. 使用 VLM 理解用户的自然语言指令。
2. 使用 Grounding DINO 定位目标并生成 Bounding Box。
3. 使用 SAM2 根据 Bounding Box 生成目标 Mask。
4. 使用 Matting 模型进一步优化边缘，生成 Alpha Matte。

### 2.3 现有方案的局限

这种多模型串联的方案虽然能够完成复杂任务，但也存在一些问题：

- **模型之间存在能力割裂：** 语义理解、目标定位和像素预测由不同模型完成。
- **目标关联容易丢失：** 上游模型识别的目标需要准确传递给下游模型。
- **系统复杂度较高：** 需要维护多个模型、接口和推理流程。
- **误差容易累积：** 上游定位错误会直接影响下游分割和抠图结果。
- **语义泛化能力受限：** 传统视觉模型往往无法直接理解复杂的自然语言指代。

## 3. 方法

本章依次介绍数据引擎、网络模型设计、训练策略与推理策略。

### 3.1 数据引擎

除了模型架构，数据引擎也是 WeVisOne-VL 的重要组成部分。

论文构建了 WDE（WeVisOne-VL Data Engine），通过知识图谱、专家模型和 VLM 复核，构建大规模目标级和像素级训练数据。

数据规模超过 100M 张图像，约 3.6B 个 Bounding Box。

#### 3.1.1 语义知识图谱

首先，通过知识图谱组织类别和自然语言指代表达。

例如：

![语义知识图谱示例](./assets/image12.png)

通过类别、属性、动作和空间关系构建不同的查询表达。

这样可以让模型学习更加复杂的自然语言目标定位。

#### 3.1.2 目标定位与语义复核

不同专家模型负责生成候选目标区域。

主要包括：

- SAM3。
- 自研开放词汇检测器。
- SAM3 Agent。

随后使用 Qwen3-VL 对候选结果进行语义复核，判断候选区域是否真正符合用户的查询条件。

#### 3.1.3 Mask 标注

对于已经验证的实例，使用 SAM2 生成对应的实例级 Mask。

重要的是，原始 Bounding Box、语义查询和后续 Mask 之间保持实例对应关系。

因此，同一个目标能够同时提供：

![图像标注目标类型](./assets/image13.png)

#### 3.1.4 Matting 标注

对于 Alpha Matte，使用 BiRefNet 和 MatAnyone2 等模型生成候选 Alpha。

再结合专用 Matting Annotator（Mask2Alpha）进行大规模数据标注。

这样就能够将原有的实例分割数据扩展为连续 Alpha 监督数据。

#### 3.1.5 Hard Negative Construction

为了提高模型的拒答能力，数据引擎还会专门构建困难负样本。

例如：

图像中有红色汽车，但用户要求寻找蓝色汽车。

如果图像中不存在蓝色汽车，模型就应该输出：

```text
<ref>blue car</ref>
<box>None</box>
```

这些负样本经过整图复核，避免将检测器漏检误认为真正的无目标样本。

模型训练完成后，还会对错误样本进行反馈分析，持续补充困难正样本和困难负样本。

这使数据引擎形成：

![数据引擎迭代流程](./assets/image14.png)

### 3.2 网络模型设计

WeVisOne-VL 给出的答案是：以 VLM 为核心，通过结构化 Token 预测完成目标级感知，再利用一个轻量级 Pixel Decoder 将语义特征转换成像素级结果。

WeVisOne-VL（WeChat Vision All-in-One）由腾讯微信视觉团队提出，基于 Qwen3-VL 构建，提供 2B 和 4B 两种模型规模。

其核心思想是：

**利用 Qwen3-VL 解决 What & Where，利用 Pixel Decoder 解决 Which Pixels。**

整个模型将视觉感知划分为两个层次。

#### 3.2.1 Object-level Perception：目标级感知

目标级感知主要回答：

- 图像中有什么目标？
- 用户描述的是哪个目标？
- 目标位于什么位置？
- 图像中有多少个目标？
- 是否存在符合描述的目标？

这一部分主要由 Qwen3-VL 完成。

模型通过自然语言理解图像和用户指令，再以结构化 Token 的形式输出预测结果，包括：

- 目标类别或语义描述。
- Bounding Box。
- Point。
- 目标数量。
- OCR 文本及其位置。

#### 3.2.2 Pixel-level Perception：像素级感知

目标级定位得到的是一个矩形区域，但 Bounding Box 无法描述目标的精确边界。

例如：

- 人物头发与背景之间的边界。
- 动物毛发的细小结构。
- 透明玻璃或半透明物体。
- 不规则物体的边缘。
- 多个相邻目标之间的像素分界。

因此，WeVisOne-VL 引入 Pixel Decoder。

Pixel Decoder 根据 Qwen3-VL 提供的实例语义特征、目标 Bounding Box 和多层视觉特征，生成完整的像素级预测结果。

支持两种主要输出：

- Segmentation Mask：二值分割掩码。
- Alpha Matte：连续透明度预测结果。

最终，模型通过统一的架构实现从目标级定位到像素级预测的完整感知链路。

#### 3.2.3 整体架构拆解

WeVisOne-VL 的整体架构由两个主要部分组成：

1. Qwen3-VL：负责视觉语义理解和结构化目标定位。
2. Pixel Decoder：负责将目标语义表示转换成像素级预测结果。

整体数据流可以概括为：

![](./assets/image2.png)

#### 3.2.4 Qwen3-VL：视觉语义理解与目标定位

Qwen3-VL 是整个架构的主体，负责理解输入图像和用户指令。

其内部主要包含：

- Vision Encoder：提取图像视觉特征。
- Vision-Language Projector：完成视觉特征与语言特征空间之间的映射。
- LLM：根据图像特征和文本指令进行自回归生成。

输入图像经过 Vision Encoder 后，得到视觉特征。

LLM 结合视觉特征和用户指令，生成结构化的预测结果。

例如：

用户要求：

```text
Locate all the persons in this image.
```

模型输出：

```text
<ref>person</ref>
<box>
<120><150><820><900><OBJ>
</box>
```

其中：

- `<ref>`：表示目标的语义类别。
- `<box>`：表示目标的空间位置。
- `<120><150><820><900>`：表示 Bounding Box 的归一化坐标。
- `<OBJ>`：表示当前实例对应的像素级预测查询。

需要注意，Qwen3-VL 不只是生成普通文本，而是通过扩展 Token Vocabulary，将空间信息和实例信息纳入统一的自回归生成过程。

#### 3.2.5 结构化 Token：统一目标级与像素级输出

这是 WeVisOne-VL 非常重要的设计。

模型增加了专门的坐标 Token：

```text
<0>, <1>, <2>, ... <1000>
```

通过这些 Token 表示归一化坐标。

对于 Bounding Box：

```text
<x1><y1><x2><y2>
```

只需要四个坐标 Token。

对于 Point：

```text
<x><y>
```

只需要两个坐标 Token。

坐标范围为 0～1000，对应图像宽度和高度的千分比。

例如：

```text
<120><150><820><900>
```

可以理解为：

- 左上角：图像宽度的 12%、高度的 15%。
- 右下角：图像宽度的 82%、高度的 90%。

对于需要进行像素级预测的任务，在每个目标的 Bounding Box 后面额外生成一个特殊 Token：

```text
<OBJ>
```

完整结构：

```text
<ref>person</ref>
<box>
<120><150><820><900><OBJ>
</box>
```

`<OBJ>` 是连接 VLM 和 Pixel Decoder 的关键接口。

它对应的 Hidden State 将作为当前实例的语义表示，传递给 Pixel Decoder。

另外，当目标不存在时，模型可以输出 `None`，而不是强行预测一个目标。这使模型具备目标不存在时的拒答能力。

#### 3.2.6 Pixel Decoder：像素级预测模块

Pixel Decoder 是 WeVisOne-VL 最核心的结构创新之一。

它只有约 9.6M 参数，相比 Qwen3-VL 主干网络非常轻量。

与传统方案不同，WeVisOne-VL 不需要在推理阶段额外引入一个独立的大型 SAM 分割骨干网络，而是复用 Qwen3-VL 自身的多层 ViT 特征。

Pixel Decoder 主要包含三个部分：

1. Visual Feature Adapter。
2. Box-guided Query Decoder。
3. Instance-conditioned Dense Head。

##### 3.2.6.1 Visual Feature Adapter

**作用：提取并整合多层视觉特征，构建像素级视觉特征空间。**

Qwen3-VL 的 Vision Encoder 在不同 Transformer 层中包含不同层次的视觉信息。

较浅层特征通常保留更多空间结构和局部细节，较深层特征则包含更加丰富的语义信息。

Pixel Decoder 从 Vision Encoder 中提取四层合并前（Pre-merge）的视觉特征。

这些特征经过：

- 特征维度映射。
- 位置编码。
- 层级编码。
- Depthwise Convolution。
- Pointwise Convolution。
- FFN 特征精炼。

最终形成统一的视觉特征 Memory。

可以理解为：

![](./assets/image3.png)

##### 3.2.6.2 Box-guided Query Decoder

**作用：将实例语义信息和空间位置信息融合，构建目标实例查询。**

Pixel Decoder 并不是直接根据整张图像生成 Mask，而是针对每个目标实例单独构建 Query。

Query 由两部分组成：

1. `<OBJ>` Token 对应的 Hidden State。
2. 当前目标的 Bounding Box。

假设模型检测到了两个目标：

![实例与 Box、OBJ 的对应关系](./assets/image4.png)

那么 Pixel Decoder 就会得到两个实例查询。

首先，`<OBJ>` Hidden State 经过线性映射，得到 Content Query：

![语义特征生成 Content Query](./assets/image5.png)

然后，将 Bounding Box 经过 Fourier Position Encoding，得到 Position Query：

![Bounding Box 生成 Position Query](./assets/image6.png)

两者融合后形成完整的实例查询表示。

随后，经过 6 层 Deformable Query Decoder。

其主要包含：

- Self-Attention：不同实例之间进行信息交互。
- Deformable Cross-Attention：根据目标空间位置，从视觉特征 Memory 中提取相关信息。
- FFN：进一步优化实例查询表示。

最终得到具有语义信息和空间定位能力的实例 Query。

这一模块的核心价值在于：

**让 Pixel Decoder 不仅知道要分割什么，还知道目标大致位于什么位置。**

Bounding Box 提供空间先验，`<OBJ>` Hidden State 提供语义先验，两者共同约束后续的像素预测。

##### 3.2.6.3 Instance-conditioned Dense Head

**作用：根据实例 Query 和视觉特征生成完整的像素级 Mask。**

前面的 Query Decoder 已经得到每个实例的语义表示。

Dense Head 接下来需要解决：

如何将一个低维的实例 Query 转换成整张图像上的像素级预测？

首先，Visual Feature Adapter 输出的视觉特征经过多层融合，形成 Pixel Feature。

同时，原始 RGB 图像经过浅层 CNN，提取颜色、纹理和局部边缘信息。

两路特征融合：

![视觉特征与 RGB 特征融合](./assets/image7.png)

接下来，利用实例 Query 生成动态卷积核（Dynamic Kernel）。

![Instance Query 生成 Coarse Mask](./assets/image8.png)

由于每个实例都有独立的 Query，因此每个实例都可以生成对应的 Mask。

最后，模型通过 Coarse-to-Fine Refinement 逐步优化预测结果。

精修分为三个阶段：

| 阶段 | 输出分辨率 | 主要作用 |
| --- | --- | --- |
| S/4 | 256 × 256 | 恢复初步的目标轮廓 |
| S/2 | 512 × 512 | 优化局部结构和边缘 |
| S/1 | 1024 × 1024 | 恢复最终的高分辨率细节 |

精修过程中会进一步融合：

- 原始 RGB 图像。
- Pixel Feature。
- 上一阶段的预测结果。
- 当前实例的 Query。

最终通过 Sigmoid 得到连续的 Alpha 预测：

![Mask 的 Coarse-to-Fine 精修](./assets/image9.png)

对于 Segmentation 任务，可以将 Alpha 以 $0.5$ 为阈值转换成二值 Mask。

对于 Matting 任务，则直接保留 0～1 的连续 Alpha 值。

因此，分割和抠图能够共享同一套实例级像素预测架构。

### 3.3 训练策略

WeVisOne-VL 并不是直接将一个随机初始化的 Pixel Decoder 接入 Qwen3-VL，然后进行端到端训练。

作者采用了课程式训练策略（Curriculum Training），通过三个阶段逐步建立语义定位能力和像素预测能力。

整体训练分为：

1. SFT Stage 1：Task Alignment。
2. SFT Stage 2：High-resolution & Dense Perception。
3. SFT Stage 3：Token-Pixel Joint Training。
4. Mixed-task RL：GRPO。

其中，Stage 3 内部还包含 Pixel Decoder Warm-up 和 Matting Fine-tuning。

#### 3.3.1 SFT Stage 1：Task Alignment

第一阶段主要让 Qwen3-VL 学会新的视觉任务表达方式。

训练数据包含：

- Object Detection。
- Referring Localization。
- Counting。
- Pointing。
- OCR。
- Segmentation 等。

训练策略：

| 模块 | 训练状态 |
| --- | --- |
| Vision Encoder | Frozen |
| Vision-Language Projector | Frozen |
| LLM | Trainable |
| Pixel Decoder | 不参与训练 |

训练数据规模约为 90.2M，训练约 13K steps。

训练目标是 Next Token Prediction：

![SFT Stage 1 Task Alignment 训练流程](./assets/image11.png)

对于分割样本，这一阶段也会学习生成 `<OBJ>` Token，但不激活 Pixel Decoder，也不计算 Mask Loss。

主要目标是让模型建立目标实例和 `<OBJ>` Token 之间的对应关系。

#### 3.3.2 SFT Stage 2：High-resolution & Dense Perception

第二阶段主要提升模型在高分辨率和密集目标场景下的感知能力。

与第一阶段不同，此时开始解冻完整的 VLM。

| 模块 | 训练状态 |
| --- | --- |
| Vision Encoder | Trainable |
| Vision-Language Projector | Trainable |
| LLM | Trainable |
| Pixel Decoder | 不参与训练 |

训练数据约 40.5M，训练约 9K steps。

这一阶段主要进行两项优化：

**第一，提高图像分辨率。**

增加视觉 Token 数量，让模型能够保留更多小目标和局部结构信息。

**第二，提高密集目标预测能力。**

增加每条 Response 中允许预测的目标数量，使模型能够处理密集场景。

需要注意，第二阶段的 Segmentation 样本仍然主要使用 NTP Loss，不进行 Pixel Decoder 的像素级联合优化。

#### 3.3.3 SFT Stage 3：Token-Pixel Joint Training

这是整个训练方案最核心的阶段。

目标是让 `<OBJ>` Hidden State 真正成为连接 VLM 和 Pixel Decoder 的实例语义接口。

这一阶段包含三个步骤。

##### 3.3.3.1 Step 1：Pixel Decoder Warm-up

首先，将随机初始化的 Pixel Decoder 接入已经完成 Stage 2 训练的 Qwen3-VL。

使用大规模 Segmentation 数据进行监督训练。

训练规模：

- 分割样本：250M。
- 训练步数：100K。
- Mask Resolution：512 × 512。

训练 Loss：

$L_{\mathrm{seg}} = 20 \cdot L_{\mathrm{focal}} + L_{\mathrm{dice}}$

其中：

- Focal Loss：解决前景和背景像素数量不平衡的问题。
- Dice Loss：优化预测 Mask 和 Ground Truth Mask 的重叠程度。

Warm-up 的主要目的是让 Pixel Decoder 学会利用视觉特征、实例语义和 Bounding Box 生成合理的 Mask。

完成 Warm-up 后，保留 Pixel Decoder 权重和学习到的 `<OBJ>` Token Embedding，并重新加载 Stage 2 的 VLM 检查点。

这样可以避免 Warm-up 期间 VLM 其他参数的更新破坏原有的多任务能力。

##### 3.3.3.2 Step 2：Token-Pixel Joint Training

接下来，正式进行 VLM 和 Pixel Decoder 的联合训练。

作者采用 1:1 的 NTP 和 Pixel Training 调度。

两种训练任务分别承担不同职责：

**NTP Training：**

继续优化语言模型的结构化输出能力，保持目标语义和 Bounding Box 定位能力。

**Pixel Training：**

利用 `<OBJ>` Hidden State 和视觉特征计算 Mask Loss，使模型学习更适合像素预测的实例表示。

联合训练 Loss：

$L_{\mathrm{joint}} = L_{\mathrm{NTP}} + 10 \cdot L_{\mathrm{seg}}$

其中：

$L_{\mathrm{seg}} = 20 \cdot L_{\mathrm{focal}} + L_{\mathrm{dice}}$

因此：

$L_{\mathrm{joint}} = L_{\mathrm{NTP}} + 200 \cdot L_{\mathrm{focal}} + 10 \cdot L_{\mathrm{dice}}$

训练规模：

- SFT Stage 3 数据：41.8M。
- 联合训练步数：约 9K。
- Pixel Decoder Learning Rate：1e-5。
- Vision Encoder Learning Rate：5e-6。
- Projector Learning Rate：5e-6。
- LLM Learning Rate：5e-6。

其中，LLM 使用 LoRA 进行训练，同时对 Token Embedding 和 LM Head 进行全量训练。

最重要的是：

Mask Loss 可以通过计算图反向传播到 VLM。

因此，模型不再只是让 Pixel Decoder 适应现有的 VLM 特征，而是让 VLM 本身也逐渐学会产生更适合像素级预测的实例表示。

这才是真正的 Token-Pixel Joint Training。

##### 3.3.3.3 Step 3：Matting Fine-tuning

完成联合训练后，作者进一步针对精细抠图任务进行专门优化。

这一阶段冻结 VLM，只训练 Pixel Decoder。

训练规模：

- Matting 样本：约 130M。
- 训练步数：100K。
- 输出分辨率：1024 × 1024。

Loss 主要包含：

$$
\begin{aligned}
L_{\mathrm{mat}} ={} & 200 \cdot L_{\mathrm{L1}} \\
                     &+ 5 \cdot L_{\mathrm{gradient}} \\
                     &+ 50 \cdot L_{\mathrm{Laplacian}} \\
                     &+ L_{\mathrm{hard\ pixel}}
\end{aligned}
$$

其中：

- L1 Loss：优化预测 Alpha 与 Ground Truth Alpha 的像素差异。
- Gradient Loss：优化边缘梯度。
- Laplacian Loss：优化不同尺度的细节结构。
- Hard Pixel Loss：进一步关注困难前景和背景像素。

这一步主要提升：

- 头发边缘。
- 毛发细节。
- 透明物体。
- 半透明区域。
- 前景与背景的精细过渡。

#### 3.3.4 Mixed-task RL：GRPO

完成监督训练后，作者还引入了混合任务强化学习。

主要目的是进一步提高定位质量和目标不存在时的拒答能力。

训练方式：

1. 对同一个 Image-Prompt 组合采样多个 Response。
2. 使用规则化 Reward 评估每个 Response。
3. 计算组内相对优势。
4. 使用 GRPO 更新模型。

定位 Reward 主要基于 Bounding Box IoU。

对于同一语义类别的预测框和 Ground Truth，使用匈牙利匹配进行一对一匹配。

奖励函数：

$$
\mathrm{Reward} = \frac{2 \sum \mathrm{IoU}^3}{N_{\mathrm{gt}} + N_{\mathrm{pred}}}
$$

这种设计可以：

- 惩罚漏检。
- 惩罚重复预测。
- 鼓励更精确的 Bounding Box。
- 提高密集场景下的实例定位质量。

对于 Segmentation 和 Matting，RL 阶段主要使用 Box-based Reward，而不是直接计算 Mask 或 Alpha 的像素级奖励。

如果目标不存在，只有模型不输出目标时才能获得正确的负样本奖励。

RL 阶段主要更新 LLM，不更新 Pixel Decoder。

### 3.4 推理策略

![WeVisOne-VL 完整推理链路](./assets/image1.png)

WeVisOne-VL 的推理过程可以分成两个主要阶段：

1. What & Where：由 Qwen3-VL 完成语义理解和目标定位。
2. Which Pixels：由 Pixel Decoder 完成实例级像素预测。

#### 3.4.1 第一次 Forward：What & Where

输入：

```text
Image + Text Prompt
```

首先，图像进入 Qwen3-VL。

Vision Encoder 提取视觉特征，LLM 根据图像和用户指令进行自回归生成。

例如：

```text
Locate the person in this image.
```

模型输出：

```text
<ref>person</ref>
<box>
<120><150><820><900><OBJ>
</box>
```

第一次 Forward 主要完成以下工作：

- 理解用户的语义需求。
- 判断目标类别。
- 判断目标是否存在。
- 确定目标数量。
- 预测目标 Bounding Box。
- 为需要像素级预测的实例生成 `<OBJ>` Token。

这一阶段回答的是：

**What：需要找什么？**

**Where：目标在哪里？**

此时模型已经具备目标级感知结果，但还没有得到最终的像素级 Mask。

#### 3.4.2 重新组织输入：Teacher Forcing

第一次 Forward 完成后，模型已经获得完整的结构化 Response。

接下来，需要将第一次生成的完整 Response 重新组织到模型输入中。

新的输入为：

```text
Image + Text Prompt + First Generated Response
```

这里的关键是：

第一次 Forward 生成的是离散 Token，而 Pixel Decoder 需要的是这些 Token 对应的 Hidden State。

因此，需要将完整 Response 再次输入 Qwen3-VL。

#### 3.4.3 第二次 Forward：提取中间特征

第二次 Forward 使用 Teacher Forcing 模式。

此时不需要再次进行自回归生成，而是将已经生成的 Response 作为已知输入，让模型执行一次前向计算。

通过 Feature Hook 提取：

- Vision Encoder 的多层视觉特征。
- `<OBJ>` Token 对应的 LLM Hidden State。

同时，解析第一次生成的 Bounding Box。

因此，这一步会得到四类信息：

| 输入信息 | 来源 | 作用 |
| --- | --- | --- |
| Visual Features | Vision Encoder | 提供图像空间和语义信息 |
| OBJ Hidden State | LLM | 提供目标实例语义表示 |
| Bounding Box | 第一次 Forward | 提供目标空间位置 |
| RGB Image | 原始输入图像 | 提供纹理和边缘细节 |

#### 3.4.4 Pixel Decoder：Which Pixels?

四类信息进入 Pixel Decoder。

![Pixel Decoder 像素预测流程](./assets/image10.png)

这一阶段回答的是：

**Which Pixels：目标具体包含哪些像素？**

最终输出：

- Instance Bounding Box。
- Instance Segmentation Mask。
- Continuous Alpha Matte。

#### 3.4.5 完整推理过程总结

| 阶段 | 模块 | 输入 | 输出 |
| --- | --- | --- | --- |
| 第一次 Forward | Qwen3-VL | Image + Prompt | Structured Response |
| 结果解析 | Token Parser | Structured Response | Bounding Box + OBJ Position |
| 第二次 Forward | Qwen3-VL | Image + Prompt + Generated Response | Visual Features + OBJ Hidden State |
| 像素预测 | Pixel Decoder | 四类信息 | Mask / Alpha Matte |
| 结果输出 | Post-processing | Mask / Alpha | 最终实例级结果 |

需要注意，像素级任务的第二次 Forward 是特征提取过程，而不是重新生成答案。

官方推理实现中，`decode_masks()` 会将生成的 Response 重新输入模型，通过 Hook 获取特征和 `<OBJ>` Hidden State，再执行 Pixel Decoder。

因此，像素级任务通常需要两次 VLM 前向路径；普通检测、定位等不需要 Pixel Decoder 的任务则不必执行第二次特征提取。

#### 3.4.6 部署优化策略

##### 3.4.6.1 可以采用的优化策略

部署阶段：

- VLM 负责生成目标和实例信息。
- Pixel Decoder 负责像素级预测。
- 两个模块可以独立编译和部署。

##### 3.4.6.2 部署推理优化方向

可以重点研究：

- Vision Encoder 特征缓存，减少重复计算。
- 第二次 Forward 的视觉特征复用。
- Pixel Decoder TensorRT Engine 独立部署。
- 多实例 Query Batch 推理。
- OBJ Hidden State 与 Bounding Box 的高效数据传输。
- Mask 输出分辨率和实例数量的动态调度。

其中，**视觉特征缓存与复用**尤其值得关注，因为两次 Forward 都需要处理相同的图像输入。如果能够在不改变输出精度的前提下复用第一次 Forward 的视觉特征，就有机会减少第二次 Forward 的重复计算。

## 4. 实验数据

### 4.1 基准结果与指标

论文在目标检测、指代定位、计数、指点、OCR、指代分割和抠图等 30 多个基准上进行了评测。

部分 WeVisOne-VL-4B 结果如下：

| 任务 | Benchmark | 最强公开基线 | WeVisOne-VL-4B |
| --- | --- | ---: | ---: |
| Detection | LVIS F1 Mean | 50.7 | 55.3 |
| Dense Detection | Dense200 F1 Mean | 58.7 | 71.3 |
| Referring | RefCOCOg F1 Mean | 77.6 | 81.8 |
| Rejection | WeRef-Bench Rejection Rate | 73.0 | 96.4 |
| Counting | PixMo-Count Accuracy | 82.8 | 89.6 |
| OCR | TotalText F1 Mean | 43.3 | 52.0 |
| Referring Segmentation | ReasonSeg gIoU | 65.0 | 71.2 |
| Box Matting | P3M-500-NP MAD | 15.4 | 7.3 |
| Referring Matting | WeRefMat MAD | 22.4 | 9.8 |

注：不同任务采用不同指标，MAD 越低越好，其他指标根据表格定义判断。数据来自官方项目 README。

### 4.2 结果分析

从实验结果可以看到：

1. **开放语义定位能力增强：** 模型可以理解更加复杂的类别、属性和自然语言指代。
2. **密集目标检测能力提升：** 能够在拥挤场景中识别更多独立实例。
3. **拒答能力增强：** 对于不存在的目标，能够更可靠地输出 None。
4. **像素级预测能力增强：** 不仅能够定位目标，还能够生成精细的 Mask 和 Alpha Matte。
5. **模型统一性提升：** 检测、定位、分割和抠图可以通过统一的 VLM 接口完成。

## 5. 总结

### 5.1 架构优势

**第一：统一语义理解和像素级预测。**

通过 `<OBJ>` Token 将 VLM 和 Pixel Decoder 连接起来，使目标语义和像素级预测能够共享同一个实例表示。

**第二：Pixel Decoder 参数量较小。**

整个 Pixel Decoder 约 9.6M 参数，不需要额外加载一个大型 SAM 作为推理阶段的分割骨干。

**第三：复用 VLM 多层视觉特征。**

不需要重新构建完整的视觉编码器，直接利用 Qwen3-VL 中间层的特征，降低了额外模块的复杂度。

**第四：实例级 Query 设计。**

每个 `<OBJ>` Hidden State 和 Bounding Box 对应一个实例 Query，支持同一图像中的多目标独立预测。

**第五：支持从 Box 到 Alpha 的统一输出。**

通过共享像素解码结构，实现二值分割和连续透明度预测。

### 5.2 架构局限性

**第一：像素级任务存在额外推理开销。**

像素级任务通常需要两次 Qwen3-VL 前向路径：

- 第一次生成结构化 Response。
- 第二次通过 Teacher Forcing 提取中间特征。

这会增加额外的计算量和推理延迟。

**第二：Pixel Decoder 依赖上游定位结果。**

Pixel Decoder 使用 Bounding Box 作为空间先验。

如果上游模型预测的目标类别或 Bounding Box 错误，下游 Mask 也可能出现错误。

Pixel Decoder 主要负责精确像素预测，并不完全替代上游的语义定位能力。

**第三：整体模型仍然依赖较大的 VLM 主干。**

虽然 Pixel Decoder 只有约 9.6M 参数，但主体仍然是 2B / 4B 规模的 Qwen3-VL。

因此，不能简单地将整个模型理解成一个轻量级分割网络。

**第四：高分辨率像素预测存在计算和显存压力。**

当图像中存在大量目标时，每个实例都需要对应的 Query 和 Mask 预测。

目标数量和输出分辨率都会影响 Pixel Decoder 的计算开销。

**第五：复杂自然语言指令仍然存在挑战。**

论文指出，模型主要面向单轮视觉感知，直接输出结构化结果以保证推理效率，没有采用复杂的思维链推理。

面对模糊、歧义或需要多轮交互的真实用户指令，模型仍然有进一步提升的空间。

### 5.3 总体结论

WeVisOne-VL 的核心价值并不是简单地将 Qwen3-VL 与一个分割头组合起来，而是通过结构化 Token 建立了一个统一的语义定位与像素预测框架。

整个架构可以概括为：

- Qwen3-VL 负责理解用户指令，识别目标并生成结构化的空间信息。
- `<OBJ>` Token 将目标实例的语义表示传递给 Pixel Decoder。
- Bounding Box 提供空间先验。
- Visual Feature Adapter 提供多层视觉特征。
- Box-guided Query Decoder 构建实例级 Query。
- Instance-conditioned Dense Head 生成全图 Mask 和 Alpha Matte。

在训练阶段，通过三阶段课程式 SFT、Pixel Decoder Warm-up、Token-Pixel Joint Training、Matting Fine-tuning 和 Mixed-task RL，逐步建立语义理解、目标定位和精细像素预测能力。

在推理阶段，则通过两次 VLM 前向路径和独立 Pixel Decoder，实现从自然语言指令到实例级像素预测的完整流程。

**最终，WeVisOne-VL 实现了从 What、Where 到 Which Pixels 的统一视觉感知。**

它所体现的核心设计理念是：

> 让 VLM 负责理解目标，让专用像素解码器负责精细预测，通过实例级语义表示连接两者，在保持模型模块化的同时实现目标级与像素级感知的统一。

## 参考资料

[1] Liang et al., *WeVisOne-VL: Unified Visual Perception from Objects to Pixels*, arXiv:2610.31329 (2026).

https://arxiv.org/abs/2610.31329

[2] WeVisOne-VL Official Project Page.

https://tencent.github.io/WeVisOne-VL/

[3] WeVisOne-VL Official GitHub Repository.

https://github.com/Tencent/WeVisOne-VL

[4] Inference Engine.

https://github.com/Tencent/WeVisOne-VL/blob/main/wevisone_vl/engine.py

[5] Pixel Decoder Implementation.

https://github.com/Tencent/WeVisOne-VL/blob/main/wevisone_vl/mask_decoder.py

[6] Training Documentation.

https://github.com/Tencent/WeVisOne-VL/blob/main/training/README.md

[7] Training Model Implementation.

https://github.com/Tencent/WeVisOne-VL/blob/main/training/sft/model.py

## 部署补充：MicroFormer 本地推理

本节是仓库部署说明，保留上文技术报告内容不变。插件包沿用仓库扁平模型目录：`configuration_wevisone_vl.py` 保存 Pixel Decoder 配置，`modular_wevisone_vl.py` 定义官方 Pixel Decoder 与 AOT 导出包装，`modeling_wevisone_vl.py` 组合生成、特征提取和解码，`processing_wevisone_vl.py` 负责图像及提示词，`example.py` 是不经过 HTTP 的本地用法示例。

推理分为三段：

1. TensorRT-LLM 从本地 WeVisOne-VL-2B checkpoint 生成结构化回答；
2. 插件使用 Transformers 对提示词和生成回答做 teacher-forced 前向，读取 `<OBJ>` 隐藏状态和 Qwen3-VL 的四层 pre-merge 特征；
3. 通用 Torch-TensorRT backend 执行 Pixel Decoder AOT 程序。模型特有的特征抓取、坐标解析和 mask 后处理都留在 WeVisOne 插件中。

Qwen3-VL 通过官方 Processor 按原图比例和固定 200704 像素预算处理图片。当前严格 AOT 产物固定为 28×28 特征网格，因此插件在进入 Pixel Decoder 前会重采样 pre-merge 特征图以兼容这个输入形状；官方实现则把实际 `grid_hw` 直接传入解码器。该适配支持不同宽高比，但会改变特征图的空间采样密度，可能影响细粒度 mask 质量；若要与官方可变网格完全一致，需要后续为特征图高宽构建动态或分桶 AOT 产物。Pixel Decoder 的 RGB 分支按官方推理流程缩放到 1024×1024，输出 mask 再插值回原图尺寸。考虑到 8 GB 显存部署，单次解码最多支持 4 个对象。`runtime_options.feature_device` 默认为 `cpu`，并使用 BF16 与 4 个 CPU 线程提取特征，让显卡避免再常驻一份 2B Transformers 模型；TensorRT-LLM 和 Pixel Decoder 仍在 GPU 上运行。

模型权重固定下载自 `tencent/WeVisOne-VL-2B` 的 revision `fcf8c8ca7fa481b514005ef591c8b72bed39618a`，保存在 `checkpoints/wevisone-vl-2b`，必须包含 `config.json`、`model.safetensors`、Tokenizer/Processor 文件和官方 `mask_decoder.pt`。Pixel Decoder AOT 程序保存在 `artifacts/wevisone_vl_2b`。

在 WSL 的 `trtllm-1.3.0` 环境中，从仓库根目录构建 AOT 程序：

```bash
conda activate trtllm-1.3.0
export PYTHONPATH="$PWD/src"
export CUDA_HOME=/usr/local/cuda-13.4
export HWLOC_COMPONENTS=-gl
python scripts/build_wevisone_vl_2b.py \
  --model checkpoints/wevisone-vl-2b \
  --output artifacts/wevisone_vl_2b
```

脚本先显示 Torch-TensorRT 图分区，再以 `require_full_compilation=True` 编译；编译后会比较 AOT 与 PyTorch 参考输出，并写入包含严格编译标记的 `manifest.json`。启动前可运行本地清单检查，然后直接通过示例跑模型前向：

```bash
python -m microformer.launcher validate --model wevisone-vl-2b
python -m microformer.models.wevisone_vl_2b.example
```

示例默认读取仓库根目录的 `test.jpg`，执行 segmentation，并将可视化及结构化输出保存到 `outputs/wevisone_vl_2b`。编辑 `example.py` 顶部常量可更换图片、任务或查询。

启动服务：

```bash
python -m microformer.launcher serve --model wevisone-vl-2b --host 127.0.0.1 --port 8012
```

服务同时提供 `/v1/chat/completions` 和图片感知接口 `POST /v1/image/pcs`（`multipart/form-data`）：`image` 图片必填；`text` 为目标描述，必填；`task` 可选，默认 `segmentation`，也可设为 `detection`、`referring`、`matting`、`ocr` 等模型支持的任务；`mask_threshold` 可选，默认 `0.5`；`model` 可选，填写时必须为 `wevisone-vl-2b`。成功响应包含模型原始 `response`、`instances[].box_xyxy`（原图像素坐标）、`instances[].bbox_xyxy_normalized` 和可选的 `instances[].mask`（与 SAM 图片接口一致的 packbits 编码）。模型输出仍需业务侧复核后再保存。路由实现在共享的 `microformer.api.annotation` 中，模型插件不包含网络服务代码。

Torch-TensorRT 导出将对象维度的最小形状固定为 2（Torch 导出会将动态长度为 1 的维度专门化）。当只有一个目标时，WeVisOne 插件会复制该 query 输入并在返回时丢弃重复 mask；API 仍返回一个目标。

新环境可在仓库根目录准备依赖和固定 revision 的权重：

```bash
pip install -e "src/microformer[trtllm,wevisone-vl]"
hf download tencent/WeVisOne-VL-2B \
  --revision fcf8c8ca7fa481b514005ef591c8b72bed39618a \
  --local-dir checkpoints/wevisone-vl-2b \
  config.json model.safetensors mask_decoder.pt processor_config.json \
  tokenizer.json tokenizer_config.json generation_config.json chat_template.jinja
```
