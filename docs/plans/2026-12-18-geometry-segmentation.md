# 几何图形语义分割小实验实施计划

**目标**　让能运行第二章分类示例的读者，用 CPU 完成一次从生成掩码、像素级训练到检查预测结果的实验，手算并验证 IoU 和 Dice。

**实现思路**　用同一组几何坐标绘制图像和二值掩码。用三种空间分辨率的轻量编码器—解码器恢复原图大小，为每个像素输出一个前景分数。训练、评估和结果解读集中在 notebook，数据生成与指标计算单独保留为可复用模块。

**技术栈**　Python、NumPy、PyTorch、Matplotlib、Jupyter 和标准库 `unittest`。

以下文件路径用于自有仓库，提交到 Datawhale 时的章节位置和导航改动另定。首次 CPU 实测结果、复现步骤与真实数据的进阶选项见[入门文档](../../geometry_segmentation/README.md)。

## 论文与代码参考

| 论文 | 落到小实验里的做法 | 可查阅的代码 |
| --- | --- | --- |
| Ronneberger 等，U-Net，MICCAI 2015 | 解码的每一级将上采样特征与同尺度的编码特征沿通道拼接。在 notebook 中打印拼接前后的形状，解释浅层特征如何把局部空间信息传给解码器。 | [论文](https://doi.org/10.1007/978-3-319-24574-4_28) · [作者的 Caffe / MATLAB 发布页](https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/) · [PyTorch 解码器参考 v0.3.3](https://github.com/qubvel-org/segmentation_models.pytorch/blob/v0.3.3/segmentation_models_pytorch/decoders/unet/decoder.py#L35-L41) · [MIT 许可证](https://github.com/qubvel-org/segmentation_models.pytorch/blob/v0.3.3/LICENSE) |
| Long 等，Fully Convolutional Networks for Semantic Segmentation，CVPR 2015 | 把整图分类的输出改成与输入一一对应的像素预测。解码时显式指定目标高宽，损失计算前检查 logits 与掩码的形状完全一致。 | [CVF 论文](https://www.cv-foundation.org/openaccess/content_cvpr_2015/html/Long_Fully_Convolutional_Networks_2015_CVPR_paper.html) · [作者的 Caffe 实现及 BSD-2 声明](https://github.com/shelhamer/fcn.berkeleyvision.org/blob/master/README.md#L20-L22) · [torchvision 尺寸恢复参考 v0.16.2](https://github.com/pytorch/vision/blob/v0.16.2/torchvision/models/segmentation/_utils.py#L20-L28) · [BSD-3-Clause 许可证](https://github.com/pytorch/vision/blob/v0.16.2/LICENSE) |

两套 PyTorch 代码参考版本均发布于 2023 年。实验模块用基础 PyTorch 算子独立实现，保留论文和参考代码的署名链接。若后续直接移植代码片段，在文件中保留原版权和许可声明，并核对与上游 GPL-3.0 的兼容性。[上游许可证](https://github.com/datawhalechina/dive-into-cv-pytorch/blob/master/LICENSE)

## 一、生成数据并核对图像与掩码

- [ ] 在 `geometry_segmentation/shapes.py` 实现 `generate_sample(rng, size=64)`，返回一张 RGB 图像 `[3, H, W]` 和对应的二值掩码 `[1, H, W]`。用同一像素网格计算圆形和矩形的范围，图形像素取 `1`，背景取 `0`，重叠区域按并集标注。颜色、位置、大小和背景可变化。
- [ ] 由 `ShapesDataset` 在内存中生成样本。首版用 256 张训练图和 64 张测试图，对应种子 `2026` 和 `2027`。训练顺序和模型初始化另设固定种子。记录种子与各集合的样本数，便于复跑相同配置。
- [ ] 在 notebook 的数据检查部分遍历两个集合，对每个样本断言空间尺寸一致、掩码只含 `0/1`，并验证同种子重复生成结果相同。展示图像、掩码和叠图，用中心像素、边缘与重叠处核对坐标。用不同种子的同一索引查看两组生成结果，避免误用相同随机序列。

## 二、定义像素指标并通过手算测试

- [ ] 在 `tests/test_metrics.py` 先写手算用例，再在 `geometry_segmentation/metrics.py` 实现 `mask_iou(pred, target)` 和 `mask_dice(pred, target)`，输入已二值化且对齐的掩码。按图统计前景像素的交集、并集和前景总数。阈值处理放在评估代码中，测试集报告逐图分数的算术平均。
- [ ] 在同一张 `2×2` 网格上取真值 `[[1, 1], [0, 0]]` 和预测 `[[1, 0], [1, 0]]`。交集有一个像素，并集有三个像素，两张掩码各有两个前景像素，因此 IoU 为 `1/3`，Dice 为 `1/2`。补充完全重合、完全不重合和空掩码用例。双方均空返回 `1`，只有一方为空返回 `0`，在教材中明确这个约定。
- [ ] 从仓库根目录执行 `python -m unittest discover -s tests -v`。检查手算值和边界用例全部通过，再运行训练。

## 三、跑通 CPU 训练和预测

- [ ] 在 `geometry_segmentation/geometry_segmentation.ipynb` 展示数据检查、模型、训练与评估的完整流程。编码依次经过 `64 → 32 → 16` 三种空间分辨率。每级解码按对应编码特征的高宽上采样，再沿通道拼接，用 `1×1` 卷积从最终特征输出 `[B, 1, H, W]` 的 logits。展示训练样本的张量形状，并用 `63×65` 输入检查奇数边长同样能准确恢复。Notebook 复用数据和指标模块。
- [ ] 用 `BCEWithLogitsLoss(reduction="none")` 展示每个位置的损失，再对像素与批次取均值反向传播。默认用 CPU、批次大小 16 和 4 个 epoch 作为首轮配置，记录训练用时及各轮损失。结束后用固定权重在测试集推理，`sigmoid` 后以 `0.5` 为阈值生成二值掩码，计算 IoU 和 Dice。训练轮数与阈值在查看最终测试分数前确定。
- [ ] 安装依赖后，从仓库根目录运行 `jupyter nbconvert --to notebook --execute --inplace geometry_segmentation/geometry_segmentation.ipynb`。预期所有单元格在新内核中按顺序执行完成，输出训练用时和测试集两项指标。训练和评估全程使用本地生成数据。以约一分钟内完成默认 CPU 训练为首轮目标，交付时记录实测配置和耗时。

## 四、选出真实预测并完成教材

- [ ] 在 notebook 中输出两组真实模型预测，并导出 `geometry_segmentation/assets/prediction_comparison.png`。选一张掩码基本贴合、IoU 高的样本，以及一张有明显漏分或误分的样本。每组展示原图、真值、预测、误差叠图与两项指标，标记样本编号并说明观察到的错误。优先从同一次测试运行中选择。如果测试集缺少明显失败，按预先设定的低对比度参数用种子 `2028` 生成挑战样本，单独标注来源，常规测试均值仍只统计原测试集。
- [ ] 在 `geometry_segmentation/README.md` 写入门讲解、依赖、CPU 运行命令、复现配置和预测对比。用同一个像素位置串起标签、logit、损失和阈值，再用手算例解释 IoU 和 Dice 的分母。注明哪些设计借鉴了 U-Net 和 FCN。讲明合成实验仅评估当前生成规则下的表现，真实图像的纹理、光照、遮挡和标注差异超出这个实验的验证范围。
- [ ] 加入前置学习提示。复用第二章的数据加载与训练循环，读过检测章节的读者可以拿边界框 IoU 对照掩码 IoU。链接到 [2.3 模型训练与验证](https://datawhalechina.github.io/dive-into-cv-pytorch/#/chapter02_image_classification_introduction/2.3_model_training_and_verification/README.md) 和 [3.1 目标检测基本概念](https://datawhalechina.github.io/dive-into-cv-pytorch/#/chapter03_object_detection_introduction/3_1.md)，完成实验无需先学检测。

## 验收与提交

| 交付物 | 验收证据 |
| --- | --- |
| 固定种子生成器 | 两个集合的种子和样本数可查。逐样本尺寸、二值取值、同种子复现均已检查，叠图验证空间对齐。 |
| 完整 notebook | 新内核一次运行完成，记录 CPU 用时、三种空间分辨率、逐像素损失、测试集 IoU 和 Dice。 |
| 指标单元测试 | `unittest` 全部通过，覆盖 `1/3`、`1/2` 和重合、不重合、空掩码情况。 |
| 预测可视化 | 同一次训练的两组真实预测，附来源、分数及可见的误分或漏分解释。 |
| 入门 Markdown 与学习提示 | 能按文档复跑，分类和检测链接可打开，合成数据的适用范围和局限写清楚。 |

自有仓库按四个可审阅节点提交并推送：规划、数据与指标（含测试）、CPU notebook 与预测图、教材与最终复验。每次提交前检查变更范围，推送后核对远端提交号。
