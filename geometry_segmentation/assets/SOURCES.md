# 图片来源和样本说明

图号按[图文教程](../README.md)的出现顺序排列。[仓库首页](../../README.md)图 1、图 2 分别对应教程的图 2、图 9。打开仓库中的图片即可查看，无需在运行 Notebook 时联网取图。

## 教材插图

| 教程位置 | 本地原图 | 作者、出处及许可 |
| --- | --- | --- |
| 图 1 · 一张图里的狗、猫和背景 | [d2l-segmentation.svg](references/d2l-segmentation.svg) | Aston Zhang、Zachary C. Lipton、Mu Li、Alexander J. Smola，《动手学深度学习》中文版，[语义分割和数据集](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/chapter_computer-vision/semantic-segmentation-and-dataset.md)。[原图](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/img/segmentation.svg) · [教材版权声明](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/config.ini#L7-L9) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| 图 4 · 两个目标框的交并比 | [datawhale-iou.png](references/datawhale-iou.png) | Datawhale CV 小组《动手学 CV · PyTorch 版》，宋志龙，[第 3.1.4 节，图 3-4](https://github.com/datawhalechina/dive-into-cv-pytorch/blob/d2290a80dfaa20c627db8cf6192ec8a4a856cc65/docs/chapter03_object_detection_introduction/3_1.md)。[原图](https://github.com/datawhalechina/dive-into-cv-pytorch/blob/d2290a80dfaa20c627db8cf6192ec8a4a856cc65/markdown_imgs/chapter03/3-4.png) · [上游许可](https://github.com/datawhalechina/dive-into-cv-pytorch/blob/d2290a80dfaa20c627db8cf6192ec8a4a856cc65/LICENSE) · [GPL 3.0 文本](references/GPL-3.0.txt) |

两张图都保留原图内容，教材只调整显示宽度，并在图下另写中文图注。各自的来源和许可适用于相应的引用材料。

## 本实验的六张图

[Notebook](../geometry_segmentation.ipynb) 调用[绘图代码](../figures.py)生成这六张图。下表链接到随书版本。自己执行后，新图存入 `geometry_segmentation/outputs/`。

| 图号 | 图片 | 数据和绘制方法 |
| --- | --- | --- |
| 2 | [图像和掩码](mask_alignment.png) | 第 1 节。用种子 2026 生成的训练样本 #12，白框放大后得到 6×6 个标签。 |
| 3 | [网络结构](architecture.png) | 第 2 节。按 [TinySegmenter](../model.py) 重画，参考 Ronneberger、Fischer、Brox 的 [U-Net 论文图 1](https://arxiv.org/abs/1505.04597)（MICCAI 2015）。通道数、三种分辨率、插值和两条跳连取自本实验，右上角是输出尺寸示意。 |
| 5 | [IoU 和 Dice](iou_dice.png) | 第 3 节。用与[单元测试](../../tests/test_metrics.py)相同的 2×2 掩码逐格标出 TP、FN、FP、TN。 |
| 6 | [训练曲线](training_curves.png) | 第 4 节。每轮记录训练集平均 BCE 和验证集前景 IoU、Dice。 |
| 7 | [预测和误差](prediction_comparison.png) | 第 6 节。常规测试样本 #27 和额外生成的低对比度挑战图。挑战图没有计入测试集平均分。 |
| 8 | [对比度实验](contrast_study.png) | 第 7 节。种子 2028，固定模型与掩码，分别取 0.65、0.12、0.10 和 0.015。 |

图 6 至图 8 的随书版本使用 PyTorch 2.13.0 CPU 版。Notebook 预览保留了 PyTorch 2.16.0 CPU 版的一次运行。两个环境的实测分数见[训练曲线说明](../README.md#读训练曲线)。

## 选做练习

[两种损失的预测对照](loss_study.png)由 Notebook 第 9 节调用 [loss_study](../figures.py) 生成。每列取该组第 0 张图，前两列共用种子 2033 的同一张图和掩码，第二列执行 `1 - image`。其余四列分别用种子 2034 至 2037 生成。两行预测来自本项目用 BCE 和 Soft Dice 分别训练的模型，运行环境为 Python 3.12、PyTorch 2.16.0 CPU。[逐组平均分](../README.md#换成-soft-dice-会怎样)

## 宠物照片与预测图

**数据与标注**　Omkar M. Parkhi、Andrea Vedaldi、Andrew Zisserman、C. V. Jawahar，[The Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)。相关论文为 [Cats and Dogs](https://doi.org/10.1109/CVPR.2012.6248092)，CVPR 2012。照片版权归原图权利人所有。样本 ID 与官方数据包中的文件名对应，例如 `images/german_shorthaired_5.jpg` 和 `annotations/trimaps/german_shorthaired_5.png`。

**本项目的处理**　[读取程序](../pet_data.py)将照片转为 RGB 并用双线性插值缩放至 96×96，标注用最近邻插值。将宠物映射为前景，背景映射为 0，未分类区域用灰色显示并跳过计分。[训练程序](../pet_experiment.py)生成预测、逐图指标和误差叠图。两张图均按测试子集 IoU 从低到高排列后的最高分、第 13 名、最低分选取，展示顺序如下。

| 插图与记录 | 上排 | 中排 | 下排 |
| --- | --- | --- | --- |
| [图 9 · 第一组](pet_predictions.png) · [运行记录](pet_results_py313.json) | `japanese_chin_43` | `german_shorthaired_5` | `Persian_273` |
| [图 10 · 第二组](pet_predictions_py312.png) · [运行记录](pet_results_py312.json) | `Siamese_224` | `Bengal_198` | `Ragdoll_210` |

图 9 对应训练耗时 35.99 秒的运行。仓库还保留了[较早一次运行的记录](pet_results.json)，耗时 57.57 秒，样本、训练损失和得分与图 9 的记录一致。

**图像许可**　牛津大学 VGG 的[数据集发布页](https://www.robots.ox.ac.uk/~vgg/data/pets/)标明 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)，并说明原照片版权归原权利人。本项目按该许可分享图 9 和图 10 的教学合成图，保留上述数据来源和修改说明。[标注压缩包](https://thor.robots.ox.ac.uk/~vgg/data/pets/annotations.tar.gz)中的 `annotations/README` 另写有研究用途和原图网站条款，两处表述有差异。单张原照的使用条件请同时参阅原始来源。
