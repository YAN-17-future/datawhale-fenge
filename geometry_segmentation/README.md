# 几何图形语义分割小实验

模型能找到图中的圆形和矩形吗？在这个实验里，两个图形都属于前景。你会生成图像和掩码、在 CPU 上训练小模型，然后检查预测漏掉了哪些像素、又多画了哪些像素。只要掌握 Python、张量和基本卷积，并能运行第二章的分类示例，就可以开始。

## 运行实验

在装有 CPU 版 PyTorch 的 Python 环境中，从仓库根目录运行以下命令。安装 Python 包后，训练和评估使用本地生成的图像。

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy "matplotlib>=3.7" "pillow>=9.1" notebook nbconvert
python -m unittest discover -s tests -v
python -m nbconvert --to notebook --execute --inplace geometry_segmentation/geometry_segmentation.ipynb
```

也可以在 Jupyter 中打开 [Notebook](geometry_segmentation.ipynb)，选择已安装上述依赖的 Python 内核，从第一格运行到最后一格。默认训练 4 轮，批次大小为 16，使用 2 个 CPU 线程。训练集 256 张，种子为 `2026`。测试集 64 张，种子为 `2027`。

## 从整图类别到每个像素的标签

分类模型为整张图预测类别。语义分割模型为图上的每个位置预测类别。这里的输入是 `[B, 3, H, W]` 的 RGB 图像，标签是 `[B, 1, H, W]` 的二值掩码。背景取 `0`，圆形和矩形取 `1`，两者重叠的像素也取 `1`。

生成器用同一组行列坐标绘制图形与掩码。Notebook 验证两组样本的尺寸、掩码取值和种子复现，并把掩码叠到原图上供检查。以后如果加翻转或裁剪，图像和掩码要一起变换，原来对应的像素才能继续对齐。

编码器依次得到 `64×64`、`32×32`、`16×16` 三种分辨率的特征。解码器把低分辨率特征按浅层特征的尺寸上采样，然后沿通道拼接。最终的 `1×1` 卷积在每个位置输出一个 logit，形状与真值掩码一致。跳连参考 U-Net，输出与输入尺寸对齐的思路来自 FCN。[U-Net 论文及作者代码](https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/) · [FCN 论文](https://www.cv-foundation.org/openaccess/content_cvpr_2015/html/Long_Fully_Convolutional_Networks_2015_CVPR_paper.html) · [参考实现与许可证](../docs/plans/2026-12-18-geometry-segmentation.md#论文与代码参考)

以第一批第一张图的第 3 行、第 23 列为例，从 0 开始计数。本次运行在第一次更新前，该处真值是 `1`，模型的 logit 约为 `0.520`。经过 sigmoid，模型为前景分配的概率约为 `0.627`，这个像素的二元交叉熵约为 `0.466`。训练代码把原始 logit 和真值交给 `BCEWithLogitsLoss`，得到同尺寸的损失张量，再对所有位置和样本取平均做反向传播。推理时才把概率与 `0.5` 比较，得到 `0` 或 `1`。

## 手算 IoU 与 Dice

在一个 `2×2` 网格上，设真值是 `[[1, 1], [0, 0]]`，预测是 `[[1, 0], [1, 0]]`。两者只在左上角重合，并集覆盖三个格子，真值和预测各有两个前景像素。

| 指标 | 算式 | 本例 |
| --- | --- | --- |
| IoU | 交集像素数 ÷ 并集像素数 | `1 / 3` |
| Dice | 2 × 交集像素数 ÷ 两张掩码的前景像素数之和 | `2 × 1 / (2 + 2) = 1 / 2` |

完全贴合时分数为 1，没有重合但存在前景时为 0。本实验约定两张空掩码也算完全贴合，给 1 分。报告测试集分数时，先算每张图的前景 IoU 和 Dice，再分别取算术平均。

## 看成功和失败的预测

![两行结果依次展示原图、真值、预测和误差。上行只漏分了一个像素，下行漏掉了全部前景。](assets/prediction_comparison.png)

在 Intel Core i9-14900HX 上，以 PyTorch `2.13.0+cpu` 使用 2 个线程训练 4 轮，两次训练循环分别耗时 **3.29 秒和 6.58 秒**。平均训练损失从 `0.5219` 降到 `0.2722`，64 张常规测试图的平均 IoU 为 `0.9859`，平均 Dice 为 `0.9929`。耗时随机器和环境变化。

图的上行是常规测试样本 `#27`，IoU 为 `0.9981`、Dice 为 `0.9991`，只漏掉一个前景像素。下行是用固定种子 `2028` 生成的低对比度挑战样本。同一个模型把它的 666 个前景像素都判成背景，两项指标均为 `0`。误差图用橙色标出漏分，蓝色标出误分。挑战图独立于上述 64 张测试图。

这些分数描述固定生成规则下的表现。常规样本的前景明显比背景亮，背景和纹理简单。真实场景里的光照、遮挡、背景纹理和标注差异需要真实数据另行验证。可以从低对比度样本出发，观察前景逐渐接近背景时，漏分如何增加。

已经跑过分类示例的读者可以复用数据加载、训练和验证的流程，着重观察损失张量怎样从按图分类变为按像素预测。读过检测章节的读者可以对照框 IoU，观察同一套交并比定义换成像素集合后怎么计算。[第二章 2.3 模型训练与验证](https://datawhalechina.github.io/dive-into-cv-pytorch/#/chapter02_image_classification_introduction/2.3_model_training_and_verification/README.md) · [第三章 3.1 目标检测基本概念](https://datawhalechina.github.io/dive-into-cv-pytorch/#/chapter03_object_detection_introduction/3_1.md)

## 进阶练习：换成真实图像

**Oxford-IIIT Pet** 收录了 37 个猫狗品种的照片。我们沿用几何图形实验的[三尺度模型](model.py)，在宠物照片上从头训练。两次实验的训练集、输入尺寸、训练轮数和有效像素范围各有不同，分数只用于解读各自的预测结果。[牛津 VGG 数据页](https://www.robots.ox.ac.uk/~vgg/data/pets/)

### 运行 Oxford-IIIT Pet 实验

从牛津官方下载[图像包](https://thor.robots.ox.ac.uk/~vgg/data/pets/images.tar.gz)和[标注包](https://thor.robots.ox.ac.uk/~vgg/data/pets/annotations.tar.gz)，合计约 800 MB。将两者解压到同一个目录，使目录下有 `images/`、`annotations/trimaps/`、`annotations/trainval.txt` 和 `annotations/test.txt`。压缩包的 MD5 可与 [torchvision 数据集定义](https://github.com/pytorch/vision/blob/v0.16.2/torchvision/datasets/oxford_iiit_pet.py)核对。

在仓库根目录打开 PowerShell，设置数据路径并运行下面的命令。脚本会在数据目录的 `results/` 下生成 `pet_results.json` 和 `pet_predictions.png`。

```powershell
$petDir = "$env:LOCALAPPDATA/datawhale-fenge/oxford-pet"
python -m geometry_segmentation.pet_experiment --data "$petDir"
```

[数据读取代码](pet_data.py)先检查每张原图和掩码的尺寸，再把两者缩放至 `96×96`。RGB 图像用双线性插值，掩码用最近邻插值保留类别编号。这里多了一类标签，直接把所有非零值当成前景会把整张图都选中。

| 原始标签 | 含义 | 训练和评估方式 |
| --- | --- | --- |
| 1 | 宠物 | 前景 |
| 2 | 背景 | 背景 |
| 3 | 未分类 | 跳过该位置的损失，计算交集、并集和前景总数时也跳过 |

[训练脚本](pet_experiment.py)用种子 `2031` 从官方 `trainval` 中抽取 512 张训练图，用种子 `2032` 从官方 `test` 中抽取 128 张测试图。两个子集互不重叠。训练 8 轮，批量 16，Adam 学习率 `0.003`，推理阈值 `0.5`。先计算每张图有效区域的前景 IoU 和 Dice，再分别取算术平均。

### 对照预测和原始标注

本机使用 2 个 CPU 线程，两次训练循环分别用时 **30.49 秒和 57.57 秒**，计时从图片读入内存后开始。两次的平均训练 BCE 都从 `0.5962` 降到 `0.3296`，128 张测试子集的平均 IoU 为 **0.5707**，Dice 为 **0.7002**。这些数字只覆盖本次抽取的子集。[复跑记录](assets/pet_results.json)

生成的图按列展示照片、标注、预测和误差。橙色表示漏分，蓝色表示误分，灰色为忽略区域。按 IoU 从低到高排序后，依次展示最高分、第 13 名和最低分。读图时先把标注与原图对照，再看预测。

| 样本 | IoU | Dice | 从图中能看到什么 |
| --- | --- | --- | --- |
| `japanese_chin_43` | 0.9815 | 0.9907 | 草地上的狗大部分轮廓贴合，腿和背部边缘有少量漏分。 |
| `german_shorthaired_5` | 0.3089 | 0.4720 | 狗脚下的水面倒影被预测为前景，头部和背部有漏分。 |
| `Persian_273` | 0.0003 | 0.0006 | 官方掩码将图像四角标为前景，猫身中心标为背景，疑似标注异常。该图按原标签计入均值，解读模型失误时参考上一行。 |

数据来自 Parkhi 等人的《Cats and Dogs》（CVPR 2012）。牛津当前网页标示 CC BY-SA 4.0，压缩包内的 `annotations/README` 写有研究用途及原图网站条款。两处表述有差异，因此照片与包含照片的对比图保存在本地数据目录。[官方数据页](https://www.robots.ox.ac.uk/~vgg/data/pets/)

### 其他练习数据集

| 其他数据集 | 适合练习什么 |
| --- | --- |
| [PASCAL VOC 2012 Segmentation](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) | 从第三章的 VOC 目标框过渡到同系列数据的像素标注。适合继续学多类别语义分割、忽略标签和按类别计算 IoU。用 `torchvision.datasets.VOCSegmentation` 读取。[torchvision 读取文档](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.VOCSegmentation.html) |
| [DUTS](http://saliencydetection.net/duts/) | CVPR 2017 发布的显著目标数据集，提供 10,553 张训练图和 5,019 张测试图以及人工像素标注。适合观察真实背景下的二值预测，前景的含义是显著目标。 |
