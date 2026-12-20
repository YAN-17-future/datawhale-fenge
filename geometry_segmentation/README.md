# 几何图形语义分割小实验

下面这张图里有一个圆和一个矩形。假如用一个方框把圆框起来，四个角上总会带进一些背景。要把圆沿着轮廓抠出来，就得知道每个像素属于圆还是背景。给图中的每个像素分配类别，这个任务叫作**语义分割**。

![从左到右依次是原图、二值掩码、叠加了掩码的原图和圆弧边缘的 6×6 标签。](assets/mask_alignment.png)

第二幅图给出了每个位置的答案。这张与原图等高、等宽的标签图叫作**掩码**。深蓝色是前景 `1`，浅灰色是背景 `0`。圆和矩形都属于前景，所以交叠处也填 `1`。

看第三幅图左边的白框。把框里的标签放大，就得到最右边的 6×6 网格。第一行只有最后一格是前景，最后一行有四格是前景。把这些格子涂深，就能看见一小段圆弧。以后自己做数据集时，也可以把掩码叠回原图，沿着边界检查有没有错位。

## 运行实验

如果你能运行第二章的分类示例，就可以从 [Notebook](geometry_segmentation.ipynb) 的第一格开始。这里沿用数据加载、反向传播、更新权重的流程。你会看到每个像素怎样产生损失，亲手改正一个误分的像素，再用同一张图找出模型失效的条件。[第二章 2.3 模型训练与验证](https://datawhalechina.github.io/dive-into-cv-pytorch/#/chapter02_image_classification_introduction/2.3_model_training_and_verification/README.md)

**先找对文件夹。** 下载并解压整个仓库，在能同时看到 `geometry_segmentation`、`tests` 和 `requirements.txt` 的目录打开终端。若当前目录里直接摆着 `shapes.py` 和 `model.py`，先运行 `cd ..` 回到上一级。单独下载 Notebook 会缺少配套代码。

**准备环境。** 推荐 Python 3.12。若沿用第二章的环境，先运行 `python -c "import torch; print(torch.__version__)"`，能看到版本号就跳过安装 PyTorch 的命令。新环境可以用下面的命令安装 CPU 版，再安装其余依赖。

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

**打开实验。** 先运行测试，看到 `Ran 10 tests` 和 `OK` 后启动 Jupyter。

```powershell
python -m unittest discover -s tests -v
python -m notebook geometry_segmentation/geometry_segmentation.ipynb
```

在浏览器中选 **Run → Run All Cells**（运行 → 运行所有单元格）。第一次请从头执行，GitHub 预览里的输出是上一次保存的结果。等第 5 节显示 64 张测试图的分数、第 7 节出现对比度实验图，就可以回到第 3 节改一个像素。六张新图保存在 `geometry_segmentation/outputs/`，随书插图保存在 `assets/`。

做练习时，用 **Shift + Enter** 重跑当前格。修改第 4 节的训练参数后，从训练格开始向下运行。每次运行训练格都会重新初始化模型，方便比较两次实验。

<details>
<summary>从命令行执行，或排查启动问题</summary>

想在终端直接运行全部单元格并保留一份结果，可以在仓库根目录执行

```powershell
python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=180 --output-dir geometry_segmentation/outputs geometry_segmentation/geometry_segmentation.ipynb
```

如果终端里测试通过，浏览器却报 `ModuleNotFoundError`，在新代码格中运行 `import sys; print(sys.executable)`，与终端里 `python -c "import sys; print(sys.executable)"` 的结果对照。两个路径不同时，在 **Kernel → Change Kernel** 中选择刚才安装依赖的 Python 环境，再从头运行。

如果出现 `DefaultCPUAllocator: not enough memory`，先关闭重复运行的内核。也可以把第 4 节的 `batch_size = 16` 改为 `8`，重新执行训练和后续单元格。批量变小时，每轮更新权重的次数会增加，指标也可能变化。

</details>

## 怎样把每个预测放回原来的位置？

一批图像的形状是 `[B, 3, H, W]`，其中 `B` 是图片数，`H` 和 `W` 分别是高和宽。掩码的形状是 `[B, 1, H, W]`，一个通道就能记录每个位置的二值标签。若只对原图做翻转或裁剪，就会破坏这种对应关系。[查看生成器](shapes.py)

沿图中的实线走一遍。编码器连续做两次池化，使特征图从 64×64 缩小到 16×16。解码器再逐级恢复尺寸。细看虚线，它们让解码器在恢复边界时，可以直接查看编码阶段保留下来的局部细节。

![三尺度网络的 U 形路径。编码通道为 8、16、24，解码器拼接同尺寸的编码特征，再输出单通道分数。](assets/architecture.png)

图中有两个标记为 C 的圆圈，表示沿通道拼接。先看下面的圆圈。从下方上来的特征是 `[B, 24, 32, 32]`，从左边传来的是 `[B, 16, 32, 32]`。如果沿通道拼接，哪一维会变？

```python
# low 来自瓶颈层，half 来自编码器的第二层
up_half = F.interpolate(low, size=half.shape[-2:], mode="bilinear", align_corners=False)
merged = torch.cat((up_half, half), dim=1)
```

结果是 `[B, 40, 32, 32]`。通道数相加，行列坐标仍然对齐。这里显式指定目标高宽，遇到奇数尺寸也能恢复到相应位置。Notebook 还会用 `63×65` 输入验证这一点。

图中画的是本实验的三尺度网络，共有 23,697 个参数。布局参考 U-Net 论文图 1。右上角用真值掩码示意输出尺寸，实际预测见后面的误差图。[模型源码](model.py) · [U-Net 原论文](https://arxiv.org/abs/1505.04597) · [FCN 论文](https://www.cv-foundation.org/openaccess/content_cvpr_2015/html/Long_Fully_Convolutional_Networks_2015_CVPR_paper.html) · [参考实现](../docs/plans/2026-12-18-geometry-segmentation.md#论文与代码参考)

## 从一个像素看损失和预测

最后一层 `1×1` 卷积给每个像素输出一个原始分数，叫作 **logit**。以第一次更新权重前，第一批第一张图的第 3 行、第 23 列为例，行列从 0 开始计数。

| 读取位置 | 本次运行的值 | 怎么理解 |
| --- | --- | --- |
| 真值掩码 | `1` | 这个位置属于图形 |
| 模型输出 | `0.520` | 这是原始分数，可以超出 0 到 1 的范围 |
| 前景概率 | `sigmoid(0.520) ≈ 0.627` | 按 0.5 的阈值，模型把该处判为前景 |
| 二元交叉熵 | `−ln(0.627) ≈ 0.466` | 这个位置判对了，但模型还可以更有把握 |

训练时将原始分数和掩码交给 `BCEWithLogitsLoss(reduction="none")`。它在内部处理 sigmoid，输出形状为 `[B, 1, H, W]` 的逐像素损失。取平均后再做反向传播。若真值为背景，损失用的是 `−ln(1 − 前景概率)`。

## 手算 IoU 和 Dice

把真实前景涂在上面一行，把预测前景涂在左边一列。**先数一数，有几格被涂了两遍？有几格至少被涂过一遍？**

![四格示意。左上角命中、右上角漏分、左下角误分、右下角判对背景。IoU 为三分之一，Dice 为二分之一。](assets/iou_dice.png)

左上角是交集，只有 1 格。把漏分和误分也算上，并集共有 3 格。右下角属于两张掩码共同的背景，不参与这两个前景指标的计数。

| 指标 | 分子与分母 | 本例 |
| --- | --- | --- |
| IoU | 交集大小 ÷ 并集大小 | `1 / 3` |
| Dice | 两倍交集大小 ÷ 两张掩码各自前景数之和 | `2 × 1 / (2 + 2) = 1 / 2` |

**动手改一格。** 把预测掩码的左下角从 1 改成 0。交集没变，两个分数还会提高吗？在 Notebook 第 3 节先改再算。

<details>
<summary>展开核对答案</summary>

误分减少了一格。交集仍为 1，并集缩小到 2，因此 IoU 升至 `1/2`。真实前景有 2 格，预测前景只剩 1 格，Dice 升至 `2/3`。如果再把右上角补回来，两个分数都会达到 1。

</details>

本实验约定两张掩码都空时得 1 分，只有一张空时得 0 分。学过目标检测的读者可以把两个目标框换成两组前景像素，用同一套交集和并集的定义计算 IoU。[指标源码](metrics.py) · [手算单元测试](../tests/test_metrics.py) · [第三章 3.1 目标检测与框 IoU](https://datawhalechina.github.io/dive-into-cv-pytorch/#/chapter03_object_detection_introduction/3_1.md)

## 读训练曲线

训练损失在下降，模型碰到新图也能分得更准吗？我们让三组图各自承担一项工作。Notebook 检查了全部 384 张图片的尺寸、二值标签和可复现性，并确认没有重复图像。

| 数据 | 张数 | 种子 | 用途 |
| --- | ---: | ---: | --- |
| 训练集 | 256 | 2026 | 每批更新权重，统计每轮平均 BCE |
| 验证集 | 64 | 2033 | 每轮结束后计算逐图前景 IoU、Dice，再分别取平均 |
| 测试集 | 64 | 2027 | 训练结束后用最终模型评估一次 |

![四轮实测。训练 BCE 从 0.5219 降到 0.2722，验证集的 IoU 和 Dice 总体上升。](assets/training_curves.png)

先看右图的蓝色实线。第 2 轮的验证 IoU 约为 0.798，第 3 轮升到 0.939，首次越过 0.9。再看左图，同期训练损失从 0.401 降到 0.331。这说明模型在这组未参与权重更新的图上也有改善。两个面板的纵轴含义不同，分别看各自的变化趋势。

随书插图使用 PyTorch 2.13.0 CPU 版，在 Intel Core i9-14900HX 上用 2 个线程训练 4 轮，每批 16 张，训练用时 8.25 秒，计时不含验证。第 4 轮验证集的平均 IoU 为 `0.985877`、Dice 为 `0.992865`。换成独立测试集后，平均 **IoU 为 `0.985939`，Dice 为 `0.992896`**。

换用 PyTorch 2.16.0 CPU 版复跑时，测试 IoU 为 `0.985684`，Dice 为 `0.992767`。固定种子可以复现数据，模型结果仍会随 PyTorch 版本和运行环境略有变化。可以先核对 Notebook 第 3 节的手算结果，再看训练损失有没有下降、预测轮廓有没有贴近图形。

## 看看模型分错了哪些像素

![两行结果依次展示原图、真值、预测和误差。上行只漏分一个像素，下行漏掉整个前景。](assets/prediction_comparison.png)

先看上排误差图里的白圈。测试样本 #27 的圆弧边缘有一个橙色点，表示一个真实前景像素被判成了背景。它的 IoU 达到 0.9981，仍有一处错误。蓝色用来标记相反的情况，即背景被误判为前景。

下排用种子 `2028` 额外生成了一张低对比度挑战图。模型把全部 666 个前景像素判为背景，两项分数均为 0。它单独用于观察失败原因，未计入上面的测试均值。

## 只改变前景与背景的颜色差

上面两张图的形状和位置也不同。要检验对比度的影响，可以固定种子、图形、背景、噪声和模型，只调整生成器里的 `contrast` 参数。数值越小，前景颜色越接近背景。先试着判断，模型会在哪一列开始明显漏分？

![同一张图逐步降低对比度，青线是真实轮廓，深蓝色预测前景逐渐缺失，四次 IoU 分别为 0.9881、0.7628、0.3874、0。](assets/contrast_study.png)

看第二列的矩形左边，预测边界已经向内缩。到第三列，矩形内部也出现了成片的空缺。最后一列只剩青色的真实轮廓。打开 Notebook 第 7 节，把中间两个参数改成 `0.11` 和 `0.09`，只运行这一格就能看到变化，无需重新训练。

这个例子说明，模型对这张图中的颜色差很敏感。要判断这种现象是否普遍，可以再换几个种子。合成图的光照、纹理和遮挡都比较简单，真实场景表现需要用真实照片另行验证。

### 延伸阅读

- 《动手学深度学习》用猫狗照片解释了语义分割和实例分割的区别。读完可以想一想，如果要把两个互相重叠的圆分别数出来，现在这张只记录 0 和 1 的掩码还够用吗？[语义分割和数据集](https://github.com/d2l-ai/d2l-zh/blob/master/chapter_computer-vision/semantic-segmentation-and-dataset.md)
- 对上采样感兴趣，可以看全卷积网络一节，跟着文中的计算过程，看看一个输出像素怎样从附近的输入像素得到数值。[全卷积网络](https://github.com/d2l-ai/d2l-zh/blob/master/chapter_computer-vision/fcn.md)
- 想在照片上叠加多种颜色的标签，可以参考 torchvision 的示例，试着改变掩码的透明度，观察哪些细节更容易看清。[掩码可视化示例](https://github.com/pytorch/vision/blob/main/gallery/others/plot_visualization_utils.py)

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

同一台电脑、同一组样本和训练参数，换环境后会得到多接近的结果？下面两次都用 2 个 CPU 线程，计时从图片读入内存后开始。

| 运行环境 | 训练用时 | 最后一轮训练 BCE | 测试子集 IoU | 测试子集 Dice |
| --- | ---: | ---: | ---: | ---: |
| Python 3.13 · PyTorch 2.13.0 CPU | 57.57 秒 | 0.3296 | 0.5707 | 0.7002 |
| Python 3.12 · PyTorch 2.16.0 CPU | 50.69 秒 | 0.3262 | 0.4116 | 0.5369 |

两次训练损失相近，测试得分却相差不少。固定抽样和初始化种子也无法保证跨环境得到相同的模型。这里的两次短实验没有单独控制 Python、PyTorch 等版本因素，无法把差异归因于某一个版本。复现时可以先核对数据划分和忽略区域，再检查自己生成的误差图。[第一组记录](assets/pet_results.json) · [第二组记录](assets/pet_results_py312.json)

生成的图按列展示照片、标注、预测和误差。橙色表示漏分，蓝色表示误分，灰色为忽略区域。按 IoU 从低到高排序后，依次展示最高分、第 13 名和最低分。下表列出第一组环境的样本。第二组的最低分样本换成了 `Ragdoll_210`，模型漏掉了标注中的全部 2591 个前景像素。读图时先把标注与原图对照，再看预测。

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
