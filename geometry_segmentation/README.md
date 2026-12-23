# 几何图形语义分割小实验

[文件索引](../README.md) · [运行实验](#运行实验) · [六张基础实验图](#六张图分别在哪一步生成) · [导出结果](#保存完整运行结果) · [损失对照](#换成-soft-dice-会怎样) · [真实照片练习](#运行-oxford-iiit-pet-实验) · [图片出处](assets/SOURCES.md)

## 从图像分类到语义分割

第二章做图像分类时，我们给一张图片预测类别。第三章学目标检测，又给图中的物体画上了外接矩形框。现在看图 1，假如要把小狗从照片里抠出来，只知道框的位置够用吗？

<img src="assets/references/d2l-segmentation.svg" width="720" alt="左侧是挨在一起的狗和猫，右侧用两种蓝色分别标出狗和猫，白色表示背景。">

*图 1　猫、狗和背景的像素标签。引自 Aston Zhang 等人的《动手学深度学习》中文版，[语义分割和数据集](https://zh.d2l.ai/chapter_computer-vision/semantic-segmentation-and-dataset.html)。[原图](https://github.com/d2l-ai/d2l-zh/blob/e6b18ccea71451a55fcd861d7b96fddf2587b09a/img/segmentation.svg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)*

顺着小狗右边的轮廓往下看。上半段挨着背景，到了下面就挨着猫了。要沿轮廓把狗抠出来，就得判断这个位置的像素属于狗、猫，还是背景。给图中每个像素分配类别，这个任务叫作**语义分割**。

我们先把问题简化。图 2 里只有圆和矩形，两种形状都算前景。这样，每个像素只需要一个二值标签。

![从左到右依次是原图、二值掩码、叠加了掩码的原图和圆弧边缘的 6×6 标签。](assets/mask_alignment.png)

*图 2　从左到右依次为输入图像、二值掩码、掩码叠图和局部放大图。取自本实验 Notebook 第 1 节的训练样本 #12。*

图 2 第二列是一张和原图一样大的标签图，叫作**掩码**。深蓝色的像素标为 `1`，表示前景，浅灰色的标为 `0`，表示背景。圆和矩形都算前景，两者重叠的地方也只填一个 `1`。

生成器分别随机选取圆和矩形的位置。默认的 256 张训练图里，有 126 张的两个图形相交，另外 130 张互不重叠。

看第三列左边的白框。把框里的标签放大，就得到最右边的 6×6 网格。第一行只有最后一格是前景，最后一行有四格是前景。把这些格子涂深，就能看见一小段圆弧。以后自己做数据集时，也可以把掩码叠回原图，沿着边界检查有没有错位。

## 运行实验

如果你能运行第二章的分类示例，就可以从 [Notebook](geometry_segmentation.ipynb) 的第一格开始。这里沿用数据加载、反向传播、更新权重的流程。你会看到每个像素怎样产生损失，亲手改正一个误分的像素，再用同一张图找出模型失效的条件。[第二章 2.3 模型训练与验证](https://datawhalechina.github.io/dive-into-cv-pytorch/#/chapter02_image_classification_introduction/2.3_model_training_and_verification/README.md)

**先找对文件夹。** 下载并解压整个仓库，在能同时看到 `geometry_segmentation`、`tests` 和 `requirements.txt` 的目录打开终端。若当前目录里直接摆着 `shapes.py` 和 `model.py`，先运行 `cd ..` 回到上一级。单独下载 Notebook 会缺少配套代码。

### 新建 Python 环境

推荐用 64 位 Python 3.12。第一次安装依赖需要联网。装好后，几何图形实验和网页导出都能离线完成。只有后面的宠物练习需要另外下载数据。

在 Windows 的 PowerShell 里，先确认 `python --version` 显示的是你打算用的版本。下面的命令会在仓库里新建一个 `.venv` 文件夹。每一步都用这个文件夹里的 Python，不需要激活环境，也不用改 PowerShell 的执行策略。

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

如果装了多个 Python 版本，可以用 `py -3.12 -m venv .venv` 指定版本。下次打开同一个仓库，直接用已有的 `.venv` 运行实验即可。

<details>
<summary>macOS 和 Linux 的安装命令</summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch
python -m pip install -r requirements.txt
python -m pip check
```

后面示例里的 `.\.venv\Scripts\python.exe` 换成 `python`。另开终端时先在仓库根目录执行 `source .venv/bin/activate`。

</details>

<details>
<summary>已经能运行第二章，想沿用原来的环境</summary>

进入原来的环境，运行 `python -c "import torch; print(torch.__version__)"`。能打印版本号，就可以跳过安装 PyTorch 的步骤。仍要运行 `python -m pip install -r requirements.txt`，其中包括离线导出需要的依赖。后面命令中的 `.\.venv\Scripts\python.exe` 换成 `python`。

</details>

### pip 找不到 torch 怎么办

如果看到 `No matching distribution found for torch`，往上翻几行。出现超时、代理或证书错误时，pip 可能根本没拿到版本列表。

1. 在浏览器打开 [PyTorch CPU 安装源](https://download.pytorch.org/whl/cpu/torch/)。如果打不开，换到能访问该地址的网络，或按所在网络的要求配置代理和证书。网络恢复后，重试刚才失败的安装命令即可。
2. 网页能打开时，用下面两条命令核对 Python 和 pip。确认是 64 位 Python，且 pip 路径指向当前仓库的 `.venv`。浏览器和终端的代理设置可能不同。
3. 仍找不到匹配版本时，按 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)选择操作系统、Pip 和 CPU，核对支持的 Python 版本。如果失败的是 `requirements.txt` 中的其他包，检查 [PyPI](https://pypi.org/simple/) 能否访问。

```powershell
.\.venv\Scripts\python.exe -c "import sys, struct; print(sys.executable, sys.version, struct.calcsize('P') * 8)"
.\.venv\Scripts\python.exe -m pip --version
```

### 跑一次完整实验

先运行第一条命令。看到测试结果最后一行是 `OK`，再运行第二条启动 Jupyter。保持这个终端开着。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m notebook geometry_segmentation/geometry_segmentation.ipynb
```

在浏览器里选 **Run → Run All Cells**（运行 → 运行所有单元格）。页面可能马上跳到第 10 节，前面的代码还在排队。往上滚到第 9 节，代码格旁边的 `[*]` 表示正在运行或等待执行。

只想做基础实验时，从第一格开始逐格按 **Shift + Enter**，读完第 8 节就可以停下。这样会跳过第 9 节的第二次训练。

| 想确认什么 | 去哪里看 |
| --- | --- |
| 新的一次运行开始了吗 | 第一格打印“实验启动于”和本机时间。刚打开文件就能看到的时间属于上次保存的输出 |
| 训练到哪一轮了 | 第 4 节用 BCE 训练，第 9 节用 Soft Dice 训练，每轮结束都会打印一行 `Epoch` |
| 只做基础实验，什么时候可以停 | 第 7 节对比度图下方出现本次的“基础实验完成”和时间。第 8 节是结果解读 |
| 选了全部运行，什么时候可以保存 | 第 9 节最后一张图下方出现本次的“选做实验完成”和时间，内核恢复空闲。第 10 节是思考题 |

等运行结束再按 **Ctrl + S**。如果内核已经空闲，却没看到新的完成时间，往上找第一个报错的代码格。修正后从那一格往下重跑。想从空白输出开始，可按[清空输出的步骤](#六张图分别在哪一步生成)操作。

练习时，用 **Shift + Enter** 重跑当前格。改了第 4 节的训练参数，选中训练格后点 **Run → Run Selected Cell and All Below**。每次都会从相同的初始权重开始训练，后面的图和分数也会一起更新。

## 六张图分别在哪一步生成

训练从 Notebook **第 4 节**开始。下表的前三张图用来解释输入、网络和指标，后三张图用到了训练记录或模型预测。文件名链接到教程示例，自己运行的结果保存在 `geometry_segmentation/outputs/`。本文图 1、图 4 是引用的教材插图，图 9、图 10 来自独立的真实照片实验。[全部图片来源](assets/SOURCES.md)

| Notebook 位置 | 图片文件 | 生成这张图需要什么 |
| --- | --- | --- |
| 第 1 节 · 训练前 | [mask_alignment.png](assets/mask_alignment.png) | 生成器画出的第 12 号训练样本、真实掩码和局部放大的 36 个标签 |
| 第 2 节 · 训练前 | [architecture.png](assets/architecture.png) | 实验网络的结构示意图。右上角用真实掩码示意输出尺寸 |
| 第 3 节 · 训练前 | [iou_dice.png](assets/iou_dice.png) | 两个手工设定的 2×2 掩码。改一格练习的分数显示在下方代码格 |
| 第 4 节 · 训练后 | [training_curves.png](assets/training_curves.png) | 每轮训练的平均损失，以及该轮结束后在验证集上算出的 IoU 和 Dice |
| 第 6 节 · 测试后 | [prediction_comparison.png](assets/prediction_comparison.png) | 第 5 节的测试预测，以及必要时用同一个模型推理的低对比度挑战图 |
| 第 7 节 · 训练后 | [contrast_study.png](assets/contrast_study.png) | 固定模型和掩码，对四种对比度分别推理。改参数后只重跑这一格即可 |

第 9 节要等两个模型都做完预测，才会生成 [loss_study.png](assets/loss_study.png)。各组的平均分见[六组对照结果](#换成-soft-dice-会怎样)。

**第 5 节在哪里看分数？** 找到 `Held-out test (64 images)` 这一行。它是整个测试集的平均分，第 6 节图右侧的数字则是每张图各自的分数。

**为什么还没点运行就有图？** Notebook 会连同输出一起保存。要亲眼看一遍从无到有的过程，可以先另存一份副本到同一目录，在副本中选择 **Edit → Clear Outputs of All Cells** 清空已保存的输出，再选 **Run → Run All Cells**。完成后查看 `outputs/` 中 PNG 的修改时间。固定种子下重复运行，图片可能看起来完全相同。

## 保存完整运行结果

### 导出刚才改过的练习

先在 Jupyter 中按 **Ctrl + S**。在仓库根目录另开一个终端，执行下面这条命令。它只读取已保存的 Notebook，不会重新训练，也不会改动原文件。

```powershell
.\.venv\Scripts\python.exe -m geometry_segmentation.export_html
```

双击 `geometry_segmentation/outputs/geometry_segmentation.html`，用新版 Edge、Chrome、Firefox 或 Safari 打开。正文、代码、7 张图和第 9 节的公式都在这一个文件里。公式在导出时转成 MathML，断网也能读。论文、章节等外部链接仍需要联网。

只做了基础实验，或者改过第 4 节参数但还没重跑第 9 节，用下面这条命令。它只导出第 1 至 8 节和 6 张图，文件名是 `geometry_segmentation-basic.html`，不会覆盖完整版本。

```powershell
.\.venv\Scripts\python.exe -m geometry_segmentation.export_html --basic
```

导出器读取的是磁盘上的内容。只改了代码却没运行，旧输出也会被保留下来。导出前，核对第一格和最后一张图下方的时间。若另存了 Notebook，在命令末尾加上带引号的文件路径，例如 `"geometry_segmentation/我的练习.ipynb"`。网页写到这份文件旁的 `outputs/`，同名网页会更新。

### 从头运行并另存一份

如果想保留正在编辑的 Notebook，另跑一份新的结果，在仓库根目录依次执行下面两条命令。第一条会重新训练，第二条导出这次运行的副本。两条命令都会更新 `outputs/` 里的同名文件。想保留上次的网页，请先给它改名。

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=180 --output-dir geometry_segmentation/outputs geometry_segmentation/geometry_segmentation.ipynb
.\.venv\Scripts\python.exe -m geometry_segmentation.export_html geometry_segmentation/outputs/geometry_segmentation.ipynb
```

<details>
<summary>用 Jupyter 菜单导出后，怎么会看到 &lt;h2&gt; 和 &lt;p&gt;？</summary>

在 Notebook 7.7.0 和 nbconvert 7.18.0 的一次实测中，选择 **File → Save and Export Notebook As → HTML**，保留默认的 **Sanitize HTML output** 并点 **Ok** 后，下载的网页把部分标题和段落显示成了标签。普通 HTML 导出还可能需要联网加载公式。遇到这种情况，可以保留安全设置，改用上面的离线导出命令。

</details>

<details>
<summary>运行时找不到依赖或内存不足怎么办？</summary>

如果终端里测试通过，浏览器却报 `ModuleNotFoundError`，在新代码格中运行 `import sys; print(sys.executable)`，与终端里 `.\.venv\Scripts\python.exe -c "import sys; print(sys.executable)"` 的结果对照。两个路径不同时，在 **Kernel → Change Kernel** 中选择刚才安装依赖的 Python 环境，再从头运行。

如果出现 `DefaultCPUAllocator: not enough memory`，先关闭重复运行的内核。也可以把第 4 节的 `batch_size = 16` 改为 `8`，重新执行训练和后续单元格。批量变小时，每轮更新权重的次数会增加，指标也可能变化。

</details>

## 怎样把每个预测放回原来的位置？

一批图像的形状是 `[B, 3, H, W]`，其中 `B` 是图片数，`H` 和 `W` 分别是高和宽。掩码的形状是 `[B, 1, H, W]`，一个通道就能记录每个位置的二值标签。若只对原图做翻转或裁剪，就会破坏这种对应关系。[查看生成器](shapes.py)

沿图中的实线走一遍。编码器连续做两次池化，使特征图从 64×64 缩小到 16×16。解码器再逐级恢复尺寸。细看虚线，它们让解码器在恢复边界时，可以直接查看编码阶段保留下来的局部细节。

![三尺度网络的 U 形路径。编码通道为 8、16、24，解码器拼接同尺寸的编码特征，再输出单通道分数。](assets/architecture.png)

*图 3　实验中的三尺度编码器与解码器。参考 Ronneberger 等人 [U-Net 论文图 1](https://arxiv.org/abs/1505.04597) 的布局，按本实验的通道数和特征图尺寸重画。*

图中有两个标记为 C 的圆圈，表示沿通道拼接。先看下面的圆圈。从下方上来的特征是 `[B, 24, 32, 32]`，从左边传来的是 `[B, 16, 32, 32]`。如果沿通道拼接，哪一维会变？

```python
# low 来自瓶颈层，half 来自编码器的第二层
up_half = F.interpolate(low, size=half.shape[-2:], mode="bilinear", align_corners=False)
merged = torch.cat((up_half, half), dim=1)
```

结果是 `[B, 40, 32, 32]`。通道数相加，行列坐标仍然对齐。这里显式指定目标高宽，遇到奇数尺寸也能恢复到相应位置。Notebook 还会用 `63×65` 输入验证这一点。

这个网络共有 23,697 个参数。右上角用真值掩码示意输出尺寸，训练后的预测见图 7。[模型源码](model.py) · [FCN 论文](https://www.cv-foundation.org/openaccess/content_cvpr_2015/html/Long_Fully_Convolutional_Networks_2015_CVPR_paper.html) · [参考实现](../docs/plans/2026-12-18-geometry-segmentation.md#论文与代码参考)

## 从一个像素看损失和预测

最后一层 `1×1` 卷积给每个像素输出一个原始分数，叫作 **logit**。以第一次更新权重前，第一批第一张图的第 3 行、第 23 列为例，行列从 0 开始计数。

| 读取位置 | 本次运行的值 | 怎么理解 |
| --- | --- | --- |
| 真值掩码 | `1` | 这个位置属于图形 |
| 模型输出 | `0.520` | 这是原始分数，可以超出 0 到 1 的范围 |
| 前景概率 | `sigmoid(0.520) ≈ 0.627` | 按 0.5 的阈值，模型把该处判为前景 |
| 二元交叉熵 | `−ln(0.627) ≈ 0.466` | 这个位置判对了，但模型还可以更有把握 |

训练时将原始分数和掩码交给 `BCEWithLogitsLoss(reduction="none")`。它在内部处理 sigmoid，输出形状为 `[B, 1, H, W]` 的逐像素损失。取平均后再做反向传播。若真值为背景，损失用的是 `−ln(1 − 前景概率)`。

### 怎样判断权重真的更新了

漏写了 `optimizer.step()`，权重没动，为什么每轮打印的损失还有变化？

每轮开始时，程序都会把训练图打乱。同一张图这次和哪些图分在一批，会影响批归一化层算出的均值和方差。即使权重不变，算出来的损失也可能略有不同。

第 4 节和第 9 节都直接检查权重。训练前，代码会复制一份可学习参数，训练结束后再[逐项对照](training_checks.py)。

- 如果提示“可学习参数没有更新”，到批次循环里找一找 `loss.backward()` 和 `optimizer.step()`。两行都在的话，再看学习率是不是 0。
- 如果出现 `NaN` 或 `Inf`，先查输入和损失里有没有这些值，再试着调小学习率。

[GitHub 自动测试](../.github/workflows/test.yml)会按默认设置跑完两次训练。两次都要求最后一轮的训练损失比第一轮低，验证 IoU 比第一轮高。中间某一轮退步了也能通过。自己做练习时，可以只跑一轮，也可以故意把参数调差，看看曲线怎么变。

## 手算 IoU 和 Dice

第三章用交并比（IoU）衡量两个框的重叠程度。图 4 中，分子是黄色区域的面积，分母是两个框合起来覆盖的面积。黄色部分在分母里只算一次。

<img src="assets/references/datawhale-iou.png" width="380" alt="分子为红框与绿框交叠的黄色区域，分母为两个框的并集。">

*图 4　目标检测中的交并比。引自 Datawhale《动手学 CV》[第 3.1 节图 3-4](https://github.com/datawhalechina/dive-into-cv-pytorch/blob/d2290a80dfaa20c627db8cf6192ec8a4a856cc65/docs/chapter03_object_detection_introduction/3_1.md)，[原图与许可](assets/SOURCES.md#教材插图)。*

做分割时，圆弧和矩形组合成的轮廓很难用一个框表示。我们可以直接数像素。画一个田字格，把真实前景涂在上面一行，把预测前景涂在左边一列。**有几格被涂了两遍？有几格至少被涂过一遍？**

![四格示意。左上角命中、右上角漏分、左下角误分、右下角判对背景。IoU 为三分之一，Dice 为二分之一。](assets/iou_dice.png)

*图 5　掩码的交集与并集。与图 4 的黄色区域对应的是左上角的 TP。图由本实验 Notebook 第 3 节生成。*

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

还用这个田字格，这次只把左上角标为前景。模型给左上角的前景概率是 0.9，另外三格都是 0.1。如果直接调用 `.bool()`，四个数都不为零，四格就全成了前景。用 0.5 作阈值，只有左上角会留下来，IoU 和 Dice 都等于 1。

```python
probabilities = torch.tensor([[0.9, 0.1], [0.1, 0.1]])
target = torch.tensor([[1, 0], [0, 0]])
prediction = probabilities >= 0.5
print(mask_iou(prediction, target), mask_dice(prediction, target))  # 1.0 1.0
```

这两个函数都要求输入 0/1 掩码或布尔掩码。报错指向 `pred`，通常要看预测概率有没有按阈值转成掩码。指向 `target`，就要查数据集里的标签各代表什么。比如后面用到的宠物数据集，标签 3 表示未分类，算分时要跳过这些像素。

本实验约定两张掩码都空时得 1 分，只有一张空时得 0 分。学过目标检测的读者可以把两个目标框换成两组前景像素，用同一套交集和并集的定义计算 IoU。[指标源码](metrics.py) · [手算单元测试](../tests/test_metrics.py) · [第三章 3.1 目标检测与框 IoU](https://datawhalechina.github.io/dive-into-cv-pytorch/#/chapter03_object_detection_introduction/3_1.md)

## 读训练曲线

训练损失在下降，模型碰到新图也能分得更准吗？我们让三组图各自承担一项工作。Notebook 检查了全部 384 张图片的尺寸、二值标签和可复现性，并确认没有重复图像。

| 数据 | 张数 | 种子 | 用途 |
| --- | ---: | ---: | --- |
| 训练集 | 256 | 2026 | 每批更新权重，统计每轮平均 BCE |
| 验证集 | 64 | 2033 | 每轮结束后计算逐图前景 IoU、Dice，再分别取平均 |
| 测试集 | 64 | 2027 | 训练结束后用最终模型评估一次 |

![四轮实测。训练 BCE 从 0.5219 降到 0.2722，验证集的 IoU 和 Dice 总体上升。](assets/training_curves.png)

*图 6　四轮训练的损失和验证集得分。每个点对应本实验 Notebook 第 4 节的一轮记录。*

先看右图的蓝色实线。第 2 轮的验证 IoU 约为 0.798，第 3 轮升到 0.939，首次越过 0.9。再看左图，同期训练损失从 0.401 降到 0.331。这说明模型在这组未参与权重更新的图上也有改善。两个面板的纵轴含义不同，分别看各自的变化趋势。

随书插图使用 PyTorch 2.13.0 CPU 版，在 Intel Core i9-14900HX 上用 2 个线程训练 4 轮，每批 16 张，训练用时 8.25 秒，计时不含验证。第 4 轮验证集的平均 IoU 为 `0.985877`、Dice 为 `0.992865`。换成独立测试集后，平均 **IoU 为 `0.985939`，Dice 为 `0.992896`**。

换用 PyTorch 2.16.0 CPU 版复跑时，测试 IoU 为 `0.985684`，Dice 为 `0.992767`。固定种子可以复现数据，模型结果仍会随 PyTorch 版本和运行环境略有变化。可以先核对 Notebook 第 3 节的手算结果，再看训练损失有没有下降、预测轮廓有没有贴近图形。

## 看看模型分错了哪些像素

这张对比图在第 6 节执行 `show_figure(figures.comparison(...))` 时保存。原图和真实掩码来自[数据生成器](shapes.py)，预测掩码来自训练好的[分割网络](model.py)。把预测与真值逐像素对照，就能画出误差位置，并用[指标函数](metrics.py)算出右侧的分数。

![两行结果依次展示原图、真值、预测和误差。上行只漏分一个像素，下行漏掉整个前景。](assets/prediction_comparison.png)

*图 7　测试样本与低对比度挑战图的预测。两行取自 Notebook 第 6 节，使用同一组训练好的权重。*

先看上排误差图里的白圈。测试样本 #27 的圆弧边缘有一个橙色点，表示一个真实前景像素被判成了背景，记作漏分（FN）。它的 IoU 达到 0.9981，仍有一处错误。蓝色表示相反的情况，即背景被误判为前景，记作误分（FP）。

上排选的是测试集中 IoU 最高的一张。下排优先展示 IoU 最低的测试图。如果最低分仍达到 0.75，就用种子 `2028` 额外生成一张低对比度挑战图。图中这次走的是后一种情况。模型把全部 666 个前景像素判为背景，两项分数均为 0。挑战图单独用于观察失败原因，未计入测试均值。

## 只改变前景与背景的颜色差

上面两张图的形状和位置也不同。要检验对比度的影响，可以固定种子、图形、背景、噪声和模型，只调整生成器里的 `contrast` 参数。数值越小，前景颜色越接近背景。先试着判断，模型会在哪一列开始明显漏分？

![同一张图逐步降低对比度，青线是真实轮廓，深蓝色预测前景逐渐缺失，四次 IoU 分别为 0.9881、0.7628、0.3874、0。](assets/contrast_study.png)

*图 8　固定图形的位置和大小，逐步减小前景与背景的颜色差。青线表示真实边界，深蓝色表示预测前景。取自 Notebook 第 7 节。*

看第二列的矩形左边，预测边界已经向内缩。到第三列，矩形内部也出现了成片的空缺。最后一列只剩青色的真实轮廓。打开 Notebook 第 7 节，把中间两个参数改成 `0.11` 和 `0.09`，只运行这一格就能看到变化，无需重新训练。

这个例子说明，模型对这张图中的颜色差很敏感。要判断这种现象是否普遍，可以再换几个种子。合成图的光照、纹理和遮挡都比较简单，真实场景表现需要用真实照片另行验证。

## 换成 Soft Dice 会怎样

一张 64×64 的图里只有一个半径为 4 的小圆，占了 49 个像素。把整张图都判成背景，4096 个像素里就有 4047 个判对了，准确率约为 98.8%。圆却整个漏掉了，前景 IoU 和 Dice 都是 0。

第 4 节用二元交叉熵（BCE）逐像素计算损失，最后取平均。如果想按前景的重叠程度来训练，能直接用第 3 节的 Dice 吗？

假设一行只有两个像素，真值是 `[1, 0]`，模型给出的前景概率是 `[0.6, 0.4]`。按 0.5 划分，两处都判对了，Dice 已经是 1。只要第一个概率不低于 0.5，第二个低于 0.5，不管它们怎么变，Dice 都是 1。这个阈值操作截断了梯度。

Soft Dice 保留了这两个概率。把它们和对应的真值相乘再相加，得到软交集 `0.6 × 1 + 0.4 × 0 = 0.6`。代入 Dice 公式，得分约为 `2 × 0.6 / (0.6 + 0.4 + 1) = 0.6`。

这时，把第一个概率调高、第二个调低，Soft Dice 还能继续提高。训练时就用 `1 − Soft Dice` 作损失。[代码](losses.py)先算出每张图的损失，再对这一批图取平均。

Notebook 第 9 节只换损失函数。两个模型的初始权重相同，读图顺序也一样，都用 Adam 训练 4 轮，预测时都取 0.5 作阈值。图里前两列的圆和矩形位置完全相同。第二列把每个颜色通道的值从 `x` 换成了 `1 − x`。

![六列依次为常规验证、颜色反转、单圆、单矩形、三个圆和小圆。颜色反转后，两种模型都把大量背景判成了前景。](assets/loss_study.png)

*第 9 节练习图　每列取该组第 0 张图。青线勾出真实轮廓，深蓝色是预测前景。图里的 IoU 对应单张图，下表列出每组 64 张图的平均分。图片由本项目在 CPU 上生成。[生成说明](assets/SOURCES.md#选做练习)*

| 验证或挑战组 | 种子 | BCE · IoU | BCE · Dice | Soft Dice · IoU | Soft Dice · Dice |
| --- | ---: | ---: | ---: | ---: | ---: |
| 常规验证 | 2033 | 0.9856 | 0.9927 | 0.9720 | 0.9858 |
| 同一组图反色 | 2033 | 0.1729 | 0.2926 | 0.1859 | 0.3114 |
| 单圆 | 2034 | 0.9669 | 0.9832 | 0.9283 | 0.9626 |
| 单矩形 | 2035 | 0.9962 | 0.9981 | 0.9947 | 0.9973 |
| 三个圆，允许相交 | 2036 | 0.9689 | 0.9842 | 0.9344 | 0.9661 |
| 小圆，前景约占 1.2% | 2037 | 0.9012 | 0.9478 | 0.8034 | 0.8906 |

第二列里，青线外面几乎全是深蓝色。反色后，两个模型都把大片明亮的背景当成了前景。图形的位置和轮廓没变，BCE 这一组的平均 IoU 却从 0.9856 降到 0.1729，Soft Dice 这一组也从 0.9720 降到 0.1859。

最后一列的小圆只有 49 个像素，边上多涂几格，IoU 就会明显下降。训练 4 轮后，用 BCE 训练的模型在小圆组上得分更高。

记下第 9 节表格里 `Tiny circle` 这一行的两个 IoU。把第 4 节的 `epochs` 从 4 改成 8，从训练格开始往下重跑。图下方会显示这次的训练轮数和小圆组的平均分。哪种方法这次分得更准？

<details>
<summary>对照 4 轮和 8 轮的实测结果</summary>

| 训练轮数 | BCE 训练后的小圆平均 IoU | Soft Dice 训练后的小圆平均 IoU |
| --- | ---: | ---: |
| 4 | 0.9012 | 0.8034 |
| 8 | 0.9825 | 0.9994 |

从 4 轮延长到 8 轮，两个模型在小圆组上的平均 IoU 都提高了。第 4 轮领先的是 BCE，到第 8 轮，Soft Dice 追了上来，还超过了 BCE。只给出小圆组的分数，漏掉训练轮数，就很难解释这两次比较为什么会得出相反的结论。

两次都用 Python 3.12、PyTorch 2.16.0 CPU 和同一组种子。换了种子或运行环境，分数可能会变。六组对照数据都不计入第 5 节的测试均值。

</details>

## 怎样把圆和矩形分开标

图 2 里，圆和矩形的交叠处标了一个 1。光看这张二值掩码，已经分不清这个 1 代表圆还是矩形。要把两类分开，得回到生成图形的那一步。

生成器先画圆，再画矩形。只标看得见的部分时，掩码也照这个顺序填。背景留作 0，圆填 1，矩形填 2。这样，矩形盖住圆的地方自然就从 1 变成了 2。

| 要改的地方 | 二值分割 | 三类语义分割 |
| --- | --- | --- |
| 标签 | 浮点数 `[B, 1, H, W]` | 长整型 `[B, H, W]`，每个位置填 0、1 或 2 |
| 最后一层 | 输出 1 个通道 | 输出 3 个通道，各代表一类 |
| 训练 | `BCEWithLogitsLoss` | `CrossEntropyLoss` 直接接收原始分数，内部处理 log-softmax |
| 预测 | sigmoid 后按 0.5 切分 | `logits.argmax(dim=1)`，要看概率时用 `softmax(dim=1)` |

算圆的 IoU 时，把圆当作前景，在整个评估集上分别累加交集和并集的像素数，再用交集总数除以并集总数。矩形和背景也这样算。把各类 IoU 加起来取平均，就得到 mIoU。

假设背景、圆、矩形的 IoU 分别是 0.99、0.60、0.90。三类一起算，mIoU 是 0.83。只算圆和矩形，结果就是 0.75。同一批预测能算出两个平均分，读结果时得留意有没有算上背景。

### 延伸阅读

- 《动手学深度学习》用猫狗照片解释了语义分割和实例分割的区别。读完可以想一想，如果要把两个互相重叠的圆分别数出来，现在这张只记录 0 和 1 的掩码还够用吗？[语义分割和数据集](https://github.com/d2l-ai/d2l-zh/blob/master/chapter_computer-vision/semantic-segmentation-and-dataset.md)
- 对上采样感兴趣，可以看全卷积网络一节，跟着文中的计算过程，看看一个输出像素怎样从附近的输入像素得到数值。[全卷积网络](https://github.com/d2l-ai/d2l-zh/blob/master/chapter_computer-vision/fcn.md)
- 想在照片上叠加多种颜色的标签，可以参考 torchvision 的示例，试着改变掩码的透明度，观察哪些细节更容易看清。[掩码可视化示例](https://github.com/pytorch/vision/blob/main/gallery/others/plot_visualization_utils.py)

## 进阶练习：换成真实图像

回到图 1。假如只需要把宠物从背景里抠出来，猫和狗就可以共用一个前景标签。这时，几何图形实验里学过的二值分割方法就用得上了。

**Oxford-IIIT Pet** 收录了 37 个猫狗品种的照片。我们沿用前面的[三尺度模型](model.py)，在宠物照片上从头训练。想先看看效果，可以直接读[图 9 和图 10](#对照预测和原始标注)。自己训练时再准备数据。[牛津 VGG 数据页](https://www.robots.ox.ac.uk/~vgg/data/pets/)

### 运行 Oxford-IIIT Pet 实验

从牛津官方下载[图像包](https://thor.robots.ox.ac.uk/~vgg/data/pets/images.tar.gz)和[标注包](https://thor.robots.ox.ac.uk/~vgg/data/pets/annotations.tar.gz)，合计约 800 MB。将两者解压到同一个目录，使目录下有 `images/`、`annotations/trimaps/`、`annotations/trainval.txt` 和 `annotations/test.txt`。压缩包的 MD5 可与 [torchvision 数据集定义](https://github.com/pytorch/vision/blob/v0.16.2/torchvision/datasets/oxford_iiit_pet.py)核对。

在仓库根目录打开 PowerShell，把 `$petDir` 改成实际解压目录，再运行下面的命令。统计记录在 `$petDir/results/pet_results.json`，照片预测图在 `$petDir/results/pet_predictions.png`。如果指定了 `--output`，两个文件都会写到指定的目录。

```powershell
$petDir = "$env:LOCALAPPDATA/datawhale-fenge/oxford-pet"
.\.venv\Scripts\python.exe -m geometry_segmentation.pet_experiment --data "$petDir"
```

[数据读取代码](pet_data.py)先检查每张原图和掩码的尺寸，再把两者缩放至 `96×96`。RGB 图像用双线性插值，掩码用最近邻插值保留类别编号。这里多了一类标签，直接把所有非零值当成前景会把整张图都选中。

| 原始标签 | 含义 | 训练和评估方式 |
| --- | --- | --- |
| 1 | 宠物 | 前景 |
| 2 | 背景 | 背景 |
| 3 | 未分类 | 跳过该位置的损失，计算交集、并集和前景总数时也跳过 |

[训练脚本](pet_experiment.py)用种子 `2031` 从官方 `trainval` 中抽取 512 张训练图，用种子 `2032` 从官方 `test` 中抽取 128 张测试图。两个子集互不重叠。训练 8 轮，批量 16，Adam 学习率 `0.003`，推理阈值 `0.5`。先计算每张图有效区域的前景 IoU 和 Dice，再分别取算术平均。

### 对照预测和原始标注

先看图 9 的第二行。狗的腿下面有倒影，模型把倒影也当成狗了吗？先看第二列的标注，再沿着第三列的预测轮廓往下看。第四列把漏分涂成橙色，误分涂成蓝色，灰色部分是标注中未分类的区域。

![第一组实验。第一行的狗轮廓基本贴合，第二行的水面倒影被误分，第三行的波斯猫标注疑似反转。](assets/pet_predictions.png)

*图 9　宠物分割第一组结果（Python 3.13、PyTorch 2.13.0 CPU）。图像与标注来自 Parkhi 等人的 [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)，预测、误差和排图由本项目生成。[样本与许可](assets/SOURCES.md#宠物照片与预测图) · [本次记录](assets/pet_results_py313.json)*

第二行有 344 个背景像素被误判为前景（FP），还有 61 个前景像素被漏掉（FN）。狗脚下的大片蓝色正好盖住了倒影。回想图 5，误分的像素计入并集，却没有给交集增加一个像素。即使模型找到了狗的躯干，这张图的 IoU 也只有 0.3089。

第三行的 IoU 只有 0.0003。这次先别急着改模型。原图四个角都是草地，官方标注却给了前景标签 `1`，猫身中心反而是背景 `2`。这张图可能存在标注错误。我们保留了原始标签，计算平均分时也包含了这个样本。

![第二组实验。暹罗猫的躯干被找到，孟加拉猫与布偶猫的大部分前景被漏掉。](assets/pet_predictions_py312.png)

*图 10　宠物分割第二组结果（Python 3.12、PyTorch 2.16.0 CPU）。照片与标注同样来自 [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)，预测与排图由本项目生成。[样本与许可](assets/SOURCES.md#宠物照片与预测图) · [本次记录](assets/pet_results_py312.json)*

图 10 第三行的 IoU 也接近 0。这里的标注与照片中猫的位置一致，模型却漏掉了全部 2591 个有效前景像素。**图 9 和图 10 的最后一行分数很接近，排查问题时要看的地方却不同。** 前者需要核对标注，后者能从误差图上直接看出大面积漏分。

### 怎样比较两组结果

两次训练使用相同的 512 张训练图和 128 张测试图。每次都将测试图按 IoU 从低到高排序，展示最高分、第 13 名和最低分。因此图 9 和图 10 同一行里的照片可能不同。要比较整体表现，请看下面 128 张图的平均分。两次都用 2 个 CPU 线程，计时从图片读入内存后开始。

| 运行环境 | 训练用时 | 最后一轮训练 BCE | 测试子集 IoU | 测试子集 Dice |
| --- | ---: | ---: | ---: | ---: |
| Python 3.13 · PyTorch 2.13.0 CPU | 35.99 秒 | 0.3296 | 0.5707 | 0.7002 |
| Python 3.12 · PyTorch 2.16.0 CPU | 50.69 秒 | 0.3262 | 0.4116 | 0.5369 |

两次的训练损失相近，测试得分却相差不少。固定种子可以让我们抽到同一组照片，换了运行环境，模型学到的权重仍可能不同。这里同时改变了 Python 和 PyTorch 等软件版本，仅凭这两次实验无法把差异归因到其中某一项。表中的数值只描述本次抽取的测试子集。

两组图都可以随教材离线查看。每张照片的样本名、出处、处理步骤、许可说明和早期复跑记录见[图片来源页](assets/SOURCES.md)。

### 其他练习数据集

| 其他数据集 | 适合练习什么 |
| --- | --- |
| [PASCAL VOC 2012 Segmentation](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) | 从第三章的 VOC 目标框过渡到同系列数据的像素标注。适合继续学多类别语义分割、忽略标签和按类别计算 IoU。用 `torchvision.datasets.VOCSegmentation` 读取。[torchvision 读取文档](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.VOCSegmentation.html) |
| [DUTS](http://saliencydetection.net/duts/) | CVPR 2017 发布的显著目标数据集，提供 10,553 张训练图和 5,019 张测试图以及人工像素标注。适合观察真实背景下的二值预测，前景的含义是显著目标。 |
