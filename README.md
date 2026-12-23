# 几何图形语义分割小实验

给图里的圆画一个外接框，四个角上还留着背景。要是想沿着圆弧把它抠出来，模型就得逐个像素判断哪些地方属于圆。这就是本节要动手做的语义分割。

**[图文教程](geometry_segmentation/README.md) · [完整 Notebook](geometry_segmentation/geometry_segmentation.ipynb) · [安装与运行](geometry_segmentation/README.md#运行实验) · [离线导出](geometry_segmentation/README.md#保存完整运行结果) · [六张基础实验图](geometry_segmentation/README.md#六张图分别在哪一步生成) · [BCE 与 Soft Dice](geometry_segmentation/README.md#换成-soft-dice-会怎样) · [真实照片分割](#换成真实照片会怎样) · [图片出处](geometry_segmentation/assets/SOURCES.md)**

![圆弧边缘的 36 个像素，深蓝色为前景，浅灰色为背景。](geometry_segmentation/assets/mask_alignment.png)

*图 1　把白框里的 36 个像素放大，就能看见圆弧在掩码里是什么样子。图由本实验 Notebook 第 1 节生成。*

学过卷积、跑过《动手学 CV》第二章的分类示例，就可以做这个实验。训练步骤和第二章一样，图像和掩码都在本地生成，用 CPU 就能跑。

基础实验训练 4 轮，到第 8 节结束。选择“运行所有单元格”时，第 9 节还会从头训练 4 轮。这回换用 Soft Dice，看看同一个小圆，两次预测的边缘差在哪儿。

## 第一次运行

1. 在 GitHub 选择 **Code → Download ZIP**，解压整个仓库。Notebook 会用到同目录的 Python 文件。
2. 在能看到 `geometry_segmentation/`、`tests/` 和 `requirements.txt` 的目录打开终端。按[安装说明](geometry_segmentation/README.md#运行实验)创建 Python 3.12 环境，安装依赖并运行测试。遇到下载问题，见 [pip 找不到 torch 怎么办](geometry_segmentation/README.md#pip-找不到-torch-怎么办)。
3. 在 Windows PowerShell 里用 `.\.venv\Scripts\python.exe -m notebook geometry_segmentation/geometry_segmentation.ipynb` 打开实验。若已经激活环境，把开头的 `.\.venv\Scripts\python.exe` 换成 `python`。
4. 在 Jupyter 里选 **Run → Run All Cells**（运行 → 运行所有单元格）。页面可能马上跳到第 10 节。等第 9 节图下出现本次的“选做实验完成”和时间，再按 **Ctrl + S**。只跑基础实验时，看第 7 节图下的“基础实验完成”。[怎样看进度](geometry_segmentation/README.md#跑一次完整实验)
5. 第 5 节给出 64 张图的测试均值。看完第 6 节的成功和失败预测，可以在第 7 节改对比度，按 **Shift + Enter** 重跑这一格。第 9 节把同一张图反色，第 10 节留了一道多类别思考题。

## 在哪里看结果

想把刚跑完的结果发给同学？保存 Notebook 后，在仓库根目录另开一个 PowerShell 窗口，运行 `.\.venv\Scripts\python.exe -m geometry_segmentation.export_html`。只做基础实验时在末尾加 `--basic`。把 `geometry_segmentation/outputs/` 下生成的 HTML 发给对方即可，图片和公式都能离线查看。

刚打开 Notebook 就能看到图，是因为文件保存了上一次执行的输出。**要看自己刚跑出的预测，打开第 6 节，或在本地打开 `geometry_segmentation/outputs/prediction_comparison.png`。** 重新执行该格会更新同名图片，可以通过文件的修改时间核对。

| 想看什么 | 在哪里找 | 什么时候更新 |
| --- | --- | --- |
| 基础实验的六张示例图 | [geometry_segmentation/assets/](geometry_segmentation/assets/) | 随仓库提供，做练习时保留原图供对照 |
| 自己生成的实验图 | `geometry_segmentation/outputs/` | 每次运行绘图单元格时更新对应的图片 |
| 训练损失和验证曲线 | Notebook 第 4 节，`outputs/training_curves.png` | 完成训练并执行画曲线的单元格后 |
| 测试集平均 IoU、Dice | Notebook 第 5 节的 `Held-out test` 输出 | 用训练好的模型评估后 |
| BCE 和 Soft Dice 在六组图上的表现 | 第 9 节的表格和 `outputs/loss_study.png`（[随书示例](geometry_segmentation/assets/loss_study.png)） | 运行最后一个代码格后更新。图中标的是单张得分，图下比较的是小圆组的平均 IoU |
| 离线阅读的网页 | `outputs/geometry_segmentation.html` 或 `outputs/geometry_segmentation-basic.html` | [导出已保存的结果](geometry_segmentation/README.md#保存完整运行结果)时更新，默认不重跑训练 |
| 带输出的 Notebook 副本 | `outputs/geometry_segmentation.ipynb` | [从头运行并另存一份](geometry_segmentation/README.md#从头运行并另存一份)后生成 |

## 代码和资料在哪里

| 想做什么 | 文件位置 |
| --- | --- |
| 查实验设计和各步学习目标 | [学习路线与原始实施计划](docs/plans/2026-12-18-geometry-segmentation.md) · [论文与代码参考](docs/plans/2026-12-18-geometry-segmentation.md#论文与代码参考) |
| 改样本数量、随机种子、训练轮数或对比度 | [Notebook](geometry_segmentation/geometry_segmentation.ipynb) 第 1、4、7 节 |
| 看圆和矩形怎样变成掩码 | [shapes.py](geometry_segmentation/shapes.py) |
| 看三尺度网络和跳跃连接 | [model.py](geometry_segmentation/model.py) |
| 看 IoU、Dice 的计算和手算例 | [metrics.py](geometry_segmentation/metrics.py) · [test_metrics.py](tests/test_metrics.py) |
| 比较 BCE 和 Soft Dice，检查模型梯度 | [Soft Dice 实现](geometry_segmentation/losses.py) · [模型与损失测试](tests/test_model.py) |
| 改插图配色、标注或排版 | [figures.py](geometry_segmentation/figures.py) |
| 排查权重没有更新的原因 | [训练检查](geometry_segmentation/training_checks.py) · [测试用例](tests/test_training_checks.py) · [排查方法](geometry_segmentation/README.md#怎样判断权重真的更新了) |
| 检查运行环境、数据、指标和 Notebook | [依赖](requirements.txt) · [单元测试](tests/) · [推送和拉取请求的自动检查](.github/workflows/test.yml) |
| 核对自己跑出的结果 | [CPU 复测记录（2026-12-23）](docs/reports/2026-12-23-cpu.md)，含合成数据、反色实验和宠物照片的分项结果 |
| 查离线导出和网页检查 | [导出脚本](geometry_segmentation/export_html.py) · [导出测试](tests/test_export_html.py) |
| 选做真实照片分割 | [Oxford-IIIT Pet 教程](geometry_segmentation/README.md#运行-oxford-iiit-pet-实验) · [数据读取](geometry_segmentation/pet_data.py) · [训练与评估](geometry_segmentation/pet_experiment.py) |
| 查找外部插图和实验图的出处 | [图片来源、使用说明和原图链接](geometry_segmentation/assets/SOURCES.md) |

## 换成真实照片会怎样

先看第二行。狗站在水里，脚下有一片倒影。对照真实掩码和预测掩码，能看出模型把哪一部分也算成了狗吗？

![Oxford-IIIT Pet 三组结果。第一行轮廓基本吻合，第二行误分了倒影，第三行的原始标注疑似前景背景颠倒。](geometry_segmentation/assets/pet_predictions.png)

*图 2　同一网络在宠物照片上从头训练后的预测。左起为原图、真实掩码、预测掩码和误差图。橙色表示漏分，蓝色表示误分，灰色像素不计分。照片和标注来自 [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)，预测与排图由本项目生成。[样本与许可](geometry_segmentation/assets/SOURCES.md#宠物照片与预测图)*

第二行蓝色区域大多落在倒影上。第三行还藏着另一类问题，建议把第二列的掩码与猫的轮廓对照一下。[两次训练的结果与分析](geometry_segmentation/README.md#对照预测和原始标注)里保留了这两组图。浏览示例无需下载数据，自己训练时再按[宠物实验说明](geometry_segmentation/README.md#运行-oxford-iiit-pet-实验)准备照片和标注。
