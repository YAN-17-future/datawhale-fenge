# 几何图形语义分割小实验

给一张有圆和矩形的图片，怎样找出图形覆盖的每个像素？这个实验用 PyTorch 在 CPU 上训练一个三尺度分割网络，再用 IoU 和 Dice 检查它漏掉了哪里。图片和掩码由程序生成，安装依赖后就可以离线练习。

**[阅读图文教程](geometry_segmentation/README.md) · [预览完整 Notebook](geometry_segmentation/geometry_segmentation.ipynb) · [安装与运行](geometry_segmentation/README.md#运行实验) · [六张图的生成位置](geometry_segmentation/README.md#六张图分别在哪一步生成)**

![圆弧边缘的 36 个像素，深蓝色为前景，浅灰色为背景。](geometry_segmentation/assets/mask_alignment.png)

## 第一次运行

1. 在 GitHub 选择 **Code → Download ZIP**，解压整个仓库。Notebook 会用到同目录的 Python 文件。
2. 在同时包含 `geometry_segmentation/`、`tests/` 和 `requirements.txt` 的文件夹打开终端。按[安装说明](geometry_segmentation/README.md#运行实验)准备环境。
3. 在终端运行 `python -m notebook geometry_segmentation/geometry_segmentation.ipynb`。在浏览器顶部选择 **Run → Run All Cells**，中文界面选择 **运行 → 运行所有单元格**。
4. 第 5 节给出 64 张测试图的平均分，第 6 节展示一张成功预测和一张失败预测，第 7 节可以自己改对比度。改好当前格后按 **Shift + Enter** 重新执行。

## 在哪里看结果

刚打开 Notebook 就能看到图，是因为文件保存了上一次执行的输出。**要看自己刚跑出的预测，打开第 6 节，或在本地打开 `geometry_segmentation/outputs/prediction_comparison.png`。** 重新执行该格会更新同名图片，可以通过文件的修改时间核对。

| 想看什么 | 在哪里找 | 什么时候更新 |
| --- | --- | --- |
| 教程中的六张示例图 | [geometry_segmentation/assets/](geometry_segmentation/assets/) | 随仓库提供，做练习时保留原图供对照 |
| 自己生成的六张 PNG | `geometry_segmentation/outputs/` | 每次执行对应绘图格时写入，本地生成 |
| 训练损失和验证曲线 | Notebook 第 4 节，`outputs/training_curves.png` | 完成训练并执行画曲线的单元格后 |
| 测试集平均 IoU、Dice | Notebook 第 5 节的 `Held-out test` 输出 | 用训练好的模型评估后 |
| 包含代码和输出的完整副本 | `geometry_segmentation/outputs/geometry_segmentation.ipynb` 或同名 `.html` | [执行对应导出命令](geometry_segmentation/README.md#保存完整运行结果)后 |

## 代码和资料在哪里

| 想做什么 | 文件位置 |
| --- | --- |
| 改样本数量、随机种子、训练轮数或对比度 | [Notebook](geometry_segmentation/geometry_segmentation.ipynb) 第 1、4、7 节 |
| 看圆和矩形怎样变成掩码 | [shapes.py](geometry_segmentation/shapes.py) |
| 看三尺度网络和跳跃连接 | [model.py](geometry_segmentation/model.py) |
| 看 IoU、Dice 的计算和手算例 | [metrics.py](geometry_segmentation/metrics.py) · [test_metrics.py](tests/test_metrics.py) |
| 改插图配色、标注或排版 | [figures.py](geometry_segmentation/figures.py) |
| 查安装依赖、检查数据生成和指标 | [requirements.txt](requirements.txt) · [tests/](tests/) |
| 选做真实照片分割 | [Oxford-IIIT Pet 教程](geometry_segmentation/README.md#运行-oxford-iiit-pet-实验) · [数据读取](geometry_segmentation/pet_data.py) · [训练与评估](geometry_segmentation/pet_experiment.py) |

几何图形的原图和掩码在内存中生成。只有选做宠物照片实验才需要下载数据。宠物实验默认把结果放在所选数据目录的 `results/` 下。
