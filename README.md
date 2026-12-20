# 几何图形语义分割小实验

用 PyTorch 在 CPU 上训练一个小网络，找出圆和矩形覆盖的每个像素。图片和掩码由程序生成，装好 Python 依赖后就可以离线练习。

![圆弧边缘的 36 个像素，深蓝色为前景，浅灰色为背景。](geometry_segmentation/assets/mask_alignment.png)

**先看讲解**　[图文教程](geometry_segmentation/README.md)从上图的 36 个像素讲到网络结构和训练曲线。[带运行结果的 Notebook](geometry_segmentation/geometry_segmentation.ipynb) 里有两道动手练习，分别修改一个像素和一张图的对比度。

**自己运行**　用 GitHub 的 **Code → Download ZIP** 下载整个仓库并解压，或者用 Git 克隆。Notebook 会导入同目录的 Python 文件。打开同时包含 `geometry_segmentation`、`tests` 和 `requirements.txt` 的文件夹，在这里打开终端，按[运行实验](geometry_segmentation/README.md#运行实验)操作。

**换成真实照片**　完成几何图形实验后，可以选做 [Oxford-IIIT Pet 分割](geometry_segmentation/README.md#运行-oxford-iiit-pet-实验)。这部分需要另外下载数据。
