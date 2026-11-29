# uvinsdet-ssd300（SSD300绝缘子串定位）

给定一张变电站巡检 RGB 图像，模型输出每串绝缘子的边框。本项目保留 SSD300-VGG16，把 COCO 检测器的主干和形状兼容的检测头参数迁移到单类任务，重新学习背景与绝缘子的分类。

**输入**　300 × 300　·　**模型规模**　23,745,908 个参数　·　**随附权重**　seed 42

## 为什么有些检测头权重可以直接继承

取 SSD 某个特征图位置，设它有 A 个默认框。回归层给每个框输出 4 个坐标偏移，分类层给每个框输出各类分数。旧配方用 ImageNet 特征主干，检测头从随机值开始。在只有 319 张训练图的条件下，本项目从 COCO 的 SSD300 开始，分别处理这两组输出。

| 部位 | 换到绝缘子任务时做什么 | 一个有 4 个默认框的位置 |
|---|---|---|
| 主干与默认框 | 继承 COCO 检测主干，保留原有尺度和长宽比 | 同一个位置继续产生 4 个候选 |
| 回归头 | 在各检测尺度逐项检查张量形状，兼容的权重与偏置直接复制 | 仍输出 4 × 4 = 16 个数，训练从学过的偏移量开始 |
| 分类头 | 新建「背景、绝缘子」两类输出，尺寸不匹配的张量保留新初始化 | 由 4 × 91 个 COCO 输出槽变成 4 × 2 = 8 个数 |

训练代码给已学到纹理和轮廓的主干较小的学习率 **0.0001**，检测头用 **0.001**。同一次更新合并两项损失，取两倍的框回归损失加一倍的分类损失。训练和离线评估也统一了输入归一化，RGB 均值为 0.48235、0.45882、0.40784，各通道标准差为 1/255，输入张量取值为 0～1。推理直接重建两类结构并加载随附权重。[构建与形状筛选](src/insulator_ssd/models.py) · [分组学习率](scripts/train.py#L60) · [训练损失](src/insulator_ssd/engine.py#L32)

**同一种子比较，定位改善了多少？** 使用 seed 42、同一官方测试集（193 张、467 个框），固定 NMS IoU 为 0.55。mAP75 从 **0.22514 升到 0.53041**，mAP50–95 从 **0.29755 升到 0.47296**。前者专看预测框至少覆盖到 IoU 0.75 时的表现。这个对照同时含权重迁移和归一化修订，两项的独立贡献需要另做消融。下面的三种子表则回答新配方自身的波动有多大。[新旧配方逐次记录](results/comparison.json)

## 运行一个样例

在 Python 3.11 环境中运行。将 `photo.jpg` 换成图片路径，推理会生成带框图和结果摘要。

```bash
python -m pip install -r requirements.txt
python scripts/infer.py --checkpoint weights/ssd300-seed42.pth --input photo.jpg --device cpu
```

## 数据与训练决策

UVInsDet 有 591 张图片和 1,415 个绝缘子框。保留官方 193 张测试图，再将其余样本固定划分为 319 张训练图和 79 张验证图。训练和评估都使用 SSD 的 RGB 归一化参数。使用 AdamW 训练 60 轮，固定测试时 NMS 为 0.55。[UVInsDet 数据集 · CC BY 4.0](https://doi.org/10.5281/zenodo.18197601)

| 随机种子 | mAP50 | mAP75 | mAP50–95 | mAR100 |
|---|---:|---:|---:|---:|
| 42 | 0.74366 | 0.53041 | 0.47296 | 0.56788 |
| 43 | 0.76085 | 0.55418 | 0.48010 | 0.56338 |
| 44 | 0.75294 | 0.52667 | 0.47647 | 0.56360 |

三个种子的 mAP50–95 为 **0.47651 ± 0.00357**（均值 ± 样本标准差）。任务只标记绝缘子位置，材料和缺陷类型都不在类别表内。测试集在项目早期用于诊断，这里按固定测试集解释。[逐次原始数值](results/test.csv)

## 从训练到复核

将官方压缩包解到 `data/raw/uvinsdet/`，其下应有 `data/images`、`data/labels` 和 `data/labels_2class`。准备脚本保留负样本，并输出带图像哈希的划分清单。

```bash
python scripts/prepare_uvinsdet.py
python scripts/train.py --seed 42
python scripts/evaluate.py weights/ssd300-seed42.pth --split test --nms-threshold 0.55
```

评估其他种子时，固定数据清单，仅更换训练种子和待评估权重。训练初始化采用 Torchvision 的 SSD300 COCO 权重。[实验配置](configs/uvinsdet_ssd300_final.yaml) · [Torchvision SSD300](https://pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssd300_vgg16.html)

---

**分享缘起**　代码编写、实验运行和结果整理主要由 AI 完成。出于个人兴趣把过程留下来，希望这条迁移学习路线能让相近的小课题少走一点弯路。

## 发布下载

当前整理版提供完整代码包、仓库内随附的模型与结果，以及 SHA256 校验文件。

- [GitHub Releases](https://github.com/xuyu-001/uvinsdet-ssd300/releases)
- [自建 Git Releases](https://git.xuyu001.work/xuyu/uvinsdet-ssd300/releases)
