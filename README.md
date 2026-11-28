# 绝缘子串定位 · SSD300 迁移学习

给定一张变电站巡检 RGB 图像，模型输出每串绝缘子的边框。本项目保留 SSD300-VGG16，把 COCO 检测器的主干和形状兼容的检测头参数迁移到单类任务，重新学习背景与绝缘子的分类。

**输入**　300 × 300　·　**模型规模**　23,745,908 个参数　·　**随附权重**　seed 42

## 优化落在检测头的初始化上

原配方从 ImageNet 主干开始训练，检测头随机初始化。这里改从已经学过框定位的 COCO SSD300 开始，为“背景／绝缘子”新建两类检测头。加载时逐个检查张量形状，匹配的框回归权重直接迁移，输出维度改变的分类层重新学习。主干以 0.0001、检测头以 0.001 微调。[模型构建与权重筛选](src/insulator_ssd/models.py#L7) · [分组学习率](scripts/train.py#L60)

固定 seed 42、同一批 193 张测试图和 NMS 0.55，原配方的 mAP50–95 为 0.29755，迁移配方为 0.47296，提高 **17.54 个百分点**。这轮实验也统一了训练与评估的图像归一化，所以差值反映整套修订的效果。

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
