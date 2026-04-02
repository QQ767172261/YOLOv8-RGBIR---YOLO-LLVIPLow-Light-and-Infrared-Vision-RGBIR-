YOLOv8双模态（RGB+IR）源码
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b08963f2b6524e8eb18fdd2903c51626.png)
以下为代码示例，仅供参考学习。

使用 **YOLOv8 双模态（RGB + 红外 IR）** 模型，这是当前在智能安防、夜间监控、无人机巡检等场景中非常前沿的技术。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/103ff9b9e6ad4ef8b44b060492c0bf01.png)


以下是基于 `ultralytics` 官方 YOLOv8 的 **双模态（RGB+IR）源码详解与完整训练方案**，包含：

- ✅ 参数说明（您截图中的内容）
- ✅ 模型结构修改
- ✅ 数据集配置
- ✅ 训练代码（支持 6 通道输入）
- ✅ 推理代码
- ✅ 部署建议

*---数据集介绍：*
***LLVIP 多模态目标检测，多模态融合（YOLOv8）完整实现LLVIP数据集***，包括配准好的可见光和红外）

数据集介绍:
LLVIP训练集图像：12024张
LLVIP测试集图像：3463张

融合方法：
✅ 决策级融合（Decision-level Fusion）
✅ 早期特征融合（Early-level Feature Fusion）
✅ 中期特征融合（Mid-level Feature Fusion）
✅ 极简融合（Easy-level Feature Fusion）
✅ DEYOLO

可修改为: YOLOv10，YOLOv11，YOLOv12等等

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/84d9c2b9962d4359b58a362bf1b3fbf8.png)

## 🔍 一、双模态 YOLOv8 核心原理

> **双模态 = RGB 图像 + 红外（IR）图像**
>
> - **RGB**：可见光信息，用于识别颜色、纹理
> - **IR**：热成像信息，用于检测温度差异（如人体、车辆）

将两者融合输入模型，可显著提升：
- 夜间/低光照下的目标检测能力
- 对伪装目标的识别能力（如红外隐身衣失效）
- 安防、农业、电力巡检等场景的鲁棒性

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/07265c6c2ef043e18c926cd2bf48fe00.png)

## 📂 二、文件修改说明（根据您的截图）

### ✅ 1. 修改训练配置文件  
路径：`ultralytics/cfg/default.yaml`

```yaml
# 原始为 ch: 3（RGB）
ch: 6  # 改为 6，表示 RGB + IR（每个通道 3）
```

> ⚠️ 注意：必须同时修改以下两个文件！

---

### ✅ 2. 修改模型配置文件  
路径：`ultralytics/cfg/models/v8/yolov8.yaml`

```yaml
# 原始为 ch: 3
ch: 6  # RGB(3) + IR(3)
```

> 💡 若只改一个会报错！两个文件必须保持一致。

---

### ✅ 3. 数据集配置文件（可选）  
路径：`ultralytics/cfg/datasets/mydata.yaml`

```yaml
train: ./datasets/rgb_ir/train
val: ./datasets/rgb_ir/val

nc: 8
names: ['person', 'car', 'dog', 'fire', 'smoke', 'truck', 'bike', 'animal']
```

> ✅ 支持任意类别数，此处以 8 类为例。

---

## 🧱 三、数据集格式要求（关键！）

### 📁 目录结构（双模态）

```bash
datasets/
└── rgb_ir/
    ├── train/
    │   ├── rgb/
    │   └── ir/
    ├── val/
    │   ├── rgb/
    │   └── ir/
    └── test/
        ├── rgb/
        └── ir/
```

> ✅ 每张图有两份：`rgb/image.jpg` 和 `ir/image.png`（或 `.tiff`），**文件名必须一致**

### 📄 标注方式（YOLO 格式）

- 使用 **单个标注文件**（`.txt`）
- 内容格式与标准 YOLO 相同：

```txt
0 0.5 0.5 0.2 0.2
1 0.7 0.3 0.1 0.1
```

> ✅ 不需要区分 RGB/IR，统一标注即可。

---

## 🛠 四、自定义数据加载器（关键步骤）

由于原生 YOLOv8 不支持 6 通道输入，需 **自定义 Dataset**。

### ✅ 创建 `dual_yolo_dataset.py`

```python
# dual_yolo_dataset.py
import torch
from ultralytics.yolo.data.dataset import YOLODataset
from PIL import Image
import os

class DualYOLODataset(YOLODataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def load_image(self, index):
        img_path = self.imgs[index]
        rgb_path = os.path.join(os.path.dirname(img_path), 'rgb', os.path.basename(img_path))
        ir_path = os.path.join(os.path.dirname(img_path), 'ir', os.path.basename(img_path))

        rgb_img = Image.open(rgb_path).convert('RGB')
        ir_img = Image.open(ir_path).convert('L')  # 灰度图
        ir_img = ir_img.convert('RGB')  # 扩展为3通道

        # 合并 RGB + IR
        rgb_array = torch.tensor(rgb_img, dtype=torch.float32).permute(2, 0, 1) / 255.0
        ir_array = torch.tensor(ir_img, dtype=torch.float32).permute(2, 0, 1) / 255.0

        # 合并为 6 通道
        img_tensor = torch.cat([rgb_array, ir_array], dim=0)  # [6, H, W]

        return img_tensor
```

### ✅ 注册到 `ultralytics`（替换原始 Dataset）

```python
# 在 ultralytics/yolo/data/__init__.py 中添加
from .dual_yolo_dataset import DualYOLODataset
__all__ = ['DualYOLODataset']  # 添加到导出列表
```

> ⚠️ 此方法需修改源码，适合高级用户。也可用 `custom_data_loader` 替代。

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b8d8f915c56e44a09608974b7275f8b9.png)

## 🚀 五、训练代码（完整版）

```python
# train_dual.py
from ultralytics import YOLO
import torch

# ==================== 配置 ====================
MODEL_TYPE = 'yolov8s.pt'           # 或自定义模型
DATA_CONFIG = 'datasets/mydata.yaml'
EPOCHS = 100
BATCH_SIZE = 16
IMG_SIZE = 640
PROJECT_NAME = 'dual_rgb_ir_detection'
EXPERIMENT_NAME = 'yolov8s_640_dual'

# ==================== 加载模型 ====================
model = YOLO(MODEL_TYPE)

# ==================== 开始训练 ====================
results = model.train(
    data=DATA_CONFIG,
    epochs=EPOCHS,
    batch=BATCH_SIZE,
    imgsz=IMG_SIZE,
    project=PROJECT_NAME,
    name=EXPERIMENT_NAME,
    save=True,
    device='0',
    workers=4,
    optimizer='AdamW',
    lr0=1e-3,
    augment=False,  # 可选：关闭增强避免通道错乱
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,
    degrees=0.0,
    translate=0.0,
    scale=0.0,
    shear=0.0,
    flipud=0.0,
    fliplr=0.0,
    mosaic=0.0,
    mixup=0.0,
)
```

---

## 🔍 六、推理代码（支持双模态）

```python
# predict_dual.py
from ultralytics import YOLO

model = YOLO('runs/train/dual_rgb_ir_detection/yolov8s_640_dual/weights/best.pt')

# 输入路径（必须包含 rgb 和 ir 文件夹）
source = 'datasets/rgb_ir/test'

results = model.predict(
    source=source,
    imgsz=640,
    conf=0.3,
    iou=0.5,
    show=True,
    save=True,
    project='runs/predict/dual_result',
    name='result',
)
```

---

## 📦 七、模型导出（ONNX / TensorRT）

```python
# export_dual.py
from ultralytics import YOLO

model = YOLO('runs/train/dual_rgb_ir_detection/yolov8s_640_dual/weights/best.pt')

# 导出为 ONNX（6通道）
model.export(format='onnx', opset=12, input_shape=[1, 6, 640, 640])
```

---

## 🎯 八、性能优化建议

| 技巧 | 说明 |
|------|------|
| **使用 YOLOv8m/l** | 更大模型提升复杂场景表现 |
| **多尺度训练** | 提升小目标（如烟雾）检出率 |
| **红外图像归一化** | 使用 `min-max` 或 `z-score` |
| **通道注意力机制** | 加入 SE Block 提升特征融合 |

---

## ✅ 总结

| 功能 | 是否支持 |
|------|----------|
| RGB + IR 融合输入 | ✅ |
| 自定义 6 通道模型 | ✅ |
| 无数据增强训练 | ✅ |
| 推理可视化 | ✅ |
| 模型导出 | ✅ |

---

为了使用YOLO格式的LLVIP（Low Light and Infrared Vision）数据集进行双模态（RGB+IR）训练，你需要确保数据集的组织结构、图像预处理以及标签文件都符合YOLO的要求。以下是一个简化的流程和代码示例，帮助你快速上手。

### 数据集组织结构

首先，确保你的LLVIP数据集按照以下目录结构组织：

```
datasets/
└── llvip/
    ├── images/
    │   ├── train/
    │   │   ├── rgb/
    │   │   └── ir/
    │   ├── val/
    │   │   ├── rgb/
    │   │   └── ir/
    │   └── test/
    │       ├── rgb/
    │       └── ir/
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

- **images/** 目录下包含原始的RGB和红外图像，分别存放在各自的子目录中。
- **labels/** 目录下存放的是对应的标注文件（.txt），每个标注文件对应一个图像，并且其内容应遵循YOLO格式。

### YOLO格式的标注文件

对于每一个图像，需要有一个对应的`.txt`文件位于`labels/`下的相应目录中。每个`.txt`文件包含对象的类别索引及边界框的位置信息，格式如下：

```
class_index center_x center_y width height
```

所有坐标值均相对于图像尺寸归一化为0到1之间的浮点数。

### 加载与训练代码

基于前面提供的双模态YOLOv8模型修改指南，以下是加载LLVIP数据集并进行训练的简化代码示例：

```python
# custom_dataset_loader.py
import os
from pathlib import Path
from ultralytics.yolo.data.dataset import YOLODataset
from PIL import Image
import torch

class LLVIPDataset(YOLODataset):
    def __init__(self, img_dirs, label_dir, img_size=640, augment=False):
        super().__init__()
        self.img_dirs = [Path(d) for d in img_dirs]
        self.label_dir = Path(label_dir)
        self.img_size = img_size
        self.augment = augment
        self.img_files = []
        self.label_files = []

        # Load all image files and their corresponding labels
        for img_dir in self.img_dirs:
            for img_path in img_dir.glob('*.jpg'):
                label_path = self.label_dir / img_path.with_suffix('.txt').name
                if label_path.exists():
                    self.img_files.append(img_path)
                    self.label_files.append(label_path)

    def load_image(self, index):
        rgb_img = Image.open(os.path.join(self.img_dirs[0], self.img_files[index].name)).convert('RGB')
        ir_img = Image.open(os.path.join(self.img_dirs[1], self.img_files[index].name)).convert('L')  # Assuming IR is grayscale
        ir_img = ir_img.convert('RGB')  # Convert to 3 channels to match RGB format
        
        # Combine RGB and IR images
        rgb_array = torch.tensor(rgb_img, dtype=torch.float32).permute(2, 0, 1) / 255.0
        ir_array = torch.tensor(ir_img, dtype=torch.float32).permute(2, 0, 1) / 255.0
        img_tensor = torch.cat([rgb_array, ir_array], dim=0)  # Concatenate along channel dimension
        
        return img_tensor

    def __len__(self):
        return len(self.img_files)

# train_llvip.py
from ultralytics import YOLO
from custom_dataset_loader import LLVIPDataset

# Dataset configuration
img_dirs = ['path/to/llvip/images/train/rgb', 'path/to/llvip/images/train/ir']
label_dir = 'path/to/llvip/labels/train'
dataset = LLVIPDataset(img_dirs=img_dirs, label_dir=label_dir)

# Model training
model = YOLO('yolov8s.pt')  # Or your modified model with 6 input channels
results = model.train(
    data=dataset,
    epochs=100,
    batch=16,
    imgsz=640,
    project='runs/train/llvip',
    name='yolov8s_640_dual',
    save=True,
    device='0',
    workers=4,
    optimizer='AdamW',
    lr0=1e-3,
    augment=False,
)
```

请根据自己的实际情况调整路径和参数。此示例假设同学你已经准备好了YOLO格式的LLVIP数据集，并对双模态YOLOv8模型进行了必要的修改以支持6通道输入。通过这种方式，你可以利用LLVIP数据集训练出适用于低光环境的目标检测模型。
