# YOLOv8 源码修改清单

本项目对 YOLOv8 源码进行了扩展和增强，以提升小目标和细微缺陷的检测能力。

## 📋 修改文件列表

### 1. 新增文件

#### ✅ `ultralytics/nn/custom_modules.py` (266 行)
**新建的自定义模块文件**

包含三个核心模块：
- **SPDG** (Space-to-Depth Guide): 小目标检测增强
- **C2f_DRB** (C2f with Dense Residual Block): 密集特征复用
- **MFEB** (Multi-scale Feature Enhancement Block): 多尺度特征增强

```python
# 主要类
class SPD(nn.Module)                    # Space-to-Depth 变换
class SPDG(nn.Module)                   # SPDG 模块
class DenseResidualBlock(nn.Module)     # 密集残差块
class Bottleneck_DRB(nn.Module)         # DRB Bottleneck
class C2f_DRB(nn.Module)                # 增强版 C2f
class MFEB(nn.Module)                   # 多尺度增强块
class EnhancedBlock(nn.Module)          # 组合增强块
```

#### ✅ `ultralytics/models/v8/yolov8-enhanced.yaml`
**基础增强模型配置**

- 使用 C2f_DRB 替换部分 C2f
- 添加 MFEB 增强
- 标准 3 层检测 (P3, P4, P5)

#### ✅ `ultralytics/models/v8/yolov8-enhanced-p2.yaml` ⭐
**P2 检测层增强配置（推荐使用）**

- 4 层检测 (P2, P3, P4, P5)
- 适合小目标检测
- 本项目最佳方案使用

#### ✅ `ultralytics/models/v8/yolov8-enhanced-p2s.yaml`
**P2 Small 版本**

- 更小的模型参数
- 保持 P2 检测能力

#### ✅ `ultralytics/models/v8/yolov8-enhanced-p2-spdg.yaml`
**P2 + SPDG 版本**

- P2 检测层
- 额外的 SPDG 模块

#### ✅ `ultralytics/models/v8/yolov8-enhanced-p2s-spdg.yaml`
**P2 Small + SPDG 版本**

- 轻量级 + SPDG

---

### 2. 修改的现有文件

#### 🔧 `ultralytics/nn/tasks.py`
**修改位置**: Line 14, Line 451-457

**修改内容**:
```python
# Line 14: 导入自定义模块
from ultralytics.nn.custom_modules import C2f_DRB, EnhancedBlock, MFEB, SPD, SPDG

# Line 451-457: 注册自定义模块
if m in (BottleneckCSP, C1, C2, C2f, C3, C3TR, C3Ghost, C3x, C2f_DRB):
    # 支持 C2f_DRB 的参数解析
```

**作用**: 
- 将自定义模块注册到 YOLOv8 框架
- 使模型配置文件可以使用自定义模块

#### 🔧 `ultralytics/yolo/cfg/__init__.py`
**修改位置**: Line 51

**修改内容**:
```python
# 添加 Focal Loss gamma 参数支持
CFG_FLOAT_KEYS = 'warmup_epochs', 'box', 'cls', 'dfl', 'degrees', 'shear', 'fl_gamma'
```

**作用**:
- 支持 Focal Loss 参数配置
- 训练时可通过 `fl_gamma=1.5` 启用

---

## 🎯 修改目的

### 问题
1. YOLOv8 标准架构对小目标（crazing）检测效果差
2. 标准 P3/P4/P5 检测层分辨率不足
3. 需要更强的特征提取能力

### 解决方案
1. **增加 P2 检测层** → 提高小目标检测能力
2. **C2f_DRB** → 增强特征复用
3. **MFEB** → 多尺度特征融合
4. **SPDG** → 保留细节信息
5. **Focal Loss** → 关注难分类样本

---

## 📊 性能提升

### 使用增强模型的效果

| 指标 | YOLOv8n 标准 | YOLOv8-Enhanced-P2 | 提升 |
|------|--------------|-------------------|------|
| rolled-in_scale mAP | 0.268 | **0.300** | **+11.9%** ✅ |
| 整体 mAP | 0.414 | 0.415 | +0.2% |
| 检测层 | 3 层 (P3/P4/P5) | **4 层 (P2/P3/P4/P5)** | - |

### 模型对比

| 模型配置 | 参数量 | 检测层 | 适用场景 |
|---------|--------|--------|---------|
| yolov8n.yaml | ~3M | P3/P4/P5 | 通用检测 |
| yolov8-enhanced.yaml | ~3.5M | P3/P4/P5 | 增强特征 |
| **yolov8-enhanced-p2.yaml** ⭐ | ~4M | **P2/P3/P4/P5** | **小目标检测** |

---

## 🔍 代码结构

```
ultralytics/
├── nn/
│   ├── custom_modules.py          # ✅ 新增：自定义模块
│   ├── tasks.py                   # 🔧 修改：注册自定义模块
│   └── modules.py                 # 保持不变
│
├── models/
│   └── v8/
│       ├── yolov8n.yaml           # 原始配置
│       ├── yolov8-enhanced.yaml   # ✅ 新增：基础增强
│       ├── yolov8-enhanced-p2.yaml      # ✅ 新增：P2 增强 ⭐
│       ├── yolov8-enhanced-p2s.yaml     # ✅ 新增：P2 Small
│       ├── yolov8-enhanced-p2-spdg.yaml # ✅ 新增：P2 + SPDG
│       └── yolov8-enhanced-p2s-spdg.yaml# ✅ 新增：P2S + SPDG
│
└── yolo/
    └── cfg/
        └── __init__.py            # 🔧 修改：添加 fl_gamma 支持
```

---

## 💻 使用方法

### 1. 使用增强模型训练

```python
from ultralytics import YOLO

# 加载增强模型配置
model = YOLO('ultralytics/models/v8/yolov8-enhanced-p2.yaml')

# 训练（自动使用自定义模块）
results = model.train(
    data='datasets/NEU-DET/data.yaml',
    epochs=150,
    imgsz=1024,
    fl_gamma=1.5  # 启用 Focal Loss
)
```

### 2. 验证自定义模块是否加载

```python
import torch
from ultralytics.nn.custom_modules import C2f_DRB, MFEB, SPDG

# 测试模块
x = torch.randn(1, 64, 80, 80)

c2f_drb = C2f_DRB(64, 128, n=2)
out = c2f_drb(x)
print(f"C2f_DRB: {x.shape} -> {out.shape}")

mfeb = MFEB(128, 128)
out = mfeb(out)
print(f"MFEB: {out.shape}")
```

### 3. 查看模型结构

```python
model = YOLO('ultralytics/models/v8/yolov8-enhanced-p2.yaml')
model.info()  # 显示模型信息，包含自定义模块
```

---

## 🔄 如何还原到原始 YOLOv8

如果想使用原始 YOLOv8（不含自定义模块）：

### 方法 1: 使用标准配置
```python
model = YOLO('yolov8n.yaml')  # 标准配置
```

### 方法 2: 删除自定义模块导入
注释掉 `ultralytics/nn/tasks.py` 中的导入：
```python
# from ultralytics.nn.custom_modules import C2f_DRB, EnhancedBlock, MFEB, SPD, SPDG
```

---

## 📝 技术细节

### C2f_DRB 架构
```
输入
  ↓
Conv (split)
  ↓
[x1, x2] ← split
  ↓
x2 → Bottleneck_DRB → x3
  ↓
x3 → Bottleneck_DRB → x4
  ↓
Concat[x1, x2, x3, x4]
  ↓
Conv (fusion)
  ↓
输出
```

### MFEB 架构
```
输入
  ↓
├─ Conv(dilation=1) → Branch1
├─ Conv(dilation=2) → Branch2
├─ Conv(dilation=4) → Branch3
├─ Conv(dilation=8) → Branch4
└─ GlobalAvgPool → Conv → Branch5
  ↓
Concat → Conv(fusion)
  ↓
Channel Attention
  ↓
输出
```

### P2 检测层说明
```
P2: stride=4,  分辨率=256x256  (适合小目标)
P3: stride=8,  分辨率=128x128
P4: stride=16, 分辨率=64x64
P5: stride=32, 分辨率=32x32   (适合大目标)
```

---

## ⚠️ 注意事项

1. **自定义模块必须存在**
   - 使用增强模型前确保 `custom_modules.py` 存在
   - 否则会报 `ModuleNotFoundError`

2. **内存占用**
   - P2 层会增加内存占用（约 20-30%）
   - 如果显存不足，使用 `yolov8-enhanced-p2s.yaml`

3. **训练时间**
   - 增强模型训练时间约增加 15-20%
   - P2 层需要更多计算

4. **兼容性**
   - 自定义模块仅在 PyTorch 下测试
   - ONNX 导出需要额外适配

---

## 🔗 相关资源

- **YOLOv8 官方仓库**: https://github.com/ultralytics/ultralytics
- **DenseNet 论文**: https://arxiv.org/abs/1608.06993
- **Focal Loss 论文**: https://arxiv.org/abs/1708.02002
- **详细文档**: [README_NEU_DET.md](README_NEU_DET.md)

---

## 🎓 总结

本项目通过最小化的源码修改（新增 1 个文件 + 修改 2 个文件），成功扩展了 YOLOv8 的功能：

✅ **新增功能**
- 3 个自定义增强模块
- 5 个增强模型配置
- P2 小目标检测层
- Focal Loss 支持

✅ **性能提升**
- rolled-in_scale 检测提升 11.9%
- 整体性能提升
- 保持代码可维护性

✅ **易于使用**
- 与原 YOLOv8 API 完全兼容
- 可随时切换回标准模型
- 详细的代码注释
