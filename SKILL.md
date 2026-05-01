---
name: img-to-dxf
description: |
  将 JPG/PNG 图像转换为分图层 DXF 矢量描图底稿。
  支持两种图像类型：
  1. 彩色规划图/总平面图 — HSV 颜色分割，输出 AI_DONE/AI_REF/MANUAL 图层
  2. 黑白工程草图/线稿 — 边缘检测 + Hough 变换，输出 SKETCH_* 图层
  兼容 AutoCAD 2008+（R12 格式）。
  适用场景：教学描图练习、规划底图准备、彩色效果图矢量化、工科草图矢量化。
  当用户提到"描图"、"图片转DXF"、"JPG转CAD"、"矢量化"、"底图转CAD"、
  "trace image"、"vectorize"、"彩色图转线稿"、"草图转CAD" 时使用。
argument-hint: '<图像路径> [--output <输出.dxf>] [--fine]'
allowed-tools: 'Read, Bash, Write'
metadata:
  author: April
  title: 图像转 DXF
  description_zh: 图像转分图层 DXF 描图底稿（彩色规划图 + 黑白工程草图）
  version: 2.0.0
  license: MIT
---

# 图像转 DXF 描图底稿

## Usage

```bash
/img-to-dxf "<图像路径>" [--output <输出.dxf>] [--fine]
```

## 能力边界

### 路径 A：彩色规划图（HSV 颜色分割）

**高完成度（AI_DONE，可直接用）**：场地边界、水体、绿地、树木

**参考描图（AI_REF，需人工收口）**：建筑轮廓、道路/铺装——比从零描快，但不是施工精度

优化目标：彩色总平面图、规划汇报图。深色系渲染图或航拍影像可能需要微调参数。

### 路径 B：黑白工程草图（边缘检测 + Hough 变换）

**检测能力**：直线段（零件边缘）、圆（孔位φ标注对应的圆）、闭合轮廓（零件主形状）

**图层输出**：SKETCH_OUTLINE（主轮廓）/ SKETCH_LINE（直线）/ SKETCH_CIRCLE（圆）/ SKETCH_DETAIL（小特征）/ SKETCH_REF（全部原始轮廓参考）

**已知限制**：手绘线条断续和纸张纹理会导致部分误检；标注文字会作为小特征出现在 SKETCH_DETAIL 层；效果与草图质量强相关

### 通用限制

- `.dwg` 文件 → 提示用户在 CAD 中「另存为 → DXF」
- 施工级精确重建 → 建议手工绘制

**已验证优于 Inkscape 白描路线**：用户亲测确认，Inkscape 多次扫描产生的节点过密、图层无语义区分，不如本方案。

## 工作流程

### 第一步：确认输入

从 `$ARGUMENTS` 中解析：

- **图像路径**（必需）：JPG/PNG 格式
- **--output**：可选，指定输出 DXF 路径。若省略，自动以源文件名生成（如 `总平面图.jpg` → `总平面图_trace.dxf`），保存在当前工作目录
- **--fine**：可选，启用精细模式（处理分辨率 2200px，轮廓抽稀更弱，文件更大但细节更多）

用 Read 读取图片查看内容，确认图像类型并决定处理路径：

1. **彩色规划图**（有明显颜色区分的绿地、水体、建筑等）→ 走**路径 A**（第三步起）
2. **黑白工程草图/线稿**（铅笔/墨水手绘，白纸黑线，有标注尺寸）→ 走**路径 B**（跳到「黑白草图路径」）
3. 如果是 `.dwg` 文件 → 提示：当前工具处理光栅图像，不读取 DWG。请在 CAD 软件中使用「另存为 → DXF」

### 第二步：检查依赖（不可跳过）

**必须先执行此步再运行转换脚本**，将检查结果展示给用户：

```bash
python -c "import ezdxf, PIL, numpy, scipy, matplotlib; print('依赖已就绪')" 2>&1
```

- 输出 `依赖已就绪` → 继续第三步
- 报 `ModuleNotFoundError` → 提示安装后重试：

```bash
pip install ezdxf pillow numpy scipy matplotlib
```

### 第三步：运行矢量化

基础模式：
```bash
python .claude/skills/img-to-dxf/vectorize_siteplan_to_dxf.py \
  --input "<图像路径>" \
  --output "<临时_raw.dxf>" \
  --dxf-version R12 \
  --max-dim 1600 \
  --preview "<预览图路径>"
```

精细模式（用户指定 `--fine`）：
```bash
python .claude/skills/img-to-dxf/vectorize_siteplan_to_dxf.py \
  --input "<图像路径>" \
  --output "<临时_raw.dxf>" \
  --dxf-version R12 \
  --max-dim 2200 \
  --simplify-factor 0.6 \
  --preview "<预览图路径>"
```

脚本输出包含裁切范围、处理比例、各图层实体数量。将统计展示给用户。

**必须使用 `--dxf-version R12`**：ezdxf 即使指定旧版本仍可能写入 MLEADERSTYLE 对象，R12 是 AutoCAD 2008 唯一稳定兼容的格式。

### 第四步：重组图层为描图工作版

```bash
python .claude/skills/img-to-dxf/prepare_trace_workboard.py \
  --input "<临时_raw.dxf>" \
  --output "<输出路径>"
```

此步将原始图层重映射为三组：

- `AI_DONE_BOUNDARY` / `AI_DONE_WATER` / `AI_DONE_GREEN` / `AI_DONE_TREE` — 可直接使用
- `AI_REF_BUILDING` / `AI_REF_ROAD` — 参考描图层
- `MANUAL_BUILDING` / `MANUAL_ROAD` / `MANUAL_NOTE` — 预留手工图层（空）

### 第五步：建筑参考轮廓规整（推荐）

询问用户是否需要对建筑轮廓做正交化处理（直线拟合、规整折角、过滤误识别碎块）。

如果需要：
```bash
python .claude/skills/img-to-dxf/regularize_building_reference_dxf.py \
  --input "<第四步输出>" \
  --output "<建筑规整版.dxf>" \
  --source-image "<原始图像路径>"
```

处理内容：
- 原始建筑参考层备份为 `AI_REF_BUILDING_RAW`
- 对每个建筑多边形做 RDP 简化 → 主轴检测 → 正交化重建
- 用原图做屋顶像素真实性过滤，删除误识别碎块

### 第六步：道路参考优化（可选）

询问用户是否需要道路优化。如果需要，分两小步：

**6a. 道路重提取**（从原图重新提取，比修改旧轮廓更准）：
```bash
python .claude/skills/img-to-dxf/regularize_road_reference_dxf.py \
  --input "<第五步输出或第四步输出>" \
  --output "<道路规整版.dxf>" \
  --source-image "<原始图像路径>" \
  --preview "<道路预览.png>"
```

**6b. 道路碎块清理**（删除面积过小的干扰块）：
```bash
python .claude/skills/img-to-dxf/cleanup_road_reference_dxf.py \
  --input "<道路规整版.dxf>" \
  --output "<最终输出.dxf>" \
  --source-image "<原始图像路径>" \
  --min-area 700 \
  --preview "<清理预览.png>"
```

### 第七步：输出结果

将最终文件路径和图层统计整理后展示给用户，格式如下：

```text
---
**转换结果：`<输出文件名>`**

格式：DXF R12 / AC1009（兼容 AutoCAD 2008+）

**可直接使用的图层（AI_DONE）：**
- AI_DONE_BOUNDARY：场地边界（X 个实体）
- AI_DONE_WATER：水体（X 个实体）
- AI_DONE_GREEN：绿地（X 个实体）
- AI_DONE_TREE：树木（X 个实体）

**描图参考层（AI_REF，建议手工精描）：**
- AI_REF_BUILDING：建筑参考轮廓（X 个实体）
- AI_REF_ROAD：道路参考（X 个实体）

**手工图层（MANUAL，预留空层）：**
- MANUAL_BUILDING / MANUAL_ROAD / MANUAL_NOTE

**使用建议：**
1. 在 AutoCAD 中打开 DXF，按图层控制各要素显示
2. AI_DONE_* 图层可直接作为底图使用
3. 在 MANUAL_BUILDING 和 MANUAL_ROAD 上沿 AI_REF_* 参考线手工精描
4. 坐标为图像像素坐标，如需真实比例需按图上比例尺校正
---
```

## 路径 B：黑白草图工作流

当第一步识别图像为黑白工程草图时，走此路径。**不经过**第三步到第六步的彩色管线。

### B-1：检查依赖

```bash
python -c "import ezdxf, cv2, numpy, PIL, matplotlib; print('依赖已就绪')" 2>&1
```

缺少 `cv2` 时安装：

```bash
pip install opencv-python
```

### B-2：运行草图矢量化

```bash
python .claude/skills/img-to-dxf/vectorize_sketch_to_dxf.py \
  --input "<图像路径>" \
  --output "<输出.dxf>" \
  --dxf-version R12 \
  --max-dim 1600 \
  --preview "<预览图.png>"
```

可调参数（按需传递）：
- `--threshold-block-size 25`：自适应阈值块大小，纸张纹理重时增大
- `--min-line-length 30`：最短线段长度
- `--min-circle-radius 5` / `--max-circle-radius 100`：圆检测半径范围
- `--min-contour-area 500`：最小轮廓面积，噪点多时增大

### B-3：输出结果

```text
---
**转换结果：`<输出文件名>`**

格式：DXF R12 / AC1009（兼容 AutoCAD 2008+）

**图层说明：**
- SKETCH_OUTLINE (白)：零件主轮廓（X 个实体）
- SKETCH_LINE (红)：检测的直线段（X 个实体）
- SKETCH_CIRCLE (蓝)：检测的圆/孔位（X 个实体）
- SKETCH_DETAIL (绿)：小特征/标注残留（X 个实体）
- SKETCH_REF (灰)：全部原始轮廓参考（X 个实体）

**使用建议：**
1. 在 AutoCAD 中打开 DXF，按图层控制显示
2. SKETCH_CIRCLE 对应孔位，可直接使用或微调半径
3. SKETCH_LINE 和 SKETCH_OUTLINE 作为描图参考
4. 打开 SKETCH_REF 可查看所有未分类轮廓
5. 坐标为图像像素坐标，按图上标注尺寸校正比例
---
```

---

## 注意事项

- **R12 格式限制**：R12 不支持 LWPOLYLINE，脚本自动使用 POLYLINE2D 替代
- **中文文件名**：建议输出文件使用纯英文名，避免 AutoCAD 2008 的编码兼容问题
- **处理耗时**：基础模式通常 10-30 秒，精细模式可能 1-2 分钟，取决于图像尺寸
- **彩色管线颜色阈值**：基于彩色总平面图调试，可调整 `vectorize_siteplan_to_dxf.py` 中 `segment_layers()` 的 HSV 阈值
- **草图管线限制**：手绘线条断续和纸张纹理会产生部分误检线段；标注文字会出现在 SKETCH_DETAIL 层

## 脚本管线

```text
[第一步：图像类型判断]
  |
  +-- 彩色规划图 → 路径 A:
  |   vectorize_siteplan_to_dxf.py   图像 → 原始分层 DXF
  |           ↓
  |   prepare_trace_workboard.py     图层重组 → AI_DONE/AI_REF/MANUAL
  |           ↓
  |   regularize_building_reference_dxf.py   建筑正交化（可选）
  |           ↓
  |   regularize_road_reference_dxf.py       道路重提取（可选）
  |           ↓
  |   cleanup_road_reference_dxf.py          道路碎块清理（可选）
  |
  +-- 黑白草图 → 路径 B:
      vectorize_sketch_to_dxf.py     图像 → SKETCH_* 分层 DXF（直接输出）
```

## 最终检查清单

- [ ] Python 依赖已检查（路径 A: ezdxf, PIL, numpy, scipy, matplotlib；路径 B: 加 cv2）
- [ ] DXF 版本为 R12（`--dxf-version R12`）
- [ ] 输出文件名不含中文
- [ ] 图层统计已展示给用户
- [ ] 已告知用户图层含义（路径 A: AI_DONE vs AI_REF；路径 B: SKETCH_* 各层用途）
- [ ] 已提醒坐标为像素坐标，非真实比例
