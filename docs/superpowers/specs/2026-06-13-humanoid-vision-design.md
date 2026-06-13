# 人形机器人视觉感知控制模块设计文档

**项目**：Humanoid Vision Edge Deploy  
**创建日期**：2026-06-13  
**版本**：v1.0  
**状态**：Design Complete

---

## 1. 概述

### 1.1 项目目标

设计一个具有工程落地意义的人形机器人视觉感知控制模块，可部署在边端设备（Jetson AGX Orin / 地平线旭日 X3）上。

### 1.2 核心功能

| 功能 | 说明 |
|------|------|
| SLAM | 同步定位与地图构建 |
| 物体检测与识别 | 目标检测、分类、追踪 |

### 1.3 技术约束

| 约束项 | 规格 |
|--------|------|
| 目标平台 | Jetson AGX Orin / 地平线旭日 X3 |
| 功耗预算 | 15-50W |
| 处理延迟 | < 30ms（30fps 实时处理） |
| 通信协议 | ROS2 |
| 相机类型 | RGB-D 相机（RealSense D435i） |

---

## 2. 系统架构

### 2.1 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    视觉感知控制模块 (VisionCtrl)                   │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────────────┐   │
│  │  RealSense │───▶│  Perception │───▶│     ROS2 Topics      │   │
│  │   D435i    │    │   Pipeline  │    │                     │   │
│  └─────────────┘    └──────┬──────┘    │  /vision/odometry   │   │
│                            │           │  /vision/objects    │   │
│                            ▼           │  /vision/depth_cloud │   │
│                     ┌─────────────┐    └─────────────────────┘   │
│                     │  Edge AI    │                               │
│                     │   Runtime   │                               │
│                     │ (TensorRT)  │                               │
│                     └─────────────┘                               │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 核心组件

| 组件 | 职责 |
|------|------|
| RealSense D435i | RGB-D 图像采集 |
| Perception Pipeline | 感知数据处理流水线 |
| Edge AI Runtime | TensorRT 模型推理引擎 |
| ROS2 Interface | 机器人中间件通信 |

---

## 3. 感知流水线

### 3.1 处理流程

```
输入 ──▶ 去畸变 ──▶ 深度滤波 ──▶ 目标检测 ──▶ 目标跟踪 ──▶ 输出
         │           │            │           │
         ▼           ▼            ▼           ▼
      [查表插值]  [双边滤波]   [YOLOv8n]   [ByteTrack]
                             [INT8量化]
```

### 3.2 流水线规格

| 阶段 | 功能 | 算法 | 延迟预算 | 内存预算 |
|------|------|------|---------|---------|
| 去畸变 | 镜头畸变校正 | 查表插值 | 1ms | 10MB |
| 深度滤波 | 降噪 + 空洞填充 | 双边滤波 | 2ms | 20MB |
| 目标检测 | 物体检测 + 分类 | YOLOv8n-INT8 | 15ms | 200MB |
| 目标跟踪 | 多目标追踪 | ByteTrack | 5ms | 50MB |

**总延迟目标**：< 30ms（满足 30fps 实时处理）

---

## 4. 核心接口

### 4.1 主节点接口

```python
class VisionControlNode:
    """ROS2 视觉感知控制节点"""
    
    def __init__(self):
        self.pipeline = PerceptionPipeline()
        self.ai_runtime = TensorRTExecutor()
        self.tracker = ByteTracker()
    
    def on_rgb_depth(self, rgb: Image, depth: Image) -> PerceptionResult:
        """处理 RGB-D 输入，返回感知结果"""
        rgb_corrected = self.pipeline.undistort(rgb)
        depth_filtered = self.pipeline.filter_depth(depth)
        detections = self.ai_runtime.detect(rgb_corrected, model="yolov8n-int8")
        objects_3d = self.pipeline.associate_depth(detections, depth_filtered)
        tracked = self.tracker.update(objects_3d)
        return PerceptionResult(objects=tracked, timestamp=rgb.timestamp)
```

### 4.2 数据结构

| 字段 | 类型 | 说明 |
|------|------|------|
| `objects` | `List[TrackedObject]` | 跟踪目标列表 |
| `timestamp` | `float` | 时间戳 |
| `latency_ms` | `float` | 处理延迟 |

### 4.3 TrackedObject 结构

| 字段 | 类型 | 说明 |
|------|------|------|
| `bbox` | `List[float]` | [x1, y1, x2, y2] |
| `class_id` | `int` | 物体类别 ID |
| `confidence` | `float` | 置信度 |
| `track_id` | `int` | 跟踪 ID |
| `position_3d` | `Point3D` | 3D 位置 (m) |
| `velocity` | `Vector3D` | 3D 速度 (m/s) |

---

## 5. 模型量化与部署

### 5.1 量化流程

```
训练模型 (FP32)
       │
       ▼
PyTorch → ONNX → TensorRT INT8
       │                │
       ▼                ▼
  校准数据集 → 量化参数 → Engine 文件
```

### 5.2 模型配置

| 模型 | 原版精度 | 量化精度 | 输入尺寸 | Jetson AGX Orin 推理时间 |
|------|---------|---------|---------|----------------------|
| YOLOv8n | 37.0 AP | INT8 | 640×640 | ~8ms |
| YOLOv8s | 44.0 AP | INT8 | 640×640 | ~12ms |

**推荐**：使用 YOLOv8n-INT8 作为默认模型，平衡精度与速度

**校准要求**：
- 使用 100-200 张实际场景图片
- 包含不同光照、遮挡、物体类别

---

## 6. ROS2 接口

### 6.1 Topics

| Topic | 消息类型 | 频率 | 说明 |
|-------|---------|------|------|
| `/vision/rgb` | `sensor_msgs/Image` | 30Hz | 原始 RGB |
| `/vision/depth` | `sensor_msgs/Image` | 30Hz | 深度图 |
| `/vision/detections` | `VisionDetections` | 30Hz | 检测结果 |
| `/vision/objects_3d` | `TrackedObjects` | 30Hz | 3D 跟踪目标 |
| `/vision/odom` | `nav_msgs/Odometry` | 30Hz | 视觉里程计 |

### 6.2 Services

| Service | 功能 |
|---------|------|
| `/vision/set_mode` | 切换检测模式 |
| `/vision/reload_model` | 热重载模型 |

---

## 7. 边端部署架构

### 7.1 部署拓扑

```
┌────────────────────────────────────────────────────────────┐
│                      Jetson AGX Orin                         │
├────────────────────────────────────────────────────────────┤
│                                                            │
│  ┌──────────┐    ┌──────────────────────────────────┐    │
│  │ RealSense│───▶│      Docker Container             │    │
│  │  D435i   │    │  ┌────────────────────────────┐   │    │
│  └──────────┘    │  │   VisionCtrl Node (ROS2)   │   │    │
│                   │  │  ┌────────────────────┐  │   │    │
│                   │  │  │ PerceptionPipeline  │  │   │    │
│                   │  │  └────────────────────┘  │   │    │
│                   │  │  ┌────────────────────┐  │   │    │
│                   │  │  │  TensorRT Runtime   │  │   │    │
│                   │  │  └────────────────────┘  │   │    │
│                   │  └────────────────────────────┘   │    │
│                   └──────────────────────────────────┘    │
│                                                            │
│  功耗预算：15-30W                                          │
│  内存预算：2GB VRAM + 4GB RAM                              │
└────────────────────────────────────────────────────────────┘
```

### 7.2 部署特点

- Docker 容器化部署，环境隔离
- 模型预编译为 TensorRT Engine
- 自动功耗/性能监控
- 远程模型更新支持

---

## 8. 项目结构

```
humanoid-vision/
├── src/
│   └── vision_control/
│       ├── __init__.py
│       ├── node.py              # ROS2 主节点
│       ├── pipeline/
│       │   ├── __init__.py
│       │   ├── distortion.py    # 去畸变
│       │   ├── depth_filter.py  # 深度滤波
│       │   └── association.py   # 深度关联
│       ├── ai/
│       │   ├── __init__.py
│       │   ├── detector.py       # 目标检测
│       │   ├── tracker.py       # 目标跟踪
│       │   └── tensorrt.py      # TensorRT 推理
│       ├── ros/
│       │   ├── __init__.py
│       │   ├── publisher.py     # ROS2 发布器
│       │   └── subscriber.py    # ROS2 订阅器
│       └── utils/
│           ├── __init__.py
│           └── logger.py         # 日志工具
├── config/
│   ├── camera.yaml             # 相机配置
│   ├── model.yaml              # 模型配置
│   └── ros.yaml                # ROS2 配置
├── models/
│   └── yolov8n-int8.engine     # TensorRT 模型
├── scripts/
│   ├── build_docker.sh         # Docker 构建脚本
│   ├── quantize_model.py        # 模型量化脚本
│   └── calibrate.py            # INT8 校准脚本
├── tests/
│   ├── test_pipeline.py
│   ├── test_detector.py
│   └── test_integration.py
├── Dockerfile
├── docker-compose.yml
├── package.xml
└── README.md
```

---

## 9. 验收标准

| 指标 | 目标值 | 测量方法 |
|------|--------|---------|
| 处理延迟 | < 30ms | 内置 latency 计时 |
| 检测精度 | > 35 AP | COCO Val 数据集 |
| 功耗 | < 30W | nvtop / tegrastats |
| 内存占用 | < 6GB | nvidia-smi |
| 帧率 | 30 fps | rostopic hz |

---

## 10. 下一步

设计已完成，准备进入实现阶段。

**待选择**：
- A. 继续 → 创建实施计划，开始编码
- B. 暂停 → 保存当前设计，稍后继续
- C. 调整 → 返回修改某个部分

您想如何继续？