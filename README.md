# Humanoid Vision — Perception Control Module

A ROS2-based vision perception system for humanoid robots, optimized for edge deployment on NVIDIA Jetson AGX Orin using TensorRT inference.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     vision_control_node                      │
├─────────────────────────────────────────────────────────────┤
│  ROS2 Topics (stereo_camera, depth, detections, tracked_objs) │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐  │
│  │  Distortion  │──▶│  Depth Filter │──▶│   Depth      │  │
│  │  Corrector    │   │              │   │  Associator  │  │
│  └──────────────┘   └──────────────┘   └──────────────┘  │
│                                           │                │
│  ┌──────────────┐                        │                │
│  │ ObjectDetector│◀───────────────────────┘                │
│  │  (TensorRT)   │                                        │
│  └──────────────┘                                          │
│         │                                                  │
│  ┌──────▼──────┐                                           │
│  │ ObjectTracker│  (Kalman filter + Hungarian assignment)  │
│  └──────────────┘                                           │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Pipeline overview:**
1. Stereo camera raw frames → distortion correction
2. Depth map → bilateral filtering + hole filling
3. Detections + filtered depth → 3D localization
4. Multi-object tracking → stable trajectories

---

## Requirements

| Component     | Version / Notes                          |
|---------------|------------------------------------------|
| Hardware      | NVIDIA Jetson AGX Orin (or discrete GPU)  |
| OS            | Ubuntu 22.04 (JetPack 6.0)               |
| ROS2          | Humble Hawksbill                         |
| Python        | 3.8+                                     |
| CUDA          | 12.x                                     |
| TensorRT      | 8.6+                                     |
| OpenCV        | 4.x (with CUDA support on Jetson)       |

---

## Installation

```bash
# 1. Install ROS2 Humble
sudo apt install ros-humble-desktop

# 2. Install system dependencies
sudo apt install tensorrt libopencv-dev python3-opencv python3-pip

# 3. Build the ROS2 package
cd /path/to/humanoid-vision
source /opt/ros/humble/setup.bash
colcon build --packages-select vision_control
source install/setup.bash

# 4. Install Python dependencies
pip install torch ultralytics numpy onnx

# 5. (Optional) Install pycuda for GPU inference
pip install pycuda
```

---

## Model Preparation

```bash
# Export YOLOv8 to ONNX (from the ultralytics package)
yolo export model=yolov8n.pt format=onnx opset=11

# Quantize ONNX to TensorRT engine
python scripts/quantize_model.py \\
    --model models/yolov8n.onnx \\
    --output models/yolov8n.fp16.engine \\
    --precision FP16

# For INT8, first generate a calibration cache
python scripts/calibrate.py \\
    --model models/yolov8n.onnx \\
    --dataset data/calibration/ \\
    --output models/calibration.cache \\
    --num-images 500

python scripts/quantize_model.py \\
    --model models/yolov8n.onnx \\
    --output models/yolov8n.int8.engine \\
    --precision INT8 \\
    --calibration-data data/calibration/
```

**Precision tradeoffs:**

| Mode  | Latency | Accuracy | Notes                              |
|-------|---------|----------|------------------------------------|
| FP32  | Baseline| Highest  | Default compatibility              |
| FP16  | ~2x faster | ~same | Recommended for Jetson Orin        |
| INT8  | ~4x faster | Slight drop | Requires calibration data      |

---

## Usage

```bash
# Run the vision node
ros2 run vision_control vision_control_node

# Run with custom config
ros2 run vision_control vision_control_node \\
    --ros-args -p model_path:=models/yolov8n.fp16.engine \\
               -p conf_threshold:=0.6 \\
               -p nms_threshold:=0.5
```

### Python API

```python
from vision_control.ai.detector import ObjectDetector

detector = ObjectDetector("models/yolov8n.fp16.engine")
detector.load_model()

import cv2
frame = cv2.imread("test.jpg")
detections = detector.detect(frame)

for det in detections:
    print(f"{det.class_name}: {det.confidence:.2f}  bbox={det.bbox}")
```

---

## Testing

```bash
# Run all unit tests
python -m pytest tests/ -v

# Run detection tests only
python -m pytest tests/test_detector.py -v

# With coverage report
python -m pytest tests/ --cov=vision_control --cov-report=html
```

---

## Project Structure

```
humanoid-vision/
├── src/vision_control/
│   ├── ai/                # ObjectDetector, ObjectTracker, TensorRTInference
│   ├── pipeline/          # DepthFilter, DistortionCorrector, DepthAssociator
│   ├── ros/               # Publishers and subscribers
│   ├── utils/             # Logging utilities
│   └── node.py            # Main ROS2 node
├── scripts/
│   ├── quantize_model.py  # ONNX → TensorRT engine (FP32/FP16/INT8)
│   └── calibrate.py       # INT8 calibration cache generator
├── tests/
│   ├── test_detector.py   # ObjectDetector + DepthFilter unit tests
│   ├── test_pipeline.py   # Pipeline integration tests
│   └── test_integration.py
├── config/                # YAML launch configurations
├── models/                # TensorRT engine files
└── README.md
```

---

## License

MIT License
