"""Object detection module using TensorRT."""
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import logging

from .tensorrt import TensorRTInference

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Detected object representation."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x_min, y_min, x_max, y_max

    def __post_init__(self):
        if isinstance(self.bbox, (list, tuple)) and len(self.bbox) == 4:
            self.bbox = tuple(self.bbox)


class ObjectDetector:
    """Performs object detection using TensorRT-optimized models."""

    # COCO class names (subset)
    COCO_CLASSES = {
        0: "person", 41: "cup", 44: "bottle", 56: "chair",
        58: "potted plant", 59: "tv", 63: "laptop", 64: "mouse",
        65: "keyboard", 74: "book"
    }

    def __init__(self, model_path: str, conf_threshold: float = 0.5, nms_threshold: float = 0.4):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.inference_engine: Optional[TensorRTInference] = None
        self.input_size = (640, 640)
        self.class_names = self.COCO_CLASSES

    def load_model(self):
        """Load TensorRT model and initialize inference engine."""
        self.inference_engine = TensorRTInference(self.model_path)
        if self.inference_engine.load_engine():
            logger.info(f"Model loaded: {self.model_path}")
            self.warmup(iterations=3)
        else:
            raise RuntimeError(f"Failed to load model: {self.model_path}")

    def detect(self, image: np.ndarray) -> List[Detection]:
        """Run inference on a single image."""
        if self.inference_engine is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Preprocess
        input_tensor = self.preprocess(image)

        # Inference
        outputs = self.inference_engine.infer([input_tensor])

        if not outputs:
            return []

        # Postprocess
        detections = self.postprocess(outputs[0], image.shape[:2])

        return detections

    def preprocess(self, image: np.ndarray, target_size: Tuple[int, int] = (640, 640)) -> np.ndarray:
        """Preprocess image for inference (resize, normalize, transpose)."""
        h, w = image.shape[:2]
        target_h, target_w = target_size

        # Calculate scale for letterbox
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        # Resize with letterbox (maintain aspect ratio)
        resized = self._letterbox(image, (new_h, new_w), target_size)

        # Normalize (0-255 -> 0-1)
        normalized = resized.astype(np.float32) / 255.0

        # HWC -> CHW
        transposed = np.transpose(normalized, (2, 0, 1))

        # Add batch dimension
        batched = np.expand_dims(transposed, axis=0)

        return batched

    def _letterbox(self, image: np.ndarray, new_shape: Tuple[int, int],
                   color: Tuple[int, int, int] = (114, 114, 114)) -> np.ndarray:
        """Resize image with letterbox padding to maintain aspect ratio."""
        shape = image.shape[:2]  # current shape [height, width]
        new_h, new_w = new_shape

        # Scale ratio (new / old)
        r = min(new_h / shape[0], new_w / shape[1])

        # Compute padding
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_w - new_unpad[0], new_h - new_unpad[1]

        # Divide padding into 2 sides
        dw /= 2
        dh /= 2

        if shape[::-1] != new_unpad:
            import cv2
            image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        image = cv2.copyMakeBorder(image, top, bottom, left, right,
                                  cv2.BORDER_CONSTANT, value=color)

        return image

    def postprocess(self, outputs: np.ndarray, image_shape: Tuple[int, int]) -> List[Detection]:
        """Parse model outputs and apply NMS."""
        predictions = outputs[0]  # Shape: [num_predictions, 84] (84 = 4 bbox + 80 classes for YOLOv8n)

        # Transpose: [num_predictions, 84] -> [84, num_predictions]
        predictions = predictions.T

        # Extract boxes and scores
        boxes = predictions[:, :4]
        class_scores = predictions[:, 4:]

        # Get class IDs and scores
        class_ids = np.argmax(class_scores, axis=1)
        confidences = np.max(class_scores, axis=1)

        # Filter by confidence threshold
        mask = confidences > self.conf_threshold
        boxes = boxes[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        if len(boxes) == 0:
            return []

        # Convert from [cx, cy, w, h] to [x1, y1, x2, y2]
        boxes_xyxy = self._xywh2xyxy(boxes)

        # Apply NMS
        keep_indices = self.nms(boxes_xyxy, confidences, self.nms_threshold)

        # Build Detection objects
        detections = []
        for idx in keep_indices:
            detection = Detection(
                class_id=int(class_ids[idx]),
                class_name=self.class_names.get(int(class_ids[idx]), "unknown"),
                confidence=float(confidences[idx]),
                bbox=self._scale_boxes(boxes_xyxy[idx], image_shape)
            )
            detections.append(detection)

        return detections

    def _xywh2xyxy(self, boxes: np.ndarray) -> np.ndarray:
        """Convert bounding boxes from [cx, cy, w, h] to [x1, y1, x2, y2]."""
        xyxy = np.copy(boxes)
        xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2  # x1 = cx - w/2
        xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2  # y1 = cy - h/2
        xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2  # x2 = cx + w/2
        xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2  # y2 = cy + h/2
        return xyxy

    def _scale_boxes(self, box: np.ndarray, original_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
        """Scale boxes from model input size to original image size."""
        h, w = original_shape
        scale = min(self.input_size[0] / h, self.input_size[1] / w)

        # Scale back to original size
        x1 = int(box[0] / scale)
        y1 = int(box[1] / scale)
        x2 = int(box[2] / scale)
        y2 = int(box[3] / scale)

        # Clip to image bounds
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))

        return (x1, y1, x2, y2)

    def nms(self, boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
        """Non-Maximum Suppression."""
        if len(boxes) == 0:
            return []

        # Sort by confidence (descending)
        order = scores.argsort()[::-1]
        keep = []

        while len(order) > 0:
            idx = order[0]
            keep.append(int(idx))

            if len(order) == 1:
                break

            # Compute IoU with remaining boxes
            remaining = order[1:]
            ious = self._compute_iou(boxes[idx], boxes[remaining])

            # Keep boxes with IoU < threshold
            mask = ious <= iou_threshold
            order = remaining[mask]

        return keep

    def _compute_iou(self, box: np.ndarray, other_boxes: np.ndarray) -> np.ndarray:
        """Compute IoU between one box and multiple boxes."""
        # Intersection area
        x1 = np.maximum(box[0], other_boxes[:, 0])
        y1 = np.maximum(box[1], other_boxes[:, 1])
        x2 = np.minimum(box[2], other_boxes[:, 2])
        y2 = np.minimum(box[3], other_boxes[:, 3])

        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

        # Union area
        area1 = (box[2] - box[0]) * (box[3] - box[1])
        area2 = (other_boxes[:, 2] - other_boxes[:, 0]) * (other_boxes[:, 3] - other_boxes[:, 1])
        union = area1 + area2 - intersection

        return intersection / (union + 1e-6)

    def warmup(self, iterations: int = 10):
        """Warm up inference engine with dummy inputs."""
        if self.inference_engine is None:
            return

        logger.info(f"Warming up model with {iterations} iterations...")
        dummy_input = np.random.randn(1, 3, *self.input_size).astype(np.float32)

        for i in range(iterations):
            try:
                self.inference_engine.infer([dummy_input])
            except Exception as e:
                logger.warning(f"Warmup iteration {i} failed: {e}")
                break

        logger.info("Warmup completed")