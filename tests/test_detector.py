"""Tests for the object detection module."""
import sys
import os
import pytest
import numpy as np

# Resolve src/ as the project root for imports
_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "src"))

from vision_control.ai.detector import ObjectDetector, Detection

# Optional: skip tests that need cv2 if it is not installed
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    cv2 = None


# ----------------------------------------------------------------------
#  ObjectDetector
# ----------------------------------------------------------------------
class TestObjectDetector:
    """Test ObjectDetector class."""

    @pytest.fixture
    def sample_image(self):
        """Return a 480x640 RGB image with random uint8 values."""
        return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    def test_initialization(self):
        """Detector stores its configuration correctly."""
        detector = ObjectDetector(
            model_path="test.engine",
            conf_threshold=0.5,
            nms_threshold=0.4,
        )
        assert detector.model_path == "test.engine"
        assert detector.conf_threshold == 0.5
        assert detector.nms_threshold == 0.4
        assert detector.inference_engine is None
        assert detector.input_size == (640, 640)

    def test_preprocess_shape(self, sample_image):
        """Preprocess produces the expected batched CHW tensor."""
        detector = ObjectDetector("test.engine")
        preprocessed = detector.preprocess(sample_image, target_size=(640, 640))
        # Shape must be (1, 3, 640, 640)
        assert preprocessed.shape == (1, 3, 640, 640)
        assert preprocessed.dtype == np.float32

    def test_preprocess_normalization(self, sample_image):
        """Preprocessed values are in [0, 1] after division."""
        detector = ObjectDetector("test.engine")
        preprocessed = detector.preprocess(sample_image, target_size=(640, 640))
        assert preprocessed.min() >= 0.0
        assert preprocessed.max() <= 1.0

    def test_preprocess_batched(self, sample_image):
        """Preprocess adds a batch dimension correctly."""
        detector = ObjectDetector("test.engine")
        preprocessed = detector.preprocess(sample_image, target_size=(640, 640))
        assert preprocessed.shape[0] == 1  # batch size

    @pytest.mark.skipif(not HAS_CV2, reason="cv2 not available")
    def test_letterbox_preserves_aspect(self):
        """Letterbox padding fills the correct area without distorting content."""
        detector = ObjectDetector("test.engine")
        # 1280x720 image resized to fit within 640x640
        img = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        result = detector._letterbox(img, (320, 640), (640, 640))
        assert result.shape == (640, 640, 3)

    def test_nms_empty_boxes(self):
        """NMS returns empty list for empty input."""
        detector = ObjectDetector("test.engine")
        assert detector.nms(np.array([]).reshape(0, 4), np.array([]), 0.5) == []

    def test_nms_single_box(self):
        """NMS returns the single box when only one exists."""
        detector = ObjectDetector("test.engine")
        boxes = np.array([[100, 100, 200, 200]], dtype=np.float32)
        scores = np.array([0.9], dtype=np.float32)
        keep = detector.nms(boxes, scores, iou_threshold=0.5)
        assert keep == [0]

    def test_nms_filters_overlapping(self):
        """NMS discards lower-scoring boxes that overlap significantly."""
        detector = ObjectDetector("test.engine")
        # Two highly overlapping boxes
        boxes = np.array([
            [100, 100, 200, 200],
            [110, 110, 190, 190],
        ], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        keep = detector.nms(boxes, scores, iou_threshold=0.5)
        assert 0 in keep
        assert 1 not in keep

    def test_nms_no_overlap(self):
        """NMS keeps all boxes when they do not overlap."""
        detector = ObjectDetector("test.engine")
        boxes = np.array([
            [10, 10, 50, 50],
            [200, 200, 250, 250],
        ], dtype=np.float32)
        scores = np.array([0.9, 0.8], dtype=np.float32)
        keep = detector.nms(boxes, scores, iou_threshold=0.3)
        assert set(keep) == {0, 1}

    def test_xywh2xyxy(self):
        """Center-width conversion is correct."""
        detector = ObjectDetector("test.engine")
        xywh = np.array([[100, 100, 40, 40]], dtype=np.float32)
        xyxy = detector._xywh2xyxy(xywh)
        # cx=100, cy=100, w=40, h=40 -> x1=80, y1=80, x2=120, y2=120
        expected = np.array([[80, 80, 120, 120]], dtype=np.float32)
        np.testing.assert_array_almost_equal(xyxy, expected)

    def test_warmup_no_error(self):
        """warmup() runs without raising even when no model is loaded."""
        detector = ObjectDetector("test.engine")
        try:
            detector.warmup(iterations=1)
        except NotImplementedError:
            pytest.fail("warmup raised NotImplementedError unexpectedly")

    def test_class_names_loaded(self):
        """COCO class names map is present and non-empty."""
        detector = ObjectDetector("test.engine")
        assert len(detector.class_names) > 0
        assert 0 in detector.class_names
        assert detector.class_names[0] == "person"


# ----------------------------------------------------------------------
#  Detection dataclass
# ----------------------------------------------------------------------
class TestDetection:
    """Test Detection dataclass."""

    def test_creation(self):
        """Detection stores all fields."""
        det = Detection(
            class_id=0,
            class_name="person",
            confidence=0.95,
            bbox=(100, 100, 200, 200),
        )
        assert det.class_id == 0
        assert det.class_name == "person"
        assert det.confidence == 0.95
        assert det.bbox == (100, 100, 200, 200)

    def test_bbox_conversion_to_tuple(self):
        """Bbox is always converted to a tuple."""
        det = Detection(0, "test", 0.5, [1, 2, 3, 4])
        assert isinstance(det.bbox, tuple)
        assert det.bbox == (1, 2, 3, 4)

    def test_repr_contains_fields(self):
        """String representation includes class name and confidence."""
        det = Detection(class_id=0, class_name="person", confidence=0.95, bbox=(0, 0, 100, 100))
        r = repr(det)
        assert "person" in r
        assert "0.95" in r


# ----------------------------------------------------------------------
#  DepthFilter  (tests the pipeline depth_filter module)
# ----------------------------------------------------------------------
class TestDepthFilter:
    """Test DepthFilter in vision_control.pipeline.depth_filter."""

    @pytest.fixture
    def sample_depth(self):
        """Return a 240x320 depth map with some zero holes."""
        depth = np.random.randint(100, 3000, (240, 320), dtype=np.float32)
        depth[0:20, 0:20] = 0
        depth[100:120, 200:220] = 0
        return depth

    def test_filter_returns_same_shape(self, sample_depth):
        """filter() returns an array with the same shape as input."""
        from vision_control.pipeline.depth_filter import DepthFilter
        df = DepthFilter()
        filtered = df.filter(sample_depth)
        assert filtered.shape == sample_depth.shape

    def test_filter_zeros_invalid_depth(self, sample_depth):
        """filter() sets out-of-range values to zero."""
        from vision_control.pipeline.depth_filter import DepthFilter
        df = DepthFilter()
        # Create depth with a value beyond 10 m
        depth = sample_depth.copy()
        depth[50, 50] = 20000
        filtered = df.filter(depth)
        # After filtering, large values should be zero
        assert filtered[filtered > 10000].sum() == 0

    def test_fill_holes_fills_zeros(self, sample_depth):
        """fill_holes() reduces the number of zero pixels."""
        from vision_control.pipeline.depth_filter import DepthFilter
        df = DepthFilter()
        zeros_before = np.count_nonzero(sample_depth == 0)
        filled = df.fill_holes(sample_depth)
        zeros_after = np.count_nonzero(filled == 0)
        assert zeros_after < zeros_before

    def test_fill_holes_preserves_valid_pixels(self, sample_depth):
        """fill_holes() does not modify existing valid depth values."""
        from vision_control.pipeline.depth_filter import DepthFilter
        df = DepthFilter()
        valid_mask = sample_depth > 0
        filled = df.fill_holes(sample_depth)
        np.testing.assert_array_equal(filled[valid_mask], sample_depth[valid_mask])

    def test_validate_depth_clips_range(self, sample_depth):
        """validate_depth() zeroes values outside [min_depth, max_depth]."""
        from vision_control.pipeline.depth_filter import DepthFilter
        df = DepthFilter()
        validated = df.validate_depth(sample_depth, min_depth=100, max_depth=5000)
        assert validated[validated < 100].sum() == 0
        assert validated[validated > 5000].sum() == 0

    def test_validate_depth_preserves_valid(self, sample_depth):
        """validate_depth() keeps values within the valid range."""
        from vision_control.pipeline.depth_filter import DepthFilter
        df = DepthFilter()
        valid = sample_depth[(sample_depth >= 100) & (sample_depth <= 5000)]
        validated = df.validate_depth(sample_depth, min_depth=100, max_depth=5000)
        valid_after = validated[(sample_depth >= 100) & (sample_depth <= 5000)]
        np.testing.assert_array_equal(valid, valid_after)

    def test_downsample_reduces_size(self, sample_depth):
        """downsample() reduces image dimensions by the given scale."""
        from vision_control.pipeline.depth_filter import DepthFilter
        df = DepthFilter()
        downsampled = df.downsample(sample_depth, scale=0.5)
        h, w = sample_depth.shape
        assert downsampled.shape == (h // 2, w // 2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
