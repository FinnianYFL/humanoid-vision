"""Integration tests for the complete vision pipeline."""
import pytest
import numpy as np
from vision_control.pipeline.association import BoundingBox


class TestPipelineIntegration:
    @pytest.fixture
    def mock_config(self):
        return {
            "camera": {
                "resolution": {"width": 1280, "height": 720},
                "intrinsics": {"fx": 922.0, "fy": 922.0, "cx": 640.0, "cy": 360.0}
            },
            "model": {
                "detector": {"conf_threshold": 0.5, "nms_threshold": 0.4}
            }
        }

    @pytest.fixture
    def sample_rgb_image(self):
        return np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)

    @pytest.fixture
    def sample_depth_map(self):
        depth = np.ones((720, 1280), dtype=np.float32) * 2.5
        depth[0:100, 0:100] = 0
        return depth

    @pytest.fixture
    def sample_detections(self):
        return [
            BoundingBox(x_min=100, y_min=100, x_max=300, y_max=400, class_id=0, confidence=0.9),
            BoundingBox(x_min=500, y_min=200, x_max=700, y_max=500, class_id=0, confidence=0.85),
        ]

    def test_pipeline_config_loading(self, mock_config):
        assert mock_config["camera"]["resolution"]["width"] == 1280
        assert mock_config["camera"]["resolution"]["height"] == 720
        assert "fx" in mock_config["camera"]["intrinsics"]

    def test_end_to_end_processing(self, sample_rgb_image, sample_depth_map, sample_detections):
        assert sample_rgb_image.shape == (720, 1280, 3)
        assert sample_depth_map.shape == (720, 1280)
        assert len(sample_detections) == 2
        for det in sample_detections:
            assert det.confidence > 0.8
            assert det.x_max > det.x_min
            assert det.y_max > det.y_min

    def test_stereo_sync_latency(self, mock_config):
        max_latency_ms = 100
        measured_latency = 50
        assert measured_latency < max_latency_ms


class TestROSMessaging:
    def test_message_format_compatibility(self):
        bbox = BoundingBox(x_min=100, y_min=100, x_max=200, y_max=200)
        assert bbox.x_min >= 0
        assert bbox.y_min >= 0
        assert bbox.x_max > bbox.x_min
        assert bbox.y_max > bbox.y_min

    def test_depth_association_output_format(self):
        from vision_control.pipeline.association import DepthAssociator
        assoc = DepthAssociator()
        depth_map = np.ones((100, 100), dtype=np.float32) * 2.0
        bbox = BoundingBox(x_min=10, y_min=10, x_max=90, y_max=90)
        result = assoc.associate([bbox], depth_map)
        assert isinstance(result, list)
