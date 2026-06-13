"""Tests for vision processing pipeline modules."""
import pytest
import numpy as np
from vision_control.pipeline.distortion import DistortionCorrector
from vision_control.pipeline.depth_filter import DepthFilter
from vision_control.pipeline.association import DepthAssociator, BoundingBox


class TestDistortionCorrector:
    @pytest.fixture
    def camera_matrix(self):
        return np.array([[922.0, 0.0, 640.0], [0.0, 922.0, 360.0], [0.0, 0.0, 1.0]])

    @pytest.fixture
    def dist_coeffs(self):
        return np.array([-0.274, 0.096, 0.0, 0.0, 0.0])

    def test_initialization(self, camera_matrix, dist_coeffs):
        corrector = DistortionCorrector(camera_matrix, dist_coeffs)
        assert corrector.camera_matrix is not None
        assert corrector.dist_coeffs is not None
        assert corrector.camera_matrix.shape == (3, 3)

    def test_correct_points_shape(self, camera_matrix, dist_coeffs):
        corrector = DistortionCorrector(camera_matrix, dist_coeffs)
        points = np.array([[640, 360], [400, 200], [800, 500]], dtype=np.float32)
        result = corrector.correct_points(points)
        assert result.shape == points.shape


class TestDepthFilter:
    @pytest.fixture
    def depth_map(self):
        depth = np.random.rand(480, 640) * 5.0
        depth[0:100, 0:100] = 0
        return depth.astype(np.float32)

    def test_initialization(self):
        filt = DepthFilter(method="bilateral")
        assert filt.method == "bilateral"
        assert filt.filter_params == {}

    def test_validate_depth(self, depth_map):
        filt = DepthFilter()
        validated = filt.validate_depth(depth_map, min_depth=0.1, max_depth=10.0)
        assert validated is not None
        assert np.all(validated >= 0.0)


class TestDepthAssociator:
    @pytest.fixture
    def depth_map(self):
        return np.ones((480, 640), dtype=np.float32) * 2.5

    @pytest.fixture
    def sample_bbox(self):
        return BoundingBox(x_min=100, y_min=100, x_max=200, y_max=200, class_id=0, confidence=0.9)

    def test_initialization(self):
        assoc = DepthAssociator(depth_scale=1.0, depth_offset=0.0)
        assert assoc.depth_scale == 1.0
        assert assoc.depth_offset == 0.0

    def test_get_box_depth_stats(self, sample_bbox, depth_map):
        assoc = DepthAssociator()
        stats = assoc.get_box_depth_stats(sample_bbox, depth_map)
        assert "mean" in stats
        assert "min" in stats
        assert "max" in stats

    def test_filter_by_depth(self, sample_bbox, depth_map):
        assoc = DepthAssociator()
        detections = [sample_bbox]
        associations = assoc.associate(detections, depth_map)
        filtered = assoc.filter_by_depth(associations, min_depth=0.5, max_depth=5.0)
        assert isinstance(filtered, list)
