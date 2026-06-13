"""Depth map association module."""
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class BoundingBox:
    """2D bounding box representation."""
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    class_id: int = 0
    confidence: float = 1.0


class DepthAssociator:
    """Associates depth information with detected objects for 3D localization."""

    def __init__(self, camera_params: Optional[Dict] = None, depth_scale: float = 1.0):
        """
        Initialize with camera intrinsic parameters.

        Args:
            camera_params: Dictionary containing camera parameters
            depth_scale: Scale factor for depth values
        """
        self.camera_params = camera_params or {
            'fx': 554.38,
            'fy': 554.38,
            'cx': 320.0,
            'cy': 240.0
        }
        self.depth_scale = depth_scale

    def associate(self, detections: List, depth_map: np.ndarray) -> List[Dict]:
        """Associate depth with each detection bounding box."""
        results = []

        for det in detections:
            if isinstance(det, BoundingBox):
                bbox = det
            else:
                # Assume Detection dataclass
                bbox = BoundingBox(
                    x_min=det.bbox[0], y_min=det.bbox[1],
                    x_max=det.bbox[2], y_max=det.bbox[3],
                    class_id=getattr(det, 'class_id', 0),
                    confidence=getattr(det, 'confidence', 1.0)
                )

            depth = self.get_3d_center(bbox, depth_map)
            stats = self.get_box_depth_stats(bbox, depth_map)

            results.append({
                'bbox': bbox,
                'depth': depth,
                'depth_stats': stats,
                'position_3d': self._depth_to_3d(
                    (bbox.x_min + bbox.x_max) // 2,
                    (bbox.y_min + bbox.y_max) // 2,
                    depth[2] if depth else 0
                ) if depth else None
            })

        return results

    def get_3d_center(self, bbox: BoundingBox, depth_map: np.ndarray) -> Tuple[float, float, float]:
        """Compute 3D center point of detected object."""
        cx = (bbox.x_min + bbox.x_max) // 2
        cy = (bbox.y_min + bbox.y_max) // 2

        # Get depth in a small region around bbox center
        half_size = 5
        x_min = max(0, cx - half_size)
        x_max = min(depth_map.shape[1], cx + half_size)
        y_min = max(0, cy - half_size)
        y_max = min(depth_map.shape[0], cy + half_size)

        region = depth_map[y_min:y_max, x_min:x_max]
        valid_mask = (region > 0) & (region < 10000)

        if not np.any(valid_mask):
            return (0, 0, 0)

        median_depth = float(np.median(region[valid_mask])) * self.depth_scale
        x, y, z = self._depth_to_3d(cx, cy, median_depth)

        return (x, y, z)

    def get_box_depth_stats(self, bbox: BoundingBox, depth_map: np.ndarray) -> Dict[str, float]:
        """Get depth statistics for a bounding box region."""
        x_min = max(0, bbox.x_min)
        x_max = min(depth_map.shape[1], bbox.x_max)
        y_min = max(0, bbox.y_min)
        y_max = min(depth_map.shape[0], bbox.y_max)

        region = depth_map[y_min:y_max, x_min:x_max]
        valid_mask = (region > 0) & (region < 10000)

        if not np.any(valid_mask):
            return {'min': 0, 'max': 0, 'mean': 0, 'std': 0}

        valid_depths = region[valid_mask] * self.depth_scale

        return {
            'min': float(np.min(valid_depths)),
            'max': float(np.max(valid_depths)),
            'mean': float(np.mean(valid_depths)),
            'std': float(np.std(valid_depths))
        }

    def filter_by_depth(self, associations: List[Dict], min_depth: float, max_depth: float) -> List[Dict]:
        """Filter associations by depth range."""
        filtered = []
        for assoc in associations:
            depth = assoc.get('depth', 0)
            if depth and min_depth <= depth <= max_depth:
                filtered.append(assoc)
        return filtered

    def compute_3d_box(self, bbox: BoundingBox, depth_map: np.ndarray,
                       camera_intrinsics: Optional[np.ndarray] = None) -> Dict:
        """Compute 3D bounding box from 2D detection and depth."""
        if camera_intrinsics is None:
            camera_intrinsics = np.array([
                [self.camera_params['fx'], 0, self.camera_params['cx']],
                [0, self.camera_params['fy'], self.camera_params['cy']],
                [0, 0, 1]
            ])

        # Get 4 corners of the 2D bbox
        corners_2d = np.array([
            [bbox.x_min, bbox.y_min, 1],
            [bbox.x_max, bbox.y_min, 1],
            [bbox.x_max, bbox.y_max, 1],
            [bbox.x_min, bbox.y_max, 1]
        ], dtype=np.float32)

        # Get average depth for the bbox
        depth_stats = self.get_box_depth_stats(bbox, depth_map)
        z = depth_stats['mean']

        # Project to 3D
        inv_intrinsics = np.linalg.inv(camera_intrinsics)
        corners_3d = []

        for corner in corners_2d:
            uv = corner * z
            xyz = inv_intrinsics @ uv
            corners_3d.append(xyz.tolist())

        return {
            'corners_3d': corners_3d,
            'center_3d': self.get_3d_center(bbox, depth_map),
            'depth': z
        }

    def _depth_to_3d(self, u: int, v: int, depth: float) -> Tuple[float, float, float]:
        """Convert 2D pixel coordinates and depth to 3D camera coordinates."""
        fx = self.camera_params['fx']
        fy = self.camera_params['fy']
        cx = self.camera_params['cx']
        cy = self.camera_params['cy']

        x = (u - cx) * depth / fx
        y = (v - cy) * depth / fy
        z = depth

        return (x, y, z)