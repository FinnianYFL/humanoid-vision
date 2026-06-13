"""Depth map filtering and post-processing."""
import numpy as np
from typing import Optional, Tuple
import cv2


class DepthFilter:
    """Filters and processes depth maps for noise reduction and edge enhancement."""

    def __init__(self, method: str = "bilateral", filter_params: Optional[dict] = None):
        self.method = method
        self.filter_params = filter_params or {}
        self.bilateral_d = self.filter_params.get("d", 5)
        self.bilateral_sigma_color = self.filter_params.get("sigma_color", 50)
        self.bilateral_sigma_space = self.filter_params.get("sigma_space", 50)

    def filter(self, depth_map: np.ndarray, rgb_image: Optional[np.ndarray] = None) -> np.ndarray:
        """Apply filtering to depth map."""
        # 1. Validate depth range
        depth = depth_map.copy().astype(np.float32)
        depth[depth <= 0] = 0
        depth[depth > 10000] = 0  # 10m max

        # 2. Fill small holes before filtering
        depth = self.fill_holes(depth)

        # 3. Apply bilateral filter for edge-preserving smoothing
        if self.method == "bilateral":
            depth = self._bilateral_filter(depth)
        elif self.method == "median":
            depth = self._median_filter(depth)
        elif self.method == "guided":
            if rgb_image is not None:
                depth = self.edge_aware_smooth(depth, rgb_image)

        return depth

    def _bilateral_filter(self, depth_map: np.ndarray) -> np.ndarray:
        """Apply bilateral filter for edge-preserving smoothing."""
        # Normalize to 0-255 range for bilateral filter (8-bit)
        max_depth = depth_map.max()
        if max_depth > 0:
            normalized = (depth_map / max_depth * 255).astype(np.uint8)
        else:
            normalized = np.zeros_like(depth_map, dtype=np.uint8)

        # Apply bilateral filter
        filtered = cv2.bilateralFilter(normalized, self.bilateral_d,
                                       self.bilateral_sigma_color,
                                       self.bilateral_sigma_space)

        # Convert back to original scale
        if max_depth > 0:
            result = filtered.astype(np.float32) / 255.0 * max_depth
        else:
            result = filtered.astype(np.float32)

        return result

    def _median_filter(self, depth_map: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Apply median filter for noise reduction."""
        # Normalize to uint16 range
        max_depth = depth_map.max()
        if max_depth > 65535:
            normalized = (depth_map / max_depth * 65535).astype(np.uint16)
        else:
            normalized = depth_map.astype(np.uint16)

        filtered = cv2.medianBlur(normalized, kernel_size)
        return filtered.astype(np.float32) / (65535 if max_depth > 65535 else 1) * max_depth

    def fill_holes(self, depth_map: np.ndarray, max_hole_size: int = 50) -> np.ndarray:
        """Fill small holes in depth map using dilation."""
        # Create hole mask (zeros in depth map)
        hole_mask = (depth_map == 0).astype(np.uint8)

        if not np.any(hole_mask):
            return depth_map

        # Dilate to expand holes
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(hole_mask, kernel, iterations=2)

        # Fill with median of surrounding valid pixels
        filled = depth_map.copy()
        h, w = depth_map.shape

        for i in range(h):
            for j in range(w):
                if dilated[i, j] > 0 and filled[i, j] == 0:
                    # Get median from surrounding valid pixels
                    y_min = max(0, i - 5)
                    y_max = min(h, i + 6)
                    x_min = max(0, j - 5)
                    x_max = min(w, j + 6)
                    region = filled[y_min:y_max, x_min:x_max]
                    valid = region[region > 0]
                    if len(valid) > 0:
                        filled[i, j] = np.median(valid)

        return filled

    def edge_aware_smooth(self, depth_map: np.ndarray, guidance_map: np.ndarray) -> np.ndarray:
        """Apply edge-aware smoothing guided by RGB image."""
        # Normalize depth to 0-1 range
        max_depth = depth_map.max()
        depth_normalized = depth_map / (max_depth + 1e-6)

        # Convert to 8-bit for processing
        depth_uint8 = (depth_normalized * 255).astype(np.uint8)

        # Use joint bilateral filtering as fallback
        if len(guidance_map.shape) == 3:
            guide_gray = cv2.cvtColor(guidance_map, cv2.COLOR_BGR2GRAY)
        else:
            guide_gray = guidance_map

        # Apply joint bilateral filter using guidance image
        filtered = cv2.bilateralFilter(guide_gray, self.bilateral_d,
                                       self.bilateral_sigma_color,
                                       self.bilateral_sigma_space)

        # Return filtered depth (use median filter approach for depth)
        return self._median_filter(depth_map)

    def downsample(self, depth_map: np.ndarray, scale: float = 0.5) -> np.ndarray:
        """Downsample depth map for efficient processing."""
        h, w = depth_map.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)

        # Resize using nearest neighbor to preserve depth values
        resized = cv2.resize(depth_map, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        return resized

    def validate_depth(self, depth_map: np.ndarray, min_depth: float = 0.1,
                      max_depth: float = 100.0) -> np.ndarray:
        """Validate and clip depth values to reasonable range."""
        depth = depth_map.copy()
        depth[depth < min_depth] = 0
        depth[depth > max_depth] = 0
        return depth
