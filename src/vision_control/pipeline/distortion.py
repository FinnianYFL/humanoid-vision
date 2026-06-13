"""Lens distortion correction for camera images."""
import numpy as np
from typing import Optional, Tuple
import cv2


class DistortionCorrector:
    """Corrects lens distortion in camera images using camera calibration parameters."""

    def __init__(self, camera_matrix: np.ndarray, dist_coeffs: np.ndarray,
                 new_camera_matrix: Optional[np.ndarray] = None):
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.new_camera_matrix = new_camera_matrix or camera_matrix
        self._remap_maps: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def correct(self, image: np.ndarray) -> np.ndarray:
        """Apply undistortion to an image."""
        if self.camera_matrix is None:
            return image

        return cv2.undistort(
            image,
            self.camera_matrix,
            self.dist_coeffs,
            newCameraMatrix=self.new_camera_matrix
        )

    def correct_points(self, points: np.ndarray) -> np.ndarray:
        """Undistort 2D image points."""
        if self.camera_matrix is None or len(points) == 0:
            return points

        points = np.array(points, dtype=np.float32).reshape(-1, 1, 2)

        undistorted = cv2.undistortPoints(
            points,
            self.camera_matrix,
            self.dist_coeffs,
            P=self.new_camera_matrix
        )

        return undistorted.reshape(-1, 2)

    def correct_points_3d(self, points: np.ndarray, rvec: np.ndarray,
                         tvec: np.ndarray) -> np.ndarray:
        """Undistort 3D points with rotation and translation."""
        if self.camera_matrix is None or len(points) == 0:
            return points

        points = np.array(points, dtype=np.float32).reshape(-1, 1, 3)

        # Convert rotation vector to matrix
        rvec_mat, _ = cv2.Rodrigues(np.array(rvec, dtype=np.float32))

        undistorted = cv2.undistortPoints(
            points,
            self.camera_matrix,
            self.dist_coeffs,
            R=rvec_mat,
            T=np.array(tvec, dtype=np.float32),
            P=self.new_camera_matrix
        )

        return undistorted.reshape(-1, 3)

    def get_remap_maps(self, image_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """Generate precomputed remap maps for efficient undistortion."""
        if self._remap_maps is not None:
            stored_size = self._remap_maps[0].shape
            if stored_size == image_size[::-1]:  # OpenCV uses HxW
                return self._remap_maps

        self._remap_maps = cv2.initUndistortRectifyMap(
            self.camera_matrix,
            self.dist_coeffs,
            np.eye(3),
            self.new_camera_matrix,
            image_size,
            cv2.CV_32FC1
        )

        return self._remap_maps

    def undistort(self, image: np.ndarray) -> np.ndarray:
        """Alias for correct() - correct lens distortion using camera intrinsics."""
        return self.correct(image)
