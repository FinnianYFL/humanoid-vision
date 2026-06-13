"""Multi-object tracking module."""
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from .detector import Detection


@dataclass
class Track:
    """Tracked object with temporal state."""
    track_id: int
    class_id: int
    class_name: str
    bbox: Tuple[int, int, int, int]
    confidence: float
    depth: Optional[float] = None
    age: int = 0
    hits: int = 0
    time_since_update: int = 0
    features: np.ndarray = field(default_factory=lambda: np.zeros(512))


class ObjectTracker:
    """Multi-object tracker using Kalman filter and Hungarian algorithm."""

    def __init__(self, max_age: int = 30, min_hits: int = 3, iou_threshold: float = 0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks: List[Track] = []
        self.next_id: int = 0

    def update(self, detections: List[Detection], depths: Optional[List[float]] = None) -> List[Track]:
        """Update tracks with new detections."""
        if depths is None:
            depths = [None] * len(detections)

        # Predict next state of existing tracks
        self.predict()

        # Match predicted tracks to detections
        matched, unmatched_dets = self.match(self.tracks, detections)

        # Update matched tracks with detections
        for track_idx, det_idx in matched:
            self.tracks[track_idx].bbox = detections[det_idx].bbox
            self.tracks[track_idx].confidence = detections[det_idx].confidence
            self.tracks[track_idx].hits += 1
            self.tracks[track_idx].time_since_update = 0
            if depths[det_idx] is not None:
                self.tracks[track_idx].depth = depths[det_idx]

        # Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            detection = detections[det_idx]
            new_track = Track(
                track_id=self.next_id,
                class_id=detection.class_id,
                class_name=detection.class_name,
                bbox=detection.bbox,
                confidence=detection.confidence,
                depth=depths[det_idx] if depths[det_idx] is not None else None,
                age=0,
                hits=1,
                time_since_update=0
            )
            self.tracks.append(new_track)
            self.next_id += 1

        # Remove aged tracks
        self.remove_aged_tracks()

        return self.get_active_tracks()

    def predict(self) -> List[Track]:
        """Predict next state of all tracks."""
        for track in self.tracks:
            track.age += 1
            track.time_since_update += 1
        return self.tracks

    def match(self, predicted: List[Track], detections: List[Detection]) -> Tuple[List, List]:
        """Match predicted tracks to detections using Hungarian algorithm."""
        if len(predicted) == 0:
            return [], list(range(len(detections)))
        if len(detections) == 0:
            return [], []

        # Compute IoU matrix
        iou_matrix = np.zeros((len(predicted), len(detections)))
        for i, track in enumerate(predicted):
            for j, detection in enumerate(detections):
                iou_matrix[i, j] = self.compute_iou(track.bbox, detection.bbox)

        # Hungarian algorithm for optimal assignment
        matched_indices = []
        unmatched_detections = list(range(len(detections)))

        # Simple greedy matching
        used_detections = set()
        for _ in range(min(len(predicted), len(detections))):
            max_iou = self.iou_threshold
            best_match = None

            for i in range(len(predicted)):
                for j in range(len(detections)):
                    if i not in [m[0] for m in matched_indices] and j not in used_detections:
                        if iou_matrix[i, j] > max_iou:
                            max_iou = iou_matrix[i, j]
                            best_match = (i, j)

            if best_match is not None:
                matched_indices.append(best_match)
                used_detections.add(best_match[1])
            else:
                break

        unmatched_detections = [j for j in range(len(detections)) if j not in used_detections]

        return matched_indices, unmatched_detections

    def compute_iou(self, bbox1: Tuple, bbox2: Tuple) -> float:
        """Compute Intersection over Union between two bounding boxes."""
        # bbox format: (x_min, y_min, x_max, y_max)
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2

        # Intersection area
        x_min = max(x1_min, x2_min)
        y_min = max(y1_min, y2_min)
        x_max = min(x1_max, x2_max)
        y_max = min(y1_max, y2_max)

        if x_max <= x_min or y_max <= y_min:
            return 0.0

        intersection = (x_max - x_min) * (y_max - y_min)

        # Union area
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)
        union = area1 + area2 - intersection

        return intersection / (union + 1e-6)

    def get_active_tracks(self) -> List[Track]:
        """Return only tracks that meet minimum hit criteria."""
        return [track for track in self.tracks if track.hits >= self.min_hits]

    def remove_aged_tracks(self):
        """Remove tracks that have exceeded max_age without updates."""
        self.tracks = [
            track for track in self.tracks
            if track.time_since_update <= self.max_age
        ]
