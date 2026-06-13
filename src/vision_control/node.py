"""ROS2 main node for humanoid vision perception pipeline."""
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
import time
import yaml
import os

from .pipeline.distortion import DistortionCorrector
from .pipeline.depth_filter import DepthFilter
from .pipeline.association import DepthAssociator
from .ai.detector import ObjectDetector
from .ai.tracker import ObjectTracker
from .ai.tensorrt import TensorRTInference
from .ros.publisher import VisionPublisher
from .ros.subscriber import VisionSubscriber
from .utils.logger import get_logger


class VisionControlNode(Node):
    """Main ROS2 node coordinating the vision perception pipeline."""

    def __init__(self):
        super().__init__("vision_control_node")
        self.logger = get_logger("VisionControl")
        self._start_time = time.time()
        self._frame_count = 0
        self._last_fps_time = time.time()

        self.logger.info("Initializing VisionControlNode...")

        # Create callback group for thread-safe execution
        self._cb_group = ReentrantCallbackGroup()

        # Initialize publishers and subscribers
        self.publisher = VisionPublisher()
        self.subscriber = VisionSubscriber(callback_group=self._cb_group)

        # Initialize pipeline components
        self.detector = None
        self.tracker = ObjectTracker()
        self.depth_filter = DepthFilter()
        self.depth_associator = DepthAssociator()

        # Performance tracking
        self._latency_sum = 0.0
        self._latency_count = 0

        # Load configuration
        self._load_config()

        # Wire up subscriber callbacks
        self.subscriber.set_rgb_callback(self._on_rgb_depth)

        self.logger.info("VisionControlNode initialized successfully")

    def _load_config(self):
        """Load configuration from YAML files."""
        try:
            # Determine config path (support both absolute and relative paths)
            config_paths = [
                '/workspace/config/model.yaml',
                'config/model.yaml',
                os.path.join(os.path.dirname(__file__), '..', '..', 'config', 'model.yaml')
            ]

            model_config = None
            for config_path in config_paths:
                if os.path.exists(config_path):
                    with open(config_path, 'r') as f:
                        model_config = yaml.safe_load(f)
                    break

            if model_config is None:
                raise FileNotFoundError("model.yaml not found")

            model_path = model_config['model']['detector']['engine_path']
            conf_threshold = model_config['model']['detector']['conf_threshold']
            nms_threshold = model_config['model']['detector']['nms_threshold']

            # Initialize detector
            self.detector = ObjectDetector(
                model_path=model_path,
                conf_threshold=conf_threshold,
                nms_threshold=nms_threshold
            )
            self.detector.load_model()
            self.logger.info(f"Model loaded: {model_path}")

        except Exception as e:
            self.logger.warning(f"Failed to load model config: {e}")
            # Continue without detector for testing
            self.detector = ObjectDetector("dummy.engine")

    def _on_rgb_depth(self, rgb, depth, stamp):
        """Callback for synchronized RGB-D frames."""
        frame_start = time.time()

        try:
            # Step 1: Depth filtering
            depth_filtered = self.depth_filter.filter(depth)

            # Step 2: Object detection
            detections = self.detector.detect(rgb)

            if not detections:
                self.publisher.publish_latency(0)
                return

            # Step 3: Depth association (2D -> 3D)
            associations = self.depth_associator.associate(detections, depth_filtered)

            # Step 4: Object tracking
            tracks = self.tracker.update(detections)

            # Step 5: Build output with tracking info
            output_objects = []
            for track in tracks:
                # Find matching association
                assoc = next(
                    (a for a in associations if a['bbox'].class_id == track.class_id),
                    None
                )
                output_objects.append({
                    'track_id': track.track_id,
                    'detection': track,
                    'position_3d': assoc['position_3d'] if assoc else None
                })

            # Step 6: Publish results
            self.publisher.publish_detections(output_objects)

            # Step 7: Publish latency
            latency_ms = (time.time() - frame_start) * 1000
            self.publisher.publish_latency(latency_ms)

            # Update performance stats
            self._update_performance(latency_ms)

        except Exception as e:
            self.logger.error(f"Frame processing failed: {e}")

    def _update_performance(self, latency_ms: float):
        """Update and log performance metrics."""
        self._latency_sum += latency_ms
        self._latency_count += 1
        self._frame_count += 1

        # Log FPS every second
        current_time = time.time()
        if current_time - self._last_fps_time >= 1.0:
            fps = self._frame_count / (current_time - self._last_fps_time)
            avg_latency = self._latency_sum / self._latency_count if self._latency_count > 0 else 0

            self.logger.info(
                f"FPS: {fps:.1f}, Avg Latency: {avg_latency:.1f}ms, "
                f"Frames: {self._frame_count}"
            )

            # Reset counters
            self._frame_count = 0
            self._latency_sum = 0
            self._latency_count = 0
            self._last_fps_time = current_time

    def spin(self):
        """Main spin loop."""
        self.get_logger().info("Vision pipeline spinning...")

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.01)

            # Additional processing if needed
            # (RGB-D frames are handled via callbacks)

        self.shutdown()

    def shutdown(self):
        """Clean up resources."""
        self.get_logger().info("Shutting down VisionControlNode...")
        self.publisher.destroy_node()
        self.subscriber.destroy_node()
        self.destroy_node()
        self.get_logger().info("Shutdown complete")


def main(args=None):
    rclpy.init(args=args)
    try:
        node = VisionControlNode()
        node.spin()
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
