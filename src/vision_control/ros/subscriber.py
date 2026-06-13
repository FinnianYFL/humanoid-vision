"""ROS2 topic subscriber for camera data input."""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, Reliability, History
from rclpy.callback_groups import CallbackGroup
from sensor_msgs.msg import Image, CameraInfo
from message_filters import Subscriber, ApproximateTimeSynchronizer
from typing import Callable, Optional, List, Tuple
import numpy as np
import cv_bridge


_cv_bridge = cv_bridge.CvBridge()


class VisionSubscriber(Node):
    """Subscribes to ROS2 camera topics and synchronizes multi-camera feeds."""

    def __init__(self, node_name: str = "vision_subscriber",
                 qos_depth: int = 10, callback_group: Optional[CallbackGroup] = None):
        super().__init__(node_name, callback_group=callback_group)
        qos = QoSProfile(depth=qos_depth, reliability=Reliability.RELIABLE, history=History.KEEP_LAST)

        # RGB image subscription
        self.rgb_sub = Subscriber(self, "/camera/color/image_raw", Image, qos_profile=qos)

        # Depth image subscription
        self.depth_sub = Subscriber(self, "/camera/depth/image_raw", Image, qos_profile=qos)

        # Approximate-time synchronizer (slop = 0.1 s)
        self._sync = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub],
            queue_size=10,
            slop=0.1,
        )
        self._sync.registerCallback(self._on_sync_callback)

        # Separate depth callback (raw depth stream)
        self.depth_sub.registerCallback(self._on_depth_callback)

        self._rgb_callback: Optional[Callable] = None
        self._depth_callback: Optional[Callable] = None

        self.get_logger().info(f"VisionSubscriber '{node_name}' initialized")

    def set_rgb_callback(self, callback: Callable[[np.ndarray], None]):
        """Set callback for synchronized RGB-D pairs (provides (rgb, depth, stamp))."""
        self._rgb_callback = callback

    def set_depth_callback(self, callback: Callable[[np.ndarray], None]):
        """Set callback for raw depth images."""
        self._depth_callback = callback

    def _on_sync_callback(self, rgb_msg: Image, depth_msg: Image):
        """Synchronized callback: process RGB + Depth as a pair."""
        rgb = self._image_msg_to_numpy(rgb_msg)
        depth = self._image_msg_to_numpy(depth_msg)
        stamp = rgb_msg.header.stamp

        if self._rgb_callback:
            self._rgb_callback(rgb, depth, stamp)

    def _on_depth_callback(self, depth_msg: Image):
        """Callback for raw depth image stream."""
        depth = self._image_msg_to_numpy(depth_msg)
        if self._depth_callback:
            self._depth_callback(depth)

    def _image_msg_to_numpy(self, msg: Image) -> np.ndarray:
        """Convert a ROS Image message to a numpy array using cv_bridge."""
        cv_image = _cv_bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        return np.asarray(cv_image)

    def destroy_node(self):
        """Clean up ROS resources."""
        super().destroy_node()

