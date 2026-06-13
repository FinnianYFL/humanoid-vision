"""ROS2 topic publisher for vision results."""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, Reliability, History
from rclpy.time import Time
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, NavSatFix
from geometry_msgs.msg import PoseWithCovariance, TwistWithCovariance, Pose, Twist, Vector3, Point
from nav_msgs.msg import Odometry
from std_msgs.msg import Header, Float32, Float32MultiArray
from vision_control.ros.msg import TrackedObjects, TrackedObject
from typing import List, Optional, Dict, Any
import numpy as np


class VisionPublisher(Node):
    """ROS2 publisher for vision perception results."""

    def __init__(self, node_name: str = "vision_publisher", qos_depth: int = 10):
        super().__init__(node_name)
        qos = QoSProfile(depth=qos_depth, reliability=Reliability.RELIABLE, history=History.KEEP_LAST)

        # Declare topic-publication gates
        self.declare_parameter("publish_depth_cloud", True)
        self.declare_parameter("publish_odom", True)
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("camera_frame", "camera_link")

        # Core publishers
        self.detection_pub = self.create_publisher(TrackedObjects, "/vision/objects_3d", qos)
        self.depth_cloud_pub = self.create_publisher(PointCloud2, "/vision/depth_cloud", qos)
        self.odom_pub = self.create_publisher(Odometry, "/vision/odom", qos)
        self.perf_pub = self.create_publisher(Float32, "/vision/latency_ms", qos)

        self.get_logger().info(f"VisionPublisher '{node_name}' initialized")

    def publish_detections(self, objects: List[Dict]):
        """Publish 3D tracked object list."""
        msg = TrackedObjects()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.get_parameter("camera_frame").value

        for obj in objects:
            track = TrackedObject()
            track.track_id = obj.get("track_id", 0)

            det = obj["detection"]
            track.class_id = det.class_id
            track.class_name = det.class_name
            track.confidence = det.confidence

            # 2D bounding box
            track.bbox_x1 = float(det.bbox[0])
            track.bbox_y1 = float(det.bbox[1])
            track.bbox_x2 = float(det.bbox[2])
            track.bbox_y2 = float(det.bbox[3])

            # 3D position
            pos_3d = obj["position_3d"]
            if pos_3d:
                track.position.x = float(pos_3d[0])
                track.position.y = float(pos_3d[1])
                track.position.z = float(pos_3d[2])

            msg.objects.append(track)

        self.detection_pub.publish(msg)

    def publish_depth_cloud(self, cloud_msg: PointCloud2):
        """Publish filtered point cloud if enabled."""
        if self.get_parameter("publish_depth_cloud").value:
            self.depth_cloud_pub.publish(cloud_msg)

    def publish_odom(self, position: np.ndarray, velocity: np.ndarray,
                     stamp: Optional[Time] = None):
        """Publish odometry (visual odometry from depth structure)."""
        if not self.get_parameter("publish_odom").value:
            return

        odom_frame = self.get_parameter("odom_frame").value
        base_frame = self.get_parameter("base_frame").value

        msg = Odometry()
        msg.header.stamp = stamp if stamp else self.get_clock().now().to_msg()
        msg.header.frame_id = odom_frame
        msg.child_frame_id = base_frame
        msg.pose.pose.position.x = float(position[0])
        msg.pose.pose.position.y = float(position[1])
        msg.pose.pose.position.z = float(position[2])
        msg.twist.twist.linear.x = float(velocity[0])
        msg.twist.twist.linear.y = float(velocity[1])
        msg.twist.twist.linear.z = float(velocity[2])

        self.odom_pub.publish(msg)

    def publish_latency(self, latency_ms: float):
        """Publish single-frame processing latency in milliseconds."""
        msg = Float32()
        msg.data = latency_ms
        self.perf_pub.publish(msg)

    def destroy_node(self):
        """Clean up ROS resources."""
        super().destroy_node()
