# Humanoid Robot Vision Perception Control Module
ARG BASE_IMAGE=nvcr.io/nvidia/l4t-jetpack:r36.2.0
FROM ${BASE_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive
ARG ROS_DISTRO=humble

ENV DEBIAN_FRONTEND=${DEBIAN_FRONTEND}
ENV ROS_DISTRO=${ROS_DISTRO}
ENV PYTHONPATH=/workspace/src:/opt/ros/${ROS_DISTRO}/lib/python3/site-packages:$PYTHONPATH

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3-pip python3-dev python3-numpy python3-opencv \
    libopencv-dev libeigen3-dev libyaml-cpp-dev \
    git wget curl build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install ROS2 Python packages
RUN pip3 install --no-cache-dir \
    rclpy sensor_msgs nav_msgs std_msgs vision_msgs image_transport \
    message_filters cv_bridge --extra-index-url https://pypi.simple-ros2.org/simple

# Install AI/ML dependencies
RUN pip3 install --no-cache-dir tensorrt pycuda torch torchvision onnx onnxruntime polygraphy

# Create workspace directories
RUN mkdir -p /workspace/src /workspace/models /workspace/config /workspace/logs
WORKDIR /workspace

# Copy source code
COPY src/ /workspace/src/
COPY config/ /workspace/config/
COPY models/ /workspace/models/

# Install vision_control package
RUN cd /workspace/src && pip3 install -e .

# Update PYTHONPATH for runtime
ENV PYTHONPATH=/workspace/src:$PYTHONPATH

# Expose ROS2 and monitoring ports
EXPOSE 8888 9090

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python3 -c "import rclpy; rclpy.ok()" || exit 1

CMD ["bash"]