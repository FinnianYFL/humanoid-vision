#!/bin/bash
set -e
IMAGE_NAME=""
IMAGE_TAG=""
FULL_IMAGE_NAME=":"
ROS_DISTRO=""
BASE_IMAGE=""
while [[ $# -gt 0 ]]; do
    case  in
        --no-cache)
            NO_CACHE="--no-cache"
            shift
            ;;
        --tag)
            IMAGE_TAG=""
            FULL_IMAGE_NAME=":"
            shift 2
            ;;
        *)
            echo "Unknown option: "
            exit 1
            ;;
    esac
done
echo "Building "
echo "Base image: "
echo "ROS distro: "
docker build  \
    --build-arg BASE_IMAGE="" \
    --build-arg ROS_DISTRO="" \
    -t "" \
    -f Dockerfile \
    .
echo "Build complete: "
