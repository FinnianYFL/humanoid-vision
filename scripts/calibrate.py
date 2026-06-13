#!/usr/bin/env python3
"""INT8 calibration script for TensorRT YOLOv8 models."""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Generator, Optional
import numpy as np

try:
    import tensorrt as trt
    HAS_TENSORRT = True
except ImportError:
    HAS_TENSORRT = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class CalibrationDataLoader:
    """Loads and preprocesses calibration images in batches."""

    def __init__(self, dataset_path: str, input_shape: tuple = (640, 640), batch_size: int = 1):
        self.dataset_path = Path(dataset_path)
        self.input_shape = input_shape
        self.batch_size = batch_size
        self.image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        self.files = self._find_images()
        self._batch_idx = 0

    def _find_images(self) -> List[Path]:
        images = []
        for ext in self.image_extensions:
            images.extend(self.dataset_path.glob(f"*{ext}"))
            images.extend(self.dataset_path.glob(f"*{ext.upper()}"))
        return sorted(images)

    def _load_image(self, path: Path) -> Optional[np.ndarray]:
        """Load an image, resize to input_shape, and normalize to [0, 1]."""
        if HAS_CV2:
            img = cv2.imread(str(path))
            if img is None:
                return None
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            from PIL import Image
            img = Image.open(str(path)).convert("RGB")
            img = np.array(img)
        img = cv2.resize(img, self.input_shape) if HAS_CV2 else np.array(
            Image.fromarray(img).resize(self.input_shape)
        )
        img = img.astype(np.float32) / 255.0
        # HWC -> CHW
        img = np.transpose(img, (2, 0, 1))
        return img

    def preprocess(self, image_path: Path) -> np.ndarray:
        """Load and preprocess a single image, returning a batch of 1."""
        img = self._load_image(image_path)
        if img is None:
            return np.zeros((3, *self.input_shape), dtype=np.float32)
        return np.expand_dims(img, axis=0)

    def get_batch(self) -> Optional[np.ndarray]:
        """Return the next batch of preprocessed images, or None when exhausted."""
        total = len(self.files)
        if self._batch_idx >= total:
            return None

        end = min(self._batch_idx + self.batch_size, total)
        batch_images = []
        for path in self.files[self._batch_idx:end]:
            img = self._load_image(path)
            if img is not None:
                batch_images.append(img)

        self._batch_idx = end
        if not batch_images:
            return None
        return np.stack(batch_images, axis=0)

    def __iter__(self) -> Generator[np.ndarray, None, None]:
        self._batch_idx = 0
        return self

    def __next__(self) -> np.ndarray:
        batch = self.get_batch()
        if batch is None:
            raise StopIteration
        return batch

    def __len__(self) -> int:
        return (len(self.files) + self.batch_size - 1) // self.batch_size


class Int8Calibrator(trt.IInt8LegacyCalibrator):
    """INT8 calibrator backed by a CalibrationDataLoader."""

    def __init__(self, data_loader: CalibrationDataLoader):
        trt.IInt8LegacyCalibrator.__init__(self)
        self.data_loader = data_loader
        self.batch_size = data_loader.batch_size
        self._current_batch = 0

    def get_batch(self, names) -> List[int]:
        batch = self.data_loader.get_batch()
        if batch is None:
            return []
        assert batch.flags["C_CONTIGUOUS"], "Input batch must be row-major"
        d_input = int(np.array(batch, dtype=np.float32).ctypes.data)
        self._current_batch += 1
        return [d_input]

    def get_batch_size(self) -> int:
        return self.batch_size

    def read_calibration_cache(self) -> Optional[bytes]:
        cache_path = "models/calibration.cache"
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache: bytes) -> None:
        cache_path = "models/calibration.cache"
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "wb") as f:
            f.write(cache)


def calibrate_model(onnx_path: str, data_loader: CalibrationDataLoader,
                   output_cache: str) -> bool:
    """Run INT8 calibration on an ONNX model and write the calibration cache."""
    if not HAS_TENSORRT:
        raise RuntimeError("TensorRT is not installed")

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = builder.create_common_parser(network)

    with open(onnx_path, "rb") as f:
        parser.parse(f.read())

    config = builder.create_builder_config()
    config.max_workspace_size = 1 << 30
    config.set_flag(trt.BuilderFlag.INT8)
    config.int8_calibrator = Int8Calibrator(data_loader)

    engine = builder.build_engine(network, config)
    if engine is None:
        raise RuntimeError("Calibration failed: could not build engine")

    os.makedirs(os.path.dirname(output_cache) or ".", exist_ok=True)
    with open(output_cache, "wb") as f:
        f.write(engine.serialize())

    print(f"Calibration cache saved to: {output_cache}")
    return True


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate an INT8 calibration cache for a TensorRT engine",
        epilog="""
Example:
  python scripts/calibrate.py \\
      --model models/yolov8n.onnx \\
      --dataset data/coco_val2017/ \\
      --output models/calibration.cache \\
      --num-images 100 \\
      --batch-size 1
        """
    )
    parser.add_argument("--model", "-m", required=True, help="Input ONNX model path")
    parser.add_argument("--dataset", "-d", required=True, help="Calibration image directory")
    parser.add_argument("--output", "-o", required=True, help="Output calibration cache path")
    parser.add_argument(
        "--num-images", "-n", type=int, default=1000,
        help="Maximum number of calibration images to use (default: 1000)"
    )
    parser.add_argument("--batch-size", "-b", type=int, default=1, help="Batch size (default: 1)")
    parser.add_argument(
        "--input-shape", "-s", nargs=2, type=int, default=[640, 640],
        help="Model input size as H W (default: 640 640)"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.model):
        print(f"[Error] Model not found: {args.model}")
        sys.exit(1)
    if not os.path.exists(args.dataset):
        print(f"[Error] Dataset not found: {args.dataset}")
        sys.exit(1)

    print("TensorRT INT8 Calibration")
    print(f"  Model:       {args.model}")
    print(f"  Dataset:     {args.dataset}")
    print(f"  Output:      {args.output}")
    print(f"  Num images:  {args.num_images}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Input shape: {'x'.join(map(str, args.input_shape))}")

    data_loader = CalibrationDataLoader(
        args.dataset,
        input_shape=tuple(args.input_shape),
        batch_size=args.batch_size
    )
    # Limit images if requested
    data_loader.files = data_loader.files[: args.num_images]
    print(f"  Loaded {len(data_loader.files)} calibration images")

    try:
        calibrate_model(args.model, data_loader, args.output)
    except Exception as e:
        print(f"[Error] Calibration failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
