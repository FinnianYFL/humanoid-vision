#!/usr/bin/env python3
"""YOLOv8 to TensorRT INT8 quantization script."""

import os
import sys
import argparse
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


class Int8Calibrator(trt.IInt8LegacyCalibrator):
    """INT8 calibration wrapper for TensorRT builder."""

    def __init__(self, data_loader, input_shape=(1, 3, 640, 640)):
        trt.IInt8LegacyCalibrator.__init__(self)
        self.data_loader = data_loader
        self.batch_size = input_shape[0]
        self.current_batch = 0
        self.cache_file = "models/calibration.cache"
        self._batch = None

    def get_batch(self, names):
        self._batch = self.data_loader.get_batch()
        if self._batch is None:
            return []
        assert self._batch.flags["C_CONTIGUOUS"], "Input batch must be row-major (C order)"
        d_input = int(np.array(self._batch, dtype=np.float32).ctypes.data)
        self.current_batch += 1
        return [d_input]

    def get_batch_size(self):
        return self.batch_size

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f:
            f.write(cache)


class SimpleDataLoader:
    """Minimal batched data loader for calibration."""

    def __init__(self, image_dir, batch_size=1, input_size=(640, 640)):
        self.image_dir = image_dir
        self.batch_size = batch_size
        self.input_size = input_size
        self._build_file_list()

    def _build_file_list(self):
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        import glob
        files = []
        for ext in exts:
            files += glob.glob(os.path.join(self.image_dir, f"*{ext}")) or []
            files += glob.glob(os.path.join(self.image_dir, f"*{ext.upper()}")) or []
        self.files = sorted(files)

    def _load_image(self, path):
        if HAS_CV2:
            img = cv2.imread(path)
            if img is None:
                return None
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.input_size)
        else:
            from PIL import Image
            img = Image.open(path).convert("RGB")
            img = img.resize(self.input_size)
            img = np.array(img)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        return img

    def get_batch(self):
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

    def __iter__(self):
        self._batch_idx = 0
        return self

    def __next__(self):
        batch = self.get_batch()
        if batch is None:
            raise StopIteration
        return batch

    def __len__(self):
        return (len(self.files) + self.batch_size - 1) // self.batch_size


def build_engine(onnx_path: str, output_path: str, precision: str = "FP16",
                 workspace_size: int = 1 << 30, max_batch_size: int = 1,
                 data_loader=None):
    """Build a TensorRT engine from an ONNX model."""
    if not HAS_TENSORRT:
        raise RuntimeError("TensorRT is not installed. Install with: pip install tensorrt")

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = builder.create_common_parser(network)

    with open(onnx_path, "rb") as f:
        data = f.read()
        parser.parse(data)

    config = builder.create_builder_config()
    config.max_workspace_size = workspace_size

    if precision == "FP16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "INT8":
        config.set_flag(trt.BuilderFlag.INT8)
        if data_loader is None:
            raise ValueError("INT8 precision requires a data_loader providing calibration images")
        calibrator = Int8Calibrator(data_loader)
        config.int8_calibrator = calibrator
    else:
        config.set_flag(trt.BuilderFlag.STRICT_TYPES)

    engine = builder.build_engine(network, config)
    if engine is None:
        raise RuntimeError("TensorRT engine build failed -- check that the ONNX model is valid")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(engine.serialize())

    return output_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert an ONNX model to a TensorRT engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Precision modes:
  FP32  -- Full 32-bit floating point (default for compatibility)
  FP16  -- Half precision (fastest on Ampere/Jetson GPUs)
  INT8  -- 8-bit integer (requires calibration data)

Examples:
  # FP16 on Jetson Orin:
  python scripts/quantize_model.py -m models/yolov8n.onnx -o models/yolov8n.fp16.engine --precision FP16

  # INT8 with calibration:
  python scripts/quantize_model.py -m models/yolov8n.onnx -o models/yolov8n.int8.engine \\
      --precision INT8 --calibration-data data/calibration/
        """
    )
    parser.add_argument("--model", "-m", required=True, help="Input ONNX model path")
    parser.add_argument("--output", "-o", required=True, help="Output engine path (.engine)")
    parser.add_argument(
        "--precision", "-p", default="FP16",
        choices=["FP32", "FP16", "INT8"],
        help="TensorRT precision mode (default: FP16)"
    )
    parser.add_argument(
        "--workspace-size", "-w", type=int, default=1 << 30,
        help="Maximum workspace size in bytes (default: 1 GiB)"
    )
    parser.add_argument(
        "--max-batch-size", "-b", type=int, default=1,
        help="Maximum inference batch size (default: 1)"
    )
    parser.add_argument(
        "--calibration-data", "-c", default=None,
        help="Directory containing calibration images (required for INT8)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=1,
        help="Calibration batch size (default: 1)"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.model):
        print(f"[Error] Model file not found: {args.model}")
        sys.exit(1)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    data_loader = None
    if args.precision == "INT8":
        if not args.calibration_data:
            print("[Error] INT8 precision requires --calibration-data")
            sys.exit(1)
        if not os.path.exists(args.calibration_data):
            print(f"[Error] Calibration directory not found: {args.calibration_data}")
            sys.exit(1)
        print(f"Loading calibration images from: {args.calibration_data}")
        data_loader = SimpleDataLoader(
            args.calibration_data,
            batch_size=args.batch_size,
            input_size=(640, 640)
        )
        print(f"Found {len(data_loader.files)} images, batch size {args.batch_size}")

    print(f"Quantizing model: {args.model}")
    print(f"Output:           {args.output}")
    print(f"Precision:        {args.precision}")
    print(f"Workspace:        {args.workspace_size / (1<<30):.1f} GiB")
    print(f"Batch size:       {args.max_batch_size}")

    try:
        output = build_engine(
            args.model, args.output, args.precision,
            workspace_size=args.workspace_size,
            max_batch_size=args.max_batch_size,
            data_loader=data_loader
        )
        print(f"\nTensorRT engine saved to: {output}")
    except Exception as e:
        print(f"[Error] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
