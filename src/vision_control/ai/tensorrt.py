"""TensorRT inference wrapper for optimized deep learning inference."""
import numpy as np
import tensorrt as trt
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# Suppress TensorRT verbose logging
trt_logger = trt.Logger(trt.Logger.WARNING)


class TensorRTInference:
    """High-performance TensorRT inference engine."""

    def __init__(self, engine_path: str, max_batch_size: int = 1, max_workspace_size: int = 1 << 30):
        self.engine_path = engine_path
        self.max_batch_size = max_batch_size
        self.max_workspace_size = max_workspace_size
        self.engine: Optional[trt.ICudaEngine] = None
        self.context: Optional[trt.IExecutionContext] = None
        self.inputs: List[trt.ICudaEngine] = []
        self.outputs: List[trt.ICudaEngine] = []
        self.bindings: List[int] = []  # GPU memory pointers
        self.binding_names: List[str] = []
        self.stream = None
        logger.info(f"TensorRTInference initialized with engine: {engine_path}")

    def load_engine(self) -> bool:
        """Load pre-built TensorRT engine from file."""
        try:
            with trt.Runtime(trt_logger) as runtime:
                with open(self.engine_path, 'rb') as f:
                    self.engine = runtime.deserialize_cuda_engine(f.read())

            if self.engine is None:
                logger.error("Failed to deserialize TensorRT engine")
                return False

            self.context = self.engine.create_execution_context()
            self.allocate_buffers()
            logger.info(f"Engine loaded successfully. Num bindings: {self.engine.num_bindings}")
            return True

        except FileNotFoundError:
            logger.error(f"Engine file not found: {self.engine_path}")
            return False
        except Exception as e:
            logger.error(f"Failed to load engine: {e}")
            return False

    def allocate_buffers(self):
        """Allocate GPU memory buffers for inputs and outputs."""
        if self.engine is None:
            raise RuntimeError("Engine not loaded")

        self.inputs = []
        self.outputs = []
        self.bindings = []
        self.binding_names = []

        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            shape = self.engine.get_binding_shape(i)
            dtype = self.engine.get_binding_dtype(i)

            # Calculate size
            size = np.prod(shape) * np.dtype(trt.nptype(dtype)).itemsize

            # Allocate GPU memory
            try:
                import pycuda.driver as cuda
                cuda.init()
                device = cuda.Device(0)
                ctx = device.make_context()
                buf = cuda.mem_alloc(size)
                ctx.pop()

                self.bindings.append(int(buf))
                self.binding_names.append(name)

                if self.engine.binding_is_input(i):
                    self.inputs.append(buf)
                    logger.debug(f"Input binding: {name}, shape: {shape}")
                else:
                    self.outputs.append(buf)
                    logger.debug(f"Output binding: {name}, shape: {shape}")

            except ImportError:
                # Fallback without actual GPU allocation
                logger.warning("PyCUDA not available, skipping GPU buffer allocation")
                self.bindings.append(0)

    def infer(self, inputs: List[np.ndarray]) -> List[np.ndarray]:
        """Run inference with given inputs."""
        if self.engine is None or self.context is None:
            raise RuntimeError("Engine not loaded")

        try:
            import pycuda.driver as cuda
            cuda.init()
            device = cuda.Device(0)
            ctx = device.make_context()
            ctx.push()

            try:
                # Copy inputs to GPU
                for i, input_data in enumerate(inputs):
                    if i < len(self.inputs):
                        cuda.memcpy_htod(self.inputs[i], input_data.astype(np.float32))

                # Execute inference
                success = self.context.execute_v2(bindings=self.bindings)

                if not success:
                    logger.error("Inference execution failed")
                    return []

                # Copy outputs from GPU
                results = []
                for i, output_buf in enumerate(self.outputs):
                    shape = self.engine.get_binding_shape(self.engine.num_bindings - len(self.outputs) + i)
                    output = np.empty(shape, dtype=np.float32)
                    cuda.memcpy_dtoh(output, output_buf)
                    results.append(output)

                ctx.pop()
                return results

            except Exception as e:
                ctx.pop()
                logger.error(f"Inference failed: {e}")
                raise

        except ImportError:
            logger.warning("PyCUDA not available, running in simulation mode")
            # Return dummy output for testing
            return [np.zeros((1, 84, 8400), dtype=np.float32)]

    def get_binding_index(self, name: str) -> int:
        """Get binding index for input/output name."""
        if self.engine is None:
            raise RuntimeError("Engine not loaded")

        for i in range(self.engine.num_bindings):
            if self.engine.get_binding_name(i) == name:
                return i
        return -1

    def get_binding_shape(self, name: str) -> Tuple[int, ...]:
        """Get shape of input/output binding."""
        if self.engine is None:
            raise RuntimeError("Engine not loaded")

        idx = self.get_binding_index(name)
        if idx >= 0:
            return tuple(self.engine.get_binding_shape(idx))
        raise ValueError(f"Binding not found: {name}")

    def get_binding_dtype(self, name: str) -> trt.DataType:
        """Get data type of input/output binding."""
        if self.engine is None:
            raise RuntimeError("Engine not loaded")

        idx = self.get_binding_index(name)
        if idx >= 0:
            return self.engine.get_binding_dtype(idx)
        raise ValueError(f"Binding not found: {name}")

    def cleanup(self):
        """Release all allocated resources."""
        if self.context:
            del self.context
            self.context = None

        if self.engine:
            del self.engine
            self.engine = None

        self.bindings = []
        self.inputs = []
        self.outputs = []
        logger.info("TensorRT engine cleanup completed")