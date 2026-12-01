"""Observe optional accessories with the local FaceAttribNet model."""

from pathlib import Path

import cv2
import numpy as np


MODEL_PATH = Path(__file__).resolve().parent / "assets" / "face_attrib_net.onnx"
INPUT_SIZE = 128
THRESHOLD = 0.8


def _prepare_crop(crop: np.ndarray) -> np.ndarray:
    height, width = crop.shape[:2]
    scale = min(INPUT_SIZE / height, INPUT_SIZE / width)
    resized_height = max(1, int(height * scale))
    resized_width = max(1, int(width * scale))
    top = (INPUT_SIZE - resized_height) // 2
    left = (INPUT_SIZE - resized_width) // 2

    # Qualcomm expects float RGB in [0, 1] and preserves the crop's aspect ratio.
    pixels = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    resized = cv2.resize(pixels, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.float32)
    canvas[top:top + resized_height, left:left + resized_width] = resized
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None])


def _observed_labels(probabilities: np.ndarray) -> tuple[str, ...]:
    # FaceAttribNet returns left eye, right eye, eyeglasses, mask and sunglasses.
    values = np.asarray(probabilities).reshape(-1)
    if values.shape != (5,) or not np.isfinite(values[2:]).all():
        raise ValueError("FaceAttribNet returned invalid accessory probabilities.")

    glasses, mask, sunglasses = values[2:]
    if not np.all((0 <= values[2:]) & (values[2:] <= 1)):
        raise ValueError("FaceAttribNet returned accessory probabilities outside [0, 1].")

    labels = []
    if mask >= THRESHOLD:
        labels.append("mask")
    if sunglasses >= THRESHOLD:
        labels.append("sunglasses")
    elif glasses >= THRESHOLD:
        labels.append("glasses")
    return tuple(labels)


class AccessoryObserver:
    def __init__(self):
        self.warning: str | None = None
        self._session = None
        self._input_name = ""
        self._output_name = ""
        self._closed = False
        if not MODEL_PATH.is_file():
            self.warning = "FaceAttribNet is missing. Restore the bundled model files."

    @property
    def available(self) -> bool:
        return not self._closed and self.warning is None

    def _load(self) -> None:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        session = onnxruntime.InferenceSession(
            str(MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"]
        )

        image, = session.get_inputs()
        probabilities, = session.get_outputs()
        if tuple(image.shape[1:]) != (3, INPUT_SIZE, INPUT_SIZE) or probabilities.shape[-1] != 5:
            raise ValueError("The FaceAttribNet model has an unexpected input or output shape.")
        self._input_name = image.name
        self._output_name = probabilities.name
        self._session = session

    def observe(self, crops_bgr: list[np.ndarray]) -> list[tuple[str, ...]]:
        results = [()] * len(crops_bgr)
        if not crops_bgr or not self.available:
            return results

        for index, crop in enumerate(crops_bgr):
            if crop.ndim != 3 or crop.shape[2] != 3 or not crop.size or crop.dtype != np.uint8:
                continue
            try:
                if self._session is None:
                    self._load()
                output, = self._session.run([self._output_name], {self._input_name: _prepare_crop(crop)})
                results[index] = _observed_labels(output)
            except Exception as error:
                # An optional model failure should leave face liveness available.
                self.warning = f"FaceAttribNet could not run. {error}"
                self.close()
                break
        return results

    def close(self) -> None:
        self._session = None
        self._closed = True
