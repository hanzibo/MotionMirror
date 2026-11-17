"""Lossless single-flight image slot and reusable OpenCV undistortion maps."""
from pathlib import Path
import numpy as np

MAX_IMAGE_BYTES = 128 * 1024 * 1024


def input_wait_breakdown(submitted_ns, prepare_ns, previous_published_ns):
    """Split pending-input age from time after both input and previous result exist."""
    if previous_published_ns is None:
        return dict(input_wait_ms=(prepare_ns-submitted_ns)/1e6)
    return dict(input_wait_ms=(prepare_ns-submitted_ns)/1e6,
                input_wait_previous_job_ms=max(0,min(prepare_ns,previous_published_ns)-submitted_ns)/1e6,
                input_wait_after_ready_ms=(prepare_ns-max(submitted_ns,previous_published_ns))/1e6)


class ImageSlot:
    # Writer owns the slot until the corresponding result/error arrives.
    def __init__(self, path):
        self.path = Path(path)
        self.mapping = None

    def write(self, bgr):
        if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError('SAM 图像必须为 uint8 H×W×3')
        size = bgr.nbytes
        if not 0 < size <= MAX_IMAGE_BYTES:
            raise ValueError('SAM 图像过大')
        if self.mapping is None or self.mapping.size != size:
            self.close()
            self.mapping = np.memmap(self.path, mode='w+', dtype=np.uint8, shape=(size,))
        self.mapping[:] = bgr.reshape(-1)
        return dict(shape=list(bgr.shape), nbytes=size)

    def close(self):
        if self.mapping is not None:
            self.mapping._mmap.close()
            self.mapping = None


def read_slot(path, descriptor):
    shape = descriptor['shape']
    if (len(shape) != 3 or any(type(n) is not int or n <= 0 for n in shape)
            or shape[2] != 3):
        raise ValueError('SAM 共享图像布局无效')
    size = shape[0] * shape[1] * shape[2]
    if size > MAX_IMAGE_BYTES or size != descriptor['nbytes'] or Path(path).stat().st_size != size:
        raise ValueError('SAM 共享图像长度无效')
    # Own the decoded image; no reference survives to the next request's slot.
    return np.fromfile(path, dtype=np.uint8).reshape(shape)


class Undistorter:
    def __init__(self):
        self.key = None
        self.maps = None

    def apply(self, rgb, k, distortion):
        import cv2
        if np.isfinite(distortion).all() and not np.any(distortion):
            return rgb  # Already rectified capture, preserving K and original pixels.
        key = (rgb.shape[:2], np.asarray(k).tobytes(), np.asarray(distortion).tobytes())
        if key != self.key:
            h, w = rgb.shape[:2]
            self.maps = cv2.initUndistortRectifyMap(k, distortion, None, k, (w, h), cv2.CV_16SC2)
            self.key = key
        return cv2.remap(rgb, *self.maps, interpolation=cv2.INTER_LINEAR)
