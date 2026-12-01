"""Causal, monocular RGB observations from a headless Stella VSLAM process."""

from dataclasses import dataclass
import os
from pathlib import Path
from select import select
import struct
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

MAP_SHAPE = (3, 224, 224)
MAP_CHANNELS = ("landmarks", "visited_keyframes", "tracked_landmarks")
MAP_CONTRACT = "stella-rgb-mono-egocentric-sparse224-v1"
STELLA_REVISION = "e445b5452535e781fdf6777ec33a06f5f8f5e416"
_MAX_POINTS = 200_000
_STATUS = ("initializing", "tracked", "lost")
_HEADER_V1 = struct.Struct("<4I")
_HEADER_V2 = struct.Struct("<5I")


@dataclass(frozen=True)
class VisualSlamFrame:
    raster: np.ndarray
    position: np.ndarray | None
    rotation: np.ndarray | None
    status: str
    inliers: int
    landmarks: int
    processing_ms: float
    map_lineage: int = 0
    # Observed 3D landmarks in this exposure's optical frame, arbitrary Stella units.
    tracked_camera_points: np.ndarray | None = None


def _rasterize(position, rotation, points, units_per_cell, horizontal_forward):
    # Project onto the horizontal plane implied by a level vehicle launch and
    # the calibrated pitch of its fixed camera mount.
    vertical, horizontal = horizontal_forward
    forward_x = float(rotation[0, 2])
    forward_z = vertical * float(rotation[1, 2]) + horizontal * float(rotation[2, 2])
    length = np.hypot(forward_x, forward_z)
    if length < 1e-5:
        return np.zeros(MAP_SHAPE, dtype=np.uint8)
    forward_x /= length
    forward_z /= length
    raster = np.zeros(MAP_SHAPE, dtype=np.uint8)
    for channel, xyz in enumerate(points):
        dx, dy, dz = (xyz.astype(np.float64) - position).T
        horizontal_offset = vertical * dy + horizontal * dz
        columns = np.rint((dx * forward_z - horizontal_offset * forward_x) / units_per_cell + 112)
        rows = np.rint((-dx * forward_x - horizontal_offset * forward_z) / units_per_cell + 112)
        inside = (columns >= 0) & (columns < 224) & (rows >= 0) & (rows < 224)
        raster[channel, rows[inside].astype(np.int32), columns[inside].astype(np.int32)] = 1
    raster[1, 112, 112] = 1
    return raster


class StellaVisualSlam:
    """One Stella map per flight or clip. Timestamps must increase strictly.

    Pose is camera-to-world in Stella's initial optical frame (+x right,
    +y down, +z forward). Camera positions and raster scale are monocular
    map units. An all-zero raster and absent pose indicate unavailable tracking.
    """

    def __init__(self, camera_matrix, *, bridge=None, vocabulary=None,
                 image_size=(224, 224), fps=20, distortion=(0, 0, 0, 0, 0),
                 units_per_cell=0.04, io_timeout=30.0, camera_pitch_deg=0.0,
                 initialization_anchor_seconds=0.0, reset_after_tracking_loss_seconds=0.0,
                 tracking_confirmation_frames=1, fixed_initializer_seed=False):
        matrix = np.asarray(camera_matrix, dtype=np.float64)
        distortion = np.asarray(distortion, dtype=np.float64)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or min(matrix[0, 0], matrix[1, 1]) <= 0
                or not np.allclose(matrix[[0, 1, 2, 2], [1, 0, 0, 1]], 0)
                or not np.isclose(matrix[2, 2], 1)
                or distortion.shape != (5,) or not np.isfinite(distortion).all()):
            raise ValueError("Expected a zero-skew pinhole camera and five finite distortion terms")
        if (len(image_size) != 2 or any(int(size) != size or size < 32 for size in image_size)
                or not np.isfinite([fps, units_per_cell, io_timeout]).all()
                or min(fps, units_per_cell, io_timeout) <= 0):
            raise ValueError("Valid image dimensions, frame rate, raster scale, and timeout are required")
        if not np.isfinite(camera_pitch_deg) or abs(camera_pitch_deg) >= 90:
            raise ValueError("Camera mount pitch must be finite and between -90 and 90 degrees")
        if not np.isfinite(initialization_anchor_seconds) or initialization_anchor_seconds < 0:
            raise ValueError("Initialization anchor timeout must be finite and nonnegative")
        if not np.isfinite(reset_after_tracking_loss_seconds) or reset_after_tracking_loss_seconds < 0:
            raise ValueError("Tracking loss reset interval must be finite and nonnegative")
        if type(tracking_confirmation_frames) is not int or not 1 <= tracking_confirmation_frames <= 1000:
            raise ValueError("Tracking confirmation requires 1–1000 consecutive frames")
        if not np.little_endian:
            raise RuntimeError("The Stella bridge protocol requires a little-endian host")
        bridge = bridge or os.getenv("STELLA_SLAM_BRIDGE")
        vocabulary = vocabulary or os.getenv("STELLA_SLAM_VOCABULARY")
        if not bridge or not vocabulary:
            raise ValueError("Set STELLA_SLAM_BRIDGE and STELLA_SLAM_VOCABULARY or pass both paths")
        self.image_size = tuple(map(int, image_size))
        self.units_per_cell = float(units_per_cell)
        pitch = np.deg2rad(camera_pitch_deg)
        self._horizontal_forward = (float(np.sin(pitch)), float(np.cos(pitch)))
        self.io_timeout = float(io_timeout)
        self.last_timestamp = -np.inf
        self.ever_tracked = False
        self._lineage = 0
        self._temp = TemporaryDirectory(prefix="drone-stella-")
        self._process = None
        height, width = self.image_size
        fx, fy, cx, cy = matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]
        k1, k2, p1, p2, k3 = distortion
        config = Path(self._temp.name) / "camera.yaml"
        try:
            config.write_text(f"""Camera:
  name: drone-rgb
  setup: monocular
  model: perspective
  color_order: RGB
  rows: {height}
  cols: {width}
  fps: {float(fps)}
  fx: {fx}
  fy: {fy}
  cx: {cx}
  cy: {cy}
  k1: {k1}
  k2: {k2}
  p1: {p1}
  p2: {p2}
  k3: {k3}
Feature:
  name: drone-orb
  scale_factor: 1.2
  num_levels: 8
  ini_fast_threshold: 20
  min_fast_threshold: 7
Initializer:
  use_fixed_seed: {str(bool(fixed_initializer_seed)).lower()}
Tracking:
  init_retry_threshold_time: 0.0
DroneBridge:
  initialization_anchor_seconds: {float(initialization_anchor_seconds)}
  reset_after_tracking_loss_seconds: {float(reset_after_tracking_loss_seconds)}
  tracking_confirmation_frames: {tracking_confirmation_frames}
""", encoding="utf-8")
            self._process = subprocess.Popen(
                [str(Path(bridge).expanduser().resolve()), str(config),
                 str(Path(vocabulary).expanduser().resolve())],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
            )
            os.set_blocking(self._process.stdin.fileno(), False)
            os.set_blocking(self._process.stdout.fileno(), False)
            handshake = self._read(8, monotonic() + self.io_timeout)
            if handshake == b"STELLA02":
                self._header = _HEADER_V2
            elif handshake == b"STELLA01":
                if reset_after_tracking_loss_seconds or tracking_confirmation_frames != 1:
                    raise RuntimeError("Stella map recovery requires bridge protocol 2")
                self._header = _HEADER_V1
            else:
                raise RuntimeError("Unexpected Stella bridge protocol")
        except BaseException:
            self.close()
            raise

    def _read(self, size, deadline):
        fd = self._process.stdout.fileno()
        data = bytearray()
        while len(data) < size:
            remaining = deadline - monotonic()
            if remaining <= 0 or not select([fd], [], [], remaining)[0]:
                raise TimeoutError("Timed out reading Stella VSLAM bridge response")
            try:
                chunk = os.read(fd, size - len(data))
            except BlockingIOError:
                continue
            if not chunk:
                raise RuntimeError("Stella VSLAM bridge exited before finishing a response")
            data.extend(chunk)
        return data

    def _write(self, data, deadline):
        fd = self._process.stdin.fileno()
        pending = memoryview(data)
        while pending:
            remaining = deadline - monotonic()
            if remaining <= 0 or not select([], [fd], [], remaining)[1]:
                raise TimeoutError("Timed out submitting Stella VSLAM frame")
            # A writable indication can still race with kernel pipe backpressure.
            # Retry the unsubmitted suffix under the original frame deadline.
            try:
                written = os.write(fd, pending)
            except BlockingIOError:
                continue
            if written == 0:
                raise BrokenPipeError("Stella VSLAM bridge accepted zero frame bytes")
            pending = pending[written:]

    def update(self, rgb, timestamp):
        if self._process is None:
            raise RuntimeError("Stella VSLAM session is closed")
        if not isinstance(rgb, np.ndarray) or rgb.shape != (*self.image_size, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB in calibrated HWC image dimensions")
        timestamp = float(timestamp)
        if not np.isfinite(timestamp) or timestamp <= self.last_timestamp:
            raise ValueError("Stella VSLAM timestamps must be finite and strictly increasing")
        start = monotonic()
        deadline = start + self.io_timeout
        try:
            self._write(struct.pack("<d", timestamp) + rgb.tobytes(), deadline)
            state, landmarks, observed, keyframes, *generation = self._header.unpack(
                self._read(self._header.size, deadline))
            lineage = generation[0] if generation else 0
            if lineage not in (self._lineage, self._lineage + 1) or (lineage != self._lineage and state == 1):
                raise RuntimeError("Invalid Stella VSLAM map lineage")
            counts = (landmarks, observed, keyframes)
            if (state >= len(_STATUS) or max(counts) > _MAX_POINTS
                    or (state != 1 and sum(counts))):
                raise RuntimeError("Invalid Stella VSLAM response header")
            matrix = np.frombuffer(self._read(48, deadline), dtype="<f4").reshape(3, 4)
            xyz = np.frombuffer(self._read(sum(counts) * 12, deadline), dtype="<f4").reshape(-1, 3)
            if not np.isfinite(matrix).all() or not np.isfinite(xyz).all():
                raise RuntimeError("Nonfinite Stella VSLAM pose or landmarks")
        except BaseException:
            self.close()
            raise
        self.last_timestamp = timestamp
        self._lineage = lineage
        if state == 1:
            position, rotation = matrix[:, 3].copy(), matrix[:, :3].copy()
            past = xyz[landmarks + observed:]
            raster = _rasterize(position, rotation,
                                (xyz[:landmarks], past, xyz[landmarks:landmarks + observed]),
                                self.units_per_cell, self._horizontal_forward)
            self.ever_tracked = True
        else:
            position, rotation = None, None
            raster = np.zeros(MAP_SHAPE, dtype=np.uint8)
        status = "lost" if state == 0 and self.ever_tracked else _STATUS[state]
        camera_points = None
        if state == 1 and observed:
            camera_points = (xyz[landmarks:landmarks + observed] - position) @ rotation
        return VisualSlamFrame(raster, position, rotation, status, observed, landmarks,
                               1000 * (monotonic() - start), lineage, camera_points)

    def close(self):
        process, self._process = self._process, None
        if process is not None:
            process.stdin.close()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            finally:
                process.stdout.close()
        self._temp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
