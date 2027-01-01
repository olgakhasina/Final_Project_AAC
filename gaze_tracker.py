"""Webcam eye-gaze tracking: camera -> eye features -> calibrated screen position.

Everything runs locally. Camera frames are analysed in memory and never saved or sent.
This module knows nothing about tkinter; aac_ui.py polls it from the UI loop.
"""
import math
import os
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "face_landmarker.task"
)

# MediaPipe landmark indices: (corner, corner, iris centre) for each eye
EYES = ((33, 133, 468), (362, 263, 473))
EYE_WIDTH_TO_RADIUS = 2.5     # eye opening ~3.0 cm wide / eyeball radius ~1.2 cm
BLINK_THRESHOLD = 0.65        # both eyes above this = blink, so the sample is ignored


@dataclass(frozen=True)
class GazeSample:
    seq: int
    time: float
    face_visible: bool
    features: np.ndarray | None   # None when there is no face or during a blink


def extract_features(landmarks, matrix, blend: dict, width: int, height: int):
    """Turn one face detection into gaze features, or None if they are unusable.

    The main feature is where the line of sight crosses the screen plane. Combining
    eye rotation with head pose this way compensates for small head movements.
    """
    if min(blend["eyeBlinkLeft"], blend["eyeBlinkRight"]) > BLINK_THRESHOLD:
        return None

    # Head axes: x = camera right, y = up, z = towards the camera
    rotation, position = matrix[:3, :3], matrix[:3, 3]

    def head_point(i):
        p = landmarks[i]
        return rotation.T @ np.array([p.x * width, -p.y * height, -p.z * width])

    offsets = []
    for a, b, iris in EYES:
        pa, pb = head_point(a), head_point(b)
        eye_width = np.linalg.norm(pa - pb)
        if eye_width < 1e-6:
            return None
        offsets.append((head_point(iris) - (pa + pb) / 2)[:2] / eye_width)
    dx, dy = np.clip(np.mean(offsets, axis=0) * EYE_WIDTH_TO_RADIUS, -0.7, 0.7)

    direction = rotation @ np.array([dx, dy, math.sqrt(1 - dx * dx - dy * dy)])
    if direction[2] < 0.3:    # facing far away from the screen
        return None
    hit = position - direction * (position[2] / direction[2])

    look_h = (blend["eyeLookOutLeft"] + blend["eyeLookInRight"]
              - blend["eyeLookInLeft"] - blend["eyeLookOutRight"])
    look_v = (blend["eyeLookUpLeft"] + blend["eyeLookUpRight"]
              - blend["eyeLookDownLeft"] - blend["eyeLookDownRight"])
    lids = blend["eyeBlinkLeft"] + blend["eyeBlinkRight"]
    return np.array([hit[0] / 15, hit[1] / 15, look_h, look_v, lids])


class GazeTracker:
    """Reads the webcam on a background thread and exposes the newest GazeSample."""

    def __init__(self, camera_index: int = 0):
        self.camera_index = camera_index
        self.error: str | None = None
        self.latest: GazeSample | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)

    def _run(self):
        try:
            self._track()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            print(f"[Gaze Error] {self.error}")

    def _track(self):
        import cv2
        import mediapipe as mp

        vision = mp.tasks.vision
        # Loaded as bytes because native path handling can fail on non-English folders
        with open(MODEL_PATH, "rb") as f:
            model = f.read()
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
            running_mode=vision.RunningMode.VIDEO,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        camera = cv2.VideoCapture(self.camera_index, backend)
        try:
            if not camera.isOpened():
                raise RuntimeError("could not open the camera")
            camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            with vision.FaceLandmarker.create_from_options(options) as landmarker:
                start, last_ms, seq, failures = time.monotonic(), -1, 0, 0
                while not self._stop.is_set():
                    ok, frame = camera.read()
                    if not ok:
                        failures += 1
                        if failures > 50:
                            raise RuntimeError("the camera stopped sending images")
                        time.sleep(0.05)
                        continue
                    failures = 0
                    now = time.monotonic()
                    last_ms = max(last_ms + 1, int((now - start) * 1000))
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = landmarker.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms
                    )
                    features = None
                    if result.face_landmarks:
                        height, width = rgb.shape[:2]
                        blend = {c.category_name: c.score for c in result.face_blendshapes[0]}
                        features = extract_features(
                            result.face_landmarks[0],
                            np.asarray(result.facial_transformation_matrixes[0]),
                            blend, width, height,
                        )
                    seq += 1
                    self.latest = GazeSample(seq, now, bool(result.face_landmarks), features)
        finally:
            camera.release()


class GazeMapper:
    """Ridge regression from gaze features to screen position (0..1 on each axis)."""

    LAMBDAS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)

    def __init__(self, features_per_point: list[np.ndarray], points: list[tuple]):
        x = np.vstack(features_per_point)
        counts = [len(f) for f in features_per_point]
        y = np.repeat(np.array(points, dtype=float), counts, axis=0)
        group = np.repeat(np.arange(len(points)), counts)

        # Estimate the real error by predicting each point from all the others
        best = None
        for lam in self.LAMBDAS:
            errors = []
            for g in range(len(points)):
                self._fit(x[group != g], y[group != g], lam)
                predicted = np.median(self._predict(x[group == g]), axis=0)
                errors.append(np.abs(predicted - points[g]))
            mean_error = np.mean(errors, axis=0)
            if best is None or mean_error.sum() < best[0].sum():
                best = (mean_error, lam)
        self.error_x, self.error_y = map(float, best[0])
        self._fit(x, y, best[1])

    def _expand(self, x):
        px, py = x[:, 0], x[:, 1]
        return np.column_stack([x, px * px, py * py, px * py])

    def _fit(self, x, y, lam):
        z = self._expand(x)
        self._mean = z.mean(axis=0)
        # The floor stops a feature that barely moved from amplifying its own noise
        self._scale = np.maximum(z.std(axis=0), 0.02)
        z = (z - self._mean) / self._scale
        self._offset = y.mean(axis=0)
        penalty = lam * len(z) / 10 * np.eye(z.shape[1])
        self._weights = np.linalg.solve(z.T @ z + penalty, z.T @ (y - self._offset))

    def _predict(self, x):
        return (self._expand(x) - self._mean) / self._scale @ self._weights + self._offset

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self._predict(features[None, :])[0]


class OneEuroFilter:
    """Smooths strongly while the eyes rest and reacts quickly when they jump."""

    def __init__(self, min_cutoff: float = 0.7, beta: float = 2.0):
        self.min_cutoff, self.beta = min_cutoff, beta
        self.reset()

    def reset(self):
        self._time = None

    def __call__(self, value: np.ndarray, now: float) -> np.ndarray:
        if self._time is None:
            self._time, self._value, self._speed = now, value, np.zeros_like(value)
            return value
        dt = max(1e-3, now - self._time)

        def alpha(cutoff):
            return 1 / (1 + 1 / (2 * math.pi * cutoff * dt))

        speed = (value - self._value) / dt
        self._speed = self._speed + alpha(1.0) * (speed - self._speed)
        a = alpha(self.min_cutoff + self.beta * float(np.linalg.norm(self._speed)))
        self._value = self._value + a * (value - self._value)
        self._time = now
        return self._value


class Calibration:
    """Hands-free calibration: waits for a face, then shows dots to look at one by one."""

    POINTS = [
        (0.5, 0.5), (0.06, 0.06), (0.5, 0.06), (0.94, 0.06), (0.94, 0.5),
        (0.94, 0.94), (0.5, 0.94), (0.06, 0.94), (0.06, 0.5),
        (0.28, 0.28), (0.72, 0.28), (0.72, 0.72), (0.28, 0.72),
    ]
    FACE_SECONDS = 2.5        # steady face needed before the dots start
    SETTLE_SECONDS = 0.9      # time for the eyes to reach a new dot
    COLLECT_SECONDS = 1.1
    POINT_TIMEOUT = 6.0       # give up on a dot that gets too few samples
    MIN_SAMPLES = 10
    MIN_POINTS = 9

    def __init__(self, now: float):
        self.state = "position"       # "position" -> "points" -> "done" | "failed"
        self.index = 0
        self.mapper: GazeMapper | None = None
        self._since = now
        self._last_seq = -1
        self._samples: list[np.ndarray] = []
        self._features: list[np.ndarray] = []
        self._targets: list[tuple] = []

    @property
    def point(self) -> tuple[float, float]:
        return self.POINTS[self.index]

    def point_progress(self, now: float) -> float:
        return min(1.0, (now - self._since) / (self.SETTLE_SECONDS + self.COLLECT_SECONDS))

    def update(self, sample: GazeSample | None, now: float):
        visible = sample is not None and now - sample.time < 0.5 and sample.face_visible
        if self.state == "position":
            if not visible:
                self._since = now
            elif now - self._since >= self.FACE_SECONDS:
                self.state, self._since = "points", now
            return
        if self.state != "points":
            return

        elapsed = now - self._since
        if visible and sample.seq != self._last_seq:
            self._last_seq = sample.seq
            if sample.features is not None and sample.time - self._since >= self.SETTLE_SECONDS:
                self._samples.append(sample.features)

        enough = len(self._samples) >= self.MIN_SAMPLES
        if (elapsed >= self.SETTLE_SECONDS + self.COLLECT_SECONDS and enough) \
                or elapsed >= self.POINT_TIMEOUT:
            if enough:
                self._features.append(self._without_outliers(np.array(self._samples)))
                self._targets.append(self.point)
            self._samples = []
            self._since = now
            if self.index + 1 < len(self.POINTS):
                self.index += 1
            elif len(self._targets) >= self.MIN_POINTS:
                self.mapper = GazeMapper(self._features, self._targets)
                self.state = "done"
            else:
                self.state = "failed"

    @staticmethod
    def _without_outliers(samples: np.ndarray) -> np.ndarray:
        """Keep the 70% of samples nearest the median, dropping glances and half-blinks."""
        spread = samples.std(axis=0) + 1e-3
        distance = np.linalg.norm((samples - np.median(samples, axis=0)) / spread, axis=1)
        return samples[distance <= np.quantile(distance, 0.7)]
