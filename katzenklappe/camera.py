"""Kamera-Abstraktion: Raspberry-Pi-Kamera (picamera2) oder USB/RTSP (OpenCV).

Liefert Bilder als numpy-Array im BGR-Format (OpenCV-Konvention).
"""
from __future__ import annotations

import time


class Camera:
    finished = False  # True, wenn eine Videodatei zu Ende ist

    def read(self):  # -> np.ndarray | None
        raise NotImplementedError

    def close(self) -> None: ...


class PiCamera(Camera):
    def __init__(self, width: int, height: int, fps: int) -> None:
        from picamera2 import Picamera2

        self._cam = Picamera2()
        # "RGB888" liefert bei picamera2 BGR-Reihenfolge im Speicher -> passt zu OpenCV
        conf = self._cam.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"},
            controls={"FrameRate": fps},
        )
        self._cam.configure(conf)
        self._cam.start()
        time.sleep(1.0)  # Belichtung einschwingen lassen

    def read(self):
        return self._cam.capture_array("main")

    def close(self) -> None:
        self._cam.stop()


class OpenCvCamera(Camera):
    def __init__(self, source, width: int, height: int) -> None:
        import cv2

        self._is_file = isinstance(source, str) and "://" not in source and not source.startswith("/dev/")
        self._cap = cv2.VideoCapture(source)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self._cap.isOpened():
            raise RuntimeError(f"Kamera {source!r} lässt sich nicht öffnen")

    def read(self):
        ok, frame = self._cap.read()
        if not ok and self._is_file:
            self.finished = True
        return frame if ok else None

    def close(self) -> None:
        self._cap.release()


def make_camera(cfg: dict) -> Camera:
    w, h = int(cfg.get("width", 1280)), int(cfg.get("height", 720))
    if cfg.get("backend", "picamera2") == "picamera2":
        return PiCamera(w, h, int(cfg.get("fps", 10)))
    src = cfg.get("source", 0)  # Geräte-Nr., Videodatei oder rtsp://-URL
    return OpenCvCamera(int(src) if str(src).isdigit() else src, w, h)
