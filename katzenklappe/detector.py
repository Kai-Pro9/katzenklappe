"""Bildanalyse in drei Stufen:

1. Objekterkennung (YOLO, COCO-vortrainiert): findet Katzen (und Vögel).
2. Identitäts-Klassifikator (selbst trainiert): katze1 / katze2 / fremd.
3. Beute-Klassifikator (selbst trainiert): beute / keine_beute.

Zusätzlich: Erkennt YOLO einen Vogel, der sich mit dem Kopfbereich einer
Katze überschneidet, zählt das ebenfalls als Beute.
"""
from __future__ import annotations

import logging

from .decision import CatObservation

log = logging.getLogger(__name__)

COCO_BIRD, COCO_CAT = 14, 15


def _pad_box(box, w, h, pad):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    return (
        max(0, int(x1 - pad * bw)),
        max(0, int(y1 - pad * bh)),
        min(w, int(x2 + pad * bw)),
        min(h, int(y2 + pad * bh)),
    )


def _overlaps(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class Detector:
    def __init__(
        self,
        detector_model: str,
        identity_model: str | None = None,
        prey_model: str | None = None,
        prey_class: str = "beute",
        det_conf: float = 0.4,
        imgsz: int = 640,
        crop_padding: float = 0.15,
    ) -> None:
        from ultralytics import YOLO

        self.det = YOLO(detector_model, task="detect")
        self.id_model = YOLO(identity_model, task="classify") if identity_model else None
        self.prey_model = YOLO(prey_model, task="classify") if prey_model else None
        self.prey_class = prey_class
        self.det_conf = det_conf
        self.imgsz = imgsz
        self.pad = crop_padding

    def find_cats(self, frame):
        """Gibt (Katzen-Boxen, Vogel-Boxen) zurück, Boxen als (x1,y1,x2,y2,conf)."""
        res = self.det.predict(
            frame, classes=[COCO_BIRD, COCO_CAT], conf=self.det_conf,
            imgsz=self.imgsz, verbose=False,
        )[0]
        cats, birds = [], []
        for xyxy, cls, conf in zip(
            res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()
        ):
            (cats if int(cls) == COCO_CAT else birds).append((*map(int, xyxy), float(conf)))
        return cats, birds

    def crop(self, frame, box):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = _pad_box(box[:4], w, h, self.pad)
        return frame[y1:y2, x1:x2]

    def _classify(self, model, crop):
        probs = model.predict(crop, verbose=False)[0]
        return probs.names, probs.probs.data.tolist()

    def analyze(self, frame) -> list[CatObservation]:
        cats, birds = self.find_cats(frame)
        result = []
        for box in cats:
            crop = self.crop(frame, box)
            if crop.size == 0:
                continue

            identity, id_conf = "unbekannt", 0.0
            if self.id_model is not None:
                names, p = self._classify(self.id_model, crop)
                best = max(range(len(p)), key=p.__getitem__)
                identity, id_conf = names[best], p[best]

            prey = 0.0
            if self.prey_model is not None:
                names, p = self._classify(self.prey_model, crop)
                idx = {v: k for k, v in names.items()}.get(self.prey_class)
                if idx is None:
                    raise ValueError(f"Beute-Modell kennt Klasse {self.prey_class!r} nicht: {names}")
                prey = p[idx]

            # Vogel im oberen Teil der Katzen-Box (Kopf/Maul) -> Beute-Verdacht
            x1, y1, x2, y2 = box[:4]
            head = (x1, y1, x2, y1 + (y2 - y1) * 0.6)
            for b in birds:
                if _overlaps(head, b[:4]):
                    prey = max(prey, b[4])

            result.append(CatObservation(identity, id_conf, prey, tuple(box[:4])))
        return result


def make_detector(cfg: dict, classifiers: bool = True) -> Detector:
    return Detector(
        detector_model=cfg["detector"],
        identity_model=cfg.get("identity") if classifiers else None,
        prey_model=cfg.get("prey") if classifiers else None,
        prey_class=cfg.get("prey_class", "beute"),
        det_conf=float(cfg.get("detector_conf", 0.4)),
        imgsz=int(cfg.get("imgsz", 640)),
        crop_padding=float(cfg.get("crop_padding", 0.15)),
    )
