"""Hauptprogramm: Kamera -> Erkennung -> Entscheidung -> Relais.

Start:  python -m katzenklappe.main --config config.yaml
"""
from __future__ import annotations

import argparse
import logging
import signal
import time
from datetime import datetime
from pathlib import Path

import yaml

from .camera import make_camera
from .decision import DecisionConfig, DecisionEngine
from .detector import make_detector
from .relay import make_relay

log = logging.getLogger("katzenklappe")


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_snapshot(frame, observations, folder: Path, tag: str) -> Path:
    import cv2

    folder.mkdir(parents=True, exist_ok=True)
    img = frame.copy()
    for o in observations:
        x1, y1, x2, y2 = o.box
        color = (0, 0, 255) if o.prey_prob >= 0.5 else (0, 200, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{o.identity} {o.identity_conf:.2f} beute {o.prey_prob:.2f}",
                    (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    path = folder / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{tag}.jpg"
    cv2.imwrite(str(path), img)
    return path


class CropCollector:
    """Speichert laufend Katzen-Ausschnitte, um die Modelle nachzutrainieren."""

    def __init__(self, folder: str, min_interval_s: float = 1.0) -> None:
        self.folder = Path(folder)
        self.min_interval = min_interval_s
        self._last = 0.0

    def maybe_save(self, frame, detector, observations) -> None:
        import cv2

        now = time.monotonic()
        if now - self._last < self.min_interval:
            return
        self._last = now
        day = self.folder / f"{datetime.now():%Y%m%d}"
        day.mkdir(parents=True, exist_ok=True)
        for i, o in enumerate(observations):
            crop = detector.crop(frame, o.box)
            name = f"{datetime.now():%H%M%S_%f}_{i}_{o.identity}_{o.identity_conf:.2f}_b{o.prey_prob:.2f}.jpg"
            cv2.imwrite(str(day / name), crop)


def run(cfg: dict) -> None:
    dec = cfg.get("decision", {})
    engine = DecisionEngine(
        DecisionConfig(**dec), allowed_cats=cfg["cats"]["allowed"]
    )
    relay = make_relay(cfg["relay"])
    relay.lock()

    stop = False

    def _stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    log_cfg = cfg.get("logging", {})
    events_dir = Path(log_cfg.get("events_dir", "events"))
    collector = (
        CropCollector(log_cfg.get("collect_dir", "data/unsortiert"))
        if log_cfg.get("collect_crops", False) else None
    )
    min_frame_time = 1.0 / float(cfg["camera"].get("fps", 10))

    camera = None
    try:
        detector = make_detector(cfg["models"])
        camera = make_camera(cfg["camera"])
        log.info("Bereit. Erlaubte Katzen: %s", ", ".join(cfg["cats"]["allowed"]))
        while not stop:
            t0 = time.monotonic()
            frame = camera.read()
            if frame is None:
                relay.lock()
                if camera.finished:
                    log.info("Videodatei zu Ende")
                    break
                log.warning("Kein Kamerabild – Klappe gesperrt")
                time.sleep(1)
                continue

            obs = detector.analyze(frame)
            decision = engine.update(obs)
            relay.set(decision.open)

            for ev in decision.events:
                log.info("%s – %s – %s", ev.value, decision.reason,
                         [(o.identity, round(o.identity_conf, 2), round(o.prey_prob, 2)) for o in obs])
                save_snapshot(frame, obs, events_dir, ev.value)
            if collector and obs:
                collector.maybe_save(frame, detector, obs)

            dt = time.monotonic() - t0
            if dt < min_frame_time:
                time.sleep(min_frame_time - dt)
    finally:
        # Egal was passiert: beim Beenden/Absturz Klappe sperren
        relay.lock()
        relay.close()
        if camera:
            camera.close()
        log.info("Beendet, Klappe gesperrt.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Katzenklappe mit Videoerkennung")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--dummy-relay", action="store_true", help="Relais nicht schalten, nur loggen")
    ap.add_argument("--source", help="Kamera überschreiben (z.B. Videodatei zum Testen)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    if args.dummy_relay:
        cfg["relay"]["backend"] = "dummy"
    if args.source is not None:
        cfg["camera"].update(backend="opencv", source=args.source)
    run(cfg)


if __name__ == "__main__":
    main()
