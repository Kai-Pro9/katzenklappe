"""Trainingsbilder sammeln: speichert jeden Katzen-Ausschnitt aus dem Kamerabild.

Läuft ohne eigene Modelle (nur der fertige YOLO-Detektor wird gebraucht).
Die Klappe bleibt dabei unangetastet – das Relais wird nicht angesteuert.

    python tools/collect.py --config config.yaml
    python tools/collect.py --source video.mp4     # aus Videodatei

Danach die Bilder aus data/unsortiert/ von Hand in die Ordner unter
data/identitaet/ und data/beute/ einsortieren (siehe README).
"""
import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from katzenklappe.camera import make_camera  # noqa: E402
from katzenklappe.detector import make_detector  # noqa: E402
from katzenklappe.main import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--source", help="Videodatei/Kamera statt config")
    ap.add_argument("--out", default="data/unsortiert")
    ap.add_argument("--interval", type=float, default=0.5, help="min. Sekunden zwischen Bildern")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cfg = load_config(args.config)
    if args.source is not None:
        cfg["camera"].update(backend="opencv", source=args.source)
    det = make_detector(cfg["models"], classifiers=False)
    cam = make_camera(cfg["camera"])
    out = Path(args.out)
    last, count = 0.0, 0
    try:
        while True:
            frame = cam.read()
            if frame is None:
                if args.source:  # Videodatei zu Ende
                    break
                time.sleep(0.5)
                continue
            if time.monotonic() - last < args.interval:
                continue
            cats, _ = det.find_cats(frame)
            if not cats:
                continue
            last = time.monotonic()
            day = out / f"{datetime.now():%Y%m%d}"
            day.mkdir(parents=True, exist_ok=True)
            for i, box in enumerate(cats):
                crop = det.crop(frame, box)
                cv2.imwrite(str(day / f"{datetime.now():%H%M%S_%f}_{i}.jpg"), crop)
                count += 1
            logging.info("%d Ausschnitte gespeichert", count)
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()


if __name__ == "__main__":
    main()
