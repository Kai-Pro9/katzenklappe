"""Modelle trainieren und für den Raspberry Pi exportieren (NCNN = schnell auf ARM).

    python tools/train.py detektor     # nur YOLO-Katzendetektor exportieren
    python tools/train.py identitaet   # Klassifikator katze1 / katze2 / fremd
    python tools/train.py beute        # Klassifikator beute / keine_beute

Erwartete Ordner (Ordnername = Klassenname):
    data/identitaet/katze1/*.jpg
    data/identitaet/katze2/*.jpg
    data/identitaet/fremd/*.jpg
    data/beute/beute/*.jpg
    data/beute/keine_beute/*.jpg

Tipp: Training geht auf einem PC mit Grafikkarte (oder Google Colab) viel
schneller. Danach einfach den Ordner models/<name>_ncnn_model auf den Pi kopieren.
"""
import argparse
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def split_dataset(src: Path, dst: Path, val_ratio: float, seed: int = 42) -> None:
    """data/<name>/<klasse>/ -> datasets/<name>/{train,val}/<klasse>/"""
    if dst.exists():
        shutil.rmtree(dst)
    rng = random.Random(seed)
    classes = sorted(d for d in src.iterdir() if d.is_dir())
    if len(classes) < 2:
        raise SystemExit(f"{src}: mindestens 2 Klassen-Ordner nötig, gefunden: {[c.name for c in classes]}")
    for cls in classes:
        files = sorted(f for f in cls.rglob("*") if f.suffix.lower() in IMG_EXT)
        if len(files) < 20:
            print(f"WARNUNG: {cls.name} hat nur {len(files)} Bilder – mehr ist deutlich besser (200+).")
        rng.shuffle(files)
        n_val = max(1, int(len(files) * val_ratio))
        for i, f in enumerate(files):
            part = "val" if i < n_val else "train"
            target = dst / part / cls.name
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target / f"{i:05d}{f.suffix.lower()}")
        print(f"  {cls.name}: {len(files) - n_val} train / {n_val} val")


def export_ncnn(model, name: str) -> None:
    exported = Path(model.export(format="ncnn", imgsz=model.overrides.get("imgsz", 224)))
    target = ROOT / "models" / f"{name}_ncnn_model"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(exported, target)
    print(f"Exportiert nach {target}")


def main() -> None:
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["detektor", "identitaet", "beute"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--base", default="yolo11n-cls.pt", help="Basismodell (z.B. yolo11s-cls.pt)")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    args = ap.parse_args()

    (ROOT / "models").mkdir(exist_ok=True)

    if args.what == "detektor":
        model = YOLO("yolo11n.pt")
        path = Path(model.export(format="ncnn", imgsz=640))
        target = ROOT / "models" / "yolo11n_ncnn_model"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(path, target)
        print(f"Exportiert nach {target}")
        return

    src = ROOT / "data" / args.what
    dst = ROOT / "datasets" / args.what
    print(f"Teile {src} auf ...")
    split_dataset(src, dst, args.val_ratio)

    model = YOLO(args.base)
    model.train(
        data=str(dst), epochs=args.epochs, imgsz=args.imgsz,
        project=str(ROOT / "runs"), name=args.what, exist_ok=True,
        # Augmentierung: Helligkeit/Farbe stark variieren (Tag/Nacht/IR)
        hsv_h=0.02, hsv_s=0.7, hsv_v=0.5, fliplr=0.5, erasing=0.2,
    )
    best = YOLO(str(ROOT / "runs" / args.what / "weights" / "best.pt"))
    best.overrides["imgsz"] = args.imgsz
    export_ncnn(best, args.what)


if __name__ == "__main__":
    main()
