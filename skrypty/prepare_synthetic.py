"""Konwerter danych syntetycznych (CARLA / Isaac Sim) do formatu train_points.py."""
import argparse
import json
import random
from pathlib import Path
import numpy as np


def map_coco_class(model_name: str) -> int:
    m = model_name.lower()
    if any(k in m for k in ("bus", "coach")):
        return 5
    if any(k in m for k in ("truck", "lorry", "semi", "firetruck", "ambulance", "carlamotors", "cybertruck", "sprinter")):
        return 7
    return 2


def convert_series(series_dirs: list[Path], output_dir: Path, box_type: str, num_points: int, val_ratio: float, seed: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped_records = {}
    stats = {"images": 0, "vehicles_kept": 0, "vehicles_skipped": 0}

    # Odczyt i filtrowanie pojazdów z plików annotations.json
    for s_dir in series_dirs:
        ann_files = sorted(s_dir.rglob("annotations.json"))
        print(f"Znaleziono {len(ann_files)} plików annotations.json w {s_dir}")
        for ann_path in ann_files:
            data = json.loads(ann_path.read_text())
            for frame in data.get("frames", []):
                img_path = (ann_path.parent / frame["image"]).resolve()
                if not img_path.exists():
                    continue
                w, h = frame.get("camera", {}).get("image_size") or data["settings"]["resolution"]
                w, h = int(w), int(h)
                labels = []

                for v in frame.get("vehicles", []):
                    box = v["boxes"][box_type]
                    pts_raw = box["corners_image_px"]
                    in_front = box.get("corner_in_front", [True] * 8)
                    in_img = box.get("corner_in_image", [False] * 8)

                    if not all(in_front) or any(p is None for p in pts_raw):
                        stats["vehicles_skipped"] += 1
                        continue

                    pts = np.array(pts_raw, dtype=np.float64)
                    if not np.all(np.isfinite(pts)) or np.any(np.abs(pts) > 10000) or not all(in_img[:4]):
                        stats["vehicles_skipped"] += 1
                        continue

                    x1 = float(np.clip(np.min(pts[:, 0]), 0.0, w))
                    y1 = float(np.clip(np.min(pts[:, 1]), 0.0, h))
                    x2 = float(np.clip(np.max(pts[:, 0]), 0.0, w))
                    y2 = float(np.clip(np.max(pts[:, 1]), 0.0, h))
                    bw, bh = x2 - x1, y2 - y1

                    if bw < 12.0 or bh < 12.0:
                        stats["vehicles_skipped"] += 1
                        continue

                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    kpts = pts[:num_points] / np.array([w, h], dtype=np.float64)

                    labels.append({
                        "class": map_coco_class(v.get("model", "")),
                        "bbox": [cx / w, cy / h, bw / w, bh / h],
                        "keypoints": np.round(kpts, 6).tolist(),
                    })
                    stats["vehicles_kept"] += 1

                if not labels:
                    continue

                stats["images"] += 1
                cap_id = frame.get("capture_id", frame["image"])
                group_key = f"{s_dir.name}_{ann_path.parent.parent.name}_{cap_id}"
                grouped_records.setdefault(group_key, []).append({
                    "frame": f"{ann_path.parent.parent.name}_{ann_path.parent.name}_{Path(frame['image']).stem}",
                    "image": str(img_path),
                    "width": w,
                    "height": h,
                    "labels": labels,
                })

    # Podział na zbiory train / val
    keys = sorted(grouped_records.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)
    val_keys = set(keys[:max(1, int(len(keys) * val_ratio))])

    samples = {"train": [], "val": []}
    for k in keys:
        samples["val" if k in val_keys else "train"].extend(grouped_records[k])

    # Zapis plików samples.json oraz manifest.json
    (output_dir / "samples.json").write_text(json.dumps(samples, indent=2))
    manifest = {
        "sources": [str(p) for p in series_dirs],
        "box_type": box_type,
        "num_points": num_points,
        "seed": seed,
        "stats": stats,
        "splits": {
            "train": {"images": len(samples["train"]), "vehicles": sum(len(r["labels"]) for r in samples["train"])},
            "val": {"images": len(samples["val"]), "vehicles": sum(len(r["labels"]) for r in samples["val"])},
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Zapisano zbiór w {output_dir}:")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--box-type", choices=["body", "full"], default="body")
    parser.add_argument("--num-points", type=int, choices=[4, 8], default=4)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    convert_series(
        series_dirs=[Path(p) for p in args.series],
        output_dir=Path(args.output),
        box_type=args.box_type,
        num_points=args.num_points,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )