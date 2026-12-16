"""Ewaluacja wytrenowanego modelu na dowolnym zbiorze testowym (np. Sim-to-Real na DAIR-V2X-I)."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from train_points import create_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Folder zbioru testowego (np. data/dair2000_seed42)")
    parser.add_argument("--out-name", default="previews_sim2real", help="Nazwa podfolderu w katalogu checkpointu")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--save-count", type=int, default=15)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model, _, _ = create_model(config["weights"], args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    wrapper = YOLO("yolo26m-pose.yaml", task="pose")
    wrapper.model = model

    samples = json.loads((args.data / "samples.json").read_text())["val"][:args.count]
    out = args.checkpoint.parent / args.out_name
    out.mkdir(exist_ok=True)

    errors, norm_errors, total_gt, matched = [], [], 0, 0

    for idx, row in enumerate(samples):
        res = wrapper.predict(
            row["image"], imgsz=config["imgsz"], device=args.device,
            classes=[2, 5, 7], conf=0.25, verbose=False
        )[0]
        img = res.orig_img.copy()
        h, w = img.shape[:2]

        for obj in row["labels"]:
            pts = np.rint(np.array(obj["keypoints"]) * [w, h]).astype(np.int32)
            cv2.polylines(img, [pts], True, (0, 255, 0), 2)

        preds = []
        if res.keypoints is not None:
            for box, kpts in zip(res.boxes, res.keypoints.xy):
                pts = kpts.cpu().numpy()
                cv2.polylines(img, [np.rint(pts).astype(np.int32)], True, (0, 0, 255), 2)
                preds.append({
                    "bbox": box.xyxy[0].cpu().tolist(),
                    "class": int(box.cls[0]),
                    "confidence": float(box.conf[0]),
                    "keypoints": pts.tolist(),
                })

        cv2.putText(img, "GT: green | Pred: red", (20, 35), 0, 0.8, (255, 255, 255), 2)
        if idx < args.save_count:
            cv2.imwrite(str(out / f"{row['frame']}.jpg"), img)

        total_gt += len(row["labels"])
        used = set()
        for pred in sorted(preds, key=lambda x: -x["confidence"]):
            box = np.array(pred["bbox"])
            best_iou, best_idx = 0.0, None
            for j, obj in enumerate(row["labels"]):
                if j in used or obj["class"] != pred["class"]:
                    continue
                b = np.array(obj["bbox"]) * [w, h, w, h]
                gt = np.r_[b[:2] - b[2:] / 2, b[:2] + b[2:] / 2]
                area = np.maximum(0, np.minimum(box[2:], gt[2:]) - np.maximum(box[:2], gt[:2])).prod()
                union = np.prod(box[2:] - box[:2]) + np.prod(gt[2:] - gt[:2]) - area
                iou = float(area / max(union, 1e-9))
                if iou > best_iou:
                    best_iou, best_idx = iou, j
            if best_iou >= 0.5:
                used.add(best_idx)
                matched += 1
                obj = row["labels"][best_idx]
                e = np.linalg.norm(np.array(pred["keypoints"]) - np.array(obj["keypoints"]) * [w, h], axis=1)
                errors.extend(e.tolist())
                norm_errors.extend((e / np.linalg.norm(np.array(obj["bbox"])[2:] * [w, h])).tolist())

    metrics = {
        "checkpoint": str(args.checkpoint),
        "eval_data": str(args.data),
        "images": len(samples),
        "gt_vehicles": total_gt,
        "matched_vehicles": matched,
        "detection_recall_on_eligible_gt": matched / total_gt if total_gt else None,
        "mean_corner_error_px": float(np.mean(errors)) if errors else None,
        "median_corner_error_px": float(np.median(errors)) if errors else None,
        "mean_corner_error_bbox_diagonal": float(np.mean(norm_errors)) if errors else None,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print(out)


if __name__ == "__main__":
    main()