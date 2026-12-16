import json, cv2, sys
import numpy as np
from pathlib import Path

ann_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

data = json.loads(ann_path.read_text())
for frame in data["frames"][:5]:
    img_path = ann_path.parent / frame["image"]
    img = cv2.imread(str(img_path))
    if img is None:
        continue
    h, w = img.shape[:2]
    for v in frame["vehicles"]:
        pts = v["boxes"]["body"]["corners_image_px"][:4]
        if any(p is None for p in pts):
            continue
        pts_f = np.array(pts, dtype=np.float64)
        # Odfiltrowujemy punkty wyrzucone w nieskończoność przy płaszczyźnie kamery
        if not np.all(np.isfinite(pts_f)) or np.any(np.abs(pts_f) > 10000):
            continue
        # Rysujemy pojazdy, które przynajmniej częściowo mieszczą się w kadrze
        if np.all(pts_f[:, 0] < 0) or np.all(pts_f[:, 0] > w) or np.all(pts_f[:, 1] < 0) or np.all(pts_f[:, 1] > h):
            continue
        pts_np = np.round(pts_f).astype(np.int32)
        cv2.polylines(img, [pts_np], isClosed=True, color=(0, 255, 0), thickness=2)
        for idx, (x, y) in enumerate(pts_np):
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(img, (x, y), 4, (0, 0, 255), -1)
                cv2.putText(img, str(idx), (x+4, y-4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    cv2.imwrite(str(out_dir / img_path.name), img)
print(f"Zapisano podglady w {out_dir}")
