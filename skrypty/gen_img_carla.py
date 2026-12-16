import argparse
import math
import os
import subprocess
import sys
from datetime import datetime
from itertools import groupby
from pathlib import Path

KATALOG = Path("/home/w_lokalizacja_pojazdow/carla")
backend = KATALOG / "backend"
python = backend / "venv/bin/python"
if Path(sys.prefix).resolve() != python.parent.parent.resolve():
    os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])

os.environ["CARLA_CACHE_DIR"] = str(backend / "cache")
os.environ["DATASETS_ROOT"] = "/mnt/nfs/witek/datasets"
sys.path.insert(0, str(backend))

from renderer import render
from wybor_kamer import wybierz_kamery

SCENARIUSZE = [
    ("Town12", "wieczor", "pochmurno", 20101),
    ("Town15", "rano", "slonecznie", 20202),
    ("Town10HD_Opt", "dzien", "mokro", 20303),
]


def renderuj_jeden(scena: str, pora: str, pogoda: str, ziarno: int, klatki: int, gpu: int, out_dir: Path):
    print(f"[CARLA] {scena} | {pora} | {pogoda} | {klatki} klatek/kamere", flush=True)
    kamery_sceny = wybierz_kamery(KATALOG / "kamery", scena, "1-8", "wszystkie")
    seria = out_dir / f"{scena}_{pora}_{pogoda}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    poligony = []
    for poligon, grupa in groupby(kamery_sceny, key=lambda k: k[0]):
        profile = [
            dict(
                camera_name=f"{poligon}/{nazwa}",
                camera_xyzrpy=cam["xyzrpy"],
                camera_fov=cam["fov"],
                camera_distortion=(cam["k1"], cam["k2"], cam["k3"]),
            )
            for _, nazwa, cam in grupa
        ]
        poligony.append(
            dict(
                camera_group=profile,
                capture_group=f"carla/{seria.name}/{poligon}",
                output=seria / f"poligon_{poligon}",
            )
        )
    render(
        root=KATALOG,
        poligony=poligony,
        scene=scena,
        weather=pogoda,
        time_of_day=pora,
        frames=klatki,
        fps=2,
        motion=True,
        start_time=5.0,
        resolution=(1920, 1080),
        quality="Epic",
        camera_view="wlasna",
        jpeg_quality=92,
        gpu=gpu,
        seed=ziarno,
        vehicles=50,
        port=2100,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-images", type=int, default=3600)
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--out-dir", type=Path, default=KATALOG / "wyniki_multi")
    parser.add_argument("--worker-idx", type=int, default=None)
    args = parser.parse_args()

    kamery = wybierz_kamery(KATALOG / "kamery", SCENARIUSZE[0][0], "1-8", "wszystkie")
    klatki = max(1, math.ceil(args.total_images / (len(SCENARIUSZE) * len(kamery))))

    if args.worker_idx is not None:
        scena, pora, pogoda, ziarno = SCENARIUSZE[args.worker_idx]
        renderuj_jeden(scena, pora, pogoda, ziarno, klatki, args.gpu, args.out_dir)
        return

    for idx in range(len(SCENARIUSZE)):
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--total-images", str(args.total_images),
            "--gpu", str(args.gpu),
            "--out-dir", str(args.out_dir),
            "--worker-idx", str(idx),
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()