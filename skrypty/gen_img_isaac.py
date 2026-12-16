import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

KATALOG = Path("/home/w_lokalizacja_pojazdow/isaacsim")
backend = KATALOG / "backend"
python = backend / "venv/bin/python"
if Path(sys.prefix).resolve() != python.parent.parent.resolve():
    os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])

sys.path.insert(0, str(backend))
from _renderowanie import renderuj
from wybor_kamer import wybierz_kamery

SCENARIUSZE = [
    ("city", "wieczor", "pochmurno", 30101),
    ("brownstone", "rano", "slonecznie", 30202),
]


def renderuj_jeden(scena: str, pora: str, pogoda: str, ziarno: int, klatki: int, gpu: int, out_dir: Path):
    print(f"[ISAAC] {scena} | {pora} | {pogoda} | {klatki} klatek/kamere", flush=True)
    kamery_sceny = wybierz_kamery(KATALOG / "kamery", scena, "1-8", "wszystkie")
    renderuj(
        kamery=kamery_sceny,
        scena=scena,
        pogoda=pogoda,
        pora_dnia=pora,
        liczba_klatek=klatki,
        fps=2,
        ruch=True,
        czas_startu=5.0,
        rozdzielczosc=(1920, 1080),
        jakosc="standard",
        katalog_wynikow=out_dir,
        jakosc_jpg=92,
        gpu=gpu,
        ziarno=ziarno,
        plik_sceny=None,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-images", type=int, default=2880)
    parser.add_argument("--gpu", type=int, default=3)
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