"""모듈 B 확인용 그림: eval/val_b.py 결과(b_per_instance.csv)에서 고른 딸기를 격자로 저장.

  python tools/b_check_grid.py --variant "<이름>" --split train --status x --stage ripe --out results/week12/b_train/x_as_ripe.png
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "dataset" / "StrawDI_Db1_noflower"


def crop(row, size=200):
    img = cv2.imread(str(ROOT / row["image"]))
    lab = cv2.imread(str(CLEAN / row["split"] / "label" / Path(row["image"]).name), cv2.IMREAD_UNCHANGED)
    m = (lab == int(row["iid"])).astype(np.uint8)
    ys, xs = np.nonzero(m)
    cx, cy, r = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2, int(max(np.ptp(xs), np.ptp(ys)) * 0.75) + 10
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    vis = img.copy()
    cv2.drawContours(vis, cs, -1, (255, 255, 0), 2)
    pad = cv2.copyMakeBorder(vis, r, r, r, r, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    c = cv2.resize(pad[cy:cy + 2 * r, cx:cx + 2 * r], (size, size))
    txt = f"{Path(row['image']).stem}#{row['iid']} {float(row['ripe_ratio']):.2f} p{float(row['pink']):.2f}"
    cv2.putText(c, txt, (3, size - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "results/week12/b_train/b_per_instance.csv"))
    ap.add_argument("--variant", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--status")
    ap.add_argument("--stage")
    ap.add_argument("--red_below", type=float, help="빨강(H<=15)만 비율이 이 값 미만인 것만")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.csv, encoding="utf-8"))
            if r["variant"] == a.variant and r["split"] == a.split
            and (a.status is None or r["status"] == a.status) and (a.stage is None or r["stage"] == a.stage)
            and (a.red_below is None or float(r["red"]) < a.red_below)]
    rng = np.random.default_rng(a.seed)
    if len(rows) > a.n:
        rows = [rows[i] for i in sorted(rng.choice(len(rows), a.n, replace=False))]
    if not rows:
        print("no rows")
        return
    tiles = [crop(r) for r in rows]
    cols = 8
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 30))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, grid)
    print(len(rows), "->", a.out)


if __name__ == "__main__":
    main()
