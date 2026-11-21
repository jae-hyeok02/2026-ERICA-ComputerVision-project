"""K0 라벨 -> YOLO pose 데이터셋

  python tools/k0_to_yolo_pose.py

- 대상: labels/k0_labels.csv 에서 status=='labeled' 인 딸기가 1개 이상 있는 사진만.
- 사진 속 남은 딸기 전부(dataset/StrawDI_Db1_noflower 마스크)에 박스를 단다. 클래스 하나: 0 = strawberry
- 점은 라벨된 완숙 딸기에만 넣고, 나머지 딸기와 x(제외) 딸기는 점을 "0 0 0" 으로 둔다.
- 줄 형식: class cx cy w h k0x k0y k0v [k1x k1y k1v]  (모두 0~1 정규화, visibility 는 0/1/2 그대로)
  visibility 0 인 점은 좌표도 0 0.
- K1(꽃받침)을 한 번이라도 찍었으면 kpt_shape [2,3], flip_idx [0,1]. 아니면 [1,3], [0].
- 이미지는 dataset/k0_pose/images/{split}/ 에 복사(원본은 그대로), 라벨은 dataset/k0_pose/labels/{split}/.
  출력 폴더는 매번 새로 만든다 (이전 결과 삭제).
- data/k0_pose.yaml 생성, 확인용 그림 20장 -> results/week12/c_labels/check/
"""
import argparse
import csv
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "dataset" / "StrawDI_Db1_noflower"
SPLITS = ["train", "val", "test"]


def load_csv(p):
    with open(p, encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(ROOT / "labels" / "k0_labels.csv"))
    ap.add_argument("--out", default=str(ROOT / "dataset" / "k0_pose"))
    ap.add_argument("--yaml", default=str(ROOT / "data" / "k0_pose.yaml"))
    ap.add_argument("--check-dir", default=str(ROOT / "results" / "week12" / "c_labels" / "check"))
    ap.add_argument("--n-check", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = load_csv(a.labels)
    use_k1 = any(r["status"] == "labeled" and int(r["k1_v"]) > 0 for r in rows)
    nk = 2 if use_k1 else 1
    by_img = {}
    for r in rows:
        by_img.setdefault((r["split"], r["image_path"]), {})[int(r["instance_id"])] = r
    images = [k for k, d in by_img.items() if any(r["status"] == "labeled" for r in d.values())]

    out = Path(a.out).resolve()
    if (ROOT / "dataset" / "StrawDI_Db1").resolve() in [out, *out.parents] or CLEAN.resolve() in [out, *out.parents]:
        raise SystemExit(f"출력 폴더가 원본/정리본 안에 있습니다: {out}")
    if out.exists():
        shutil.rmtree(out)
    stats = {sp: {"images": 0, "boxes": 0, "with_kpt": 0} for sp in SPLITS}
    written = []
    for sp, img_path in sorted(images):
        name = Path(img_path).name
        lab = cv2.imread(str(CLEAN / sp / "label" / name), cv2.IMREAD_UNCHANGED)
        H, W = lab.shape
        lines = []
        for iid in [int(i) for i in np.unique(lab) if i != 0]:
            ys, xs = np.nonzero(lab == iid)
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            vals = [0, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H]
            r = by_img[(sp, img_path)].get(iid)
            kp = [0.0, 0.0, 0] * nk
            if r is not None and r["status"] == "labeled":
                pts = [(float(r["k0_x"]), float(r["k0_y"]), int(r["k0_v"]))]
                if nk == 2:
                    pts.append((float(r["k1_x"]), float(r["k1_y"]), int(r["k1_v"])))
                kp = []
                for x, y, v in pts:
                    kp += [x / W, y / H, v] if v > 0 else [0.0, 0.0, 0]
                stats[sp]["with_kpt"] += 1
            vals += kp
            lines.append(" ".join(str(int(v)) if isinstance(v, (int, np.integer)) else f"{v:.6f}" for v in vals))
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / img_path, out / "images" / sp / name)
        (out / "labels" / sp / (Path(name).stem + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats[sp]["images"] += 1
        stats[sp]["boxes"] += len(lines)
        written.append((sp, name))

    yaml_path = Path(a.yaml)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    split_lines = [f"{sp}: images/{sp}" for sp in SPLITS if stats[sp]["images"]]
    yaml_path.write_text(
        "# tools/k0_to_yolo_pose.py 로 생성. K0 = 절단점(과경), K1 = 꽃받침 중심\n"
        "# path 는 절대경로 (Ultralytics는 상대 path를 자기 datasets 폴더 기준으로 풀기 때문). 다른 PC에선 스크립트를 다시 실행\n"
        f"path: {out.as_posix()}\n" + "\n".join(split_lines) + "\n\n"
        f"kpt_shape: [{nk}, 3]\n"
        f"flip_idx: [{', '.join(str(i) for i in range(nk))}]\n\n"
        "names:\n  0: strawberry\n", encoding="utf-8")

    # 확인용 그림
    chk = Path(a.check_dir)
    if chk.exists():
        for f in chk.glob("*.jpg"):
            f.unlink()
    chk.mkdir(parents=True, exist_ok=True)
    for sp, name in random.Random(a.seed).sample(written, min(a.n_check, len(written))):
        img = cv2.imread(str(out / "images" / sp / name))
        H, W = img.shape[:2]
        for line in (out / "labels" / sp / (Path(name).stem + ".txt")).read_text().split("\n"):
            if not line.strip():
                continue
            v = [float(x) for x in line.split()]
            cx, cy, w, h = v[1] * W, v[2] * H, v[3] * W, v[4] * H
            has = any(v[7 + 3 * j] > 0 for j in range(nk))
            col = (0, 255, 255) if has else (160, 160, 160)
            cv2.rectangle(img, (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2)), col, 2)
            for j in range(nk):
                x, y, vis = v[5 + 3 * j], v[6 + 3 * j], int(v[7 + 3 * j])
                if vis > 0:
                    pc = ((0, 0, 255) if vis == 2 else (0, 200, 255)) if j == 0 else (255, 120, 0)
                    cv2.circle(img, (int(x * W), int(y * H)), 7, pc, -1)
                    cv2.circle(img, (int(x * W), int(y * H)), 7, (255, 255, 255), 1)
                    cv2.putText(img, f"K{j}", (int(x * W) + 9, int(y * H) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                pc, 2, cv2.LINE_AA)
        img = cv2.copyMakeBorder(img, 44, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))   # 글씨용 위쪽 띠
        cv2.putText(img, f"{sp}/{name}  yellow=labeled  gray=other  red=K0(v2) orange=K0(v1) blue=K1",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(chk / f"{sp}_{Path(name).stem}.jpg"), img)

    print(f"kpt_shape [{nk},3] (K1 {'사용' if use_k1 else '없음'})")
    for sp in SPLITS:
        s = stats[sp]
        print(f"{sp:5s}: 사진 {s['images']:4d}  박스 {s['boxes']:5d}  점 있는 딸기 {s['with_kpt']:4d}")
    print(f"-> {out}, {yaml_path}, 확인 그림 {chk}")


if __name__ == "__main__":
    main()
