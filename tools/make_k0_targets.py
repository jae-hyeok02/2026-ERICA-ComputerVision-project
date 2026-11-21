"""절단점(K0) 라벨 대상 목록 -> labels/k0_targets.csv

  python tools/make_k0_targets.py

- 완숙 후보 = labels/instance_features.csv 에서 red_ratio >= 0.6 (원본 라벨 기준으로 계산된 값)
- 학습셋: labels/pose_train_images.csv 사진 안의 완숙 후보 전부
- 검증셋: 완숙 후보가 있는 검증 사진을 시드 0 무작위 순서로 추가해 완숙 후보 약 50개
- 테스트셋: 200장의 완숙 후보 전부
- instance_id 는 dataset/StrawDI_Db1_noflower 라벨 기준 번호, orig_instance_id 는 원본 번호.
  두 라벨에서 같은 픽셀을 비교해 매핑하고, 마스크가 완전히 같은지 확인한다.
- bbox / mask_area 는 noflower 마스크로 계산. x2, y2 는 포함(inclusive) 좌표.
- 행 순서 = 라벨링 순서: 테스트 → 검증 → 학습. 같은 사진의 딸기는 연달아.
"""
import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dataset" / "StrawDI_Db1"
CLEAN = ROOT / "dataset" / "StrawDI_Db1_noflower"
FIELDS = ["split", "image_path", "instance_id", "orig_instance_id", "x1", "y1", "x2", "y2", "mask_area", "red_ratio"]


def stem_int(n):
    return int(Path(n).stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(ROOT / "labels" / "instance_features.csv"))
    ap.add_argument("--pose-list", default=str(ROOT / "labels" / "pose_train_images.csv"))
    ap.add_argument("--out", default=str(ROOT / "labels" / "k0_targets.csv"))
    ap.add_argument("--ripe-red", type=float, default=0.6)
    ap.add_argument("--val-target", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    with open(a.features, encoding="utf-8") as fp:
        ripe = [r for r in csv.DictReader(fp) if float(r["red_ratio"]) >= a.ripe_red]
    by_img = {}
    for r in ripe:
        by_img.setdefault((r["split"], r["image"]), []).append(r)

    # 사진 선택 (순서 = 라벨링 순서)
    test_imgs = sorted((im for sp, im in by_img if sp == "test"), key=stem_int)
    val_all = sorted((im for sp, im in by_img if sp == "val"), key=stem_int)
    random.Random(a.seed).shuffle(val_all)
    val_imgs, cum = [], 0
    for im in val_all:
        if cum >= a.val_target:
            break
        val_imgs.append(im)
        cum += len(by_img[("val", im)])
    with open(a.pose_list, encoding="utf-8") as fp:
        train_imgs = [r["image"] for r in csv.DictReader(fp)]   # pose 목록 순서 유지

    out = []
    for sp, imgs in (("test", test_imgs), ("val", val_imgs), ("train", train_imgs)):
        for im in imgs:
            orig = cv2.imread(str(SRC / sp / "label" / im), cv2.IMREAD_UNCHANGED)
            clean = cv2.imread(str(CLEAN / sp / "label" / im), cv2.IMREAD_UNCHANGED)
            for r in sorted(by_img.get((sp, im), []), key=lambda r: int(r["inst_id"])):
                oid = int(r["inst_id"])
                m = orig == oid
                vals = np.unique(clean[m])
                if len(vals) != 1 or vals[0] == 0:
                    raise SystemExit(f"{sp}/{im} #{oid}: noflower 라벨에서 매핑 실패 {vals}")
                nid = int(vals[0])
                if not np.array_equal(clean == nid, m):
                    raise SystemExit(f"{sp}/{im} #{oid}: noflower 마스크가 원본과 다릅니다")
                ys, xs = np.nonzero(m)
                out.append({"split": sp, "image_path": f"dataset/StrawDI_Db1/{sp}/img/{im}",
                            "instance_id": nid, "orig_instance_id": oid,
                            "x1": int(xs.min()), "y1": int(ys.min()), "x2": int(xs.max()), "y2": int(ys.max()),
                            "mask_area": int(m.sum()), "red_ratio": r["red_ratio"]})
    with open(a.out, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    for sp, imgs in (("test", test_imgs), ("val", val_imgs), ("train", train_imgs)):
        print(f"{sp:5s}: 사진 {len(imgs):4d}장, 완숙 후보 {sum(r['split'] == sp for r in out):4d}개")
    print(f"합계 {len(out)}개 -> {a.out}")


if __name__ == "__main__":
    main()
