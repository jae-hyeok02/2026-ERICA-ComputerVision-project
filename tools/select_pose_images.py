"""절단점(pose) 학습용 학습셋 사진 목록 고정 -> labels/pose_train_images.csv

  python tools/select_pose_images.py            # 시드 0, 완숙 후보 약 550개

- 완숙 후보 = labels/instance_features.csv 에서 red_ratio >= 0.6 인 인스턴스 (train만)
- 학습셋 사진 2,800장을 시드 고정 무작위 순서로 섞고, 앞에서부터 하나씩 추가해
  누적 완숙 후보 수가 목표(550)에 처음 도달하면 멈춘다. 완숙 후보가 0개인 사진도 순서대로 포함한다.
- 완숙 후보는 꽃 후보(red_ratio <= 0.3)와 겹치지 않으므로 StrawDI_Db1_noflower 라벨에도 그대로 남아 있다.
- 이후 절단점 라벨링과 pose 학습은 이 목록 + dataset/StrawDI_Db1_noflower 라벨을 쓴다.
"""
import argparse
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(ROOT / "labels" / "instance_features.csv"))
    ap.add_argument("--out", default=str(ROOT / "labels" / "pose_train_images.csv"))
    ap.add_argument("--ripe-red", type=float, default=0.6)
    ap.add_argument("--target", type=int, default=550)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    with open(a.features, encoding="utf-8") as fp:
        rows = [r for r in csv.DictReader(fp) if r["split"] == "train"]
    n_inst, n_ripe = {}, {}
    for r in rows:
        n_inst[r["image"]] = n_inst.get(r["image"], 0) + 1
        if float(r["red_ratio"]) >= a.ripe_red:
            n_ripe[r["image"]] = n_ripe.get(r["image"], 0) + 1

    images = sorted(n_inst, key=lambda n: int(Path(n).stem))   # 섞기 전 순서를 고정해야 재현 가능
    random.Random(a.seed).shuffle(images)
    out, cum = [], 0
    for k, n in enumerate(images, 1):
        cum += n_ripe.get(n, 0)
        out.append({"order": k, "image": n, "n_ripe_candidates": n_ripe.get(n, 0), "cum_ripe_candidates": cum,
                    "img_path": f"dataset/StrawDI_Db1/train/img/{n}",
                    "label_path": f"dataset/StrawDI_Db1_noflower/train/label/{n}"})
        if cum >= a.target:
            break
    with open(a.out, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    n0 = sum(1 for r in out if r["n_ripe_candidates"] == 0)
    print(f"seed={a.seed}, ripe red>={a.ripe_red}: 사진 {len(out)}장, 완숙 후보 {cum}개 "
          f"(완숙 후보 0개인 사진 {n0}장) -> {a.out}")
    print(f"참고: 학습셋 전체 완숙 후보 {sum(n_ripe.values())}개 / 사진 {len(n_inst)}장")


if __name__ == "__main__":
    main()
