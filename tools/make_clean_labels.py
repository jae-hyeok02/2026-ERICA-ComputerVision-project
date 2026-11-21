"""검수 결과로 '꽃 제거' 정리본 라벨 만들기.

  python tools/make_clean_labels.py                 # 기본: 라벨만 새로 쓰고, 이미지는 원본 경로 매핑 파일로
  python tools/make_clean_labels.py --copy-images   # 이미지까지 복사 (약 4.2GB)

- labels/flower_review.csv 에서 decision == 'f' 인 인스턴스만 배경(0)으로 바꾼다.
- 'u'(애매), 's'(딸기), 미검수 후보는 모두 유지하고 개수만 보고한다.
- train / val / test 모두 같은 기준으로 처리한다 (정답 오류 수정이지 튜닝이 아님).
- 남은 인스턴스는 기본적으로 1..N 으로 다시 번호를 매긴다(원래 순서 유지). --keep-ids 면 원래 번호 유지.
- 원본 dataset/StrawDI_Db1 은 읽기만 한다. 출력 폴더가 원본 안을 가리키면 거부한다.

출력
  dataset/StrawDI_Db1_noflower/{split}/label/*.png   (모든 이미지에 대해 라벨 생성, 변경 없는 것도 그대로 저장)
  dataset/StrawDI_Db1_noflower/{split}/img/*.png     (--copy-images 일 때만)
  dataset/StrawDI_Db1_noflower/{split}/mapping.csv   (image, img_path, label_path, n_before, n_removed, n_after)
  dataset/StrawDI_Db1_noflower/removed_instances.csv (제거된 인스턴스 목록: 원래 번호 기준)
  dataset/StrawDI_Db1_noflower/stats.json
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dataset" / "StrawDI_Db1"
DST = ROOT / "dataset" / "StrawDI_Db1_noflower"
REVIEW_CSV = ROOT / "labels" / "flower_review.csv"
CAND_CSV = ROOT / "labels" / "flower_candidates.csv"
SPLITS = ["train", "val", "test"]


def num_key(name):
    s = Path(name).stem
    return (0, int(s)) if s.isdigit() else (1, s)


def rel(p):
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def read_csv(path):
    with open(path, encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", default=str(REVIEW_CSV))
    ap.add_argument("--candidates", default=str(CAND_CSV))
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(DST))
    ap.add_argument("--copy-images", action="store_true")
    ap.add_argument("--keep-ids", action="store_true", help="재번호 매기지 않고 원래 인스턴스 번호 유지")
    a = ap.parse_args()

    src, out = Path(a.src).resolve(), Path(a.out).resolve()
    if out == src or src in out.parents:
        raise SystemExit(f"출력 폴더가 원본 안에 있습니다: {out}")

    review = read_csv(a.review) if Path(a.review).exists() else []
    cands = read_csv(a.candidates)
    dec = {(r["split"], r["image"], int(r["inst_id"])): r["decision"] for r in review}
    remove = {}
    for (sp, im, iid), d in dec.items():
        if d == "f":
            remove.setdefault((sp, im), set()).add(iid)

    stats = {"review_file": str(Path(a.review)), "relabel": not a.keep_ids, "splits": {}}
    removed_rows = []
    for sp in SPLITS:
        sp_c = [c for c in cands if c["split"] == sp]
        ck = {(c["split"], c["image"], int(c["inst_id"])) for c in sp_c}
        cnt = {k: sum(1 for key in ck if dec.get(key) == k) for k in ("f", "s", "u")}
        cnt["unreviewed"] = sum(1 for key in ck if key not in dec)
        (out / sp / "label").mkdir(parents=True, exist_ok=True)
        if a.copy_images:
            (out / sp / "img").mkdir(parents=True, exist_ok=True)
        names = sorted((p.name for p in (src / sp / "label").glob("*.png")), key=num_key)
        n_before = n_after = n_removed = 0
        mapping = []
        for n in names:
            lab = cv2.imread(str(src / sp / "label" / n), cv2.IMREAD_UNCHANGED)
            ids = [int(i) for i in np.unique(lab) if i != 0]
            rm = remove.get((sp, n), set())
            missing = rm - set(ids)
            if missing:
                raise SystemExit(f"{sp}/{n}: 검수 파일의 인스턴스 {sorted(missing)} 가 라벨에 없습니다")
            new = lab.copy()
            if rm:
                new[np.isin(lab, list(rm))] = 0
            if not a.keep_ids:
                keep = [i for i in ids if i not in rm]
                lut = np.zeros(256, np.uint8)
                for j, i in enumerate(keep, 1):
                    lut[i] = j
                new = lut[new]
            for i in sorted(rm):
                m = lab == i
                ys, xs = np.nonzero(m)
                removed_rows.append({"split": sp, "image": n, "orig_inst_id": i, "area": int(m.sum()),
                                     "bbox_x": int(xs.min()), "bbox_y": int(ys.min()),
                                     "bbox_w": int(xs.max() - xs.min() + 1), "bbox_h": int(ys.max() - ys.min() + 1)})
            ok = cv2.imwrite(str(out / sp / "label" / n), new)
            if not ok:
                raise SystemExit(f"쓰기 실패: {out / sp / 'label' / n}")
            if a.copy_images:
                shutil.copy2(src / sp / "img" / n, out / sp / "img" / n)
                img_path = out / sp / "img" / n
            else:
                img_path = src / sp / "img" / n
            mapping.append({"image": n,
                            "img_path": rel(img_path),
                            "label_path": rel(out / sp / "label" / n),
                            "n_before": len(ids), "n_removed": len(rm), "n_after": len(ids) - len(rm)})
            n_before += len(ids)
            n_removed += len(rm)
            n_after += len(ids) - len(rm)
        with open(out / sp / "mapping.csv", "w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(mapping[0].keys()))
            w.writeheader()
            w.writerows(mapping)
        stats["splits"][sp] = {"images": len(names), "candidates": len(sp_c),
                               "removed_flower": cnt["f"], "kept_strawberry": cnt["s"], "unsure_kept": cnt["u"],
                               "unreviewed_kept": cnt["unreviewed"],
                               "instances_before": n_before, "instances_after": n_after,
                               "images_with_removal": sum(1 for m in mapping if m["n_removed"])}
        assert n_before - n_after == n_removed == cnt["f"], (sp, n_before, n_after, n_removed, cnt)

    with open(out / "removed_instances.csv", "w", newline="", encoding="utf-8") as fp:
        fields = ["split", "image", "orig_inst_id", "area", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        w.writerows(removed_rows)
    with open(out / "stats.json", "w", encoding="utf-8") as fp:
        json.dump(stats, fp, ensure_ascii=False, indent=2)

    print(f"{'split':6s} {'후보':>6s} {'꽃제거':>6s} {'딸기':>6s} {'애매':>6s} {'미검수':>6s} {'전':>7s} {'후':>7s}")
    for sp, s in stats["splits"].items():
        print(f"{sp:6s} {s['candidates']:6d} {s['removed_flower']:6d} {s['kept_strawberry']:6d} {s['unsure_kept']:6d} "
              f"{s['unreviewed_kept']:6d} {s['instances_before']:7d} {s['instances_after']:7d}")
    if any(s["unreviewed_kept"] for s in stats["splits"].values()):
        print("주의: 아직 검수하지 않은 후보가 있습니다 (유지로 처리됨).")
    print(f"출력: {out}")


if __name__ == "__main__":
    main()
