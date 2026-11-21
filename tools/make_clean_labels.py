"""꽃 후보 자동 제외 정리본 라벨 만들기 (검수 없음).

  python tools/make_clean_labels.py                 # 라벨만 새로 쓰고, 이미지는 원본 경로 매핑 파일로
  python tools/make_clean_labels.py --copy-images   # 이미지까지 복사 (약 4.2GB)

- labels/flower_candidates.csv 의 후보 전부를 배경(0)으로 바꾼다. 꽃인지 덜 익은 딸기인지 구분하지 않는다.
  근거: 후보는 빨강~주황 비율이 거의 0이라 완숙 딸기가 아니고, 이 정리본은 완숙 딸기 절단점(pose) 학습용이다.
- 안전장치: 빨강~주황 비율(red_ratio)이 --safe-red(기본 0.3) 이상인 후보는 제외하지 않고 유지한다.
- train / val / test 모두 같은 기준으로 처리한다.
- 남은 인스턴스는 기본적으로 1..N 으로 다시 번호를 매긴다(원래 순서 유지). --keep-ids 면 원래 번호 유지.
- 원본 dataset/StrawDI_Db1 은 읽기만 한다. 출력 폴더가 원본 안을 가리키면 거부한다.
- (사람 검수 결과로 f만 빼는 예전 방식은 --review labels/flower_review.csv 로 쓸 수 있다.)

출력
  dataset/StrawDI_Db1_noflower/{split}/label/*.png    (모든 이미지에 대해 라벨 생성, 변경 없는 것도 그대로 저장)
  dataset/StrawDI_Db1_noflower/{split}/img/*.png      (--copy-images 일 때만)
  dataset/StrawDI_Db1_noflower/{split}/mapping.csv    (image, img_path, label_path, n_before, n_removed, n_after)
  dataset/StrawDI_Db1_noflower/removed_instances.csv  (제외한 인스턴스: 원래 번호 기준 + 특징값)
  dataset/StrawDI_Db1_noflower/kept_by_safety.csv     (안전장치로 유지한 후보)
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


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=str(CAND_CSV))
    ap.add_argument("--review", help="주면 자동 제외 대신 이 검수 파일에서 decision=='f'인 것만 제외")
    ap.add_argument("--safe-red", type=float, default=0.3, help="빨강~주황 비율이 이 값 이상인 후보는 유지")
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(DST))
    ap.add_argument("--copy-images", action="store_true")
    ap.add_argument("--keep-ids", action="store_true", help="재번호 매기지 않고 원래 인스턴스 번호 유지")
    a = ap.parse_args()

    src, out = Path(a.src).resolve(), Path(a.out).resolve()
    if out == src or src in out.parents:
        raise SystemExit(f"출력 폴더가 원본 안에 있습니다: {out}")

    cands = read_csv(a.candidates)
    if a.review:
        f_keys = {(r["split"], r["image"], int(r["inst_id"])) for r in read_csv(a.review) if r["decision"] == "f"}
        targets = [c for c in cands if (c["split"], c["image"], int(c["inst_id"])) in f_keys]
        mode = f"review ({a.review})"
    else:
        targets = cands
        mode = "auto (후보 전체)"

    safety_kept = [c for c in targets if float(c["red_ratio"]) >= a.safe_red]
    to_remove = [c for c in targets if float(c["red_ratio"]) < a.safe_red]
    remove = {}
    for c in to_remove:
        remove.setdefault((c["split"], c["image"]), set()).add(int(c["inst_id"]))

    stats = {"mode": mode, "safe_red": a.safe_red, "relabel": not a.keep_ids,
             "candidates_total": len(cands), "safety_kept_total": len(safety_kept), "splits": {}}
    removed_rows = []
    for sp in SPLITS:
        (out / sp / "label").mkdir(parents=True, exist_ok=True)
        if a.copy_images:
            (out / sp / "img").mkdir(parents=True, exist_ok=True)
        names = sorted((p.name for p in (src / sp / "label").glob("*.png")), key=num_key)
        n_before = n_after = 0
        mapping = []
        for n in names:
            lab = cv2.imread(str(src / sp / "label" / n), cv2.IMREAD_UNCHANGED)
            ids = [int(i) for i in np.unique(lab) if i != 0]
            rm = remove.get((sp, n), set())
            missing = rm - set(ids)
            if missing:
                raise SystemExit(f"{sp}/{n}: 후보 인스턴스 {sorted(missing)} 가 라벨에 없습니다")
            new = lab.copy()
            if rm:
                new[np.isin(lab, list(rm))] = 0
            if not a.keep_ids:
                keep = [i for i in ids if i not in rm]
                lut = np.zeros(256, np.uint8)
                for j, i in enumerate(keep, 1):
                    lut[i] = j
                new = lut[new]
            if not cv2.imwrite(str(out / sp / "label" / n), new):
                raise SystemExit(f"쓰기 실패: {out / sp / 'label' / n}")
            if a.copy_images:
                shutil.copy2(src / sp / "img" / n, out / sp / "img" / n)
                img_path = out / sp / "img" / n
            else:
                img_path = src / sp / "img" / n
            mapping.append({"image": n, "img_path": rel(img_path), "label_path": rel(out / sp / "label" / n),
                            "n_before": len(ids), "n_removed": len(rm), "n_after": len(ids) - len(rm)})
            n_before += len(ids)
            n_after += len(ids) - len(rm)
        write_csv(out / sp / "mapping.csv", mapping, list(mapping[0].keys()))
        sp_rm = [c for c in to_remove if c["split"] == sp]
        removed_rows += sp_rm
        stats["splits"][sp] = {
            "images": len(names),
            "candidates": sum(c["split"] == sp for c in cands),
            "excluded": len(sp_rm),
            "safety_kept": sum(c["split"] == sp for c in safety_kept),
            "instances_before": n_before, "instances_after": n_after,
            "images_with_exclusion": sum(1 for m in mapping if m["n_removed"]),
            "images_left_empty": sum(1 for m in mapping if m["n_before"] and not m["n_after"]),
        }
        assert n_before - n_after == len(sp_rm), (sp, n_before, n_after, len(sp_rm))

    fields = list(cands[0].keys())
    write_csv(out / "removed_instances.csv", removed_rows, fields)
    write_csv(out / "kept_by_safety.csv", safety_kept, fields)
    with open(out / "stats.json", "w", encoding="utf-8") as fp:
        json.dump(stats, fp, ensure_ascii=False, indent=2)

    print(f"방식: {mode}, 안전장치: red_ratio >= {a.safe_red} 유지 -> {len(safety_kept)}개")
    print(f"{'split':6s} {'후보':>6s} {'제외':>6s} {'유지(안전)':>10s} {'전':>7s} {'후':>7s}")
    for sp, s in stats["splits"].items():
        print(f"{sp:6s} {s['candidates']:6d} {s['excluded']:6d} {s['safety_kept']:10d} "
              f"{s['instances_before']:7d} {s['instances_after']:7d}")
    print(f"출력: {out}")


if __name__ == "__main__":
    main()
