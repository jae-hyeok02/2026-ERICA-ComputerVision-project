"""13주차 — 키포인트별 σ (K0 0.07, K1 0.15) 후보를 학습셋 3-fold 밖의 표본으로 다시 확인한다.

  python eval/w13_final_k.py train     # → runs/w13_final/c384k007k1015_full/weights/last.pt
  python eval/w13_final_k.py eval      # → results/week13/c_final_sigk.json

왜: 3-fold(eval/w13_next.py sigk)에서 (0.07, 0.15) 가 σ 0.1 보다 오차 중앙값 −0.0068(95% −0.0165~−0.0001)로 '개선 후보'였다.
    네 가지 중 하나이고 구간 끝이 0 에 붙어 있어 우연일 수 있으므로, 학습에 안 쓴 사진에서 다시 본다.
학습: eval/w13_final_c.py 의 c384s01_full 과 같다 (학습셋 500개 전체, 100 epoch, 점 가중치 24, seed 0, last.pt).
      다른 것은 data yaml 의 kpt_oks_sigmas 가 [0.1, 0.1] → [0.07, 0.15] 인 것 하나뿐이다.
비교 상대: c384s01_full (σ 0.1, 같은 학습 사진). k0crop_v1 이 아니다 — 묻는 것은 "σ 를 키포인트별로 줄 것인가"다.
         테스트셋은 쓰지 않는다.

결과를 보기 전에 정한 판정 규칙 (2026-11-27 저녁, 학습 시작 전에 적음)
 주 판정 — 새 농장 사진(eval/w13_external_c.py 의 imanlab 완숙 딸기 283개, 장면 264개, 정답 박스 크롭)의
          절단점 오차 중앙값 차이(키포인트별 − σ 0.1), 장면 단위 2,000번 bootstrap 95% 구간.
          구간 전체가 0 미만 → '확인됨', 0 을 포함 → '확인 안 됨', 0 초과 → '새 사진에선 나빠짐'.
 보조 — 검증셋 줄기 보임 22개(k0_v2 박스 크롭, 사진 단위 bootstrap). 표본이 작아 판정에 쓰지 않고 방향만 적는다.
 바꾸자고 권하는 조건 — 주 판정이 '확인됨'이고 검증셋 차이의 점추정이 0 이하일 때만.
        그래도 final_model.json 은 바꾸지 않는다(교체는 팀 결정, 바꾸면 안 보임 임계값도 다시 정해야 한다).
 참고로만 적는 것 — 꽃받침(K1) 오차, 10% 이내 비율, 검증셋 AUC·보류율.
 못 막는 것 — 두 모델 모두 학습 한 번(seed 0)이라 학습 무작위성에 따른 차이는 이 비교에 섞여 있다.
"""
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import w13_ablation as W  # noqa: E402
import w13_final_c as F  # noqa: E402

SIG = (0.07, 0.15)
NAME = "c384k007k1015_full"
CAND = F.RUN / NAME / "weights" / "last.pt"
BASE = F.RUN / "c384s01_full" / "weights" / "last.pt"
OUT = ROOT / "results" / "week13" / "c_final_sigk.json"
F.DATA = ROOT / "dataset" / "w13_final_k_tmp"       # c384s01_full 과 같은 조각을 따로 만든다 (seed 0, 학습 후 지움)


def train():
    from ultralytics import YOLO
    d = F.build()
    y = d / "k.yaml"
    W.yaml_write(y, d, d / "train.txt", d / "val.txt")
    y.write_text(y.read_text(encoding="utf-8") + f"kpt_oks_sigmas: [{SIG[0]}, {SIG[1]}]\n", encoding="utf-8")
    E = F.E
    YOLO(str(ROOT / "yolo11s-pose.pt")).train(data=str(y), epochs=E["epochs"], patience=E["epochs"], imgsz=E["imgsz"], batch=E["batch"],
                                              pose=E["pose"], project=str(F.RUN), name=NAME, **E["aug"], **W.BASE)
    (F.RUN / NAME / "weights" / "best.pt").unlink(missing_ok=True)
    shutil.rmtree(d)


def verdict(ci):
    return "확인됨" if ci[1] < 0 else ("새 사진에선 나빠짐" if ci[0] > 0 else "확인 안 됨")


def evaluate():
    from ultralytics import YOLO
    import w13_external_c as X
    sys.stdout.reconfigure(encoding="utf-8")
    models = {"s01": YOLO(str(BASE)), "sigk": YOLO(str(CAND))}
    R = dict(candidate=str(CAND.relative_to(ROOT)), base=str(BASE.relative_to(ROOT)), sigma=list(SIG),
             rule="주 판정 = 새 사진 283개 오차 중앙값 차이(sigk − s01)의 장면 bootstrap 95% 구간. 검증셋 22개는 방향만.")

    rows, ve, found = F.val_errors(models)
    V = np.array([int(r["k0_v"]) for r in rows])
    K1 = np.array([int(r["k1_v"]) for r in rows])
    idx = np.arange(len(rows))
    gv = defaultdict(list)
    for i, r in enumerate(rows):
        gv[r["image_path"]].append(i)
    gv = {k: np.array(v) for k, v in gv.items()}
    R["val"] = dict(n=len(rows), n_visible=int((V == 2).sum()), found=float(found.mean()),
                    models={k: F.vstats(d, V, K1, idx) for k, d in ve.items()})

    def med_diff(q):
        q2 = q[V[q] == 2]
        return float(np.median(ve["sigk"]["e0"][q2]) - np.median(ve["s01"]["e0"][q2]))
    R["val"]["diff_median"] = dict(diff=med_diff(idx), ci=F.boot_diff(med_diff, gv))

    its = X.items()
    ext = {}
    for k, mdl in models.items():
        e0, e1 = np.full(len(its), np.inf), np.full(len(its), np.inf)
        for q, it in enumerate(its):
            p = X.predict(mdl, F.E, it)
            if p is not None:
                e0[q] = np.hypot(*(np.asarray(p[0]) - it["pp"])) / it["norm"]
                e1[q] = np.hypot(*(np.asarray(p[1]) - it["top"])) / it["norm"]
        ext[k] = (e0, e1)
    ge = defaultdict(list)
    for q, it in enumerate(its):
        ge[it["scene"]].append(q)
    ge = {k: np.array(v) for k, v in ge.items()}
    R["external"] = dict(n=len(its), n_scenes=len(ge), models={k: dict(pp_median=float(np.median(a)), pp_pck10=float((a <= .1).mean()),
                                                                     top_median=float(np.median(b)), top_pck10=float((b <= .1).mean())) for k, (a, b) in ext.items()})

    def ext_diff(q):
        return float(np.median(ext["sigk"][0][q]) - np.median(ext["s01"][0][q]))

    def top_diff(q):
        return float(np.median(ext["sigk"][1][q]) - np.median(ext["s01"][1][q]))
    all_q = np.arange(len(its))
    R["external"]["diff_median"] = dict(diff=ext_diff(all_q), ci=F.boot_diff(ext_diff, ge))
    R["external"]["diff_top_median"] = dict(diff=top_diff(all_q), ci=F.boot_diff(top_diff, ge))
    R["external"]["better_worse"] = [int((ext["sigk"][0] < ext["s01"][0]).sum()), int((ext["sigk"][0] > ext["s01"][0]).sum())]

    v = verdict(R["external"]["diff_median"]["ci"])
    R["verdict"] = v
    R["recommend_switch"] = bool(v == "확인됨" and R["val"]["diff_median"]["diff"] <= 0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(R, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"train": train, "eval": evaluate}[sys.argv[1]]()
