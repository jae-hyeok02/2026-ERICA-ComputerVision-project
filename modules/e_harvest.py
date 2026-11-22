"""모듈 E 수확/보류 판단 — A 분할 → A→B 거르기 → B 숙도 → (완숙만) C 절단점 → 딸기마다 결정.

결정 (새 기준값을 만들지 않고, 앞 모듈에서 이미 정한 값만 쓴다)
  ignore  무시     : 거르기에서 버림 (신뢰도 < 0.37, 너무 작음, 모양 이상) — 딸기가 아니라고 봄
  wait    기다림   : 숙도 미숙·부분숙 — 아직 따지 않음
  hold    보류     : 숙도 판단 불가(어두운 갈색·너무 작음) 또는 완숙인데 과경이 안 보임(크롭 pose K0 신뢰도 < 0.92)
                    → 로봇이 다른 각도에서 다시 본다 (영상이면 modules/view_fusion.py 로 여러 프레임 합침)
  harvest 수확     : 완숙이고 과경이 보임 → K0(절단점) 좌표를 넘긴다

기준값 출처
  - 거르기 신뢰도 0.37: results/week12/gate/conf_threshold.json (검증셋, eval/tune_gate.py)
  - 숙도 30/80%·색 정의: modules/b_ripeness.py (학습셋, eval/val_b.py)
  - 과경 안 보임 0.92, 크롭 pose 가중치: results/week12/c_train/final_model.json (검증셋, eval/val_c_stage2.py)
  - 크롭 박스: 모듈 C 최종 구성은 k0_v2(전체 사진 pose)로 딸기 박스를 찾지만, 여기서는 이미 모듈 A가 딸기를 찾았으므로
    **A 마스크의 박스**로 크롭한다 (검출기 하나로 끝냄). 크롭 pose는 정답 박스 ±8% 흔든 크롭으로 학습해 박스 출처에 덜 민감하다.
    검증셋에서 k0_v2 박스와 비교한 결과: results/week12/e_harvest/summary.md
  - 가시율 추정(모듈 D)은 오차가 커서 쓰지 않는다 (results/week12/d_view/summary.md)

사용
  python modules/e_harvest.py --source dataset/StrawDI_Db1/val/img/108.png --out results/week12/e_harvest/demo_108.jpg
"""
import argparse
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from modules import b_ripeness as B  # noqa: E402
from modules import gate as G  # noqa: E402
from make_k0_crops import crop_square, to_crop, to_orig, CROP_SIZE  # noqa: E402

A_WEIGHTS = ROOT / "runs" / "segment" / "strawdi_y11s_restore" / "weights" / "best.pt"
FINAL_C = ROOT / "results" / "week12" / "c_train" / "final_model.json"
A_IMGSZ = 1024
A_CONF_FLOOR = 0.05      # 예측은 낮게 받고, 실제 신뢰도 기준은 거르기(gate)가 적용


def load_c_config():
    cfg = json.loads(FINAL_C.read_text(encoding="utf-8"))
    return ROOT / cfg["crop_pose_weights"], float(cfg["k0_conf_threshold"])


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def mask_box(mask):
    ys, xs = np.nonzero(mask)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def crop_pose_predict(model, img, box):
    """eval/val_c_stage2.py 와 같은 방법: 박스 위쪽 정사각형 크롭 → 크롭 pose → 크롭 안 박스 중 목표 박스와 IoU 최대인 것의 점.
    반환 dict(k0, k0_conf, k1, k1_conf, crop_iou). 크롭에서 아무것도 못 찾으면 k0=None, k0_conf=0."""
    crop, geo = crop_square(img, box)
    res = model.predict(crop, imgsz=CROP_SIZE, conf=0.1, verbose=False)[0]
    tb = [*to_crop(box[:2], geo), *to_crop(box[2:], geo)]
    if res.boxes is None or not len(res.boxes):
        return dict(k0=None, k0_conf=0.0, k1=None, k1_conf=0.0, crop_iou=0.0)
    bx = res.boxes.xyxy.cpu().numpy()
    j = int(np.argmax([box_iou(b, tb) for b in bx]))
    kxy = res.keypoints.xy.cpu().numpy()[j]
    kc = res.keypoints.conf.cpu().numpy()[j]
    return dict(k0=np.array(to_orig(kxy[0], geo)), k0_conf=float(kc[0]), k1=np.array(to_orig(kxy[1], geo)),
                k1_conf=float(kc[1]), crop_iou=float(box_iou(bx[j], tb)))


@dataclass
class Decision:
    det: int                 # 모듈 A 예측 번호
    box: tuple
    conf: float
    gate: str                # pass / reject (hold 는 기본 꺼짐)
    gate_reason: str
    stage: str               # unripe / partial / ripe / unknown / "" (거르기에서 버림)
    ripe_ratio: float
    decision: str            # ignore / wait / hold / harvest
    reason: str
    k0: tuple = None
    k0_conf: float = float("nan")
    k1: tuple = None

    def as_dict(self):
        d = asdict(self)
        d.pop("box")
        d["box"] = [round(v, 1) for v in self.box]
        d["k0"] = None if self.k0 is None else [round(float(v), 1) for v in self.k0]
        d["k1"] = None if self.k1 is None else [round(float(v), 1) for v in self.k1]
        return d


class HarvestPipeline:
    def __init__(self, a_weights=A_WEIGHTS, crop_pose_weights=None, conf_min=None, k0_thr=None, imgsz=A_IMGSZ):
        from ultralytics import YOLO
        cp_w, thr = load_c_config()
        self.a = YOLO(str(a_weights))
        self.cp = YOLO(str(crop_pose_weights or cp_w))
        self.conf_min = G.load_conf_threshold() if conf_min is None else conf_min
        self.k0_thr = thr if k0_thr is None else k0_thr
        self.imgsz = imgsz

    def predict_a(self, img):
        res = self.a.predict(img, imgsz=self.imgsz, conf=A_CONF_FLOOR, retina_masks=True, verbose=False)[0]
        if res.masks is None:
            return [], []
        return [m.astype(bool) for m in res.masks.data.cpu().numpy()], res.boxes.conf.cpu().numpy().tolist()

    def decide(self, img, masks=None, confs=None):
        """img: BGR. masks/confs 를 주면 모듈 A 예측을 건너뛴다. 반환: (Decision 목록, 마스크 목록)."""
        if masks is None:
            masks, confs = self.predict_a(img)
        out = []
        for k, (m, c) in enumerate(zip(masks, confs)):
            g = G.check(m, c, conf_min=self.conf_min)
            box = mask_box(m) if m.any() else (0.0, 0.0, 0.0, 0.0)
            base = dict(det=k, box=box, conf=float(c), gate=g.decision, gate_reason=g.reason)
            if g.decision != "pass":
                out.append(Decision(**base, stage="", ripe_ratio=float("nan"),
                                    decision="ignore" if g.decision == "reject" else "hold", reason=g.reason))
                continue
            r = B.judge(img, m)
            base.update(stage=r.stage, ripe_ratio=r.ripe_ratio)
            if r.stage == "unknown":
                out.append(Decision(**base, decision="hold", reason="ripeness_" + r.reason))
            elif r.stage != "ripe":
                out.append(Decision(**base, decision="wait", reason=r.stage))
            else:
                p = crop_pose_predict(self.cp, img, box)
                k0 = None if p["k0"] is None else tuple(p["k0"])
                k1 = None if p["k1"] is None else tuple(p["k1"])
                if p["k0"] is None or p["k0_conf"] < self.k0_thr:
                    out.append(Decision(**base, decision="hold", reason="stem_hidden", k0=k0, k0_conf=p["k0_conf"], k1=k1))
                else:
                    out.append(Decision(**base, decision="harvest", reason="", k0=k0, k0_conf=p["k0_conf"], k1=k1))
        return out, masks


COLORS = {"harvest": (61, 38, 215), "hold": (0, 165, 255), "wait": (50, 125, 46), "ignore": (150, 150, 150)}
LABEL = {"harvest": "HARVEST", "hold": "HOLD", "wait": "WAIT", "ignore": ""}


def draw(img, decisions, masks):
    vis = img.copy()
    over = img.copy()
    for d, m in zip(decisions, masks):
        if d.decision == "ignore":
            continue
        over[m] = COLORS[d.decision]
    vis = cv2.addWeighted(over, 0.35, vis, 0.65, 0)
    for d, m in zip(decisions, masks):
        if d.decision == "ignore":
            continue
        x1, y1, x2, y2 = (int(v) for v in d.box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), COLORS[d.decision], 2)
        txt = LABEL[d.decision] + ("" if d.decision != "hold" else f" {d.reason.replace('ripeness_', '')}")
        cv2.putText(vis, txt, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, txt, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        if d.decision == "harvest" and d.k0 is not None:
            p = tuple(int(round(v)) for v in d.k0)
            cv2.drawMarker(vis, p, (255, 255, 255), cv2.MARKER_TILTED_CROSS, 16, 4)
            cv2.drawMarker(vis, p, COLORS["harvest"], cv2.MARKER_TILTED_CROSS, 16, 2)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="사진 파일")
    ap.add_argument("--out", help="결과 그림 경로 (.jpg)")
    a = ap.parse_args()
    img = cv2.imread(a.source)
    pipe = HarvestPipeline()
    decs, masks = pipe.decide(img)
    sys.stdout.reconfigure(encoding="utf-8")
    for d in decs:
        if d.decision != "ignore":
            print(json.dumps(d.as_dict(), ensure_ascii=False, default=float))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.out, draw(img, decs, masks))
        print("->", a.out)


if __name__ == "__main__":
    main()
