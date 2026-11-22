"""여러 프레임 숙도 합치기 (영상·로봇 카메라용). 딸기마다 추적 ID를 붙이고, ID별로 프레임마다 숙도를 계산해 합친다.

채택한 방식 (eval/sim_occlusion.py 실험 3, results/week12/d_view/summary.md):
  ID별 프레임의 '익은 색 비율' **중앙값**으로 판정 (30/80% 기준 그대로). 판단 불가 프레임은 뺀다.
  - 면적 최대 1장(처음 아이디어)보다 덜 익은 딸기를 완숙이라 하는 실수가 적었다 (학습 합성 21 → 7개)
  - 가시율로 프레임을 거르지 않는다: 가시율 추정 오차가 커서(평균 0.12) 거르면 오히려 나빠졌다
  - 프레임이 많을수록 좋았다 (2장 < 3장 < 5장 < 8장). 쓸 프레임이 MIN_FRAMES 미만이면 '불확실' 표시

사용 (모듈 A 분할 가중치가 생기면):
  python modules/view_fusion.py --weights <seg best.pt> --source <영상> --out results/week12/video/<이름>.csv
"""
import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules import b_ripeness as B  # noqa: E402
from modules import gate as G  # noqa: E402

MIN_FRAMES = 5


@dataclass
class TrackState:
    ratios: list = field(default_factory=list)
    frames: list = field(default_factory=list)
    n_seen: int = 0
    n_unknown: int = 0


class TrackFusion:
    def __init__(self, min_frames=MIN_FRAMES):
        self.min_frames = min_frames
        self.tracks = defaultdict(TrackState)

    def add(self, track_id, frame_idx, ripeness):
        t = self.tracks[track_id]
        t.n_seen += 1
        if ripeness.stage == "unknown":
            t.n_unknown += 1
            return
        t.ratios.append(ripeness.ripe_ratio)
        t.frames.append(frame_idx)

    def decide(self, track_id):
        t = self.tracks[track_id]
        if not t.ratios:
            return dict(track_id=track_id, stage="unknown", ripe_ratio=float("nan"), n_used=0,
                        n_seen=t.n_seen, uncertain=True)
        r = float(np.median(t.ratios))
        stage = "ripe" if r >= B.RIPE_MIN else "partial" if r >= B.UNRIPE_MAX else "unripe"
        return dict(track_id=track_id, stage=stage, ripe_ratio=round(r, 4), n_used=len(t.ratios),
                    n_seen=t.n_seen, uncertain=len(t.ratios) < self.min_frames)

    def decide_all(self):
        return [self.decide(k) for k in sorted(self.tracks)]


def process_frame(fusion, frame_idx, img_bgr, masks, confs, track_ids, conf_min=None):
    """한 프레임: 거르기(gate) → 숙도(B) → ID별 누적. 반환: 프레임별 기록 리스트."""
    rows = []
    for m, c, tid in zip(masks, confs, track_ids):
        g = G.check(m, c, conf_min=conf_min)
        rec = dict(frame=frame_idx, track_id=tid, conf=round(float(c), 4), gate=g.decision, gate_reason=g.reason)
        if g.decision == "reject" or tid is None:
            rows.append(rec)
            continue
        r = B.judge(img_bgr, m)
        fusion.add(tid, frame_idx, r)
        rec.update(stage=r.stage, ripe_ratio=round(r.ripe_ratio, 4) if r.ripe_ratio == r.ripe_ratio else "")
        rows.append(rec)
    return rows


def run_video(weights, source, out_csv, imgsz=1024, tracker="bytetrack.yaml"):
    from ultralytics import YOLO
    model = YOLO(weights)
    fusion = TrackFusion()
    frame_rows = []
    conf_min = G.load_conf_threshold()
    for i, res in enumerate(model.track(source, persist=True, tracker=tracker, imgsz=imgsz, conf=0.05,
                                        retina_masks=True, stream=True, verbose=False)):
        if res.masks is None or res.boxes.id is None:
            continue
        masks = [m.astype(bool) for m in res.masks.data.cpu().numpy()]
        frame_rows += process_frame(fusion, i, res.orig_img, masks, res.boxes.conf.cpu().numpy(),
                                    res.boxes.id.int().cpu().tolist(), conf_min)
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    tracks = fusion.decide_all()
    with open(out, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(tracks[0].keys()) if tracks else ["track_id"])
        w.writeheader()
        w.writerows(tracks)
    with open(out.with_name(out.stem + "_frames.csv"), "w", newline="", encoding="utf-8") as fp:
        keys = sorted({k for r in frame_rows for k in r})
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        w.writerows(frame_rows)
    print(f"tracks {len(tracks)} -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    a = ap.parse_args()
    run_video(a.weights, a.source, a.out, a.imgsz)
