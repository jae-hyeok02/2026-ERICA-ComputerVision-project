"""2단계 실험 학습 (테스트셋 미사용).

  python tools/train_stage2.py cls        # 보임/안 보임 분류기 (학습셋 전체 → 검증셋)
  python tools/train_stage2.py cv         # 분류기 5-fold 교차검증 (학습셋 안에서만)
  python tools/train_stage2.py pose       # 크롭 pose
  python tools/train_stage2.py all

결과: runs/classify/k0vis_v1, runs/classify/k0vis_cv{k}, runs/pose/k0crop_v1 (project 는 절대경로)
분류기는 검증셋으로 체크포인트를 고르지 않도록 last.pt 를 쓴다(평가 스크립트에서).
"""
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CROPS = ROOT / "dataset" / "k0_crops"

CLS_ARGS = dict(imgsz=320, epochs=40, batch=32, workers=2, scale=0.1, fliplr=0.5, flipud=0.0,
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.2, erasing=0.0, auto_augment=None, dropout=0.2,
                seed=0, deterministic=True, plots=True, exist_ok=True, verbose=False)
POSE_ARGS = dict(imgsz=384, epochs=120, patience=120, batch=32, workers=2, mosaic=0.0, scale=0.2,
                 translate=0.05, fliplr=0.5, flipud=0.0, hsv_h=0.0, hsv_s=0.0, pose=24, seed=0,
                 plots=True, exist_ok=True, verbose=False)


def train_cls():
    YOLO("yolo11s-cls.pt").train(data=str(CROPS / "cls"), project=str(ROOT / "runs" / "classify"),
                                 name="k0vis_v1", **CLS_ARGS)


def train_cv():
    for k in range(5):
        YOLO("yolo11s-cls.pt").train(data=str(CROPS / "cls_cv" / f"fold{k}"),
                                     project=str(ROOT / "runs" / "classify"), name=f"k0vis_cv{k}", **CLS_ARGS)


def train_pose():
    YOLO("yolo11s-pose.pt").train(data=str(CROPS / "pose.yaml"), project=str(ROOT / "runs" / "pose"),
                                  name="k0crop_v1", **POSE_ARGS)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("cls", "all"):
        train_cls()
    if what in ("cv", "all"):
        train_cv()
    if what in ("pose", "all"):
        train_pose()
    print("DONE", what)
