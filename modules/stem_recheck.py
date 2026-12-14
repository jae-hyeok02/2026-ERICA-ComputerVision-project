"""줄기 다시 보기 (14주차 → 최종 발표) — 영상에서 같은 딸기(추적 ID)를 계속 따라가며 절단점 판단을 합친다.

두 규칙 (모두 지난 프레임만 씀 → 실시간과 같은 조건):
  baseline  (14주차 시연과 같음) : 최근 `win` 번 절단점 신뢰도의 중앙값 ≥ thr 이면 수확. 최근에 줄기가 가려지면 다시 보류
  recheck   (다시 보기)          : 이 딸기를 본 동안 신뢰도 ≥ thr 인 프레임이 `k_min` 번 이상 쌓이면 수확.
                                   줄기가 지금은 가려져도 다른 프레임에서 본 절단점을 쓴다 (딸기 박스 안 상대 위치의 중앙값)
신뢰도 기준 thr 은 모듈 C 의 '줄기 안 보임' 기준(results/week12/c_train/final_model.json, 0.92) 그대로. 새 기준값 없음.
k_min · win 은 프레임 수라 영상 fps 에 맞춘다 (30fps 에서 9장 ≈ 0.3초).
"""
from collections import defaultdict, deque

import numpy as np


class StemRecheck:
    def __init__(self, thr, win=9, k_min=3, keep=9):
        self.thr, self.win, self.k_min = thr, win, k_min
        self.recent = defaultdict(lambda: deque(maxlen=win))      # (conf, rel) 최근 win 번
        self.good = defaultdict(lambda: deque(maxlen=keep))       # 신뢰도 ≥ thr 인 (rel) 최근 keep 번
        self.n_good = defaultdict(int)                            # 신뢰도 ≥ thr 인 프레임 누적 수

    def add(self, tid, conf, rel):
        """rel = 딸기 박스 안 절단점 상대 위치 (x, y) 또는 None."""
        self.recent[tid].append((conf, rel))
        if rel is not None and conf >= self.thr:
            self.good[tid].append(rel)
            self.n_good[tid] += 1

    def baseline(self, tid):
        h = self.recent[tid]
        if not h:
            return None
        kc = float(np.median([c for c, _ in h]))
        rels = [r for c, r in h if r is not None and c >= self.thr]
        return tuple(np.median(np.array(rels), 0)) if kc >= self.thr and rels else None

    def recheck(self, tid):
        if self.n_good[tid] < self.k_min:
            return None
        return tuple(np.median(np.array(self.good[tid]), 0))

    def decide(self, tid, mode="recheck"):
        return self.recheck(tid) if mode == "recheck" else self.baseline(tid)
