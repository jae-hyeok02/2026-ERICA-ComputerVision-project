"""13주차 — 가시율(모듈 D)을 정확히 알면 여러 프레임 숙도 판정이 나아지나? (상한 검사, 학습 없음)

  python eval/w13_d_value.py      # → results/week13/d_amodal/value.json

12주차 실험 3(eval/sim_occlusion.py)과 같은 딸기·같은 가짜 프레임(시드 10/11, 딸기마다 8프레임)을 다시 만들고,
추정 가시율 대신 **참 가시율**로 프레임을 고르는 방식을 '지금 방식(전체 프레임 중앙값)'과 비교한다.
참 가시율로도 나아지지 않으면, 가시율 추정(D)을 아무리 다듬어도 숙도 판정에는 쓸모가 없다는 뜻이다.
결과를 보기 전에 정한 방식: 전체 중앙값(지금) / 참 가시율 최대 1장 / 참 가시율 0.5·0.7 이상 프레임 중앙값 / 참 가시율 상위 절반 중앙값.
점수 J 는 12주차와 같다(기준 완숙을 완숙이라 한 비율 − 기준 미숙을 완숙이라 한 비율). 학습셋으로 보고 검증셋으로 확인.
2단계 (1단계에서 참 가시율 최대 1장이 지금 방식보다 높게 나와 추가, 결과 보기 전에 정함):
  추정 가시율 최대 1장 — 12주차 타원(hull, ÷SHAPE_C) / 13주차 딸기 모양(shape13, 안 가린 프레임 중앙값으로 보정).
  13주차 추정이 '전체 중앙값'보다 J 가 높고 딸기 단위 부트스트랩 2,000번 95% 구간이 0 위일 때만 "D 개선이 숙도 판정에 쓸모 있다"고 쓴다.
  12주차 데이터와 딸기 수가 달라 J 절대값은 12주차 표와 비교하지 않는다 — 같은 프레임 안에서만 비교.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import eval.sim_occlusion as SO  # noqa: E402
import modules.b_ripeness as B  # noqa: E402
import modules.d_visibility as D  # noqa: E402

OUT = ROOT / "results" / "week13" / "d_amodal" / "value.json"


def frames_for(base, seed):
    rng = np.random.default_rng(seed)
    F = []
    for it in base:
        fr = []
        while len(fr) < SO.N_FRAMES:
            scale = rng.uniform(0.6, 1.4)
            if rng.random() < 0.2:
                vm, tv = it["mask"], 1.0
            else:
                vm, tv = SO.occlude(it["mask"], rng)
                if vm.sum() < B.MIN_AREA or tv < 0.25:
                    continue
            r = B.judge(it["img"], vm)
            fr.append(dict(area=vm.sum() * scale ** 2, true_vis=tv, ratio=r.ripe_ratio, stage=r.stage, vm=vm))
        F.append(fr)
    return F


def decide(fr, how):
    ok = [f for f in fr if f["stage"] != "unknown"]
    if not ok:
        return False, False
    if how.startswith("max_"):
        key = how[4:]
        f = max(fr, key=lambda f: f[key])
        return True, f["stage"] == "ripe"
    if how == "median_all":
        pick = ok
    elif how.startswith("median_tv"):
        v = float(how.split("_")[-1])
        pick = [f for f in ok if f["true_vis"] >= v]
    elif how == "median_top_half":
        s = sorted(ok, key=lambda f: -f["true_vis"])
        pick = s[:max(1, len(s) // 2)]
    if not pick:
        return False, False
    return True, float(np.median([f["ratio"] for f in pick])) >= B.RIPE_MIN


def est_one(vm):
    from modules import d_amodal as A
    import eval.w13_amodal as AM
    par = AM.to_np(json.loads((AM.OUT / "params.json").read_text(encoding="utf-8")))
    rr = D.raw_ratio(vm, "hull", None)
    h = float(np.clip(rr / D.SHAPE_C, 0, 1)) if rr == rr else 0.0
    pad = np.pad(vm, 140)
    r = A.complete(pad, template=True, p=par)[0]
    return h, float(pad.sum() / max(r.sum(), 1))


def jboot(base, F, a, b, n=2000):
    rng = np.random.default_rng(0)
    ia = [(SO.is_ripe_base(it), *decide(fr, a)) for it, fr in zip(base, F)]
    ib = [(SO.is_ripe_base(it), *decide(fr, b)) for it, fr in zip(base, F)]
    d = []
    for _ in range(n):
        q = rng.integers(len(base), size=len(base))
        d.append(SO.jscore([ia[i] for i in q])["J"] - SO.jscore([ib[i] for i in q])["J"])
    return dict(diff=SO.jscore(ia)["J"] - SO.jscore(ib)["J"], ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])


def main():
    from concurrent.futures import ProcessPoolExecutor
    sys.stdout.reconfigure(encoding="utf-8")
    R = {}
    for split, seed in (("train", 10), ("val", 11)):
        base = SO.base_set(SO.load_instances(split))
        F = frames_for(base, seed)
        flat = [f for fr in F for f in fr]
        with ProcessPoolExecutor(4) as ex:
            ests = list(ex.map(est_one, [f["vm"] for f in flat], chunksize=16))
        c = float(np.median([e[1] for f, e in zip(flat, ests) if f["true_vis"] == 1.0]))
        for f, (h, s13) in zip(flat, ests):
            f["est_hull12"], f["est_shape13"] = h, float(np.clip(s13 / c, 0, 1))
            f.pop("vm")
        R[split] = dict(shape13_c=c, strategies={})
        for how in ("median_all", "max_true_vis", "median_tv_0.5", "median_tv_0.7", "median_top_half", "max_est_hull12", "max_est_shape13"):
            items = [(SO.is_ripe_base(it), *decide(fr, how)) for it, fr in zip(base, F)]
            R[split]["strategies"][how] = SO.jscore(items)
            print(split, how, {k: round(v, 4) if isinstance(v, float) else v for k, v in R[split]["strategies"][how].items()}, flush=True)
        R[split]["vs_median_all"] = {h: jboot(base, F, h, "median_all") for h in ("max_true_vis", "max_est_hull12", "max_est_shape13")}
        tv = np.array([f["true_vis"] for f in flat])
        occ = tv < 1.0
        R[split]["vis_mae"] = {k: float(np.abs(np.array([f[k] for f in flat])[occ] - tv[occ]).mean()) for k in ("est_hull12", "est_shape13")}
        print(split, "vs median_all", R[split]["vs_median_all"], "vis_mae", R[split]["vis_mae"], flush=True)
    OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1, default=lambda o: o.item()), encoding="utf-8")


if __name__ == "__main__":
    main()
