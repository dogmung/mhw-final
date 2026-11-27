"""계산 — 위성 수온 → 피처 7개 → 3·5·7일 열파 시작 확률 → 단계·경고.

근거: 최종 보고서(2026-11-17)
  1장 열파 정의 · 4장 B2의 7개 변수 · 6장 최종 모델(지점별 보정) · 7장 경보 문턱 · 9장 믿으면 안 되는 조건 · 11장 앱 연결
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import b_final  # noqa: F401  (Platt 피클 해제)

ROOT = Path(__file__).resolve().parent
SITES = {
    "ulsan": {"name": "울산", "grid": (35.375, 129.875), "note": "연안 · 격자는 연안에서 약 50km 밖 (여름 용승·냉수대는 보이지 않음)"},
    "ulleungdo": {"name": "울릉도", "grid": (37.375, 131.125), "note": "외해 · 해류·소용돌이가 주도"},
}
COLS = ["sst_anom", "gap_to_thresh", "d_anom_3", "d_anom_7", "sst_ma7", "doy_sin", "doy_cos"]

# 7장 경보 단계 (h=7, 보정 확률, 2016~2026 전진 검증)
STAGE = {
    "ulsan": {"주의": dict(t=0.15, detect="70% (37/53)", one_in=3.3, days=48, lead=5.2),
              "경보": dict(t=0.30, detect="36% (19/53)", one_in=2.0, days=13, lead=4.8)},
    "ulleungdo": {"주의": dict(t=0.15, detect="84% (37/44)", one_in=3.2, days=41, lead=4.4),
                  "경보": dict(t=0.25, detect="64% (28/44)", one_in=2.7, days=23, lead=3.9)},
}
COLOR = {"평소": "#2E7D32", "주의": "#E69F00", "경보": "#C0392B", "열파 진행 중": "#7B1FA2", "임계값 초과": "#8E44AD", "판정 불가": "#777"}
SST_OK = (-2.0, 35.0)


def meta():
    return json.loads((ROOT / "assets/meta.json").read_text(encoding="utf-8"))


def load_model(site):
    return joblib.load(ROOT / "models" / f"final_{site}.joblib")


def load_clim(site):
    return pd.read_csv(ROOT / "assets" / f"clim_{site}.csv")


def load_cases():
    return pd.read_csv(ROOT / "assets/cases.csv", parse_dates=["date"])


def features(sst: pd.Series, clim: pd.DataFrame) -> pd.DataFrame:
    """일별 수온 → 7개 변수. 모든 창은 과거만 본다 (보고서 2·3장)."""
    idx = pd.date_range(sst.index.min(), sst.index.max(), freq="D")
    s = sst.reindex(idx).astype(float)
    s = s.where((s > SST_OK[0]) & (s < SST_OK[1]))          # 물리적으로 불가능한 값은 결측
    doy = idx.dayofyear.values.copy()
    doy[(~idx.is_leap_year) & (idx.month > 2)] += 1          # 윤년 달력 (2/29 = 60)
    f = pd.DataFrame(index=idx)
    f["sst"] = s
    f["clim"] = clim["clim"].values[doy - 1]
    f["thresh"] = clim["thresh"].values[doy - 1]
    f["sst_anom"] = f["sst"] - f["clim"]
    f["gap_to_thresh"] = f["thresh"] - f["sst"]
    f["d_anom_3"] = f["sst_anom"] - f["sst_anom"].shift(3)
    f["d_anom_7"] = f["sst_anom"] - f["sst_anom"].shift(7)
    f["sst_ma7"] = f["sst"].rolling(7, min_periods=4).mean()
    f["doy_sin"] = np.sin(2 * np.pi * doy / 366)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 366)
    over = f["sst"] > f["thresh"]
    f["exceed_run"] = over.astype(int).groupby((~over).cumsum()).cumsum()
    return f


def predict(f: pd.DataFrame, model: dict) -> pd.DataFrame:
    """b_final.predict_today 와 같은 계산을 날짜마다."""
    ok = f[COLS].notna().all(axis=1).values
    out = pd.DataFrame(index=f.index)
    for h in (3, 5, 7):
        p = np.full(len(f), np.nan)
        if ok.any():
            raw = np.asarray(model["model"][h].predict_proba(f.loc[ok, COLS]))[:, 1]
            p[ok] = model["calibrator"][h].predict(raw)
        out[f"p{h}"] = p
    return out


def stage_of(p7: float, run: int, site: str) -> str:
    if run >= 5:
        return "열파 진행 중"
    if run > 0:
        return "임계값 초과"
    if pd.isna(p7):
        return "판정 불가"
    s = STAGE[site]
    return "경보" if p7 >= s["경보"]["t"] else ("주의" if p7 >= s["주의"]["t"] else "평소")


def judge(row: pd.Series, pr: pd.Series, site: str, m: dict) -> dict:
    """맨 위 판정 한 줄과 경고 (보고서 9장)."""
    notes = []
    if pd.isna(row["sst"]):
        return dict(stage="판정 불가", text="수온이 없거나 바닷물로 불가능한 값이라 판정하지 않습니다", notes=notes)
    run = int(row["exceed_run"])
    p7 = pr["p7"]
    if abs(row["gap_to_thresh"]) <= 0.2:
        notes.append("오늘 수온이 임계값 ±0.2℃ 안입니다. 위성 잠정값이 확정되면 초과 여부가 바뀔 수 있습니다")
    rng = m["train_range"]
    bad = [f"{c} {row[c]:+.2f} (학습 {lo:+.2f}–{hi:+.2f})" for c, (lo, hi) in rng.items()
           if not (run > 0 and c == "gap_to_thresh") and pd.notna(row[c]) and not lo <= row[c] <= hi]
    if bad:
        notes.append("학습 때 본 적 없는 값이라 로지스틱이 외삽합니다: " + ", ".join(bad))
    st = stage_of(p7, run, site)
    if st == "열파 진행 중":
        text = f"임계값 초과 {run}일째 · 평년보다 {row['sst_anom']:+.2f}℃ — 새 열파 '시작'을 예측하는 날이 아닙니다"
    elif st == "임계값 초과":
        text = f"오늘 임계값을 넘었습니다({run}일째). 5일 연속이면 열파로 확정됩니다"
        notes.insert(0, "경보 문턱은 임계값 아래인 날로만 검증했습니다. 이 날의 확률은 참고만 하세요")
    elif st == "판정 불가":
        text = "최근 수온이 부족해 7개 변수를 만들 수 없습니다"
    else:
        br = m["base_rate"]["7"]
        text = f"7일 안 시작 확률 {p7:.0%} (평소 {br:.0%}의 {p7 / br:.1f}배)"
        if st in ("주의", "경보"):
            text += f" — 이 단계는 과거에 {STAGE[site][st]['one_in']}번 중 1번 실제 열파로 이어졌습니다"
    return dict(stage=st, text=text, notes=notes)
