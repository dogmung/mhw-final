"""해양열파 웹앱 — 공통 계산 (자료 읽기 · 피처 · 예측 · 단계 판정)

피처는 팀 저장소(2026-2-oceanwind-team5)의 학습 규칙과 같게 만든다.
  - 날짜 번호·평년·임계값: 해양열파/scripts/build_features.py (doy366, mhw_clim_*.csv)
  - 모델 입력 7개 이름: 해양열파/mhw_01/src/b_adapt_A.py (계약 규격)
  - 모델: models/final_<site>.joblib (B2 로지스틱 + h별 isotonic 보정, b_final.py)
자료는 assets/ (build_assets.py 로 팀 저장소 전처리 결과에서 만든다).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
MODELS = ROOT / "models"

HORIZONS = (3, 5, 7)
MIN_DURATION = 5

SITES = {
    "ulleungdo": {"name": "울릉도", "oisst": (37.375, 131.125), "asos": "115", "buoy": "21229"},
    "ulsan": {"name": "울산", "oisst": (35.375, 129.875), "asos": "152", "buoy": "22189"},
}

# 단계 기준 — 임시값. 진행사항2.md 10절: 검증 구간에서 다시 정한다.
STAGE_RATIO = {"경보": 4.0, "주의": 2.0}


# ---------------------------------------------------------------- 자료
def doy366(idx: pd.DatetimeIndex) -> np.ndarray:
    """윤년 달력 날짜 번호(1~366). build_features.doy366 과 같다."""
    d = idx.dayofyear.values.copy()
    d[(~idx.is_leap_year) & (idx.month > 2)] += 1
    return d


def load_clim(site: str) -> pd.DataFrame:
    return pd.read_csv(ASSETS / f"clim_{site}.csv")


def load_history(site: str) -> pd.DataFrame:
    """전처리된 일별 OISST 수온 (date 색인)."""
    d = pd.read_csv(ASSETS / f"sst_{site}.csv", parse_dates=["date"])
    return d.set_index("date")["sst"]


def load_events(site: str) -> pd.DataFrame:
    e = pd.read_csv(ASSETS / f"events_{site}.csv", parse_dates=["start", "end", "peak_date"])
    return e


def base_rates(site: str) -> dict:
    """'평소' 확률 = 1995년 이후 열파가 아닌 날의 h일 내 시작 비율 (build_assets.py 가 계산)."""
    r = json.loads((ASSETS / "base_rates.json").read_text(encoding="utf-8"))[site]
    return {h: float(r[str(h)]) for h in HORIZONS}


def load_model(site: str) -> dict:
    return joblib.load(MODELS / f"final_{site}.joblib")


# ---------------------------------------------------------------- 피처 · 예측
def run_length(flag: pd.Series) -> pd.Series:
    grp = (~flag).cumsum()
    return flag.astype(int).groupby(grp).cumsum()


def make_features(sst: pd.Series, clim_tab: pd.DataFrame) -> pd.DataFrame:
    """일별 수온 → 모델 입력 7개 + 화면용 값. 모든 창은 과거만 본다."""
    idx = pd.date_range(sst.index.min(), sst.index.max(), freq="D")
    sst = sst.reindex(idx)
    d = doy366(idx)
    clim = pd.Series(clim_tab["clim"].values[d - 1], index=idx)
    thresh = pd.Series(clim_tab["thresh"].values[d - 1], index=idx)
    anom = sst - clim
    f = pd.DataFrame(index=idx)
    f["sst"], f["clim"], f["thresh"] = sst, clim, thresh
    f["sst_anom"] = anom
    f["gap_to_thresh"] = thresh - sst                 # 양수 = 임계값까지 남은 온도
    f["d_anom_3"] = anom - anom.shift(3)
    f["d_anom_7"] = anom - anom.shift(7)
    f["sst_ma7"] = sst.rolling(7, min_periods=4).mean()
    f["doy_sin"] = np.sin(2 * np.pi * d / 366)
    f["doy_cos"] = np.cos(2 * np.pi * d / 366)
    f["exceed_run"] = run_length(sst > thresh)
    f.index.name = "date"
    return f


def predict(feats: pd.DataFrame, model: dict) -> pd.DataFrame:
    """날짜별 h일 내 열파 시작 확률(보정값). 피처가 빠진 날은 빈칸."""
    cols = model["cols"]
    ok = feats[cols].notna().all(axis=1)
    out = pd.DataFrame(index=feats.index)
    X = feats.loc[ok, cols]
    for h in HORIZONS:
        p = np.full(len(feats), np.nan)
        if len(X):
            raw = model["model"][h].predict_proba(X)[:, 1]
            p[ok.values] = model["calibrator"][h].predict(raw)
        out[f"p{h}"] = p
    # 열파가 이미 확정돼 이어지는 날은 '새 열파 시작' 확률이 뜻이 없다 → 비운다.
    # 임계값을 넘은 지 1~4일째인 날은 b_final.predict_today 처럼 확률은 내고 화면에서 문구를 붙인다.
    in_event = feats["exceed_run"] >= MIN_DURATION
    out.loc[in_event, [f"p{h}" for h in HORIZONS]] = np.nan
    out["eligible"] = feats["gap_to_thresh"] > 0
    return out


def stage(row_feats: pd.Series, row_pred: pd.Series, base: dict) -> tuple[str, str]:
    """화면 맨 위 한 줄: (단계, 설명)."""
    run = int(row_feats["exceed_run"])
    if run >= MIN_DURATION:
        return "열파 진행 중", f"임계값 초과 {run}일째 — 5일 이상 이어져 열파로 봅니다"
    p7 = row_pred["p7"]
    if pd.isna(p7):
        return "판정 불가", "수온 자료가 부족해 예측하지 못했습니다"
    ratio = p7 / base[7] if base[7] else np.nan
    if run > 0:
        note = f"오늘 임계값을 넘었습니다({run}일째). 5일 연속 넘으면 열파로 확정됩니다"
    else:
        note = f"7일 안 시작 확률 {p7:.0%} (평소 {base[7]:.0%}의 {ratio:.1f}배)"
    for name, k in STAGE_RATIO.items():
        if ratio >= k:
            return name, note
    return "평소", note


def stage_series(feats: pd.DataFrame, pred: pd.DataFrame, base: dict) -> pd.Series:
    return pd.Series([stage(feats.loc[t], pred.loc[t], base)[0] for t in feats.index], index=feats.index)
