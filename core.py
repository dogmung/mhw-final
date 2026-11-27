"""해양열파 시작 예측 웹앱 — 공통 계산 (자료 읽기 · 피처 · 예측 · 단계 판정)

모델과 규칙은 최종 보고서(김윤섭, 2026-11-17)와 브랜치 b-week5-7 의 검증 결과를 그대로 따른다.
  - 모델: models/final_<site>.joblib = B2 로지스틱(수온 파생 7개) + 지점별 보정(울산 Platt, 울릉도 isotonic)
          모델 1995~2024 학습 + 보정기 2015~2025 전진 예측 — 경보 문턱을 정한 검증 조합과 같다.
  - 피처: A 전처리(build_features.py)·B 계약(b_adapt_A.py)과 같은 규칙. 모든 창은 과거만 본다.
  - 단계: h=7 보정 확률. 주의 ≥0.15, 경보 ≥0.30(울산)·≥0.25(울릉도). 2016~2026 전진 검증으로 정한 문턱.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import b_final  # noqa: F401  — 보정기(Platt) 피클 해제에 필요

ROOT = Path(__file__).resolve().parent
ASSETS, MODELS = ROOT / "assets", ROOT / "models"

HORIZONS = (3, 5, 7)
MIN_DURATION = 5
NEAR_THRESH = 0.2          # 잠정값이 확정되면 초과 여부가 뒤집힐 수 있는 폭 (보고서 9장)
SST_PLAUSIBLE = (-2.0, 35.0)  # 이 밖이면 자료 오류로 본다

SITES = {
    "ulleungdo": {"name": "울릉도", "oisst": (37.375, 131.125), "asos": "115", "buoy": "21229",
                  "desc": "외해 · 해류와 소용돌이가 수온 변동을 주도"},
    "ulsan": {"name": "울산", "oisst": (35.375, 129.875), "asos": "152", "buoy": "22189",
              "desc": "연안 · 여름 남풍 용승 (격자는 연안에서 약 50km 밖)"},
}
FEATURE_NAMES = {"sst_anom": "수온 편차", "gap_to_thresh": "임계값까지 남은 온도", "d_anom_3": "편차 3일 변화",
                 "d_anom_7": "편차 7일 변화", "sst_ma7": "7일 평균 수온", "doy_sin": "계절(sin)", "doy_cos": "계절(cos)"}

STAGE_COLOR = {"평소": "#2E7D32", "주의": "#E69F00", "경보": "#C0392B", "열파 진행 중": "#7B1FA2",
               "임계값 초과": "#8E44AD", "판정 불가": "#777777"}


# ---------------------------------------------------------------- 자료
def meta() -> dict:
    return json.loads((ASSETS / "meta.json").read_text(encoding="utf-8"))


def load_clim(site):
    return pd.read_csv(ASSETS / f"clim_{site}.csv")


def load_history(site) -> pd.Series:
    d = pd.read_csv(ASSETS / f"sst_{site}.csv", parse_dates=["date"])
    return d.set_index("date")["sst"]


def load_events(site) -> pd.DataFrame:
    return pd.read_csv(ASSETS / f"events_{site}.csv", parse_dates=["start_date", "end_date"])


def load_replay(site) -> pd.DataFrame:
    return pd.read_csv(ASSETS / f"replay_{site}.csv", parse_dates=["date"]).set_index("date")


def load_model(site) -> dict:
    return joblib.load(MODELS / f"final_{site}.joblib")


def prob_cap(model: dict) -> float | None:
    """isotonic 보정의 상단 (울릉도 약 0.34). Platt 은 상한이 없다."""
    cal = model["calibrator"][7]
    return float(np.max(cal.y_thresholds_)) if hasattr(cal, "y_thresholds_") else None


# ---------------------------------------------------------------- 피처 · 예측
def doy366(idx: pd.DatetimeIndex) -> np.ndarray:
    d = idx.dayofyear.values.copy()
    d[(~idx.is_leap_year) & (idx.month > 2)] += 1
    return d


def run_length(flag: pd.Series) -> pd.Series:
    return flag.astype(int).groupby((~flag).cumsum()).cumsum()


def make_features(sst: pd.Series, clim_tab: pd.DataFrame) -> pd.DataFrame:
    """일별 수온 → 모델 입력 7개 + 화면용 값. 모든 창은 과거만 본다."""
    idx = pd.date_range(sst.index.min(), sst.index.max(), freq="D")
    sst = sst.reindex(idx).astype(float)
    sst = sst.where((sst > SST_PLAUSIBLE[0]) & (sst < SST_PLAUSIBLE[1]))   # 물리적으로 불가능한 값은 결측 처리
    d = doy366(idx)
    clim = pd.Series(clim_tab["clim"].values[d - 1], index=idx)
    thresh = pd.Series(clim_tab["thresh"].values[d - 1], index=idx)
    anom = sst - clim
    f = pd.DataFrame(index=idx)
    f["sst"], f["clim"], f["thresh"] = sst, clim, thresh
    f["sst_anom"] = anom
    f["gap_to_thresh"] = thresh - sst
    f["d_anom_3"] = anom - anom.shift(3)
    f["d_anom_7"] = anom - anom.shift(7)
    f["sst_ma7"] = sst.rolling(7, min_periods=4).mean()
    f["doy_sin"] = np.sin(2 * np.pi * d / 366)
    f["doy_cos"] = np.cos(2 * np.pi * d / 366)
    f["exceed_run"] = run_length(sst > thresh)
    f.index.name = "date"
    return f


def predict(feats: pd.DataFrame, model: dict) -> pd.DataFrame:
    """날짜별 h일 안 열파 시작 확률 (b_final.predict_today 와 같은 계산). 피처가 빠진 날은 빈칸."""
    cols = model["cols"]
    ok = feats[cols].notna().all(axis=1).values
    out = pd.DataFrame(index=feats.index)
    for h in HORIZONS:
        p = np.full(len(feats), np.nan)
        if ok.any():
            raw = np.asarray(model["model"][h].predict_proba(feats.loc[ok, cols]))[:, 1]
            p[ok] = model["calibrator"][h].predict(raw)
        out[f"p{h}"] = p
    return out


def out_of_range(row: pd.Series, train_range: dict) -> list[str]:
    """학습 때 본 범위 밖인 입력 (로지스틱이 외삽한다)."""
    bad = []
    for c, (lo, hi) in train_range.items():
        if c in ("doy_sin", "doy_cos") or c not in row or pd.isna(row[c]):
            continue
        if row[c] < lo or row[c] > hi:
            bad.append(f"{FEATURE_NAMES.get(c, '수온')} {row[c]:+.2f} (학습 범위 {lo:+.2f}~{hi:+.2f})")
    return bad


def status(row: pd.Series, pred: pd.Series, site_meta: dict, stage: dict) -> dict:
    """화면 맨 위 판정. stage = {"watch": 0.15, "warn": 0.30}."""
    run = int(row["exceed_run"]) if pd.notna(row["exceed_run"]) else 0
    p7 = pred.get("p7", np.nan)
    br7 = site_meta["base_rate"]["7"]
    alert = site_meta["alert"]
    notes = []
    if pd.isna(row["sst"]):
        return dict(stage="판정 불가", text="오늘 수온이 없거나 물리적으로 불가능한 값이라 판정하지 않습니다", notes=notes)
    if abs(row["gap_to_thresh"]) <= NEAR_THRESH:
        notes.append("수온이 임계값 ±0.2℃ 안입니다. 위성 잠정값이 확정되면 초과 여부가 바뀔 수 있습니다")
    rng = {k: v for k, v in site_meta["train_range"].items() if not (run > 0 and k == "gap_to_thresh")}
    oor = out_of_range(row, rng)
    if oor:
        notes.append("학습 범위 밖 입력: " + " · ".join(oor) + " — 확률을 믿기 어렵습니다")
    if run >= MIN_DURATION:
        return dict(stage="열파 진행 중",
                    text=f"임계값 초과 {run}일째 · 평년보다 {row['sst_anom']:+.2f}℃ — 새 열파의 '시작'을 예측하는 날이 아닙니다",
                    notes=notes)
    if pd.isna(p7):
        return dict(stage="판정 불가", text="최근 수온이 부족해 7개 피처를 만들 수 없습니다", notes=notes)
    if run > 0:
        notes.insert(0, "경보 문턱은 '임계값 아래인 날'로만 검증했습니다. 지금 확률은 참고로만 보세요")
        return dict(stage="임계값 초과",
                    text=f"오늘 임계값을 넘었습니다({run}일째). 5일 연속 넘으면 열파로 확정됩니다 · 7일 확률 {p7:.0%}",
                    notes=notes)
    if p7 >= stage["warn"]:
        a = alert["warn"]
        return dict(stage="경보", text=f"7일 안 시작 확률 {p7:.0%} — 이 단계는 과거에 {a['one_in']:.1f}번 중 1번 실제 열파로 이어졌습니다",
                    notes=notes)
    if p7 >= stage["watch"]:
        a = alert["watch"]
        return dict(stage="주의", text=f"7일 안 시작 확률 {p7:.0%} — 이 단계는 과거에 {a['one_in']:.1f}번 중 1번 실제 열파로 이어졌습니다",
                    notes=notes)
    return dict(stage="평소", text=f"7일 안 시작 확률 {p7:.0%} (평소 {br7:.0%}의 {p7 / br7:.1f}배)", notes=notes)


def stage_of(p7: float, run: int, stage: dict) -> str:
    if run >= MIN_DURATION:
        return "열파 진행 중"
    if pd.isna(p7):
        return "판정 불가" if run == 0 else "임계값 초과"
    if run > 0:
        return "임계값 초과"
    return "경보" if p7 >= stage["warn"] else ("주의" if p7 >= stage["watch"] else "평소")


def segments(s: pd.Series) -> pd.Series:
    """빈칸에서 선을 끊기 위한 구간 번호."""
    return s.isna().cumsum()
