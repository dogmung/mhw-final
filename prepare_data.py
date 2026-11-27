"""앱 자료(assets/) 만들기 — 앱 밖에서 한 번만 돌린다. 앱은 추론만 한다.

사용: python prepare_data.py <팀 저장소(브랜치 b-week5-7)>/해양열파/mhw_01
  필요: mhw_01/models/final_*.joblib, mhw_01/src/ (B 코드),
        mhw_01/data/A_processed/ (팀 전처리 결과), mhw_01/data/processed/ (b_adapt_A → b_detect → b_labels 결과)

만드는 것
  models/final_<site>.joblib   B 최종 모델 그대로 (보고서 11장)
  assets/clim_<site>.csv       1991~2020 평년·90백분위 임계값 (모델 피처를 만든 기준)
  assets/cases.csv             재현 사례(보고서 11장: docs/showcase_events_real.csv)의 날짜별 수온·확률
                               확률은 전진 검증 값 — y년 = 1995~y−2 학습 + 2015~y−1 보정 (보고서 3·6장)
  assets/meta.json             '평소' 확률, 학습 범위, 모델 정보
"""
import json
import os
import shutil
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
APP = Path(__file__).resolve().parent
SITES = ("ulsan", "ulleungdo")
FIRST = 2015
BEFORE, AFTER = 45, 30


def run_length(flag):
    return flag.astype(int).groupby((~flag).cumsum()).cumsum()


def main(mhw01: Path):
    os.environ["MHW_USE_FAKE"] = "0"
    sys.path.insert(0, str(mhw01 / "src"))
    import b_final  # noqa: F401
    from b_baselines import SST_ONLY, b2_logistic
    from b_eval import _proba, load_dataset, usable_mask
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    (APP / "assets").mkdir(exist_ok=True)
    (APP / "models").mkdir(exist_ok=True)
    show = pd.read_csv(mhw01 / "docs/showcase_events_real.csv", parse_dates=["start_date", "end_date"])
    meta, cases = {}, []
    for site in SITES:
        shutil.copy2(mhw01 / "models" / f"final_{site}.joblib", APP / "models" / f"final_{site}.joblib")
        fm = joblib.load(mhw01 / "models" / f"final_{site}.joblib")
        clim = pd.read_csv(mhw01 / "data/A_processed" / f"mhw_clim_{site}.csv", encoding="utf-8-sig")[["doy", "clim", "thresh"]]
        clim.to_csv(APP / "assets" / f"clim_{site}.csv", index=False)

        df = load_dataset(site)
        years = df["date"].dt.year.values
        use = usable_mask(df, SST_ONLY)
        # 전진 검증 확률 (b_week57.forward + expanding_calibration, 지점별 보정 방식)
        P = {}
        for h in (3, 5, 7):
            y = df[f"y_h{h}"].values
            raw = np.full(len(df), np.nan)
            for ty in range(FIRST, int(years.max()) + 1):
                tr = use & (years <= ty - 2) & (years >= 1995)
                te = use & (years == ty)
                if te.sum() and y[tr].sum():
                    raw[te] = _proba(b2_logistic().fit(df.loc[tr, SST_ONLY], y[tr].astype(int)), df.loc[te, SST_ONLY])
            cal = np.full(len(df), np.nan)
            for ty in range(FIRST + 1, int(years.max()) + 1):
                fit = ~np.isnan(raw) & (years >= FIRST) & (years < ty)
                te = ~np.isnan(raw) & (years == ty)
                if not te.sum() or y[fit].sum() < 5:
                    continue
                if fm["cal_method"] == "platt":
                    z = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)  # noqa: E731
                    cal[te] = LogisticRegression(C=1e6, max_iter=1000).fit(z(raw[fit]), y[fit].astype(int)).predict_proba(z(raw[te]))[:, 1]
                else:
                    cal[te] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw[fit], y[fit]).predict(raw[te])
            P[h] = cal

        # 수온·평년·임계값 (화면용)
        daily = pd.read_csv(mhw01 / "data/processed" / f"daily_{site}.csv", parse_dates=["date"]).set_index("date")["sst"]
        d = df[["date"]].copy()
        d["sst"] = daily.reindex(df["date"]).values
        doy = d["date"].dt.dayofyear.values.copy()
        doy[(~d["date"].dt.is_leap_year.values) & (d["date"].dt.month.values > 2)] += 1
        d["clim"], d["thresh"] = clim["clim"].values[doy - 1], clim["thresh"].values[doy - 1]
        d["exceed_run"] = run_length(pd.Series(d["sst"].values > d["thresh"].values)).values
        for h in (3, 5, 7):
            d[f"p{h}"] = P[h]
        for e in show[show.site == site].itertuples():
            w = d[(d.date >= e.start_date - pd.Timedelta(days=BEFORE)) & (d.date <= e.start_date + pd.Timedelta(days=AFTER))].copy()
            w.insert(0, "case", f"{site}|{e.start_date:%Y-%m-%d}|{e.end_date:%Y-%m-%d}|{e.duration}|{e.i_max:.2f}")
            w.insert(0, "site", site)
            cases.append(w)

        tr = use & (years >= 1995) & (years <= int(fm["trained_through"][:4]))
        rng = {c: [round(float(df.loc[tr, c].min()), 3), round(float(df.loc[tr, c].max()), 3)] for c in SST_ONLY if not c.startswith("doy")}
        lab = df[(years >= 1995) & df["eligible"].astype(bool)]
        cap = fm["calibrator"][7]
        meta[site] = dict(cal_method=fm["cal_method"], trained_through=fm["trained_through"], calibrated_on=fm["calibrated_on"],
                          data_through=fm["data_through"], train_range=rng,
                          base_rate={str(h): round(float(lab[f"y_h{h}"].mean()), 4) for h in (3, 5, 7)},
                          p7_cap=round(float(np.max(cap.y_thresholds_)), 3) if hasattr(cap, "y_thresholds_") else None)
        print(site, fm["cal_method"], "학습", fm["trained_through"], "| 평소 7일", meta[site]["base_rate"]["7"], "| 상한", meta[site]["p7_cap"])

    out = pd.concat(cases)
    out.round(4).to_csv(APP / "assets" / "cases.csv", index=False, date_format="%Y-%m-%d")
    (APP / "assets" / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("cases", out["case"].nunique(), "rows", len(out))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]).resolve())
