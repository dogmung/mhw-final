"""검증된 최종 모델(B, 브랜치 b-week5-7)로 앱 자료(assets/)와 모델(models/)을 만든다.

사용: python build_assets.py <팀 저장소>/해양열파/mhw_01
  필요: mhw_01/data/processed/ (B 형식: features·labels·events·daily — run_all.sh 의 b_adapt_A·b_detect·b_labels 결과)
        mhw_01/data/A_processed/mhw_clim_*.csv (A 평년·임계값 — 모델 피처를 만든 기준)
        mhw_01/models/final_*.joblib, mhw_01/src/ (B 코드)

만드는 것
  models/final_<site>.joblib     B 최종 모델 그대로 복사 (모델 1995~2024 + 보정기 2015~2025, 울산 Platt·울릉도 isotonic)
  assets/clim_<site>.csv         평년·임계값 (A, 모델 피처와 같은 기준)
  assets/sst_<site>.csv          일별 OISST 수온 1991~2026-09
  assets/events_<site>.csv       열파 목록 (B 탐지)
  assets/replay_<site>.csv       날짜별 전진 검증 확률 — y 년 = 1995~y−2 모델 + 2015~y−1 보정기 (b_week57 과 같은 규칙)
  assets/meta.json               문턱·평소 확률·학습 범위·검증 숫자, 그리고 이 스크립트가 다시 계산해 맞춰 본 결과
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
SITES = ("ulleungdo", "ulsan")
H = (3, 5, 7)
FIRST = 2015
# 경보 단계 문턱 (h=7, 보정 확률) — b_week57.py STAGE, 최종 보고서 7장
STAGE = {"ulsan": {"watch": 0.15, "warn": 0.30}, "ulleungdo": {"watch": 0.15, "warn": 0.25}}
# 최종 보고서 7장 표 — 다시 계산한 값과 맞춰 본다
REPORTED = {
    ("ulsan", "watch"): dict(detected="37/53", one_in=3.27, alarm_days_yr=47.57, lead=5.19),
    ("ulsan", "warn"): dict(detected="19/53", one_in=2.00, alarm_days_yr=12.68, lead=4.79),
    ("ulleungdo", "watch"): dict(detected="37/44", one_in=3.19, alarm_days_yr=41.27, lead=4.38),
    ("ulleungdo", "warn"): dict(detected="28/44", one_in=2.66, alarm_days_yr=22.86, lead=3.93),
}


def main(mhw01: Path):
    os.environ["MHW_USE_FAKE"] = "0"
    sys.path.insert(0, str(mhw01 / "src"))
    import b_final  # noqa: F401  (Platt 피클 해제)
    from b_baselines import SST_ONLY, b2_logistic
    from b_eval import _proba, event_metrics, load_dataset, load_events, usable_mask
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    (APP / "assets").mkdir(exist_ok=True)
    (APP / "models").mkdir(exist_ok=True)
    meta = {"sites": {}, "stage": STAGE, "built_from": str(mhw01)}

    for site in SITES:
        shutil.copy2(mhw01 / "models" / f"final_{site}.joblib", APP / "models" / f"final_{site}.joblib")
        fm = joblib.load(mhw01 / "models" / f"final_{site}.joblib")
        method = fm["cal_method"]

        clim = pd.read_csv(mhw01 / "data/A_processed" / f"mhw_clim_{site}.csv", encoding="utf-8-sig")
        clim[["doy", "clim", "thresh"]].to_csv(APP / "assets" / f"clim_{site}.csv", index=False)
        daily = pd.read_csv(mhw01 / "data/processed" / f"daily_{site}.csv", parse_dates=["date"])
        daily[["date", "sst"]].to_csv(APP / "assets" / f"sst_{site}.csv", index=False, date_format="%Y-%m-%d")
        events = load_events(site)
        events.to_csv(APP / "assets" / f"events_{site}.csv", index=False, date_format="%Y-%m-%d")

        df = load_dataset(site)
        years = df["date"].dt.year.values
        use = usable_mask(df, SST_ONLY)

        # 전진 검증 확률 (b_week57.forward + expanding_calibration, 지점별 방식)
        rep = pd.DataFrame({"date": df["date"], "eligible": df["eligible"].astype(bool), "y_h7": df["y_h7"]})
        for h in H:
            y = df[f"y_h{h}"].values
            P = np.full(len(df), np.nan)
            for ty in range(FIRST, int(years.max()) + 1):
                tr = use & (years <= ty - 2) & (years >= 1995)
                te = use & (years == ty)
                if te.sum() == 0 or y[tr].sum() == 0:
                    continue
                P[te] = _proba(b2_logistic().fit(df.loc[tr, SST_ONLY], y[tr].astype(int)), df.loc[te, SST_ONLY])
            out = np.full(len(df), np.nan)
            for ty in range(FIRST + 1, int(years.max()) + 1):
                fit = ~np.isnan(P) & (years >= FIRST) & (years < ty)
                te = ~np.isnan(P) & (years == ty)
                if te.sum() == 0 or y[fit].sum() < 5:
                    continue
                if method == "platt":
                    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
                    pl = LogisticRegression(C=1e6, max_iter=1000).fit(lg(P[fit]).reshape(-1, 1), y[fit].astype(int))
                    out[te] = pl.predict_proba(lg(P[te]).reshape(-1, 1))[:, 1]
                else:
                    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(P[fit], y[fit])
                    out[te] = iso.predict(P[te])
            rep[f"p{h}"] = out
        rep.round(5).to_csv(APP / "assets" / f"replay_{site}.csv", index=False, date_format="%Y-%m-%d")

        # 검증 ① 경보 문턱 표를 다시 계산해 보고서 숫자와 맞춰 본다
        p7 = rep["p7"].values
        m = ~np.isnan(p7) & (years >= FIRST + 1)
        alert = {}
        for lvl, t in STAGE[site].items():
            em = event_metrics(p7[m], df.loc[m, "date"], events, 7, t)
            prec = 1 - em["false_alarm_rate"]
            got = dict(threshold=t, detected=f"{em['detected']}/{em['n_events']}", detect=round(em["detect_rate"], 3),
                       one_in=round(1 / prec, 2), alarm_days_yr=round(em["alarm_days_per_year"], 2),
                       lead=round(em["mean_lead_days"], 2))
            rp = REPORTED[(site, lvl)]
            got["matches_report"] = bool(got["detected"] == rp["detected"] and abs(got["one_in"] - rp["one_in"]) < 0.01
                                         and abs(got["alarm_days_yr"] - rp["alarm_days_yr"]) < 0.01 and abs(got["lead"] - rp["lead"]) < 0.01)
            alert[lvl] = got

        # 검증 ② 배포 모델 = 2026 년 전진 검증 조합인가 (같은 날 확률 비교)
        m26 = use & (years == int(years.max()))
        X26 = df.loc[m26, SST_ONLY]
        dep_diff = 0.0
        for h in H:
            pd_ = fm["calibrator"][h].predict(_proba(fm["model"][h], X26))
            dep_diff = max(dep_diff, float(np.nanmax(np.abs(pd_ - rep.loc[m26, f"p{h}"].values))))

        # 학습 범위 (배포 모델이 본 행: eligible·결측 없음·1995~2024)
        tr = use & (years >= 1995) & (years <= int(fm["trained_through"][:4]))
        rng = {c: [round(float(df.loc[tr, c].min()), 3), round(float(df.loc[tr, c].max()), 3)] for c in SST_ONLY}
        sst_tr = daily.set_index("date").loc[df.loc[tr, "date"], "sst"]
        rng["sst"] = [round(float(sst_tr.min()), 2), round(float(sst_tr.max()), 2)]

        # 검증 ③ 앱의 피처 계산(core.make_features) = 학습 피처인가
        sys.path.insert(1, str(APP))
        import core
        f_app = core.make_features(daily.set_index("date")["sst"], clim[["doy", "clim", "thresh"]])
        f_tr = df.set_index("date")[SST_ONLY]
        common = f_tr.index.intersection(f_app.index)
        feat_diff = float(np.nanmax(np.abs(f_app.loc[common, SST_ONLY].values - f_tr.loc[common].values)))

        lab = df[(years >= 1995) & df["eligible"].astype(bool)]
        meta["sites"][site] = dict(
            cal_method=method, trained_through=fm["trained_through"], calibrated_on=fm["calibrated_on"],
            data_through=fm["data_through"], deploy_year=fm["deploy_year"],
            base_rate={str(h): round(float(lab[f"y_h{h}"].mean()), 4) for h in H},
            alert=alert, deploy_vs_forward_max_diff=dep_diff, train_range=rng,
            feature_max_diff=feat_diff, feature_days=int(len(common)),
            p7_max_seen=round(float(np.nanmax(p7)), 3),
        )
        print(site, method, "| 경보 표 일치:", {k: v["matches_report"] for k, v in alert.items()},
              "| 배포=전진 최대차", f"{dep_diff:.1e}", "| 피처 최대차", f"{feat_diff:.1e}", "| p7 최대", meta["sites"][site]["p7_max_seen"])

    (APP / "assets" / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]).resolve())
