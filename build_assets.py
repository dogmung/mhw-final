"""팀 저장소의 전처리 결과 → 앱이 읽는 작은 자료(assets/) 만들기.

사용: python build_assets.py <팀 저장소>/해양열파
  읽는 파일: data/processed/daily_*.csv, features_*.csv, mhw_clim_*.csv, mhw_events_*.csv
  만드는 파일: assets/clim_<site>.csv, events_<site>.csv, sst_<site>.csv, base_rates.json
모델은 <팀 저장소>/해양열파/mhw_01/models/final_<site>.joblib 를 models/ 로 복사한다.
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

SITES = ("ulleungdo", "ulsan")
HORIZONS = (3, 5, 7)


def main(src: Path):
    proc = src / "data" / "processed"
    out = Path(__file__).resolve().parent / "assets"
    models = Path(__file__).resolve().parent / "models"
    out.mkdir(exist_ok=True)
    models.mkdir(exist_ok=True)
    rates = {}
    for s in SITES:
        pd.read_csv(proc / f"mhw_clim_{s}.csv", encoding="utf-8-sig").to_csv(out / f"clim_{s}.csv", index=False)
        pd.read_csv(proc / f"mhw_events_{s}.csv", encoding="utf-8-sig").to_csv(out / f"events_{s}.csv", index=False)
        d = pd.read_csv(proc / f"daily_{s}.csv", encoding="utf-8-sig", usecols=["date", "sst"])
        d.to_csv(out / f"sst_{s}.csv", index=False)
        lab = pd.read_csv(proc / f"features_{s}.csv", encoding="utf-8-sig",
                          usecols=["date", "label_h3", "label_h5", "label_h7"], parse_dates=["date"])
        lab = lab[lab["date"] >= "1995-01-01"]
        rates[s] = {str(h): round(float(lab[f"label_h{h}"].dropna().mean()), 6) for h in HORIZONS}
        shutil.copy2(src / "mhw_01" / "models" / f"final_{s}.joblib", models / f"final_{s}.joblib")
        print(s, len(d), "days", d["date"].iloc[0], "~", d["date"].iloc[-1], rates[s])
    (out / "base_rates.json").write_text(json.dumps(rates, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
