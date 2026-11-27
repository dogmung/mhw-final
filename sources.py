"""실시간 입력 — NOAA OISST v2.1 잠정값 (ERDDAP, 인증 없음).

보고서 8장: 학습 자료와 변수명·단위·격자가 같다. 지연 2일(한국 시각 아침에 그저께 값),
확정값과의 차이 RMSE 0.16~0.19℃.
"""
from __future__ import annotations

import datetime as dt
import io

import pandas as pd
import requests

URL = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21NrtAgg.csv"
KST = dt.timezone(dt.timedelta(hours=9))


class SourceError(Exception):
    pass


def now_kst() -> dt.datetime:
    return dt.datetime.now(KST).replace(tzinfo=None)


def fetch_oisst(lat: float, lon: float, days: int = 100) -> pd.Series:
    start = (dt.date.today() - dt.timedelta(days=days)).isoformat()
    q = f"sst[({start}):1:(last)][(0.0)][({lat})][({lon})]"
    last_err = None
    for _ in range(2):                                   # 한 번 실패하면 한 번 더
        try:
            r = requests.get(URL + "?" + q, timeout=60)
            if r.status_code >= 400:
                raise SourceError(f"HTTP {r.status_code}")
            df = pd.read_csv(io.StringIO(r.text), skiprows=[1])
            if df.empty or "sst" not in df:
                raise SourceError("응답에 수온이 없습니다")
            return pd.Series(df["sst"].astype(float).values, index=pd.to_datetime(df["time"].str[:10]), name="sst")
        except (requests.RequestException, SourceError, ValueError) as e:
            last_err = e
    raise SourceError(f"위성 수온을 받지 못했습니다 ({str(last_err)[:120]})")
