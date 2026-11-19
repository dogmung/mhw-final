"""실시간 자료 받기 — OISST 준실시간(ERDDAP, 키 없음) · 기상청 API 허브(ASOS · 해양기상부이, 키 필요)

API 키는 함수 인자로만 받는다. 파일·로그에 남기지 않고, 오류 메시지에서는 가린다.
요청 형식과 응답 파싱은 scripts/collect_asos.py · collect_buoy.py 와 같다.
"""
from __future__ import annotations

import datetime as dt
import io

import numpy as np
import pandas as pd
import requests

KST = dt.timezone(dt.timedelta(hours=9))
ERDDAP_NRT = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21NrtAgg.csv"
ASOS_URL = "https://apihub.kma.go.kr/api/typ01/url/kma_sfctm3.php"
BUOY_URL = "https://apihub.kma.go.kr/api/typ01/url/sea_obs.php"

ASOS_COLS = [
    "TM", "STN", "WD", "WS", "GST_WD", "GST_WS", "GST_TM", "PA", "PS", "PT",
    "PR", "TEMP", "TD", "HM", "PV", "RN", "RN_DAY", "RN_JUN", "RN_INT",
    "SD_HR3", "SD_DAY", "SD_TOT", "WC", "WP", "WW", "CA_TOT", "CA_MID",
    "CH_MIN", "CT", "CT_TOP", "CT_MID", "CT_LOW", "VS", "SS", "SI", "ST_GD",
    "TS", "TE_005", "TE_01", "TE_02", "TE_03", "ST_SEA", "WH", "BF", "IR", "IX",
]
BUOY_COLS = ["TP", "TM", "STN", "STN_KO", "LON", "LAT", "WH", "WD", "WS", "WS_GST", "TW", "TA", "PA", "HM", "QC"]


class SourceError(Exception):
    """받기 실패 (키 오류 · 한도 초과 · 응답 형식 이상 · 네트워크)."""


def now_kst() -> dt.datetime:
    return dt.datetime.now(KST).replace(tzinfo=None)


def _get(url: str, params: dict, key: str | None = None, timeout: int = 60, tries: int = 2) -> requests.Response:
    """한 번 실패하면 한 번 더 시도한다 (기상청 서버가 가끔 시간 초과·504를 낸다)."""
    hide = (lambda s: s.replace(key, "***")) if key else (lambda s: s)
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, params=params, timeout=timeout)
        except requests.exceptions.RequestException as exc:
            if attempt == tries:
                raise SourceError(f"연결 실패: {hide(str(exc))[:200]}") from None
            continue
        if r.status_code >= 500 and attempt < tries:
            continue
        break
    if r.status_code in (401, 403):
        raise SourceError(f"HTTP {r.status_code}: 인증키가 올바르지 않거나, 이 API(ASOS·해상관측)에 활용신청이 되어 있지 않습니다")
    if r.status_code == 429:
        raise SourceError("HTTP 429: 오늘 호출 한도를 넘었습니다")
    if r.status_code >= 400:
        raise SourceError(f"HTTP {r.status_code}: {hide(r.content.decode('utf-8', 'replace'))[:200]}")
    return r


# ---------------------------------------------------------------- OISST
def fetch_oisst_nrt(lat: float, lon: float, days: int = 90) -> pd.Series:
    """ERDDAP OISST v2.1 준실시간: 최근 days일 일별 수온(°C). 보통 2~3일 늦게 나온다."""
    start = (dt.date.today() - dt.timedelta(days=days)).isoformat()
    q = f"sst[({start}):1:(last)][(0.0)][({lat})][({lon})]"
    r = _get(ERDDAP_NRT + "?" + q, {}, timeout=60)
    df = pd.read_csv(io.StringIO(r.text), skiprows=[1])
    if df.empty or "sst" not in df:
        raise SourceError("OISST 응답이 비어 있습니다")
    s = pd.Series(df["sst"].values, index=pd.to_datetime(df["time"].str[:10]), name="sst")
    return s.astype(float)


# ---------------------------------------------------------------- ASOS
def fetch_asos(stn: str, key: str, hours: int = 48) -> pd.DataFrame:
    """ASOS 시간자료 최근 hours시간. 결측 코드는 collect/전처리와 같게 비운다(결정 10-1)."""
    end = now_kst().replace(minute=0, second=0, microsecond=0)
    start = end - dt.timedelta(hours=hours - 1)
    r = _get(ASOS_URL, {"tm1": start.strftime("%Y%m%d%H%M"), "tm2": end.strftime("%Y%m%d%H%M"),
                        "stn": stn, "help": 0, "authKey": key}, key)
    rows = [ln.split() for ln in r.text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not rows:
        raise SourceError("ASOS 응답에 관측 행이 없습니다")
    if not (len(rows[0][0]) == 12 and rows[0][0].isdigit()) or {len(x) for x in rows} != {len(ASOS_COLS)}:
        raise SourceError(f"ASOS 응답 형식이 예상과 다릅니다: {r.text[:150].replace(key, '***')}")
    df = pd.DataFrame(rows, columns=ASOS_COLS)
    df["TM"] = pd.to_datetime(df["TM"], format="%Y%m%d%H%M")
    out = df[["TM"]].copy()
    for c in ["TEMP", "WS", "WD", "HM", "PS", "CA_TOT"]:
        out[c] = pd.to_numeric(df[c], errors="coerce")
    out.loc[out["TEMP"] <= -99, "TEMP"] = np.nan                 # 기온은 -99만 결측
    for c in ["WS", "WD", "HM", "PS", "CA_TOT"]:
        out.loc[out[c] <= -9, c] = np.nan
    return out.set_index("TM")


# ---------------------------------------------------------------- 해양기상부이
def fetch_buoy_latest(stn: str, key: str, look_back: int = 6) -> pd.Series | None:
    """sea_obs.php 는 한 번에 한 시각만 준다. 최근 시각부터 거슬러 올라가 그 지점 값이 있는 첫 시각을 쓴다."""
    t = now_kst().replace(minute=0, second=0, microsecond=0)
    for _ in range(look_back):
        try:  # 아직 집계 안 된 최근 시각은 504·시간 초과가 난다 → 한 시간 전으로
            r = _get(BUOY_URL, {"tm": t.strftime("%Y%m%d%H%M"), "stn": 0, "help": 0, "authKey": key}, key,
                     timeout=12, tries=1)
        except SourceError as exc:
            if "HTTP 4" in str(exc):
                raise
            t -= dt.timedelta(hours=1)
            continue
        text = r.content.decode("euc-kr", "replace")
        if "#START7777" not in text:
            raise SourceError(f"부이 응답 형식이 예상과 다릅니다: {text[:150].replace(key, '***')}")
        for ln in text.splitlines():
            if not ln.strip() or ln.lstrip().startswith("#"):
                continue
            parts = [p.strip() for p in ln.split(",")]
            if parts and parts[-1] == "=":
                parts = parts[:-1]
            if len(parts) == len(BUOY_COLS) and parts[2] == stn:
                s = pd.Series(parts, index=BUOY_COLS, dtype=object)
                for c in ["WH", "WS", "TW", "TA", "PA", "HM"]:
                    v = pd.to_numeric(s[c], errors="coerce")
                    s[c] = np.nan if (pd.isna(v) or v <= -99) else float(v)
                s["TM"] = pd.to_datetime(s["TM"], format="%Y%m%d%H%M", errors="coerce")
                return s
        t -= dt.timedelta(hours=1)
    return None


def check_key(key: str, stn: str) -> None:
    """키 확인: ASOS 최근 3시간을 한 번 불러 본다. 실패하면 SourceError."""
    if not key or len(key.strip()) < 10:
        raise SourceError("키가 비어 있거나 너무 짧습니다")
    fetch_asos(stn, key.strip(), hours=3)
