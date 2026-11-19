"""해양열파 발생 사전예측 — 관찰 웹페이지 (껍데기, 프로젝트 2)

실행:  streamlit run app.py

- 키 없이: 과거 재현 — 전처리된 자료(1995~2026-09)로 열파 전후 예측 확률이 어떻게 움직였는지 본다
- 기상청 API 허브 키를 넣고 활성화: 실시간 관찰 — OISST 준실시간으로 오늘 예측, ASOS·부이 실측을 함께 본다
"""
from __future__ import annotations

import datetime as dt
import warnings

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import core
import sources

warnings.filterwarnings("ignore", category=UserWarning)   # joblib 모델의 sklearn 버전 경고

st.set_page_config(page_title="해양열파 사전예측", page_icon="🌊", layout="wide")

STAGE_COLOR = {"평소": "#2E7D32", "주의": "#E69F00", "경보": "#C0392B", "열파 진행 중": "#7B1FA2", "판정 불가": "#777"}
H_COLOR = alt.Scale(domain=["3일", "5일", "7일"], range=["#9ecae1", "#4292c6", "#08519c"])


# ---------------------------------------------------------------- 캐시
@st.cache_resource
def model_of(site):
    return core.load_model(site)


@st.cache_data
def history_of(site):
    clim = core.load_clim(site)
    feats = core.make_features(core.load_history(site), clim)
    pred = core.predict(feats, model_of(site))
    return feats, pred, core.load_events(site), core.base_rates(site)


@st.cache_data(ttl=3600, show_spinner="OISST 준실시간 수온을 받는 중…")
def realtime_oisst(site):
    lat, lon = core.SITES[site]["oisst"]
    sst = sources.fetch_oisst_nrt(lat, lon, days=100)
    feats = core.make_features(sst, core.load_clim(site))
    return feats, core.predict(feats, model_of(site))


# ---------------------------------------------------------------- 그림
def sst_chart(feats: pd.DataFrame, events: pd.DataFrame | None = None, mark: pd.Timestamp | None = None):
    d = feats[["sst", "clim", "thresh"]].rename(columns={"sst": "수온", "clim": "평년", "thresh": "임계값(90%)"})
    long = d.reset_index().melt("date", var_name="선", value_name="℃").dropna()
    lines = alt.Chart(long).mark_line().encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("℃:Q", scale=alt.Scale(zero=False), title="수온 (℃)"),
        color=alt.Color("선:N", scale=alt.Scale(domain=["수온", "평년", "임계값(90%)"], range=["#1f4e79", "#999", "#C0392B"]),
                        legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("선:N", scale=alt.Scale(domain=["수온", "평년", "임계값(90%)"], range=[[1, 0], [4, 3], [1, 0]]), legend=None),
        tooltip=[alt.Tooltip("date:T", title="날짜"), "선:N", alt.Tooltip("℃:Q", format=".2f")],
    )
    layers = []
    if events is not None and len(events):
        lo, hi = feats.index.min(), feats.index.max()
        ev = events[(events.end >= lo) & (events.start <= hi)].copy()
        if len(ev):
            ev["start"] = ev.start.clip(lower=lo)
            ev["end"] = ev.end.clip(upper=hi)
            layers.append(alt.Chart(ev).mark_rect(opacity=0.12, color="#7B1FA2").encode(x="start:T", x2="end:T"))
    layers.append(lines)
    if mark is not None:
        layers.append(alt.Chart(pd.DataFrame({"t": [mark]})).mark_rule(color="#333", strokeDash=[2, 2]).encode(x="t:T"))
    return alt.layer(*layers).properties(height=280)


def prob_chart(pred: pd.DataFrame, base: dict, mark: pd.Timestamp | None = None):
    d = pred[["p3", "p5", "p7"]].rename(columns={"p3": "3일", "p5": "5일", "p7": "7일"})
    long = d.reset_index().melt("date", var_name="기간", value_name="확률").dropna()
    lines = alt.Chart(long).mark_line(point=alt.OverlayMarkDef(size=12)).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("확률:Q", axis=alt.Axis(format="%"), title="h일 안 시작 확률"),
        color=alt.Color("기간:N", scale=H_COLOR, legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("date:T", title="날짜"), "기간:N", alt.Tooltip("확률:Q", format=".1%")],
    )
    layers = [lines]
    for name, k in core.STAGE_RATIO.items():
        y = base[7] * k
        layers.append(alt.Chart(pd.DataFrame({"y": [y], "l": [f"{name} ({y:.0%})"]}))
                      .mark_rule(color=STAGE_COLOR[name], strokeDash=[4, 3]).encode(y="y:Q", tooltip="l:N"))
    if mark is not None:
        layers.append(alt.Chart(pd.DataFrame({"t": [mark]})).mark_rule(color="#333", strokeDash=[2, 2]).encode(x="t:T"))
    return alt.layer(*layers).properties(height=220)


def headline(feats_row, pred_row, base, when: str):
    name, note = core.stage(feats_row, pred_row, base)
    c = STAGE_COLOR[name]
    st.markdown(
        f"<div style='border-left:6px solid {c};padding:10px 16px;background:{c}14;border-radius:4px'>"
        f"<span style='color:{c};font-weight:700;font-size:1.3rem'>{name}</span>"
        f"<span style='margin-left:12px;font-size:1.05rem'>{note}</span>"
        f"<div style='color:#666;font-size:.85rem;margin-top:4px'>{when}</div></div>",
        unsafe_allow_html=True)
    st.write("")
    m = st.columns(6)
    m[0].metric("수온", f"{feats_row['sst']:.2f}℃")
    m[1].metric("평년 대비", f"{feats_row['sst_anom']:+.2f}℃")
    gap = feats_row["gap_to_thresh"]
    m[2].metric("임계값까지", f"{gap:.2f}℃" if gap > 0 else f"초과 {-gap:.2f}℃")
    for i, h in enumerate(core.HORIZONS):
        p = pred_row[f"p{h}"]
        if feats_row["exceed_run"] >= core.MIN_DURATION:
            m[3 + i].metric(f"{h}일 안 시작", "열파 중")
            continue
        m[3 + i].metric(f"{h}일 안 시작", "—" if pd.isna(p) else f"{p:.0%}",
                        None if pd.isna(p) else f"평소의 {p / base[h]:.1f}배", delta_color="off")


# ---------------------------------------------------------------- 사이드바
with st.sidebar:
    st.header("🌊 해양열파 사전예측")
    site = st.radio("지점", list(core.SITES), format_func=lambda s: core.SITES[s]["name"], horizontal=True)
    info = core.SITES[site]
    st.caption(f"OISST 격자 {info['oisst'][0]}°N {info['oisst'][1]}°E · ASOS {info['asos']} · 부이 {info['buoy']}")

    st.divider()
    st.subheader("실시간 모드")
    active = st.session_state.get("active", False)
    if not active:
        key = st.text_input("기상청 API 허브 인증키", type="password",
                            help="apihub.kma.go.kr 에서 받은 authKey. ASOS·해상관측(sea_obs) 활용신청이 필요합니다.")
        if st.button("활성화", type="primary", disabled=not key):
            try:
                with st.spinner("키 확인 중…"):
                    sources.check_key(key, info["asos"])
                st.session_state.update(active=True, key=key.strip(), live={})
                st.rerun()
            except sources.SourceError as e:
                st.error(f"활성화 실패 — {e}")
        st.caption("키는 이 브라우저 세션 메모리에만 두고, 파일·로그에 저장하지 않습니다.")
    else:
        st.success("활성화됨")
        if st.button("비활성화 (키 지우기)"):
            for k in ("active", "key", "live"):
                st.session_state.pop(k, None)
            st.rerun()

    st.divider()
    m = model_of(site)
    st.caption(f"모델: B2 로지스틱 + isotonic 보정 (수온 파생 7개)  \n학습 자료 끝: {m['trained_through']}")
    st.caption("단계 기준(임시): 7일 확률이 평소의 2배↑ 주의, 4배↑ 경보  \n열파가 확정돼 이어지는 날은 시작 확률을 내지 않습니다")


feats_h, pred_h, events, base = history_of(site)
tab_live, tab_replay, tab_about = st.tabs(["📡 실시간 관찰", "⏪ 과거 재현", "ℹ️ 믿을 때 알아 둘 것"])

# ---------------------------------------------------------------- 실시간
with tab_live:
    if not st.session_state.get("active"):
        st.info("왼쪽에 기상청 API 허브 인증키를 넣고 **활성화**를 누르면 실시간 관찰이 켜집니다. "
                "키 없이도 **과거 재현** 탭은 쓸 수 있습니다.")
    else:
        key = st.session_state["key"]
        try:
            feats_r, pred_r = realtime_oisst(site)
        except sources.SourceError as e:
            st.error(f"OISST 준실시간 수온을 받지 못했습니다 — {e}")
            feats_r = None
        if feats_r is not None:
            last = feats_r["sst"].last_valid_index()
            lag = (dt.date.today() - last.date()).days
            headline(feats_r.loc[last], pred_r.loc[last], base,
                     f"위성 수온 기준일 {last:%Y-%m-%d} ({lag}일 전 값) · 받아온 시각 {sources.now_kst():%m-%d %H:%M} KST")
            if lag >= 3:
                st.caption(f"⚠️ 위성 수온이 {lag}일 늦습니다. 3일 예측의 실제 여유는 그만큼 줄어듭니다.")

            win = feats_r.index >= last - pd.Timedelta(days=60)
            st.markdown("##### 최근 60일 수온 · 평년 · 임계값")
            st.altair_chart(sst_chart(feats_r.loc[win]), width="stretch")
            st.markdown("##### 예측 확률의 경과")
            st.altair_chart(prob_chart(pred_r.loc[win], base), width="stretch")

        st.markdown("##### 지금의 기상·해상 실측 (기상청 API 허브)")
        st.caption("참고 관측입니다. 지금의 최종 모델은 수온만 쓰므로 이 값은 예측에 들어가지 않습니다.")
        live = st.session_state.setdefault("live", {})
        if st.button("실측 새로 받기") or site not in live:
            res = {"t": sources.now_kst()}
            try:
                res["asos"] = sources.fetch_asos(info["asos"], key, hours=48)
            except sources.SourceError as e:
                res["asos_err"] = str(e)
            try:
                res["buoy"] = sources.fetch_buoy_latest(info["buoy"], key)
            except sources.SourceError as e:
                res["buoy_err"] = str(e)
            live[site] = res
        res = live[site]
        c1, c2 = st.columns([2, 1])
        with c1:
            if "asos" in res:
                a = res["asos"]
                la = a.dropna(subset=["TEMP"]).iloc[-1]
                st.write(f"**ASOS {info['asos']}** · {a['TEMP'].last_valid_index():%m-%d %H시} — "
                         f"기온 {la['TEMP']:.1f}℃ · 풍속 {la['WS']:.1f} m/s · 풍향 {la['WD']:.0f}° · 습도 {la['HM']:.0f}%")
                al = a[["TEMP", "WS"]].rename(columns={"TEMP": "기온(℃)", "WS": "풍속(m/s)"}).reset_index() \
                    .melt("TM", var_name="변수", value_name="값").dropna()
                st.altair_chart(alt.Chart(al).mark_line().encode(
                    x=alt.X("TM:T", title=None), y=alt.Y("값:Q", title=None),
                    color=alt.Color("변수:N", legend=alt.Legend(orient="top", title=None)),
                    tooltip=["TM:T", "변수:N", "값:Q"]).properties(height=180), width="stretch")
            else:
                st.warning(f"ASOS를 받지 못했습니다 — {res.get('asos_err')}")
        with c2:
            b = res.get("buoy")
            if b is not None:
                st.write(f"**부이 {info['buoy']}** · {b['TM']:%m-%d %H시}")
                st.metric("부이 수온", "—" if pd.isna(b["TW"]) else f"{b['TW']:.1f}℃")
                st.caption(f"기온 {b['TA']}℃ · 풍속 {b['WS']} m/s · 파고 {b['WH']} m")
                st.caption("부이 수온은 오늘 값이라 위성보다 빠르지만, 학습 기준(OISST)과 계통차가 있습니다(울산 약 0.3℃).")
            else:
                st.warning(f"부이 자료를 받지 못했습니다 — {res.get('buoy_err', '최근 6시간 관측 없음')}")
        st.caption(f"실측 받아온 시각 {res['t']:%m-%d %H:%M} KST")

# ---------------------------------------------------------------- 과거 재현
with tab_replay:
    st.markdown("과거 열파가 시작되기 전후로 **모델의 확률이 어떻게 움직였는지** 봅니다. 자료: 전처리된 OISST (1995~2026-09).")
    ev = events[events.start >= "1995-01-01"].sort_values("start", ascending=False).reset_index(drop=True)
    label = [f"{r.start:%Y-%m-%d} 시작 · {r.duration}일 · 최대 +{r.max_anom:.2f}℃ · {r.category}등급" for r in ev.itertuples()]
    c1, c2 = st.columns([3, 1])
    i = c1.selectbox("열파 사건 고르기 (최근 순)", range(len(ev)), format_func=lambda k: label[k])
    span = c2.slider("앞뒤 며칠", 20, 120, (45, 30), help="시작일 앞 / 뒤")
    on = ev.loc[i, "start"]
    lo, hi = on - pd.Timedelta(days=span[0]), on + pd.Timedelta(days=span[1])
    f, p = feats_h.loc[lo:hi], pred_h.loc[lo:hi]

    stg = core.stage_series(f, p, base)
    before = stg.loc[:on - pd.Timedelta(days=1)]
    first_alert = before[before.isin(["주의", "경보"])]
    # 시작 직전 연속 구간에서 처음 울린 날
    lead = None
    if len(first_alert):
        run_start = None
        for t in before.index[::-1]:
            if before[t] in ("주의", "경보"):
                run_start = t
            else:
                break
        lead = (on - run_start).days if run_start is not None else None
    k = st.columns(4)
    k[0].metric("열파 시작일", f"{on:%Y-%m-%d}")
    k[1].metric("시작 직전 연속 주의·경보", f"{lead}일 전부터" if lead else "없음")
    k[2].metric("시작 하루 전 7일 확률", f"{p.loc[on - pd.Timedelta(days=1), 'p7']:.0%}"
                if on - pd.Timedelta(days=1) in p.index and pd.notna(p.loc[on - pd.Timedelta(days=1), 'p7']) else "—")
    k[3].metric("앞 구간 경보일 수", f"{int((before == '경보').sum())}일")

    st.altair_chart(sst_chart(f, events, mark=on), width="stretch")
    st.altair_chart(prob_chart(p, base, mark=on), width="stretch")
    st.caption("보라색 띠 = 탐지된 열파 기간, 점선 = 선택한 열파의 시작일. "
               "⚠️ 최종 모델은 1995~2026 전 기간으로 학습했으므로 이 재현은 학습에 쓴 자료 위의 결과입니다(실제 성능보다 좋아 보일 수 있음). "
               "정직한 성능은 팀 저장소의 전진 검증 결과(`해양열파/mhw_01/docs/perf_forward_real.md`)를 봅니다.")

    with st.expander("날짜별 값 보기"):
        tbl = f[["sst", "clim", "thresh", "sst_anom", "exceed_run"]].join(p[["p3", "p5", "p7"]]).assign(단계=stg)
        st.dataframe(tbl.round(3), width="stretch")

# ---------------------------------------------------------------- 한계
with tab_about:
    st.markdown(f"""
**무엇을 예측하나** — 오늘 열파가 아닐 때, 앞으로 3·5·7일 안에 **새 해양열파가 시작될 확률**.
해양열파는 1991~2020 평년 대비 날짜별 90백분위 임계값을 5일 이상 연속으로 넘는 것(Hobday 2016).

**이 숫자를 믿을 때 알아 둘 것**
- 수온은 약 27km 외해 격자 값이라 연안과 다릅니다(울산 격자는 연안에서 약 50km).
- 위성 수온(OISST 준실시간)은 2~3일 늦게 나오고, 나중에 확정값으로 조금 바뀔 수 있습니다.
- 전진 검증(울산, 7일)에서 경보 4번 중 약 3번은 열파가 오지 않았습니다.
- 열파는 평년 대비 기준이라 **생물이 위험한 수온이라는 뜻은 아닙니다**(고수온 특보는 절대 수온 기준).
- 단계(주의·경보) 기준은 임시값입니다. 검증 구간에서 다시 정할 예정입니다.
- 지금 모델은 수온만 씁니다. ASOS·부이 실측은 참고로만 보여 줍니다.

**'평소' 확률 (1995~, {core.SITES[site]['name']})** — 3일 {base[3]:.1%} · 5일 {base[5]:.1%} · 7일 {base[7]:.1%}
""")
