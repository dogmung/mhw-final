"""해양열파 시작 예측 — 울릉도·울산 (검증된 최종 모델 웹페이지)

실행:  streamlit run app.py
- 키 없이 동작: 위성 수온(OISST 잠정값)으로 오늘의 3·5·7일 열파 시작 확률과 단계
- 과거 재현: 2016–2026 전진 검증 확률 (그해 이전 자료로만 학습한 모델이 실제로 냈을 숫자)
- 기상청 API 허브 키를 넣으면 ASOS·부이 실측을 참고로 함께 본다 (예측에는 쓰지 않음)
"""
from __future__ import annotations

import datetime as dt
import warnings

import altair as alt
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

import core
import sources

warnings.filterwarnings("ignore", category=UserWarning)
st.set_page_config(page_title="해양열파 시작 예측 — 울릉도·울산", page_icon="🌊", layout="wide")

META = core.meta()
SC = core.STAGE_COLOR
H_COLOR = alt.Scale(domain=["3일", "5일", "7일"], range=["#bcd7ec", "#6baed6", "#08519c"])


# ---------------------------------------------------------------- 캐시
@st.cache_resource
def model_of(site):
    return core.load_model(site)


@st.cache_data
def static_of(site):
    clim = core.load_clim(site)
    hist = core.load_history(site)
    feats = core.make_features(hist, clim)
    return clim, feats, core.load_events(site), core.load_replay(site)


@st.cache_data(ttl=3600, show_spinner="위성 수온(OISST 잠정값)을 받는 중…")
def realtime(site):
    lat, lon = core.SITES[site]["oisst"]
    sst = sources.fetch_oisst_nrt(lat, lon, days=100)
    return sst, sources.now_kst()


# ---------------------------------------------------------------- 그림
def sst_chart(f: pd.DataFrame, band: pd.DataFrame | None = None, mark=None, height=260):
    d = f[["sst", "clim", "thresh"]].rename(columns={"sst": "수온", "clim": "평년", "thresh": "임계값(90%)"})
    long = d.reset_index().melt("date", var_name="선", value_name="℃").dropna()
    dom = ["수온", "평년", "임계값(90%)"]
    lines = alt.Chart(long).mark_line().encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("℃:Q", scale=alt.Scale(zero=False), title="수온 (℃)"),
        color=alt.Color("선:N", scale=alt.Scale(domain=dom, range=["#1f4e79", "#9e9e9e", "#C0392B"]),
                        legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("선:N", scale=alt.Scale(domain=dom, range=[[1, 0], [4, 3], [1, 0]]), legend=None),
        tooltip=[alt.Tooltip("date:T", title="날짜"), "선:N", alt.Tooltip("℃:Q", format=".2f")])
    layers = []
    if band is not None and len(band):
        layers.append(alt.Chart(band).mark_rect(opacity=0.13, color=SC["열파 진행 중"]).encode(
            x="start:T", x2="end:T", tooltip=[alt.Tooltip("label:N", title="열파")]))
    layers.append(lines)
    if mark is not None:
        layers.append(alt.Chart(pd.DataFrame({"t": [mark]})).mark_rule(color="#333", strokeDash=[2, 2]).encode(x="t:T"))
    return alt.layer(*layers).properties(height=height)


def prob_chart(p: pd.DataFrame, stage: dict, hs=("p7",), mark=None, cap=None, height=220):
    names = {"p3": "3일", "p5": "5일", "p7": "7일"}
    rows = []
    for c in hs:
        s = p[c]
        rows.append(pd.DataFrame({"date": s.index, "확률": s.values, "기간": names[c], "seg": core.segments(s).values}))
    long = pd.concat(rows).dropna(subset=["확률"])
    lines = alt.Chart(long).mark_line(point=alt.OverlayMarkDef(size=10)).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("확률:Q", axis=alt.Axis(format="%"), title="h일 안 시작 확률"),
        color=alt.Color("기간:N", scale=H_COLOR, legend=alt.Legend(orient="top", title=None)),
        detail="seg:N",
        tooltip=[alt.Tooltip("date:T", title="날짜"), "기간:N", alt.Tooltip("확률:Q", format=".1%")])
    layers = [lines]
    for name, key in (("주의", "watch"), ("경보", "warn")):
        layers.append(alt.Chart(pd.DataFrame({"y": [stage[key]], "l": [f"{name} 문턱 {stage[key]:.2f}"]}))
                      .mark_rule(color=SC[name], strokeDash=[5, 3]).encode(y="y:Q", tooltip="l:N"))
    if cap:
        layers.append(alt.Chart(pd.DataFrame({"y": [cap], "l": [f"보정 상한 {cap:.2f}"]}))
                      .mark_rule(color="#999", strokeDash=[1, 3]).encode(y="y:Q", tooltip="l:N"))
    if mark is not None:
        layers.append(alt.Chart(pd.DataFrame({"t": [mark]})).mark_rule(color="#333", strokeDash=[2, 2]).encode(x="t:T"))
    return alt.layer(*layers).properties(height=height)


def event_band(f: pd.DataFrame) -> pd.DataFrame:
    """피처의 연속 초과 일수로 열파 기간(5일 이상)을 그린다 — 실시간 자료용."""
    on = f["exceed_run"] >= 1
    grp = (on != on.shift()).cumsum()
    rows = []
    for _, g in f[on].groupby(grp[on]):
        if len(g) >= core.MIN_DURATION:
            rows.append(dict(start=g.index.min(), end=g.index.max() + pd.Timedelta(days=1),
                             label=f"{g.index.min():%m-%d}~ {len(g)}일"))
    return pd.DataFrame(rows)


def banner(stg: dict, when: str):
    c = SC[stg["stage"]]
    st.markdown(
        f"<div style='border-left:6px solid {c};padding:10px 16px;background:{c}14;border-radius:4px'>"
        f"<span style='color:{c};font-weight:700;font-size:1.35rem'>{stg['stage']}</span>"
        f"<span style='margin-left:12px;font-size:1.05rem'>{stg['text']}</span>"
        f"<div style='color:#666;font-size:.85rem;margin-top:4px'>{when}</div></div>", unsafe_allow_html=True)
    for n in stg["notes"]:
        st.warning(n, icon="⚠️")


# ---------------------------------------------------------------- 사이드바
with st.sidebar:
    st.header("🌊 해양열파 시작 예측")
    site = st.radio("지점", list(core.SITES), format_func=lambda s: core.SITES[s]["name"], horizontal=True)
    info, sm, stage = core.SITES[site], META["sites"][site], META["stage"][site]
    st.caption(f"{info['desc']}  \nOISST 격자 {info['oisst'][0]}°N {info['oisst'][1]}°E")
    st.divider()
    st.markdown(f"**단계 (7일 예측)**  \n"
                f"<span style='color:{SC['주의']}'>■</span> 주의 ≥ {stage['watch']:.2f} · "
                f"<span style='color:{SC['경보']}'>■</span> 경보 ≥ {stage['warn']:.2f}", unsafe_allow_html=True)
    st.caption(f"주의: {sm['alert']['watch']['one_in']:.1f}번 중 1번 적중 · 연 {sm['alert']['watch']['alarm_days_yr']:.0f}일  \n"
               f"경보: {sm['alert']['warn']['one_in']:.1f}번 중 1번 적중 · 연 {sm['alert']['warn']['alarm_days_yr']:.0f}일  \n"
               "(2016–2026 전진 검증)")
    st.divider()
    st.caption(f"모델: 수온 7개 변수 로지스틱 + {'Platt' if sm['cal_method'] == 'platt' else 'isotonic'} 보정  \n"
               f"학습 1995–{sm['trained_through'][:4]} · 보정 {sm['calibrated_on'].replace('~', '–')}")
    with st.expander("기상청 실측 보기 (선택)"):
        st.caption("예측에는 쓰지 않는 참고 관측입니다. API 허브 ASOS·해상관측 활용신청이 된 키가 필요합니다. "
                   "키는 이 브라우저 세션에만 있고 저장하지 않습니다.")
        if not st.session_state.get("key"):
            k = st.text_input("기상청 API 허브 인증키", type="password")
            if st.button("확인", disabled=not k):
                try:
                    with st.spinner("키 확인 중…"):
                        sources.check_key(k, info["asos"])
                    st.session_state.update(key=k.strip(), live={})
                    st.rerun()
                except sources.SourceError as e:
                    st.error(f"키 확인 실패 — {e}")
        else:
            st.success("키 확인됨")
            if st.button("키 지우기"):
                for x in ("key", "live"):
                    st.session_state.pop(x, None)
                st.rerun()

model = model_of(site)
cap = core.prob_cap(model)
clim, feats_h, events, replay = static_of(site)
tab_now, tab_replay, tab_val, tab_lim = st.tabs(["📡 지금", "⏪ 과거 재현 (전진 검증)", "📊 모델 검증·비교", "ℹ️ 믿으면 안 되는 조건"])

# ---------------------------------------------------------------- 지금
with tab_now:
    source_note = ""
    try:
        sst_rt, got = realtime(site)
        f_rt = core.make_features(sst_rt, clim)
        source_note = f"받아온 시각 {got:%m-%d %H:%M} KST"
    except sources.SourceError as e:
        st.error(f"위성 수온을 받지 못했습니다 — {e}. 아래는 저장된 자료의 마지막 날 기준입니다.")
        f_rt = feats_h.iloc[-100:]
        source_note = "저장된 자료 (실시간 아님)"
    p_rt = core.predict(f_rt, model)
    last = f_rt["sst"].last_valid_index()
    if last is None:
        st.error("최근 100일 수온이 모두 비어 있어 판정할 수 없습니다.")
        st.stop()
    lag = (dt.date.today() - last.date()).days
    row, pr = f_rt.loc[last], p_rt.loc[last]
    stg = core.status(row, pr, sm, stage)
    banner(stg, f"{info['name']} · 위성 수온 기준일 {last:%Y-%m-%d} ({lag}일 전 값) · {source_note}")
    if lag >= 3:
        st.caption(f"⚠️ 위성 수온이 {lag}일 늦습니다. 3일 예측의 실제 여유는 그만큼 줄어듭니다.")

    m = st.columns(3) + st.columns(3)
    m[0].metric("수온", f"{row['sst']:.2f}℃")
    m[1].metric("평년 대비", f"{row['sst_anom']:+.2f}℃")
    g = row["gap_to_thresh"]
    m[2].metric("임계값까지", f"{g:.2f}℃" if g > 0 else f"초과 {-g:.2f}℃")
    in_event = row["exceed_run"] >= core.MIN_DURATION
    for i, h in enumerate((7, 5, 3)):
        p = pr[f"p{h}"]
        br = sm["base_rate"][str(h)]
        if in_event:
            m[3 + i].metric(f"{h}일 안 시작", "열파 중")
        else:
            m[3 + i].metric(f"{h}일 안 시작" + (" ★" if h == 7 else ""), "—" if pd.isna(p) else f"{p:.0%}",
                            None if pd.isna(p) else f"평소 {br:.0%}의 {p / br:.1f}배", delta_color="off")
    st.caption("★ 기본은 7일 예측입니다. 위성 수온이 2일 늦게 나와 3일 예측은 실제 여유가 하루뿐입니다."
               + (f" 울릉도 확률은 보정 상한 때문에 {cap:.2f}를 거의 넘지 않습니다." if cap else ""))

    win = f_rt.index >= last - pd.Timedelta(days=60)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### 최근 60일 수온 · 평년 · 임계값")
        st.altair_chart(sst_chart(f_rt.loc[win], event_band(f_rt.loc[win])), width="stretch")
        st.caption("보라 띠 = 임계값을 5일 이상 넘은 기간(열파). 판단은 선의 높이가 아니라 파란 선이 빨간 선 위에 있는가로 합니다.")
    with c2:
        st.markdown("##### 7일 안 시작 확률의 경과")
        p_show = p_rt.loc[win].copy()
        p_show.loc[f_rt.loc[win, "exceed_run"] >= 1, ["p3", "p5", "p7"]] = np.nan
        st.altair_chart(prob_chart(p_show, stage, hs=("p3", "p5", "p7"), cap=cap), width="stretch")
        st.caption("임계값을 넘은 날(열파 중 포함)은 예측 대상이 아니라 선을 끊었습니다 — 검증과 같은 날만 그립니다. 점선 = 주의·경보 문턱, 점점선 = 보정 상한.")

    with st.expander("🧪 오늘 수온을 직접 넣어 보기 (시연 · 범위 밖 값 시험)"):
        st.caption(f"위성 기준일({last:%Y-%m-%d})의 수온만 바꿔 넣고, 앞의 99일은 실제 위성 값을 그대로 씁니다. "
                   f"학습 때 본 수온 범위: {sm['train_range']['sst'][0]:.1f}–{sm['train_range']['sst'][1]:.1f}℃, "
                   f"편차 {sm['train_range']['sst_anom'][0]:+.1f}–{sm['train_range']['sst_anom'][1]:+.1f}℃.")
        v = st.number_input("오늘 수온 (℃)", min_value=-100.0, max_value=100.0, value=float(round(row["sst"], 2)),
                            step=0.1, format="%.2f", key=f"manual_{site}")
        s2 = f_rt["sst"].copy()
        s2.loc[last] = v
        f2 = core.make_features(s2, clim)
        p2 = core.predict(f2, model)
        if not (core.SST_PLAUSIBLE[0] < v < core.SST_PLAUSIBLE[1]):
            st.error(f"{v:.2f}℃는 바닷물 수온으로 불가능한 값입니다({core.SST_PLAUSIBLE[0]:.0f}–{core.SST_PLAUSIBLE[1]:.0f}℃ 밖). "
                     "자료 오류로 보고 예측하지 않습니다.")
        banner(core.status(f2.loc[last], p2.loc[last], sm, stage), f"직접 넣은 값 {v:.2f}℃ 기준 (실제 관측이 아님)")
        mm = st.columns(4)
        mm[0].metric("평년 대비", "—" if pd.isna(f2.loc[last, "sst_anom"]) else f"{f2.loc[last, 'sst_anom']:+.2f}℃")
        for j, h in enumerate((7, 5, 3)):
            q = p2.loc[last, f"p{h}"]
            mm[1 + j].metric(f"{h}일 안 시작", "—" if pd.isna(q) else f"{q:.0%}")

    if st.session_state.get("key"):
        st.markdown("##### 기상청 실측 (참고 — 예측에 쓰지 않음)")
        live = st.session_state.setdefault("live", {})
        if st.button("실측 새로 받기") or site not in live:
            res = {"t": sources.now_kst()}
            for k_, fn in (("asos", lambda: sources.fetch_asos(info["asos"], st.session_state["key"], hours=48)),
                           ("buoy", lambda: sources.fetch_buoy_latest(info["buoy"], st.session_state["key"]))):
                try:
                    res[k_] = fn()
                except sources.SourceError as e:
                    res[k_ + "_err"] = str(e)
            live[site] = res
        res = live[site]
        a1, a2 = st.columns([2, 1])
        with a1:
            if "asos" in res and res["asos"]["TEMP"].notna().any():
                a = res["asos"]
                la = a.dropna(subset=["TEMP"]).iloc[-1]
                st.write(f"**ASOS {info['asos']}** · {a['TEMP'].last_valid_index():%m-%d %H시} — 기온 {la['TEMP']:.1f}℃ · "
                         f"풍속 {la['WS']:.1f} m/s · 습도 {la['HM']:.0f}%")
            else:
                st.warning(f"ASOS를 받지 못했습니다 — {res.get('asos_err', '관측 없음')}")
        with a2:
            b = res.get("buoy")
            if b is not None:
                st.metric(f"부이 {info['buoy']} 수온 · {b['TM']:%m-%d %H시}", "—" if pd.isna(b["TW"]) else f"{b['TW']:.1f}℃")
                st.caption("부이는 오늘 값이지만 학습 기준(OISST)과 계통차가 있습니다(울산 약 +0.3℃).")
            else:
                st.warning(f"부이 자료를 받지 못했습니다 — {res.get('buoy_err', '최근 6시간 관측 없음')}")

# ---------------------------------------------------------------- 과거 재현
with tab_replay:
    st.markdown("**그해 이전 자료로만 학습한 모델**(y년 = 1995–y−2 학습 + 2015–y−1 보정)이 그날 실제로 냈을 확률입니다. "
                "최종 보고서의 경보 문턱·'N번 중 1번'을 계산한 바로 그 예측이라, 모델이 미리 본 자료 위의 결과가 아닙니다.")
    ev = events[events.start_date >= "2016-01-01"].sort_values("start_date", ascending=False).reset_index(drop=True)
    label = [f"{r.start_date:%Y-%m-%d} 시작 · {r.duration}일 · 최대 +{r.i_max:.2f}℃" for r in ev.itertuples()]
    default = next((i for i, r in enumerate(ev.itertuples()) if r.start_date.strftime("%Y-%m") == "2024-08"), 0)
    c1, c2 = st.columns([3, 1])
    i = c1.selectbox("열파 사건 (2016년 이후, 최근 순) — 보고서 사례: 2024-08", range(len(ev)), index=default,
                     format_func=lambda k: label[k])
    span = c2.slider("앞 · 뒤 며칠", 14, 120, (45, 30))
    e = ev.loc[i]
    on = e.start_date
    lo, hi = on - pd.Timedelta(days=span[0]), on + pd.Timedelta(days=span[1])
    f, p = feats_h.loc[lo:hi], replay.loc[lo:hi, ["p3", "p5", "p7"]]
    pre = replay.loc[on - pd.Timedelta(days=14): on - pd.Timedelta(days=1), "p7"].dropna()
    first = lambda t: (on - pre[pre >= t].index.min()).days if (pre >= t).any() else None  # noqa: E731
    fw, fa = first(stage["watch"]), first(stage["warn"])
    seg = feats_h.loc[on:e.end_date, "sst"]
    hot = (seg >= 28).astype(int)
    run28 = hot.groupby((hot != hot.shift()).cumsum()).cumsum()
    t28 = run28[run28 >= 3].index.min() if (run28 >= 3).any() else None
    k = st.columns(5)
    k[0].metric("첫 주의 (시작 전 14일 안)", f"{fw}일 전" if fw else "없음")
    k[1].metric("첫 경보", f"{fa}일 전" if fa else "없음")
    pday = replay["p7"].get(on - pd.Timedelta(days=1), np.nan)
    k[2].metric("시작 하루 전 7일 확률", "—" if pd.isna(pday) else f"{pday:.0%}")
    k[3].metric("14일 중 경보가 켜진 비율", f"{(pre >= stage['warn']).mean():.0%}" if len(pre) else "—",
                help="100%에 가까우면 '미리 잡았다'기보다 '계속 켜져 있었다'에 가깝습니다(보고서 7장)")
    k[4].metric("특보 기준(28℃ 3일) 도달", f"시작 +{(t28 - on).days}일" if t28 is not None else "도달 안 함",
                help="고수온 특보 기준을 같은 위성 수온에 적용한 날. 실제 발령일과의 비교가 아닙니다")
    bands = events[(events.end_date >= lo) & (events.start_date <= hi)].assign(
        start=lambda d: d.start_date.clip(lower=lo), end=lambda d: d.end_date.clip(upper=hi) + pd.Timedelta(days=1),
        label=lambda d: d.start_date.dt.strftime("%Y-%m-%d") + " · " + d.duration.astype(str) + "일")
    st.altair_chart(sst_chart(f, bands[["start", "end", "label"]], mark=on), width="stretch")
    st.altair_chart(prob_chart(p, stage, hs=("p3", "p5", "p7"), mark=on, cap=cap), width="stretch")
    st.caption("세로 점선 = 고른 열파의 시작일. 열파 중이거나 임계값을 넘은 날은 예측 대상이 아니라 확률이 없습니다.")

    st.markdown("##### 연도별 주의·경보일 (7일 예측, 열파가 아닌 날만)")
    r = replay[replay["p7"].notna()].copy()
    r["year"] = r.index.year
    yr = r.groupby("year").agg(예측한_날=("p7", "size"),
                               주의_이상=("p7", lambda s: int((s >= stage["watch"]).sum())),
                               경보=("p7", lambda s: int((s >= stage["warn"]).sum())))
    yr["열파_시작"] = events.groupby(events.start_date.dt.year).size().reindex(yr.index).fillna(0).astype(int)
    st.dataframe(yr.T, width="stretch")
    st.caption("2021년 이후 평년(1991–2020)이 낡아 주의 단계가 자주 켜집니다. 2026년 울산은 예측한 60일 중 59일이 주의였습니다.")

# ---------------------------------------------------------------- 검증·비교
with tab_val:
    st.markdown("#### 이 웹이 검증한 그 모델을 쓰고 있는가")
    rows = []
    for s_, v in META["sites"].items():
        nm = core.SITES[s_]["name"]
        rows += [
            {"확인": f"[{nm}] 앱의 피처 계산 = 학습 피처", "결과": f"{v['feature_days']:,}일 최대 차이 {v['feature_max_diff']:.4f}",
             "통과": v["feature_max_diff"] < 1e-3},
            {"확인": f"[{nm}] 배포 모델 = 2026년 전진 검증 조합", "결과": f"같은 날 확률 최대 차이 {v['deploy_vs_forward_max_diff']:.1e}",
             "통과": v["deploy_vs_forward_max_diff"] < 1e-9},
            {"확인": f"[{nm}] 경보 문턱 표를 다시 계산해 보고서와 비교", "결과": "주의·경보 모두 탐지·N번 중 1번·연 경보일·리드 일치"
             if all(a["matches_report"] for a in v["alert"].values()) else "불일치",
             "통과": all(a["matches_report"] for a in v["alert"].values())},
        ]
    rows.append({"확인": "scikit-learn 버전 (모델 저장 버전 1.9.1)", "결과": sklearn.__version__, "통과": sklearn.__version__ == "1.9.1"})
    st.dataframe(pd.DataFrame(rows).assign(통과=lambda d: d["통과"].map({True: "✅", False: "⚠️"})),
                 hide_index=True, width="stretch")
    st.caption("앱 자료를 만들 때(build_assets.py) B 코드로 전진 검증 예측을 처음부터 다시 계산하고, 그 결과를 보고서 숫자와 대조했습니다.")

    st.markdown("#### 경보 단계 (7일, 보정 확률, 2016–2026 전진 검증)")
    al = []
    for s_, v in META["sites"].items():
        for lvl, nm in (("watch", "주의"), ("warn", "경보")):
            a = v["alert"][lvl]
            al.append({"지점": core.SITES[s_]["name"], "단계": nm, "문턱": f"≥ {a['threshold']:.2f}", "탐지": f"{a['detect']:.0%} ({a['detected']})",
                       "몇 번 중 1번 맞음": f"{a['one_in']:.1f}번", "연 경보일": f"{a['alarm_days_yr']:.0f}일", "평균 리드": f"{a['lead']:.1f}일"})
    st.dataframe(pd.DataFrame(al), hide_index=True, width="stretch")
    st.caption("제안서의 '오경보율 20%'는 어느 문턱에서도 나오지 않았습니다(최저 47%). 그래서 오경보를 숨기지 않고 'N번 중 1번'으로 보입니다.")

    v1, v2 = st.columns(2)
    with v1:
        st.markdown("#### 베이스라인 (PR-AUC, 7일, 테스트 2021–2026)")
        st.dataframe(pd.DataFrame({
            "모델": ["무작위 (양성 비율)", "B0 기후율", "B1 규칙", "B2 수온 7개 로지스틱 ★"],
            "울산": ["0.195", "0.218", "0.275", "0.435 [0.28–0.61]"],
            "울릉도": ["0.169", "0.166", "0.221", "0.344 [0.22–0.42]"]}), hide_index=True, width="stretch")
        st.caption("[ ] = 30일 블록 부트스트랩 95% 구간. 3·5일에서도 B2 > B1 > B0.")
    with v2:
        st.markdown("#### 모델 비교 (PR-AUC, 5일, 테스트)")
        st.dataframe(pd.DataFrame({
            "모델": ["로지스틱 수온 (B2) ★", "로지스틱 + 기상", "로지스틱 + 기상 + 상대 지점", "트리(HGB) + 기상"],
            "변수": [7, 22, 27, 22], "울산": [0.344, 0.322, 0.313, 0.237], "울릉도": [0.295, 0.302, 0.249, 0.255],
            "크기": ["1.8 KB", "2.5 KB", "2.8 KB", "582 KB"], "1행 추론": ["0.9 ms", "1.0 ms", "1.0 ms", "3.4 ms"]}),
            hide_index=True, width="stretch")
        st.caption("Q1 기상 변수·Q3 상대 지점: 전진 검증 짝지은 부트스트랩 12개 비교 모두 95% 구간이 0을 포함 → 차이 없음.")

    v3, v4 = st.columns(2)
    with v3:
        st.markdown("#### 확률 보정 (보정 2015–2020 → 검증 2021–2026)")
        st.dataframe(pd.DataFrame({
            "지점": ["울산"] * 3 + ["울릉도"] * 3, "h": [3, 5, 7] * 2, "방식": ["Platt"] * 3 + ["isotonic"] * 3,
            "BSS 원본": ["+0.070", "+0.067", "+0.064", "+0.090", "+0.073", "+0.068"],
            "BSS 보정": ["+0.099", "+0.113", "+0.126", "+0.087", "+0.063", "+0.054"]}), hide_index=True, width="stretch")
        st.caption("원래 로지스틱은 확률을 절반 수준으로 과소 추정합니다(학습 양성 2.5% vs 최근 14–19%).")
    with v4:
        st.markdown("#### 누수 점검 (실제 데이터)")
        st.dataframe(pd.DataFrame({
            "점검": ["입력에 미래 정보가 있나", "평년에 테스트 기간이 들어갔나", "이미 열파인 날이 학습에 있나", "분할이 시간순인가"],
            "방법": ["T 이후 자료를 바꾸고 피처 재계산 (약 1,250만 칸)", "2021년 이후 수온 +5℃ 후 평년 재계산", "예측 대상 중 열파 기간인 날", "분할 연도·전진 검증 규칙"],
            "결과": ["어긋난 칸 0", "변화 0℃", "0일", "통과"]}), hide_index=True, width="stretch")
        st.caption("분할: 학습 1995–2014 · 검증 2015–2020 · 테스트 2021–2026 (평년과 겹치지 않게). 랜덤 분할 없음.")

# ---------------------------------------------------------------- 한계
with tab_lim:
    st.markdown(f"""
#### 무엇을 예측하나
오늘 열파가 아닐 때 **앞으로 3·5·7일 안에 새 해양열파가 시작될 확률**입니다.
해양열파는 1991–2020 평년 대비 날짜별 90백분위 임계값을 5일 이상 연속으로 넘는 사건입니다(Hobday 등, 2016).
절대 수온이 아니라 평년 대비 기준이라 봄·가을·겨울의 이상 고수온도 잡습니다. 열파일의 88–94%는 28℃ 미만입니다.

**쓰는 사람** — 울릉군·울산시 수산 담당자. 이번 주 예찰을 강화하고 어업인에게 주의 안내를 보낼지 정합니다.
경보가 2–3번 중 1번 맞는 수준이라, 오경보 비용이 작은 판단에 맞춰 설계했습니다.

#### 이럴 때는 확률을 그대로 믿으면 안 됩니다
| 조건 | 왜 | 화면에서 |
|---|---|---|
| 2021년 이후, 특히 2026년 | 평년이 낡아 경보가 거의 상시로 켜짐 | '평소의 몇 배'와 임계값까지 남은 온도를 함께 표시 |
| 울산 연안 | 격자가 연안에서 약 50km 밖, 여름 용승·냉수대가 안 보임 | 외해 기준 정보임을 표시 |
| 열파가 이미 진행 중인 날 | 예측 대상이 아님 | 단계를 '열파 진행 중'으로, 확률은 비움 |
| 울릉도 확률 0.3 이상 | isotonic 보정 상단이 약 0.34에서 포화 | 경보 문턱을 0.25로, 그래프에 상한선 |
| 학습 때 본 적 없는 수온 편차 | 로지스틱이 외삽 | ⚠️ 학습 범위 밖 경고 |
| 오늘 수온이 임계값 ±0.2℃ 안 | 잠정값이 확정되면서 초과 여부가 뒤집힐 수 있음 | ⚠️ 바뀔 수 있음 표시 |
| 위성 수온 지연 | OISST 잠정값은 2일 늦음 (확정값과 RMSE 0.16–0.19℃) | 기준일 표시, 3일 이상 늦으면 ⚠️ |

#### 이 모델이 보여 주는 것
"열파 가능성 정보가 며칠 일찍 도착한다"까지입니다. 양식 피해가 줄어든다는 것은 이 프로젝트로 보일 수 없고,
열파는 평년 대비 기준이라 생물이 위험한 수온이라는 뜻도 아닙니다. 울릉도 여름은 리드가 짧아(평균 2.7일)
"7일 전 예고"라고 말하면 안 됩니다. 놓친 열파는 겨울·봄(2–3월)에 몰려 있습니다.

**'평소' 확률 ({info['name']}, 1995–, 열파가 아닌 날)** — 3일 {sm['base_rate']['3']:.1%} · 5일 {sm['base_rate']['5']:.1%} · 7일 {sm['base_rate']['7']:.1%}

자료: NOAA OISST v2.1 (0.25°, 일) · 모델·검증: 팀 저장소 `해양열파/mhw_01` (브랜치 b-week5-7) · 최종 보고서 2026-11-17
""")
