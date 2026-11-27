"""해양열파 시작 예측 — 울릉도·울산

최종 보고서(2026-11-17) 11장 "앱에 넘기는 것"을 그대로 화면으로 옮긴다.
  - 모델: final_ulsan.joblib (Platt) · final_ulleungdo.joblib (isotonic), scikit-learn 1.9.1
  - 입력: OISST 잠정값으로 만든 수온 7개 변수 · 기본 표시는 7일 예측
  - 화면 숫자: 7장 경보 문턱과 "N번 중 1번", 관측일과 받아온 시각, 9장 한계
  - 재현 모드: 2024-08 울산 · 2024-08 울릉도 등 (showcase_events_real.csv)
실행: streamlit run app.py
"""
import datetime as dt

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import core
import sources

st.set_page_config(page_title="해양열파 시작 예측 — 울릉도·울산", page_icon="🌊", layout="wide")
META = core.meta()


@st.cache_resource
def model_of(site):
    return core.load_model(site)


@st.cache_data(ttl=3600, show_spinner="위성 수온(OISST 잠정값)을 받는 중…")
def realtime(site):
    lat, lon = core.SITES[site]["grid"]
    return sources.fetch_oisst(lat, lon), sources.now_kst()


def sst_chart(f, mark=None):
    d = f[["sst", "clim", "thresh"]].rename(columns={"sst": "수온", "clim": "평년", "thresh": "임계값(90%)"})
    long = d.reset_index(names="date").melt("date", var_name="선", value_name="℃").dropna()
    dom = ["수온", "평년", "임계값(90%)"]
    ch = alt.Chart(long).mark_line().encode(
        x=alt.X("date:T", title=None), y=alt.Y("℃:Q", scale=alt.Scale(zero=False), title="수온 (℃)"),
        color=alt.Color("선:N", scale=alt.Scale(domain=dom, range=["#1f4e79", "#9e9e9e", "#C0392B"]), legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("선:N", scale=alt.Scale(domain=dom, range=[[1, 0], [4, 3], [1, 0]]), legend=None),
        tooltip=[alt.Tooltip("date:T", title="날짜"), "선:N", alt.Tooltip("℃:Q", format=".2f")])
    hot = f[f["exceed_run"] >= 1]
    layers = []
    if len(hot):
        band = pd.DataFrame({"start": hot.index, "end": hot.index + pd.Timedelta(days=1)})
        layers.append(alt.Chart(band).mark_rect(opacity=0.12, color=core.COLOR["열파 진행 중"]).encode(x="start:T", x2="end:T"))
    layers.append(ch)
    if mark is not None:
        layers.append(alt.Chart(pd.DataFrame({"t": [mark]})).mark_rule(color="#333", strokeDash=[2, 2]).encode(x="t:T"))
    return alt.layer(*layers).properties(height=250)


def prob_chart(p, site, mark=None, cap=None):
    rows = []
    for h in (3, 5, 7):
        s = p[f"p{h}"]
        rows.append(pd.DataFrame({"date": s.index, "확률": s.values, "기간": f"{h}일", "seg": s.isna().cumsum().values}))
    long = pd.concat(rows).dropna(subset=["확률"])
    layers = [alt.Chart(long).mark_line(point=alt.OverlayMarkDef(size=10)).encode(
        x=alt.X("date:T", title=None), y=alt.Y("확률:Q", axis=alt.Axis(format="%"), title="h일 안 시작 확률"),
        color=alt.Color("기간:N", scale=alt.Scale(domain=["3일", "5일", "7일"], range=["#bcd7ec", "#6baed6", "#08519c"]),
                        legend=alt.Legend(orient="top", title=None)), detail="seg:N",
        tooltip=[alt.Tooltip("date:T", title="날짜"), "기간:N", alt.Tooltip("확률:Q", format=".1%")])]
    for name, s in core.STAGE[site].items():
        layers.append(alt.Chart(pd.DataFrame({"y": [s["t"]], "l": [f"{name} {s['t']:.2f}"]}))
                      .mark_rule(color=core.COLOR[name], strokeDash=[5, 3]).encode(y="y:Q", tooltip="l:N"))
    if cap:
        layers.append(alt.Chart(pd.DataFrame({"y": [cap], "l": [f"보정 상한 {cap:.2f}"]}))
                      .mark_rule(color="#999", strokeDash=[1, 3]).encode(y="y:Q", tooltip="l:N"))
    if mark is not None:
        layers.append(alt.Chart(pd.DataFrame({"t": [mark]})).mark_rule(color="#333", strokeDash=[2, 2]).encode(x="t:T"))
    return alt.layer(*layers).properties(height=220)


def banner(j, when):
    c = core.COLOR[j["stage"]]
    st.markdown(f"<div style='border-left:6px solid {c};padding:10px 16px;background:{c}14;border-radius:4px'>"
                f"<span style='color:{c};font-weight:700;font-size:1.35rem'>{j['stage']}</span>"
                f"<span style='margin-left:12px;font-size:1.05rem'>{j['text']}</span>"
                f"<div style='color:#666;font-size:.85rem;margin-top:4px'>{when}</div></div>", unsafe_allow_html=True)
    for n in j["notes"]:
        st.warning(n, icon="⚠️")


# ---------------------------------------------------------------- 사이드바
with st.sidebar:
    st.header("🌊 해양열파 시작 예측")
    site = st.radio("지점", list(core.SITES), format_func=lambda s: core.SITES[s]["name"], horizontal=True)
    info, m = core.SITES[site], META[site]
    st.caption(info["note"])
    st.markdown("**단계 (7일 예측, 2016–2026 전진 검증)**")
    st.dataframe(pd.DataFrame([{"단계": k, "문턱": f"≥ {v['t']:.2f}", "N번 중 1번": f"{v['one_in']}번", "탐지": v["detect"], "연 경보일": f"{v['days']}일"}
                               for k, v in core.STAGE[site].items()]), hide_index=True, width="stretch")
    st.caption(f"모델: 수온 7개 변수 로지스틱 + {'Platt' if m['cal_method'] == 'platt' else 'isotonic'} 보정 · "
               f"학습 1995–{m['trained_through'][:4]} · 보정 {m['calibrated_on'].replace('~', '–')}")

model = model_of(site)
clim = core.load_clim(site)
cap = m["p7_cap"]
tab_now, tab_case, tab_lim = st.tabs(["📡 지금", "⏪ 재현 사례", "ℹ️ 믿으면 안 되는 조건"])

# ---------------------------------------------------------------- 지금
with tab_now:
    try:
        sst, got = realtime(site)
    except sources.SourceError as e:
        st.error(f"{e}. 잠시 뒤 새로고침하세요.")
        st.stop()
    f = core.features(sst, clim)
    p = core.predict(f, model)
    last = f["sst"].last_valid_index()
    if last is None:
        st.error("최근 100일 수온이 모두 비어 있어 판정할 수 없습니다.")
        st.stop()
    lag = (dt.date.today() - last.date()).days
    row, pr = f.loc[last], p.loc[last]
    banner(core.judge(row, pr, site, m), f"{info['name']} · 위성 수온 관측일 {last:%Y-%m-%d} ({lag}일 전 값) · 받아온 시각 {got:%m-%d %H:%M} KST")
    if lag >= 3:
        st.caption(f"⚠️ 위성 수온이 {lag}일 늦습니다. 예측의 실제 여유가 그만큼 줄어듭니다.")

    c = st.columns(3)
    c[0].metric("수온", f"{row['sst']:.2f}℃")
    c[1].metric("평년 대비", f"{row['sst_anom']:+.2f}℃")
    g = row["gap_to_thresh"]
    c[2].metric("임계값까지 남은 온도", f"{g:.2f}℃" if g > 0 else f"{-g:.2f}℃ 초과")
    c = st.columns(3)
    for i, h in enumerate((7, 5, 3)):
        v = pr[f"p{h}"]
        if row["exceed_run"] >= 5:
            c[i].metric(f"{h}일 안 시작", "열파 중")
        else:
            br = m["base_rate"][str(h)]
            c[i].metric(f"{h}일 안 시작" + (" (기본)" if h == 7 else ""), "—" if pd.isna(v) else f"{v:.0%}",
                        None if pd.isna(v) else f"평소의 {v / br:.1f}배", delta_color="off")
    st.caption("기본은 7일 예측입니다. 위성이 2일 늦어 3일 예측의 실제 여유는 하루뿐입니다 (보고서 8장)."
               + (f" 울릉도 확률은 보정 상한 때문에 {cap:.2f}를 거의 넘지 않습니다." if cap else ""))

    win = f.index >= last - pd.Timedelta(days=60)
    a, b = st.columns(2)
    with a:
        st.markdown("##### 최근 60일 수온 · 평년 · 임계값")
        st.altair_chart(sst_chart(f.loc[win]), width="stretch")
        st.caption("보라 띠 = 임계값을 넘은 날. 5일 이상 이어지면 열파입니다.")
    with b:
        st.markdown("##### 3·5·7일 안 시작 확률")
        ps = p.loc[win].copy()
        ps.loc[f.loc[win, "exceed_run"] >= 1] = np.nan
        st.altair_chart(prob_chart(ps, site, cap=cap), width="stretch")
        st.caption("임계값을 넘은 날은 예측 대상이 아니라 비웁니다. 점선 = 주의·경보 문턱.")

# ---------------------------------------------------------------- 재현
with tab_case:
    cases = core.load_cases()
    cs = cases[cases.site == site]
    keys = list(dict.fromkeys(cs["case"]))
    lab = {k: "{1} 시작 · {3}일 · 최대 +{4}℃".format(*k.split("|")) for k in keys}
    default = next((i for i, k in enumerate(keys) if k.split("|")[1].startswith("2024-08")), 0)
    k = st.selectbox("사례 (보고서 재현 사례)", keys, index=default, format_func=lab.get)
    w = cs[cs["case"] == k].set_index("date")
    on = pd.Timestamp(k.split("|")[1])
    pre = w.loc[on - pd.Timedelta(days=14): on - pd.Timedelta(days=1), "p7"].dropna()
    first = lambda t: (on - pre[pre >= t].index.min()).days if (pre >= t).any() else None  # noqa: E731
    S = core.STAGE[site]
    fw, fa = first(S["주의"]["t"]), first(S["경보"]["t"])
    hot = (w.loc[on:, "sst"] >= 28).astype(int)
    r28 = hot.groupby((hot != hot.shift()).cumsum()).cumsum()
    t28 = r28[r28 >= 3].index.min() if (r28 >= 3).any() else None
    pb = w["p7"].get(on - pd.Timedelta(days=1), np.nan)
    c = st.columns(4)
    c[0].metric("첫 주의 (시작 전 14일 안)", f"{fw}일 전" if fw else "없음")
    c[1].metric("첫 경보", f"{fa}일 전" if fa else "없음")
    c[2].metric("시작 전날 7일 확률", "—" if pd.isna(pb) else f"{pb:.0%}")
    c[3].metric("특보 기준(28℃ 3일) 도달", f"시작 +{(t28 - on).days}일" if t28 is not None else "도달 안 함",
                help="고수온 특보 기준을 같은 위성 수온에 적용한 날. 실제 발령일과의 비교가 아닙니다 (보고서 8장)")
    st.altair_chart(sst_chart(w, mark=on), width="stretch")
    st.altair_chart(prob_chart(w[["p3", "p5", "p7"]], site, mark=on, cap=cap), width="stretch")
    st.caption("이 확률은 그해 이전 자료로만 학습한 모델이 그때 냈을 값입니다(y년 = 1995~y−2 학습 + 2015~y−1 보정). "
               "시작 전 14일 내내 경보가 켜져 있던 사례는 '일찍 예측했다'가 아니라 '계속 켜져 있었다'에 가깝습니다 (보고서 7장).")

# ---------------------------------------------------------------- 한계
with tab_lim:
    st.markdown(f"""
#### 무엇을 예측하나
오늘 열파가 아닐 때 **앞으로 3·5·7일 안에 새 해양열파가 시작될 확률**입니다.
열파는 1991–2020 평년의 날짜별 90백분위 임계값을 5일 이상 넘는 사건입니다 (Hobday 등, 2016).

**쓰는 사람** — 울릉군·울산시 수산 담당자. 이번 주 예찰을 강화하고 어업인에게 주의 안내를 보낼지 정합니다.
경보는 2–3번 중 1번 맞는 수준이라 오경보 비용이 작은 판단에 맞춰 썼습니다.

#### 이럴 때는 확률을 그대로 믿으면 안 됩니다 (보고서 9장)
| 조건 | 왜 | 화면에서 |
|---|---|---|
| 2021년 이후, 특히 2026년 | 평년이 낡아 경보가 거의 상시로 켜짐 | '평소의 몇 배'와 임계값까지 남은 온도를 함께 표시 |
| 울산 연안 | 수온은 연안에서 약 50km 밖 격자 값, 여름 용승·냉수대가 안 보임 | 외해 기준 정보임을 표시 |
| 열파가 이미 진행 중인 날 | 예측 대상이 아님 | 며칠째인지와 평년 대비 온도를 표시 |
| 울릉도 확률 0.3 이상 | 보정 상단이 0.34에서 포화 | 경보 문턱 0.25, 그래프에 상한선 |
| 학습 때 본 적 없는 수온 편차 | 로지스틱이 외삽 | ⚠️ 경고 |
| 오늘 수온이 임계값 ±0.2℃ 안 | 잠정값이 확정되면서 초과 여부가 바뀔 수 있음 | ⚠️ "바뀔 수 있음" |

이 모델이 보여 주는 것은 "열파 가능성 정보가 며칠 일찍 도착한다"까지입니다. 양식 피해가 줄어든다는 것은 보일 수 없고,
열파는 평년 대비 기준이라 생물이 위험한 수온이라는 뜻도 아닙니다. 울릉도 여름은 리드가 짧아(평균 2.7일) "7일 전 예고"라고 말하면 안 됩니다.

**'평소' 확률 ({info['name']}, 1995–, 열파가 아닌 날)** — 3일 {m['base_rate']['3']:.1%} · 5일 {m['base_rate']['5']:.1%} · 7일 {m['base_rate']['7']:.1%}
""")
