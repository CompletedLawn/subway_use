import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

LINE_COLORS = {
    "1호선": "#0052A4", "2호선": "#00A84D", "3호선": "#EF7C1C", "4호선": "#00A5DE",
    "5호선": "#996CAC", "6호선": "#CD7C2F", "7호선": "#747F00", "8호선": "#E6186C",
    "9호선": "#BDB092", "9호선2~3단계": "#BDB092", "9호선2단계": "#BDB092",
    "공항철도 1호선": "#0090D2", "경의선": "#77C4A3", "중앙선": "#77C4A3",
    "분당선": "#F5A200", "수인선": "#F5A200", "신림선": "#6789CA",
    "우이신설선": "#B0CE18", "경춘선": "#0C8E72", "경강선": "#003DA5", "서해선": "#81A914",
}

HOURS = [
    "04시-05시", "05시-06시", "06시-07시", "07시-08시", "08시-09시", "09시-10시",
    "10시-11시", "11시-12시", "12시-13시", "13시-14시", "14시-15시", "15시-16시",
    "16시-17시", "17시-18시", "18시-19시", "19시-20시", "20시-21시", "21시-22시",
    "22시-23시", "23시-24시", "00시-01시", "01시-02시", "02시-03시", "03시-04시",
]

DEFAULT_FILES = [
    "subway_data.csv.gz",
    "서울시 지하철 호선별 역별 시간대별 승하차 인원 정보.csv",
    "subway_time.csv",
]


def find_dataset():
    base = os.path.dirname(os.path.abspath(__file__))
    for d in (base, os.path.join(base, "data"), ".", "data"):
        for f in DEFAULT_FILES:
            p = os.path.join(d, f)
            if os.path.exists(p):
                return p
    return None


@st.cache_data(show_spinner="데이터 불러오는 중...")
def load_data(source):
    fname = getattr(source, "name", str(source)).lower()
    comp = "gzip" if fname.endswith(".gz") else "infer"
    df = None
    for enc in ("utf-8-sig", "cp949", "euc-kr", "utf-8"):
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            df = pd.read_csv(source, encoding=enc, compression=comp)
            break
        except Exception:
            continue
    if df is None:
        raise ValueError("CSV 파일을 읽지 못했습니다.")

    df = df.drop(columns=["작업일자"], errors="ignore")
    df["사용월_정수"] = pd.to_numeric(df["사용월"], errors="coerce").fillna(0).astype("int32")
    s_mon = df["사용월_정수"].astype(str)
    df["사용월_표시"] = s_mon.str[:4] + "-" + s_mon.str[4:6]
    df["호선명"] = df["호선명"].astype(str).str.strip()
    df["지하철역"] = df["지하철역"].astype(str).str.strip()

    ride_cols = [f"{h} 승차인원" for h in HOURS if f"{h} 승차인원" in df.columns]
    alight_cols = [f"{h} 하차인원" for h in HOURS if f"{h} 하차인원" in df.columns]
    num_cols = ride_cols + alight_cols

    df = df.groupby(["사용월_정수", "사용월_표시", "호선명", "지하철역"], as_index=False)[num_cols].sum()
    for c in num_cols:
        df[c] = df[c].astype("int32")

    df["총_승차"] = df[ride_cols].sum(axis=1).astype("int32")
    df["총_하차"] = df[alight_cols].sum(axis=1).astype("int32")
    df["총_유동인구"] = (df["총_승차"] + df["총_하차"]).astype("int32")

    df["출근_승차"] = (df["07시-08시 승차인원"] + df["08시-09시 승차인원"]).astype("int32")
    df["출근_하차"] = (df["07시-08시 하차인원"] + df["08시-09시 하차인원"]).astype("int32")
    df["출근_합계"] = (df["출근_승차"] + df["출근_하차"]).astype("int32")

    df["퇴근_승차"] = (df["18시-19시 승차인원"] + df["19시-20시 승차인원"]).astype("int32")
    df["퇴근_하차"] = (df["18시-19시 하차인원"] + df["19시-20시 하차인원"]).astype("int32")
    df["퇴근_합계"] = (df["퇴근_승차"] + df["퇴근_하차"]).astype("int32")

    df["심야_승차"] = (df["23시-24시 승차인원"] + df["00시-01시 승차인원"]).astype("int32")
    df["심야_하차"] = (df["23시-24시 하차인원"] + df["00시-01시 하차인원"]).astype("int32")
    df["심야_합계"] = (df["심야_승차"] + df["심야_하차"]).astype("int32")

    denom = (df["출근_하차"] + df["출근_승차"]).to_numpy(dtype="float64")
    diff = (df["출근_하차"] - df["출근_승차"]).to_numpy(dtype="float64")
    df["역_성격지수"] = np.where(denom > 0, diff / np.where(denom > 0, denom, 1.0), 0.0).astype("float64")
    df["역_유형"] = np.select(
        [df["역_성격지수"] >= 0.2, df["역_성격지수"] <= -0.2],
        ["업무지구", "주거지구"],
        default="복합지구",
    )
    df["역_라벨"] = df["지하철역"] + " (" + df["호선명"] + ")"
    return df


def make_hourly_df(row):
    return pd.DataFrame([
        {
            "시간대": h.split("-")[0],
            "시간대_전체": h,
            "승차": int(row.get(f"{h} 승차인원", 0)),
            "하차": int(row.get(f"{h} 하차인원", 0)),
        }
        for h in HOURS
    ])


st.set_page_config(page_title="서울 지하철 승하차 분석", page_icon="🚇", layout="wide")
st.title("🚇 서울시 지하철 시간대별 승하차 분석 대시보드")
st.caption("공공데이터(서울열린데이터광장) 기반 역별 유동인구 · 지옥철 랭킹 · 업무/주거지구 분석")

with st.sidebar:
    st.header("⚙️ 데이터 및 필터")
    uploaded = st.file_uploader("CSV / CSV.GZ 업로드 (선택)", type=["csv", "gz"])
    if uploaded is not None:
        source = uploaded
    else:
        source = find_dataset()
        if source is None:
            st.warning("기본 데이터 파일이 없습니다. 위에서 CSV 또는 CSV.GZ 파일을 올려주세요.")
            st.stop()
        st.success(f"로드 완료: `{os.path.basename(source)}`")

df_all = load_data(source)

with st.sidebar:
    months = (
        df_all[["사용월_정수", "사용월_표시"]]
        .drop_duplicates()
        .sort_values("사용월_정수", ascending=False)["사용월_표시"]
        .tolist()
    )
    sel_month = st.selectbox("기준 월", months, index=0)
    df_month = df_all[df_all["사용월_표시"] == sel_month]
    all_lines = sorted(df_month["호선명"].unique().tolist())

    if st.checkbox("전체 호선 선택", value=True):
        sel_lines = all_lines
    else:
        defaults = [x for x in ["1호선", "2호선", "3호선", "4호선", "9호선"] if x in all_lines]
        sel_lines = st.multiselect("호선 선택", all_lines, default=defaults or all_lines[:5])

if not sel_lines:
    st.warning("최소 1개 이상의 호선을 선택해주세요.")
    st.stop()

df_cur = df_month[df_month["호선명"].isin(sel_lines)].copy()
top_st = df_cur.sort_values("총_유동인구", ascending=False).iloc[0]
top_cm = df_cur.sort_values("출근_합계", ascending=False).iloc[0]

k1, k2, k3, k4 = st.columns(4)
k1.metric("분석 역 수", f"{len(df_cur):,}개")
k2.metric("월 총 승하차", f"{int(df_cur['총_유동인구'].sum()):,}명")
k3.metric("최다 유동인구 역", top_st["지하철역"], f"{top_st['호선명']} · {int(top_st['총_유동인구']):,}명")
k4.metric("출근(07~09시) 1위", top_cm["지하철역"], f"{top_cm['호선명']} · {int(top_cm['출근_합계']):,}명")
st.divider()

tab1, tab2, tab3 = st.tabs(["📈 1. 역별 시간대 분석", "🔥 2. 지옥철 TOP 10", "🏢 3. 주거지 vs 업무지구"])

with tab1:
    st_list = df_cur.sort_values("총_유동인구", ascending=False)["역_라벨"].tolist()
    sel_st = st.selectbox("역 검색 및 선택", st_list, index=0)
    row = df_cur[df_cur["역_라벨"] == sel_st].iloc[0]
    hdf = make_hourly_df(row)
    pr = hdf.sort_values("승차", ascending=False).iloc[0]
    pa = hdf.sort_values("하차", ascending=False).iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("월 총 유동인구", f"{int(row['총_유동인구']):,}명")
    c2.metric("승차 피크", pr["시간대_전체"], f"{pr['승차']:,}명")
    c3.metric("하차 피크", pa["시간대_전체"], f"{pa['하차']:,}명")
    c4.metric("역 성격 지수", f"{float(row['역_성격지수']):+.2f}", row["역_유형"])

    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=hdf["시간대"], y=hdf["승차"], mode="lines+markers", name="승차", line=dict(color="#1f77b4", width=3)))
    fig1.add_trace(go.Scatter(x=hdf["시간대"], y=hdf["하차"], mode="lines+markers", name="하차", line=dict(color="#ff7f0e", width=3)))
    fig1.add_vrect(x0="07시", x1="09시", fillcolor="rgba(255,99,71,0.12)", layer="below", line_width=0, annotation_text="출근", annotation_position="top left")
    fig1.add_vrect(x0="18시", x1="20시", fillcolor="rgba(65,105,225,0.12)", layer="below", line_width=0, annotation_text="퇴근", annotation_position="top left")
    fig1.update_layout(title=f"{sel_st} 시간대별 승하차 ({sel_month})", xaxis_title="시간대", yaxis_title="인원(명)", hovermode="x unified", height=420)
    st.plotly_chart(fig1, use_container_width=True)

    hist = df_all[(df_all["호선명"] == row["호선명"]) & (df_all["지하철역"] == row["지하철역"])].sort_values("사용월_정수")
    if len(hist) > 1:
        with st.expander("📅 장기 월별 유동인구 추이"):
            fig_h = px.area(hist, x="사용월_표시", y="총_유동인구", labels={"사용월_표시": "사용월", "총_유동인구": "유동인구(명)"})
            fig_h.update_traces(line_color=LINE_COLORS.get(row["호선명"], "#0052A4"))
            fig_h.update_layout(height=300)
            st.plotly_chart(fig_h, use_container_width=True)

with tab2:
    o1, o2, o3 = st.columns([2, 2, 1])
    slot = o1.radio("시간대", ["출근 (07~09시)", "퇴근 (18~20시)", "심야 (23~01시)", "일 전체"], horizontal=True)
    kind = o2.radio("기준", ["승하차 합계", "승차", "하차"], horizontal=True)
    top_n = o3.slider("개수", 5, 20, 10, 5)

    prefix = {"출근 (07~09시)": "출근", "퇴근 (18~20시)": "퇴근", "심야 (23~01시)": "심야", "일 전체": "총"}[slot]
    suffix = {"승하차 합계": "유동인구" if prefix == "총" else "합계", "승차": "승차", "하차": "하차"}[kind]
    tcol = f"{prefix}_{suffix}"

    top_df = df_cur.sort_values(tcol, ascending=False).head(top_n).sort_values(tcol, ascending=True)
    fig2 = px.bar(
        top_df, x=tcol, y="역_라벨", color="호선명", color_discrete_map=LINE_COLORS,
        orientation="h", text=tcol, title=f"{sel_month} {slot} {kind} TOP {top_n}",
        labels={tcol: "인원(명)", "역_라벨": ""},
    )
    fig2.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig2.update_layout(height=max(420, top_n * 35), xaxis=dict(range=[0, max(1, int(top_df[tcol].max())) * 1.15]))
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("📋 상세 표 보기"):
        tbl = top_df.sort_values(tcol, ascending=False)[["호선명", "지하철역", "출근_승차", "출근_하차", "퇴근_승차", "퇴근_하차", "총_유동인구"]].reset_index(drop=True)
        tbl.index += 1
        st.dataframe(tbl, use_container_width=True)

with tab3:
    st.markdown("**출근(07~09시) 승차(주거지) vs 하차(업무지구)** — 대각선 위쪽(빨강)은 업무지구, 아래쪽(파랑)은 주거지구입니다.")
    max_v = max(10000, int(df_cur["출근_합계"].quantile(0.9)))
    def_v = min(max_v, int(df_cur["출근_합계"].median()))
    min_cm = st.slider("최소 출근 유동인구 필터", 0, max_v, def_v, 10000)
    sdf = df_cur[df_cur["출근_합계"] >= min_cm].copy()

    if sdf.empty:
        st.info("조건에 맞는 역이 없습니다. 슬라이더 값을 낮춰보세요.")
    else:
        lim = max(1, int(max(sdf["출근_승차"].max(), sdf["출근_하차"].max()))) * 1.05
        fig3 = px.scatter(
            sdf, x="출근_승차", y="출근_하차", size="총_유동인구", color="역_성격지수",
            color_continuous_scale="RdBu_r", range_color=[-1, 1], hover_name="역_라벨",
            hover_data={"출근_승차": ":,", "출근_하차": ":,", "총_유동인구": ":,", "역_성격지수": ":.2f", "역_유형": True},
            labels={"출근_승차": "출근 승차 (주거지)", "출근_하차": "출근 하차 (업무지구)", "역_성격지수": "성격지수"},
            title=f"{sel_month} 지하철역 성격 분포", height=520,
        )
        fig3.add_shape(type="line", x0=0, y0=0, x1=lim, y1=lim, line=dict(color="gray", width=1.5, dash="dash"))
        fig3.update_layout(xaxis=dict(range=[0, lim]), yaxis=dict(range=[0, lim]))
        st.plotly_chart(fig3, use_container_width=True)

        cl, cr = st.columns(2)
        with cl:
            st.subheader("🏢 대표 업무지구 TOP 5")
            o5 = sdf.sort_values("역_성격지수", ascending=False).head(5)[["역_라벨", "출근_하차", "출근_승차", "역_성격지수"]].reset_index(drop=True)
            o5.index += 1
            st.dataframe(o5, use_container_width=True)
        with cr:
            st.subheader("🏠 대표 주거지구 TOP 5")
            r5 = sdf.sort_values("역_성격지수", ascending=True).head(5)[["역_라벨", "출근_승차", "출근_하차", "역_성격지수"]].reset_index(drop=True)
            r5.index += 1
            st.dataframe(r5, use_container_width=True)
# === END OF APP ===
