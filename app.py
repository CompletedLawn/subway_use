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
k3.metric("최다 유동인구 역", top_st["지하철역"], f"{top_st['
