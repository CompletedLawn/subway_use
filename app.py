import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# 1. 상수 및 호선 색상 정의
# ==============================================================================
LINE_COLORS = {
    "1호선": "#0052A4",
    "2호선": "#00A84D",
    "3호선": "#EF7C1C",
    "4호선": "#00A5DE",
    "5호선": "#996CAC",
    "6호선": "#CD7C2F",
    "7호선": "#747F00",
    "8호선": "#E6186C",
    "9호선": "#BDB092",
    "9호선2~3단계": "#BDB092",
    "9호선2단계": "#BDB092",
    "공항철도 1호선": "#0090D2",
    "경의선": "#77C4A3",
    "중앙선": "#77C4A3",
    "분당선": "#F5A200",
    "수인선": "#F5A200",
    "신림선": "#6789CA",
    "우이신설선": "#B0CE18",
    "경춘선": "#0C8E72",
    "경강선": "#003DA5",
    "서해선": "#81A914",
}

HOURS_ORDER = [
    "04시-05시", "05시-06시", "06시-07시", "07시-08시", "08시-09시", "09시-10시",
    "10시-11시", "11시-12시", "12시-13시", "13시-14시", "14시-15시", "15시-16시",
    "16시-17시", "17시-18시", "18시-19시", "19시-20시", "20시-21시", "21시-22시",
    "22시-23시", "23시-24시", "00시-01시", "01시-02시", "02시-03시", "03시-04시",
]

DEFAULT_FILENAMES = [
    "subway_data.csv.gz",
    "서울시 지하철 호선별 역별 시간대별 승하차 인원 정보.csv",
    "subway_time.csv",
]


# ==============================================================================
# 2. 데이터 탐색 · 로드 · 전처리 함수
# ==============================================================================
def find_default_dataset() -> str | None:
    """저장소 루트 또는 data/ 폴더에서 기본 데이터 파일 경로를 탐색합니다."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    search_dirs = [base_dir, os.path.join(base_dir, "data"), ".", "data"]

    for directory in search_dirs:
        for fname in DEFAULT_FILENAMES:
            candidate = os.path.join(directory, fname)
            if os.path.exists(candidate):
                return candidate
    return None


def _read_csv_auto(source) -> pd.DataFrame:
    """gzip 여부 및 한글 인코딩(cp949, euc-kr, utf-8-sig, utf-8)을 자동 처리합니다."""
    filename = getattr(source, "name", str(source))
    is_gzip = filename.lower().endswith(".gz")

    last_err = None
    for enc in ("utf-8-sig", "cp949", "euc-kr", "utf-8"):
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            return pd.read_csv(
                source,
                encoding=enc,
                compression="gzip" if is_gzip else "infer",
            )
        except Exception as e:
            last_err = e
    raise ValueError(f"데이터 파일을 읽을 수 없습니다. 마지막 오류: {last_err}")


@st.cache_data(show_spinner="지하철 데이터를 불러오고 전처리하는 중...")
def load_and_preprocess(source) -> pd.DataFrame:
    """원본 데이터를 로드하여 중복 행 집계 및 파생 지표를 계산합니다."""
    df = _read_csv_auto(source)

    if "작업일자" in df.columns:
        df = df.drop(columns=["작업일자"])

    df["사용월_정수"] = df["사용월"].astype("int32")
    df["사용월_표시"] = (
        df["사용월_정수"].astype(str).str[:4] + "-" + df["사용월_정수"].astype(str).str[4:6]
    )
    df["호선명"] = df["호선명"].astype(str).str.strip()
    df["지하철역"] = df["지하철역"].astype(str).str.strip()

    ride_cols = [f"{h} 승차인원" for h in HOURS_ORDER if f"{h} 승차인원" in df.columns]
    alight_cols = [f"{h} 하차인원" for h in HOURS_ORDER if f"{h} 하차인원" in df.columns]
    num_cols = ride_cols + alight_cols

    # 동일 (사용월, 호선명, 지하철역) 중복 행 합산
    group_keys = ["사용월_정수", "사용월_표시", "호선명", "지하철역"]
    df = df.groupby(group_keys, as_index=False)[num_cols].sum()

    # 메모리 절약(Streamlit Cloud 1GB RAM 환경 최적화)을 위해 int32 변환
    for col in num_cols:
        df[col] = df[col].astype("int32")

    # 파생 지표 계산
    df["총_승차"] = df[ride_cols].sum(axis=1).astype("int32")
    df["총_하차"] = df[alight_cols].sum(axis=1).astype("int32")
    df["총_유동인구"] = (df["총_승차"] + df["총_하차"]).astype("int32")

    # 출근 시간대 (07~09시)
    df["출근_승차"] = (df["07시-08시 승차인원"] + df["08시-09시 승차인원"]).astype("int32")
    df["출근_하차"] = (df["07시-08시 하차인원"] + df["08시-09시 하차인원"]).astype("int32")
    df["출근_합계"] = (df["출근_승차"] + df["출근_하차"]).astype("int32")

    # 퇴근 시간대 (18~20시)
    df["퇴근_승차"] = (df["18시-19시 승차인원"] + df["19시-20시 승차인원"]).astype("int32")
    df["퇴근_하차"] = (df["18시-19시 하차인원"] + df["19시-20시 하차인원"]).astype("int32")
    df["퇴근_합계"] = (df["퇴근_승차
