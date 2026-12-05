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
    for enc in ("utf-8-sig", "cp949",
