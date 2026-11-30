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
    df["퇴근_합계"] = (df["퇴근_승차"] + df["퇴근_하차"]).astype("int32")

    # 심야 시간대 (23~01시)
    df["심야_승차"] = (df["23시-24시 승차인원"] + df["00시-01시 승차인원"]).astype("int32")
    df["심야_하차"] = (df["23시-24시 하차인원"] + df["00시-01시 하차인원"]).astype("int32")
    df["심야_합계"] = (df["심야_승차"] + df["심야_하차"]).astype("int32")

    # 역 성격 지수: +1에 가까울수록 업무지구, -1에 가까울수록 주거지구
    denom = (df["출근_하차"] + df["출근_승차"]).astype("float64")
    df["역_성격지수"] = ((df["출근_하차"] - df["출근_승차"]) / denom.replace(0, pd.NA)).fillna(0.0)

    def classify_station(idx: float) -> str:
        if idx >= 0.2:
            return "업무지구"
        if idx <= -0.2:
            return "주거지구"
        return "복합지구"

    df["역_유형"] = df["역_성격지수"].apply(classify_station)
    df["역_라벨"] = df["지하철역"] + " (" + df["호선명"] + ")"

    return df


def extract_hourly_df(row: pd.Series) -> pd.DataFrame:
    """단일 역(Series)의 24시간 승하차 데이터를 시각화용 DataFrame으로 변환합니다."""
    records = []
    for h in HOURS_ORDER:
        ride_col = f"{h} 승차인원"
        alight_col = f"{h} 하차인원"
        ride = int(row[ride_col]) if ride_col in row else 0
        alight = int(row[alight_col]) if alight_col in row else 0
        records.append({
            "시간대": h.split("-")[0],
            "시간대_전체": h,
            "승차": ride,
            "하차": alight,
            "합계": ride + alight,
        })
    return pd.DataFrame(records)


# ==============================================================================
# 3. Streamlit UI 구성
# ==============================================================================
st.set_page_config(
    page_title="서울 지하철 승하차 분석 대시보드",
    page_icon="🚇",
    layout="wide",
)

st.title("🚇 서울시 지하철 시간대별 승하차 분석 대시보드")
st.caption("공공데이터(서울열린데이터광장) 기반 역별 유동인구 · 지옥철 랭킹 · 업무/주거지구 분석")

# --- 사이드바: 데이터 로드 ---
with st.sidebar:
    st.header("⚙️ 데이터 및 필터 설정")
    uploaded_file = st.file_uploader(
        "CSV 또는 CSV.GZ 파일 업로드 (선택)",
        type=["csv", "gz"],
        help="저장소에 기본 데이터 파일이 있으면 자동으로 불러오며, 새 파일을 올려 덮어쓸 수도 있습니다.",
    )

    if uploaded_file is not None:
        data_source = uploaded_file
    else:
        default_path = find_default_dataset()
        if default_path is None:
            st.warning(
                "저장소에서 기본 데이터 파일(`subway_data.csv.gz` 또는 원본 `.csv`)을 찾지 못했습니다. "
                "위 업로더로 파일을 직접 올려주세요."
            )
            st.stop()
        data_source = default_path
        st.success(f"기본 데이터 로드 완료: `{os.path.basename(default_path)}`")

df_all = load_and_preprocess(data_source)

# --- 사이드바: 기준 월 & 호선 필터 ---
with st.sidebar:
    months = (
        df_all[["사용월_정수", "사용월_표시"]]
        .drop_duplicates()
        .sort_values("사용월_정수", ascending=False)["사용월_표시"]
        .tolist()
    )
    selected_month = st.selectbox("기준 월 선택", options=months, index=0)

    df_month_all = df_all[df_all["사용월_표시"] == selected_month]
    available_lines = sorted(df_month_all["호선명"].unique().tolist())

    select_all_lines = st.checkbox("전체 호선 선택", value=True)
    if select_all_lines:
        selected_lines = available_lines
    else:
        default_lines = [l for l in ["1호선", "2호선", "3호선", "4호선", "9호선"] if l in available_lines]
        selected_lines = st.multiselect(
            "분석할 호선 선택",
            options=available_lines,
            default=default_lines or available_lines[:5],
        )

if not selected_lines:
    st.warning("최소 1개 이상의 호선을 선택해주세요.")
    st.stop()

df_filtered = df_month_all[df_month_all["호선명"].isin(selected_lines)].copy()

# --- 상단 요약 KPI ---
top_station_row = df_filtered.loc[df_filtered["총_유동인구"].idxmax()]
top_commute_row = df_filtered.loc[df_filtered["출근_합계"].idxmax()]

k1, k2, k3, k4 = st.columns(4)
k1.metric("분석 대상 역 수", f"{len(df_filtered):,}개")
k2.metric("선택 월 총 승하차 인원", f"{int(df_filtered['총_유동인구'].sum()):,}명")
k3.metric(
    "최다 유동인구 역",
    top_station_row["지하철역"],
    f"{top_station_row['호선명']} · {int(top_station_row['총_유동인구']):,}명",
)
k4.metric(
    "출근 피크(07~09시) 1위",
    top_commute_row["지하철역"],
    f"{top_commute_row['호선명']} · {int(top_commute_row['출근_합계']):,}명",
)

st.divider()

# --- 메인 탭 구성 ---
tab1, tab2, tab3 = st.tabs(
    ["📈 1. 역별 시간대 분석", "🔥 2. 지옥철 TOP 10 랭킹", "🏢 3. 주거지 vs 업무지구 맵"]
)

# ==============================================================================
# TAB 1: 역별 시간대 분석
# ==============================================================================
with tab1:
    station_options = (
        df_filtered.sort_values("총_유동인구", ascending=False)["역_라벨"].tolist()
    )
    selected_station_label = st.selectbox(
        "역 검색 및 선택 (유동인구 순 정렬)",
        options=station_options,
        index=0,
    )

    station_row = df_filtered[df_filtered["역_라벨"] == selected_station_label].iloc[0]
    hourly_df = extract_hourly_df(station_row)

    peak_ride = hourly_df.loc[hourly_df["승차"].idxmax()]
    peak_alight = hourly_df.loc[hourly_df["하차"].idxmax()]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("월 총 유동인구", f"{int(station_row['총_유동인구']):,}명")
    c2.metric("승차 피크 시간대", peak_ride["시간대_전체"], f"{peak_ride['승차']:,}명")
    c3.metric("하차 피크 시간대", peak_alight["시간대_전체"], f"{peak_alight['하차']:,}명")
    c4.metric(
        "역 성격 지수",
        f"{station_row['역_성격지수']:+.2f}",
        station_row["역_유형"],
    )

    fig_hourly = go.Figure()
    fig_hourly.add_trace(
        go.Scatter(
            x=hourly_df["시간대"],
            y=hourly_df["승차"],
            mode="lines+markers",
            name="승차 인원",
            line=dict(color="#1f77b4", width=3),
            hovertemplate="%{x} 승차: %{y:,}명<extra></extra>",
        )
    )
    fig_hourly.add_trace(
        go.Scatter(
            x=hourly_df["시간대"],
            y=hourly_df["하차"],
            mode="lines+markers",
            name="하차 인원",
            line=dict(color="#ff7f0e", width=3),
            hovertemplate="%{x} 하차: %{y:,}명<extra></extra>",
        )
    )

    fig_hourly.add_vrect(
        x0="07시", x1="09시", fillcolor="rgba(255, 99, 71, 0.12)",
        layer="below", line_width=0, annotation_text="출근 피크", annotation_position="top left"
    )
    fig_hourly.add_vrect(
        x0="18시", x1="20시", fillcolor="rgba(65, 105, 225, 0.12)",
        layer="below", line_width=0, annotation_text="퇴근 피크", annotation_position="top left"
    )

    fig_hourly.update_layout(
        title=f"{selected_station_label} 시간대별 승하차 추이 ({selected_month})",
        xaxis_title="시간대",
        yaxis_title="인원 수 (명)",
        hovermode="x unified",
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_hourly, use_container_width=True)

    hist_df = df_all[
        (df_all["호선명"] == station_row["호선명"])
        & (df_all["지하철역"] == station_row["지하철역"])
    ].sort_values("사용월_정수")

    if len(hist_df) > 1:
        with st.expander("📅 이 역의 장기 월별 유동인구 추이 보기"):
            fig_hist = px.area(
                hist_df,
                x="사용월_표시",
                y="총_유동인구",
                title=f"{selected_station_label} 월별 총 유동인구 변화",
                labels={"사용월_표시": "사용월", "총_유동인구": "총 유동인구(명)"},
            )
            fig_hist.update_traces(line_color=LINE_COLORS.get(station_row["호선명"], "#0052A4"))
            fig_hist.update_layout(height=320)
            st.plotly_chart(fig_hist, use_container_width=True)

# ==============================================================================
# TAB 2: 지옥철 TOP 10 랭킹
# ==============================================================================
with tab2:
    col_opt1, col_opt2, col_opt3 = st.columns([2, 2, 1])
    with col_opt1:
        time_slot = st.radio(
            "시간대 기준",
            options=["출근 (07~09시)", "퇴근 (18~20시)", "심야 (23~01시)", "일 전체"],
            horizontal=True,
        )
    with col_opt2:
        metric_type = st.radio(
            "집계 방식",
            options=["승하차 합계", "승차 기준", "하차 기준"],
            horizontal=True,
        )
    with col_opt3:
        top_n = st.slider("표시 개수", min_value=5, max_value=20, value=10, step=5)

    col_map = {
        ("출근 (07~09시)", "승하차 합계"): "출근_합계",
        ("출근 (07~09시)", "승차 기준"): "출근_승차",
        ("출근 (07~09시)", "하차 기준"): "출근_하차",
        ("퇴근 (18~20시)", "승하차 합계"): "퇴근_합계",
        ("퇴근 (18~20시)", "승차 기준"): "퇴근_승차",
        ("퇴근 (18~20시)", "하차 기준"): "퇴근_하차",
        ("심야 (23~01시)", "승하차 합계"): "심야_합계",
        ("심야 (23~01시)", "승차 기준"): "심야_승차",
        ("심야 (23~01시)", "하차 기준"): "심야_하차",
        ("일 전체", "승하차 합계"): "총_유동인구",
        ("일 전체", "승차 기준"): "총_승차",
        ("일 전체", "하차 기준"): "총_하차",
    }
    target_col = col_map[(time_slot, metric_type)]

    top_df = df_filtered.nlargest(top_n, target_col).sort_values(target_col, ascending=True)

    fig_bar = px.bar(
        top_df,
        x=target_col,
        y="역_라벨",
        color="호선명",
        color_discrete_map=LINE_COLORS,
        orientation="h",
        text=target_col,
        title=f"{selected_month} {time_slot} {metric_type} TOP {top_n}",
        labels={target_col: "인원 수 (명)", "역_라벨": "지하철역"},
    )
    fig_bar.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig_bar.update_layout(
        height=max(420, top_n * 35),
        xaxis=dict(range=[0, top_df[target_col].max() * 1.15]),
        yaxis_title="",
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    with st.expander("📋 순위 상세 데이터 보기"):
        display_df = top_df.sort_values(target_col, ascending=False)[
            ["호선명", "지하철역", "출근_승차", "출근_하차", "퇴근_승차", "퇴근_하차", "총_유동인구"]
        ].reset_index(drop=True)
        display_df.index = display_df.index + 1
        st.dataframe(display_df, use_container_width=True)

# ==============================================================================
# TAB 3: 주거지 vs 업무지구 맵
# ==============================================================================
with tab3:
    st.markdown(
        """
        **출근 시간대(07~09시) 승차(주거지 성격) vs 하차(업무지구 성격)** 비교입니다.
        - **대각선 위쪽(빨간색):** 아침에 내리는 사람이 압도적으로 많은 **업무지구** (강남, 가산디지털단지, 여의도 등)
        - **대각선 아래쪽(파란색):** 아침에 타는 사람이 압도적으로 많은 **주거지구** (신림, 까치산, 화곡 등)
        """
    )

    min_commute = st.slider(
        "최소 출근 유동인구 필터 (작은 역 제외용)",
        min_value=0,
        max_value=int(df_filtered["출근_합계"].quantile(0.9)),
        value=int(df_filtered["출근_합계"].median()),
        step=10000,
    )

    scatter_df = df_filtered[df_filtered["출근_합계"] >= min_commute].copy()

    if scatter_df.empty:
        st.info("조건을 만족하는 역이 없습니다. 슬라이더 값을 낮춰보세요.")
    else:
        max_axis = max(scatter_df["출근_승차"].max(), scatter_df["출근_하차"].max()) * 1.05

        fig_scatter = px.scatter(
            scatter_df,
            x="출근_승차",
            y="출근_하차",
            size="총_유동인구",
            color="역_성격지수",
            color_continuous_scale="RdBu_r",
            range_color=[-1, 1],
            hover_name="역_라벨",
            hover_data={
                "출근_승차": ":,",
                "출근_하차": ":,",
                "총_유동인구": ":,",
                "역_성격지수": ":.2f",
                "역_유형": True,
            },
            labels={
                "출근_승차": "출근 시간대 승차 인원 (주거지 성격)",
                "출근_하차": "출근 시간대 하차 인원 (업무지구 성격)",
                "역_성격지수": "성격 지수",
            },
            title=f"{selected_month} 서울 지하철역 성격 분포 (출근 07~09시 기준)",
            height=540,
        )

        fig_scatter.add_shape(
            type="line",
            x0=0, y0=0, x1=max_axis, y1=max_axis,
            line=dict(color="gray", width=1.5, dash="dash"),
        )
        fig_scatter.update_layout(
            xaxis=dict(range=[0, max_axis]),
            yaxis=dict(range=[0, max_axis]),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("🏢 대표 업무지구 TOP 5")
            office_top = scatter_df.nlargest(5, "역_성격지수")[
                ["역_라벨", "출근_하차", "출근_승차", "역_성격지수"]
            ].reset_index(drop=True)
            office_top.index = office_top.index + 1
            st.dataframe(office_top, use_container_width=True)

        with col_right:
            st.subheader("🏠 대표 주거지구 TOP 5")
            res_top = scatter_df.nsmallest(5, "역_성격지수")[
                ["역_라벨", "출근_승차", "출근_하차", "역_성격지수"]
            ].reset_index(drop=True)
            res_top.index = res_top.index + 1
            st.dataframe(res_top, use_container_width=True)
