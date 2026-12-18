import streamlit as st
import pandas as pd


# %% 1. 데이터 구조 분석

def data_summary(df_eqp, df_thk, df_coord):

    df_summary = pd.DataFrame({

        "데이터": [
            "Equipment",
            "Thickness",
            "Coordinate"
        ],

        "행 개수": [
            df_eqp.shape[0],
            df_thk.shape[0],
            df_coord.shape[0]
        ],

        "열 개수": [
            df_eqp.shape[1],
            df_thk.shape[1],
            df_coord.shape[1]
        ],

        "전체 셀 개수": [
            df_eqp.size,
            df_thk.size,
            df_coord.size
        ]
    })

    return df_summary

# %% 2. 컬럼 및 데이터 타입 분석

def column_info(df):

    column_list = []

    for col in df.columns:

        # 결측치를 제외한 고유값 중 최초 3개 추출
        sample = df[col].dropna().unique()[:3]

        column_list.append({

            "컬럼명": col,

            "데이터 타입": str(df[col].dtype),

            "고유값 개수": df[col].nunique(),

            "데이터 예시": ", ".join(map(str, sample))

        })

    df_column = pd.DataFrame(column_list)

    df_column.insert(
        0,
        "No.",
        range(1, len(df_column) + 1)
    )

    return df_column

# %% 3. 결측치 및 중복 데이터 분석

def quality_check(df):

    result = pd.DataFrame({

        "컬럼명": df.columns,

        "결측치 개수": df.isnull().sum().values,

        "결측률(%)": (
            df.isnull().mean() * 100
        ).round(2).values
    })

    result = result[result["결측치 개수"] > 0]

    result = result.sort_values(
        by="결측치 개수",
        ascending=False
    )

    return result

# %% 3. Streamlit 화면 구성

def render(df_eqp, df_thk, df_coord):

    st.header("STEP 01. 데이터 탐색 및 전처리")

    st.subheader("1. 데이터 구조 확인")

    df_summary = data_summary(df_eqp, df_thk, df_coord)

    st.dataframe(
        df_summary,
        hide_index=True
    )

    st.divider()


    # 원본 데이터 확인

    st.subheader("2. 원본 데이터 확인")

    tab1, tab2, tab3 = st.tabs([
        "설비 시계열 데이터",
        "두께 계측 데이터",
        "웨이퍼 좌표 데이터"
    ])

    with tab1:

        st.dataframe(df_eqp.head(100))

    with tab2:

        st.dataframe(df_thk)

    with tab3:

        st.dataframe(df_coord)

        st.divider()

    # 컬럼 및 데이터 타입 확인

    st.subheader("3. 컬럼 및 데이터 타입 확인")

    tab4, tab5, tab6 = st.tabs([
        "설비 시계열 데이터",
        "두께 계측 데이터",
        "웨이퍼 좌표 데이터"
    ])

    with tab4:

        eqp_info = column_info(df_eqp)

        st.dataframe(
            eqp_info,
            hide_index=True,
            height=500
        )

    with tab5:

        thk_info = column_info(df_thk)

        st.dataframe(
            thk_info,
            hide_index=True
        )

    with tab6:

        coord_info = column_info(df_coord)

        st.dataframe(
            coord_info,
            hide_index=True
        )

        st.divider()

    st.subheader("4. 결측치 및 중복 데이터 확인")

    # 데이터별 품질 요약

    df_quality = pd.DataFrame({

        "데이터": [
            "Equipment",
            "Thickness",
            "Coordinate"
        ],

        "결측치 개수": [
            df_eqp.isnull().sum().sum(),
            df_thk.isnull().sum().sum(),
            df_coord.isnull().sum().sum()
        ],

        "중복 행 개수": [
            df_eqp.duplicated().sum(),
            df_thk.duplicated().sum(),
            df_coord.duplicated().sum()
        ]
    })

    st.dataframe(
        df_quality,
        hide_index=True
    )

    # 설비 데이터 결측치 상세 확인

    st.write("설비 데이터 컬럼별 결측치")

    st.dataframe(
        quality_check(df_eqp),
        hide_index=True,
        height=350
    )

    # 시간 중복 확인

    st.write(
        "설비 데이터 중복 Timestamp 개수",
        df_eqp["datetime"].duplicated().sum()
    )