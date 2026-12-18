import pandas as pd
import streamlit as st


# %% 1. 공정 Sequence 확인

def process_sequence(df_eqp):

    df = df_eqp.sort_values(["datetime", "id"]).copy()

    df = df.dropna(
        subset=["chA_VIR_Recipe_Name", "chA_VIR_Step_Name"]
    )

    sequence = (
        df.groupby("chA_VIR_Recipe_Name", sort=False)
        ["chA_VIR_Step_Name"]
        .apply(lambda x: " → ".join(
            x[x != x.shift().fillna("")]
        ))
        .reset_index()
    )

    sequence.columns = ["Recipe", "Process Sequence"]

    return sequence


# %% 2. Depo 구간 추출

def extract_pecvd(df_eqp):

    df_pecvd = df_eqp[
        df_eqp["chA_VIR_Step_Name"] == "Depo"
    ].copy()

    df_pecvd = df_pecvd.sort_values(
        ["datetime", "id"]
    ).reset_index(drop=True)

    return df_pecvd

# %% 3. Recipe 추출

def extract_recipe(df_pecvd):

    # Recipe 설정값 컬럼 선정

    recipe_cols = {
        "chA_AO_mfc2_setpoint_Si2H6": "Si2H6",
        "chA_AO_mfc3_setpoint_N2O": "N2O",
        "chA_AO_mfc10_setpoint_TN2": "TN2",
        "chA_VIR_APC_Setpoint": "Pressure",
        "USER RF SET": "Power_Set",
        "chA_VIR_Heater_Temp_Set": "Temp",
        "chA_Recipe_CurrStep_MaxStepTime": "Time"
    }

    df = df_pecvd[list(recipe_cols.keys())].copy()

    df = df.rename(columns=recipe_cols)


    # Run 번호 추출

    df["Run"] = (
        df_pecvd["chA_VIR_Recipe_Name"]
        .str.extract(r"run_(\d+)$")[0]
        .astype(int)
    )


    # Pressure 문자열 처리

    df["Pressure"] = (
        df["Pressure"]
        .str.split()
        .str[1]
        .astype(int)
    )


    # 최빈값 추출

    def representative(series):

        counts = series.value_counts()

        if counts.empty or counts.iloc[0] <= len(series) / 2:
            raise ValueError("대표 설정값 확인 필요")

        return counts.index[0]


    # Run별 대표 설정값 추출

    df_recipe = (
        df.groupby("Run", sort=False)
        .agg(representative)
        .reset_index()
    )


    # 원본 Recipe 기준 RF Power 매핑

    power_mapping = {
        362: 360,
        402: 400,
        403: 400,
        443: 440
    }

    df_recipe["Power"] = (
        df_recipe["Power_Set"].map(power_mapping)
    )

    if df_recipe["Power"].isna().any():
        raise ValueError("RF Power 설정값 확인 필요")


    # 컬럼 순서 정리

    df_recipe = df_recipe[
        [
            "Run",
            "Si2H6",
            "N2O",
            "TN2",
            "Pressure",
            "Power",
            "Power_Set",
            "Temp",
            "Time"
        ]
    ]

    return df_recipe

# %% 4. Wafer 계측 데이터 생성

def extract_waf(df_thk, df_coord):

    thk = df_thk.copy()
    coord = df_coord.copy()


    # 컬럼명 공백 제거

    thk.columns = thk.columns.str.strip()
    coord.columns = coord.columns.str.strip()


    # 측정 위치 컬럼명 통일

    thk = thk.rename(columns={
        "No": "Site"
    })

    coord = coord.rename(columns={
        "site": "Site",
        "x": "X",
        "y": "Y"
    })


    # 측정 위치 일치 여부 확인

    if set(thk["Site"]) != set(coord["Site"]):
        raise ValueError("측정 위치 번호 불일치")


    # Run 1~18 선택 (Prerun 제외)

    run_cols = [f"Run#{i}" for i in range(1, 19)]


    # Thickness와 Coordinate 병합

    df_waf = pd.merge(
        thk[["Site"] + run_cols],
        coord,
        on="Site",
        how="inner",
        validate="one_to_one"
    )


    # Wide Format → Long Format

    df_waf = df_waf.melt(
        id_vars=["Site", "X", "Y"],
        value_vars=run_cols,
        var_name="Run",
        value_name="Thickness"
    )


    # Run 번호 숫자형 변환

    df_waf["Run"] = (
        df_waf["Run"]
        .str.replace("Run#", "", regex=False)
        .astype(int)
    )


    # 컬럼 순서 정리

    df_waf = df_waf[
        ["Run", "Site", "X", "Y", "Thickness"]
    ]

    return df_waf

# %% 5. 실험 설계 구조 분석

def experiment_design(df_recipe):

    df = df_recipe.copy()

    # 공정 설정 변수 선정

    params = [
        "Si2H6", "N2O", "TN2",
        "Pressure", "Power", "Temp", "Time"
    ]


    # 동일한 Recipe 조합의 반복 횟수 산출

    recipe_counts = df[params].value_counts()


    # 가장 많이 반복된 Recipe 선정

    reference = pd.Series(
        recipe_counts.index[0],
        index=params
    )


    # 기준 Recipe와 각 Run 비교

    diff = df[params].ne(reference)


    # 변경 인자 추출

    df["변경 인자"] = diff.apply(
        lambda row: ", ".join(row.index[row])
        if row.any() else "Reference",
        axis=1
    )


    # 변경 인자 개수

    df["변경 인자 수"] = diff.sum(axis=1)


    # Run 번호 순서로 정렬

    df = df.sort_values("Run").reset_index(drop=True)


    return reference, df

# %% 3. Streamlit 화면 구성

def render(df_eqp, df_thk, df_coord):

    st.header("STEP 02. 분석용 데이터프레임 구축")

    # 공정 Sequence 확인

    st.subheader("1. 공정 Sequence 확인")

    df_sequence = process_sequence(df_eqp)

    st.dataframe(
        df_sequence,
        hide_index=True
    )

    st.divider()


    # Depo 구간 추출

    st.subheader("2. Depo 구간 추출")

    df_pecvd = extract_pecvd(df_eqp)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "전체 데이터",
        f"{len(df_eqp):,} 행"
    )

    col2.metric(
        "Depo 데이터",
        f"{len(df_pecvd):,} 행"
    )

    col3.metric(
        "Run 개수",
        df_pecvd["chA_VIR_Recipe_Name"].nunique()
    )

    st.dataframe(
        df_pecvd
    )

    st.divider()

    # Recipe 추출

    st.subheader("3. Run별 Recipe 추출")

    df_recipe = extract_recipe(df_pecvd)

    st.dataframe(
        df_recipe,
        hide_index=True,
        height=670
    )

    st.caption(
        "Gas Flow : sccm | Pressure : mTorr | "
        "Power : W | Temp : ℃ | Time : sec"
    )

    st.info(
        """
        • Depo 구간 내 설정값 변동을 고려하여
        각 공정 변수의 최빈값을 대표 설정값으로 선정하였다.

        • RF Power는 원본 Recipe와 설비 로그 설정값 간
        2~3 W의 차이가 확인되어 두 값을 구분하였다.

        • Power : 원본 Recipe 기준 설정값

        • Power_Set : 설비 로그 설정값의 최빈값
        """
    )

    st.divider()

    # Wafer 계측 데이터 생성

    st.subheader("4. Wafer 계측 데이터 구축")

    df_waf = extract_waf(df_thk, df_coord)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Wafer 개수",
        df_waf["Run"].nunique()
    )

    col2.metric(
        "측정 위치 개수",
        df_waf["Site"].nunique()
    )

    col3.metric(
        "전체 계측 데이터",
        f"{len(df_waf):,} 행"
    )

    st.dataframe(
        df_waf,
        hide_index=True,
        height=400
    )

    st.caption(
        "Thickness와 Coordinate 데이터를 측정 위치 기준으로 "
        "병합하였으며, Prerun은 분석 대상에서 제외함."
    )

    st.divider()

    # 실험 설계 구조 분석

    st.subheader("5. 실험 설계 구조 분석")

    reference, df_design = experiment_design(df_recipe)


    # 기준 Recipe 출력

    st.write("**Reference Recipe**")

    st.dataframe(
        reference.to_frame().T,
        hide_index=True
    )


    # 동일 조건 Run 확인

    ref_runs = df_design.loc[
        df_design["변경 인자"] == "Reference",
        "Run"
    ].tolist()

    st.write(
        "기준 조건 Run : "
        + ", ".join(map(str, ref_runs))
    )


    # 변경 인자 색상 강조

    params = [
        "Si2H6", "N2O", "TN2",
        "Pressure", "Power", "Temp", "Time"
    ]

    def highlight_change(row):

        return [
            "background-color: #FFE699; color: black"
            if col in params and row[col] != reference[col]
            else ""
            for col in row.index
        ]


    st.write("**Run별 공정 조건 비교**")

    st.dataframe(
        df_design.style.apply(
            highlight_change,
            axis=1
        ).format("{:.0f}", subset=params),
        hide_index=True,
        height=670
    )


    # 실험 설계 해석

    if df_design["변경 인자 수"].max() == 1:

        st.info(
            """
            기준 Recipe 대비 각 실험에서 최대 1개의
            공정 인자가 변경되었으며,
            OFAT(One Factor At a Time) 형태의
            실험 설계로 판단된다.
            """
        )