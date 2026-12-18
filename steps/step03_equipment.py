"""STEP 03-1 ~ 03-3. Depo 로그의 시간 간격과 설정값 추종 상태 확인."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from steps.step02_dataset import extract_pecvd, extract_recipe


# %% 1. 변수별 설비 설정값, 실측값, 단위
SIGNALS = {
    "Si2H6": ("chA_AO_mfc2_setpoint_Si2H6", "chA_AI_mfc2_flow_Si2H6", "sccm"),
    "N2O": ("chA_AO_mfc3_setpoint_N2O", "chA_AI_mfc3_flow_N2O", "sccm"),
    "TN2": ("chA_AO_mfc10_setpoint_TN2", "chA_AI_mfc10_flow_TN2", "sccm"),
    "Pressure": ("chA_VIR_APC_Setpoint", "chA_AI_Manometer_Pressure", "mTorr"),
    "Power": ("USER RF SET", "FORWARD POWER", "W"),
    "Temp": ("chA_VIR_Heater_Temp_Set", "chA_VIR_Heater_Temp", "°C"),
}


# %% 2. Run별 시간 간격 확인
def check_time(df_pecvd):
    df = df_pecvd.sort_values(["datetime", "id"]).copy()
    df["Run"] = df["chA_VIR_Recipe_Name"].str.extract(r"run_(\d+)$")[0].astype(int)
    times = df.groupby("Run", sort=False)["datetime"]
    df["elapsed"] = (df["datetime"] - times.transform("min")).dt.total_seconds()
    df["gap"] = times.diff().dt.total_seconds()
    summary = df.groupby("Run", sort=False).agg(
        시작=("datetime", "min"),
        끝=("datetime", "max"),
        행수=("id", "size"),
        최대간격=("gap", "max"),
        간격초과=("gap", lambda s: (s > 1).sum()),
        중복=("gap", lambda s: (s == 0).sum()),
    ).reset_index()
    summary = summary.rename(columns={
        "시작": "첫 기록", "끝": "마지막 기록", "행수": "행 수",
        "최대간격": "최대 간격(초)", "간격초과": "1초 초과(건)", "중복": "동일 시각(건)"
    })
    return df, summary


# %% 3. 설정값과 실측값 비교
def signal_data(run_df, param):
    set_col, actual_col, unit = SIGNALS[param]
    setting = run_df[set_col]
    if param == "Pressure":
        setting = setting.str.split().str[1]

    # 1초 간격의 시간축을 만들고 기록이 없는 초는 빈칸으로 남긴다.
    data = pd.DataFrame({
        "경과": run_df["elapsed"],
        "설비 설정": pd.to_numeric(setting, errors="coerce"),
        "실측": pd.to_numeric(run_df[actual_col], errors="coerce"),
    })
    if data["경과"].is_unique and data["경과"].mod(1).eq(0).all():
        data = data.set_index("경과").reindex(range(int(data["경과"].max()) + 1)).reset_index()

    return data


def plot_signal(run_df, recipe, param):
    data = signal_data(run_df, param)
    unit = SIGNALS[param][2]
    fig = go.Figure()
    for name, color, dash in [("실측", "#087F83", "solid"), ("설비 설정", "#DB652A", "dash")]:
        fig.add_scatter(x=data["경과"], y=data[name], name=name,
                        mode="lines+markers", connectgaps=False,
                        line=dict(color=color, dash=dash), marker=dict(size=5))
    if param == "Power":
        fig.add_scatter(x=[0, data["경과"].max()], y=[recipe["Power"]] * 2,
                        name="명목 Power", mode="lines",
                        line=dict(color="#6956B3", dash="dot"))
    fig.update_layout(
        title=f"Run {int(recipe['Run'])} · {param}  |  Recipe {recipe[param]:g} {unit}",
        xaxis_title="첫 Depo 기록 이후 경과 시간(초)", yaxis_title=f"{param} ({unit})",
        hovermode="x unified", height=420, legend=dict(orientation="h", y=-0.23),
        margin=dict(t=55, b=80, l=50, r=20)
    )
    return fig


# %% 4. Streamlit 화면
def render(df_eqp):
    st.header("STEP 03. 설비 시계열 분석")
    df_pecvd = extract_pecvd(df_eqp)
    df_recipe = extract_recipe(df_pecvd)
    df, summary = check_time(df_pecvd)

    st.subheader("1. Run별 Depo 기록 간격")
    st.caption("Run 내부의 연속 기록을 비교합니다. 행 수와 실제 증착 시간은 다를 수 있습니다.")
    st.dataframe(summary, hide_index=True, height=260)
    gaps = df.loc[df["gap"] > 1]
    for _, row in gaps.iterrows():
        end = row["datetime"]
        start = end - pd.Timedelta(seconds=row["gap"])
        st.write(f"Run {int(row['Run'])} · {start:%H:%M:%S} → {end:%H:%M:%S} ({row['gap']:g}초 간격)")

    st.subheader("2. 설정값과 실측값 비교")
    left, right = st.columns(2)
    run = left.selectbox("Run (공정 순서)", summary["Run"].tolist())
    param = right.selectbox("공정 변수", list(SIGNALS))
    run_df = df.loc[df["Run"] == run]
    recipe = df_recipe.loc[df_recipe["Run"] == run].iloc[0]
    st.plotly_chart(plot_signal(run_df, recipe, param))
    st.caption("초기 응답을 포함합니다. 1초 단위로 기록이 비어 있는 구간은 선을 끊어 표시합니다.")

    render_group(df)


# %% 5. STEP 03-3. 이번 18개 Run의 실험 계획에 따른 비교 그룹
GROUPS = {
    "Reference": [2, 4, 6, 10, 13, 16],
    "전체 Run": list(range(1, 19)),
    "Temperature": [1, 2, 18],
    "Power": [3, 4, 5],
    "Pressure": [6, 7, 8],
    "Si2H6": [9, 10, 11],
    "N2O": [12, 13, 14],
    "TN2": [15, 16, 17],
    "사용자 지정": [],
}

# 그룹을 전환해도 같은 Run은 같은 색으로 표시한다.
COLORS = [
    "#8549CE", "#1769C2", "#C42738", "#E57800", "#48783D", "#008579",
    "#927148", "#BE509C", "#589AD7", "#B52A60", "#607682", "#7769B7",
    "#734019", "#908209", "#2BADC0", "#333C68", "#8CA440", "#ED6558",
]


def plot_group(df, runs, show_set):
    labels = ["Si₂H₆", "N₂O", "TN₂", "Pressure", "RF Power", "Temperature"]
    fig = make_subplots(rows=3, cols=2, shared_xaxes="all",
                        subplot_titles=labels, vertical_spacing=0.11,
                        horizontal_spacing=0.12)
    for i, (param, (_, _, unit)) in enumerate(SIGNALS.items()):
        row, col = i // 2 + 1, i % 2 + 1
        fig.update_yaxes(title_text=unit, row=row, col=col)
        for run in runs:
            data = signal_data(df.loc[df["Run"] == run], param)
            color = COLORS[run - 1]
            for kind in (["실측", "설비 설정"] if show_set else ["실측"]):
                actual = kind == "실측"
                fig.add_trace(go.Scatter(
                    x=data["경과"], y=data[kind], name=f"Run {run}",
                    legendgroup=str(run), showlegend=(i == 0 and actual),
                    mode="lines+markers" if actual else "lines",
                    marker=dict(size=4), connectgaps=False,
                    line=dict(color=color, width=1.8 if actual else 1.4,
                              dash="solid" if actual else "dash"),
                    hovertemplate=(f"Run {run} · {kind}  %{{x}}초  "
                                   f"%{{y:.5g}} {unit}<extra></extra>"),
                ), row=row, col=col)
    fig.update_xaxes(title_text="경과 시간(초)", row=3)
    fig.update_layout(
        height=790 if len(runs) <= 6 else 875,
        margin=dict(l=55, r=18, t=55, b=100),
        hovermode="closest",
        legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center",
                    groupclick="togglegroup"),
    )
    return fig


def render_group(df):
    st.divider()
    st.subheader("3. Recipe 그룹별 시계열 비교")
    left, right = st.columns([2, 1])
    group = left.selectbox("비교 그룹", list(GROUPS), key="eqp_group")
    show_set = right.checkbox("설비 설정값 표시", value=False, key="eqp_set")
    runs = GROUPS[group]
    if group == "사용자 지정":
        runs = st.multiselect("비교할 Run", sorted(df["Run"].unique().tolist()),
                              default=[2, 4], key="eqp_custom")
    if not runs:
        st.info("비교할 Run을 선택해 줘.")
        return
    missing = sorted(set(runs) - set(df["Run"]))
    if missing:
        st.warning(f"Depo 기록이 없는 Run {missing}")
        return
    st.caption("선택한 Run  " + ", ".join(map(str, runs)))
    st.caption("첫 Depo 기록을 0초로 맞췄습니다. 실선은 실측값입니다. "
               + ("점선은 로그 설정값이며 RF는 USER RF SET을 사용합니다. " if show_set else "")
               + "선이 겹치면 범례에서 Run을 더블클릭해 단독으로 확인하세요.")
    st.plotly_chart(plot_group(df, runs, show_set), theme=None, key="eqp_compare")
