"""STEP 04-1, 04-2. 웨이퍼별 계측과 명목 Recipe별 반복 실험을 분리한다."""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from steps.step02_dataset import extract_pecvd, extract_recipe, extract_waf

TARGET = 3300
# Power_Set은 로그 최빈값이므로 실험 조건을 묶는 기준에서 제외한다.
PARAMS = ["Si2H6", "N2O", "TN2", "Pressure", "Power", "Temp", "Time"]
BASE = dict(zip(PARAMS, [200, 4000, 3000, 2250, 400, 400, 30]))
TEAL, BLUE, ORANGE = "#008577", "#4269AC", "#D46A29"


def condition_name(row):
    changes = [f"{p} {row[p]:g}" for p in PARAMS if row[p] != BASE[p]]
    return " / ".join(changes) or "Reference"


def build_stats(recipe, waf):
    # 1. Run과 Site를 먼저 확인한다. 49점이 빠진 웨이퍼를 조용히 합치지 않는다.
    r = recipe.copy()
    w = waf[["Run", "Site", "Thickness"]].copy()
    if r["Run"].duplicated().any() or set(r.Run) != set(w.Run):
        raise ValueError("Recipe와 계측 데이터의 Run 번호 또는 중복을 확인해 줘.")
    if r[PARAMS + ["Run"]].isna().any().any():
        raise ValueError("설정값에 결측이 있어. STEP 02의 Recipe를 확인해 줘.")
    w["Thickness"] = pd.to_numeric(w["Thickness"], errors="coerce")
    if (w.isna().any().any() or (w.Thickness <= 0).any()
            or w.duplicated(["Run", "Site"]).any()
            or not w.groupby("Run").Site.apply(lambda x: set(x) == set(range(1, 50))).all()):
        raise ValueError("Run마다 Site 1~49가 한 번씩 있어야 해. 두께의 결측과 단위도 확인해 줘.")

    # 2. 웨이퍼 1장당 1행. STEP 02에서 시간순으로 추출된 Recipe 순서를 보존한다.
    stats = w.groupby("Run").Thickness.agg(
        N="size", Mean="mean", Min="min", Max="max", SD="std"
    ).reset_index()
    run = r.merge(stats, on="Run", how="left", validate="one_to_one")
    run["Condition"] = run.apply(condition_name, axis=1)
    run["NU"] = 100 * (run.Max - run.Min) / (run.Max + run.Min)
    run["Bias"] = run.Mean - TARGET

    # 3. 일곱 설정값이 같은 웨이퍼끼리 집계한다. 장간 SD는 웨이퍼 평균의 표본 SD다.
    group = run.groupby(PARAMS, sort=False, as_index=False).agg(
        Condition=("Condition", "first"),
        Runs=("Run", lambda s: ", ".join(map(str, s))),
        Wafers=("Run", "size"), N=("N", "sum"),
        Mean=("Mean", "mean"), MeanMin=("Mean", "min"), MeanMax=("Mean", "max"),
        WTW_SD=("Mean", "std"), NU=("NU", "mean"), NU_SD=("NU", "std"),
        WIW_SD=("SD", "mean"), Min=("Min", "min"), Max=("Max", "max"),
    )
    group["Bias"] = group.Mean - TARGET
    # 전체 점의 산포는 공간 차이와 장간 차이를 모두 포함한다.
    points = w.merge(r[["Run"] + PARAMS], on="Run", validate="many_to_one")
    pooled = points.groupby(PARAMS, as_index=False).Thickness.std().rename(
        columns={"Thickness": "Pooled_SD"})
    group = group.merge(pooled, on=PARAMS, validate="one_to_one")
    group["Pooled_NU"] = 100 * (group.Max - group.Min) / (group.Max + group.Min)
    group = group.sort_values("Wafers", ascending=False, kind="stable").reset_index(drop=True)
    return run, group


def trend(run, ref):
    # 선은 실제 공정 순서만 연결한다. 다른 조건 간의 인과관계를 의미하지 않는다.
    x = [f"R{n}" for n in run.Run]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.15,
                        subplot_titles=["웨이퍼 평균 두께 (Å)", "면내 불균일도 NU (%)"])
    for row, value in enumerate(["Mean", "NU"], 1):
        fig.add_scatter(x=x, y=run[value], mode="lines+markers", row=row, col=1,
                        marker=dict(size=9, color=[TEAL if c=="Reference" else BLUE for c in run.Condition]),
                        line=dict(color="#AAB7C7", width=1.5), customdata=run.Condition,
                        hovertemplate="%{x} · %{customdata}<br>%{y:.2f}<extra></extra>")
        fig.add_hline(y=ref[value], line_color=TEAL, line_dash="dot", row=row, col=1)
    fig.add_hline(y=TARGET, line_color=ORANGE, line_dash="dash", row=1, col=1)
    fig.update_xaxes(type="category", tickangle=0)
    fig.update_layout(height=485, showlegend=False, margin=dict(t=45,b=35,l=55,r=15))
    return fig


def comparison(group):
    # 숫자형 축으로 설정값별 목표 접근성과 NU를 동시에 비교한다.
    fig = go.Figure()
    for repeated, color, label in [(False, BLUE, "단일 웨이퍼"), (True, TEAL, "반복 조건 평균")]:
        g = group.loc[group.Wafers.gt(1) == repeated]
        if g.empty:
            continue
        fig.add_scatter(x=g.Mean, y=g.NU, mode="markers+text", name=label,
                        text=["Ref" if c=="Reference" else "R"+n for c,n in zip(g.Condition,g.Runs)],
                        customdata=g[["Condition","Runs","Wafers"]].values,
                        textposition="top center", marker=dict(size=13 if repeated else 10,color=color),
                        hovertemplate=("%{customdata[0]} · Run %{customdata[1]} (%{customdata[2]}장)"
                                       "<br>평균 %{x:.2f} Å<br>평균 NU %{y:.3f}%<extra></extra>"))
    fig.add_vline(x=TARGET, line_dash="dash", line_color=ORANGE)
    fig.update_layout(height=410, xaxis_title="평균 두께 (Å)", yaxis_title="평균 WIW NU (%)",
                      legend=dict(orientation="h", y=1.12), margin=dict(t=55,b=45,l=50,r=25))
    fig.update_yaxes(range=[group.NU.min()-.12, group.NU.max()+.18])
    return fig


def show_table(data, key):
    names = {"Condition":"조건", "Runs":"포함 Run", "Wafers":"장수", "N":"측정점 수",
             "Mean":"평균 두께(Å)", "Bias":"평균−목표(Å)", "SD":"면내 SD(Å)",
             "Min":"전체 최소(Å)", "Max":"전체 최대(Å)", "NU":"WIW NU(%)" if key=="run" else "평균 WIW NU(%)",
             "WTW_SD":"장간 SD(Å)", "NU_SD":"NU 표준편차(%p)", "WIW_SD":"평균 면내 SD(Å)",
             "MeanMin":"장별 평균 최소(Å)", "MeanMax":"장별 평균 최대(Å)",
             "Pooled_SD":"전체 점 SD(Å)", "Pooled_NU":"전체 점 극차 비율(%)"}
    table = data.rename(columns=names)
    st.dataframe(table.round(3), hide_index=True, height=350)
    st.download_button("CSV 다운로드", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"PECVD_{key}.csv", mime="text/csv", key="download_"+key)


def render(df_eqp, df_thk, df_coord):
    st.header("STEP 04. 두께 및 균일도 분석")
    recipe = extract_recipe(extract_pecvd(df_eqp))
    waf = extract_waf(df_thk, df_coord)
    try:
        run, group = build_stats(recipe, waf)
    except ValueError as error:
        st.error(str(error))
        return
    if not group.Condition.eq("Reference").any():
        st.error("기준 조건을 찾을 수 없어. 명목 Power와 STEP 02의 설정값을 확인해 줘.")
        return
    ref = group.loc[group.Condition=="Reference"].iloc[0]
    st.subheader("1. Reference 반복 결과")
    st.caption(f"Run {ref.Runs}  ·  {ref.Wafers}장 / {ref.N}점  ·  목표 {TARGET:,} Å  ·  Prerun 제외")
    a,b,c,d = st.columns(4)
    a.metric("평균 두께", f"{ref.Mean:,.2f} Å")
    b.metric("평균 − 목표", f"{ref.Bias:+.2f} Å")
    c.metric("평균 WIW NU", f"{ref.NU:.3f}%")
    d.metric("웨이퍼 간 SD", f"{ref.WTW_SD:.2f} Å" if ref.Wafers>1 else "—")
    st.caption("각 웨이퍼에서 NU = 100 × (최대−최소)/(최대+최소)로 계산한 뒤 조건별로 평균합니다. NU는 낮을수록 균일합니다.")
    st.subheader("2. Recipe와 두께 계측 결과")
    st.caption("유량 sccm · 압력 mTorr · 전력 W · 온도 °C · 시간 s. 동일 조건은 명목 Power를 포함한 7개 설정값으로 묶습니다.")
    t1,t2 = st.tabs([f"Run별 · {len(run)}장", f"동일 Recipe별 · {len(group)}조건"])
    with t1:
        show_table(run[["Run","Condition","Mean","Bias","NU","SD","Min","Max","N"]+PARAMS+["Power_Set"]], "run")
    with t2:
        st.caption("장간 SD는 장별 평균 두께의 표본 표준편차입니다. 한 장만 있는 조건은 장간 SD와 NU 표준편차를 비워 둡니다. 전체 점 극차 비율은 장간 차이도 포함합니다.")
        show_table(group[["Condition","Runs","Wafers","Mean","Bias","NU","WTW_SD","NU_SD"]+PARAMS+
                         ["N","MeanMin","MeanMax","WIW_SD","Min","Max","Pooled_SD","Pooled_NU"]], "recipe")
    st.subheader("3. 공정 순서와 조건별 비교")
    p1,p2 = st.tabs(["실제 공정 순서", "두께와 NU 비교"])
    with p1:
        st.caption("청록색 점은 Reference, 점선은 Reference 평균, 주황색 선은 두께 목표입니다. R2부터 R18을 거쳐 R1이 마지막입니다.")
        st.plotly_chart(trend(run,ref), theme=None)
    with p2:
        st.caption("주황색 목표선에 가깝고 아래에 있는 조건을 먼저 검토합니다. 점에 마우스를 올리면 해당 Run과 설정 조건이 표시됩니다.")
        st.plotly_chart(comparison(group), theme=None)

    st.subheader("4. 평균 두께와 면내 불균일도")
    mode = st.radio("그래프 4·5 표시 기준", ["Run별", "Reference 통합"], horizontal=True, key="thk_mode")
    values = wafer_values(waf, df_thk)
    merged = mode == "Reference 통합"
    if merged:
        values = merge_reference(values, run)
        st.caption(f"Reference · Run {ref.Runs}  |  {ref.Wafers}장의 평균 두께 {ref.Mean:,.2f} Å · 장별 NU 평균 {ref.NU:.3f}%")
    st.caption("왼쪽 축은 평균 두께, 오른쪽 축은 NU입니다. Prerun은 비교용으로만 표시합니다.")
    st.plotly_chart(mean_nu_chart(values, ref if merged else None), theme=None)
    st.subheader("5. 두께 분포 비교")
    if merged:
        st.caption(f"Reference 상자는 {ref.Wafers}장 전체 {ref.N}점으로 장간 차이도 포함합니다. 나머지 상자는 각 1장의 49점입니다.")
    choices = [name for name in values if name != "Prerun1"]
    highlight = st.multiselect("강조할 항목", choices, default=[s for s in ["Run#3","Run#7","Run#8"] if s in choices], key="thk_box_highlight_"+mode)
    st.plotly_chart(wafer_boxplot(values, highlight), theme=None)
    st.caption("상자 중앙선은 중앙값, 상자는 25~75백분위 범위입니다. 수염 밖의 점은 1.5×IQR 기준을 벗어난 측정점입니다. 주황색은 선택한 항목을 표시합니다.")


# %% STEP 04-2 추가 시각화
def wafer_values(waf, df_thk):
    values = {f"Run#{int(n)}": g.Thickness.astype(float).tolist()
              for n,g in waf.groupby("Run", sort=True)}
    for col in df_thk.columns:
        if str(col).strip().lower().replace(" ", "").startswith("prerun"):
            pre = pd.to_numeric(df_thk[col], errors="coerce")
            if len(pre) == 49 and pre.gt(0).all() and pre.notna().all():
                values["Prerun1"] = pre.tolist()
            break
    if "Prerun1" not in values:
        st.warning("Prerun의 유효한 49점이 없어 Run 데이터만 표시합니다.")
    return values


def chart_style(fig, labels):
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=labels,
                     tickangle=-40, dtick=1, automargin=True, showgrid=False)
    fig.update_layout(template="plotly_white", height=455,
                      margin=dict(l=60,r=60,t=65,b=65), font=dict(size=13),
                      legend=dict(orientation="h", x=0, y=1.13, yanchor="bottom"))
    return fig


def merge_reference(values, run):
    # Run 번호를 고정하지 않고 기존 조건 분류를 사용한다.
    names = [f"Run#{int(n)}" for n in run.loc[run.Condition.eq("Reference"), "Run"]]
    pooled = [point for name in names for point in values[name]]
    return {"Reference": pooled, **{k: v for k, v in values.items() if k not in names}}


def mean_nu_chart(values, ref=None):
    # 개요 표와 동일한 극차 비율을 웨이퍼별로 계산한다.
    df = pd.DataFrame({k: pd.Series(v) for k, v in values.items()})
    nu = 100 * (df.max()-df.min()) / (df.max()+df.min())
    labels = list(df.columns)
    if "Prerun1" in labels:
        labels.insert(0, labels.pop(labels.index("Prerun1")))
    means = df.mean()[labels]
    if ref is not None:
        # 통합 분포의 극차를 면내 NU로 사용하지 않는다.
        means.loc["Reference"] = ref.Mean
        nu.loc["Reference"] = ref.NU
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=labels, y=means.tolist(), name="평균 두께", marker_color=[TEAL if k=="Reference" else "#4472C4" for k in labels],
                texttemplate="%{y:,.0f}", textposition="outside", cliponaxis=False,
                hovertemplate="%{y:,.2f} Å<extra>평균 두께</extra>", secondary_y=False)
    fig.add_scatter(x=labels, y=[TARGET]*len(labels), name=f"목표 {TARGET:,} Å",
                    mode="lines", line=dict(color="#C43B3B", dash="dash", width=2),
                    hoverinfo="skip", secondary_y=False)
    fig.add_scatter(x=labels, y=nu[labels].tolist(), name="WIW NU",
                    mode="lines+markers", line=dict(color="#ED792B", width=3),
                    marker=dict(size=7), hovertemplate="%{y:.3f}%<extra>WIW NU</extra>",
                    secondary_y=True)
    fig.update_yaxes(title_text="평균 두께 (Å)", range=[min(3000,means.min()-100),max(3900,means.max()+150)],
                     tickformat=",.0f", secondary_y=False)
    fig.update_yaxes(title_text="WIW NU (%)", range=[min(5,nu.min()-.2),max(7,nu.max()+.3)],
                     showgrid=False, secondary_y=True)
    fig.update_layout(hovermode="x unified", bargap=.4, uniformtext=dict(minsize=9,mode="hide"))
    return chart_style(fig, labels)


def wafer_boxplot(values, highlight):
    labels = list(values)
    fig = go.Figure()
    for name, points in values.items():
        fig.add_box(y=points, x=[name]*len(points), name=name, showlegend=False,
                    fillcolor="#F2B68C" if name in highlight else (TEAL if name=="Reference" else "#9DCCDF"),
                    line=dict(color="#395267",width=1.5), marker=dict(size=4),
                    quartilemethod="linear", boxpoints="outliers", width=.58)
    fig.add_scatter(x=labels, y=[TARGET]*len(labels), mode="lines", name=f"목표 {TARGET:,} Å",
                    line=dict(color="#C43B3B",dash="dash",width=2), hoverinfo="skip")
    fig.update_yaxes(title_text="두께 (Å)", tickformat=",.0f")
    return chart_style(fig, labels)
