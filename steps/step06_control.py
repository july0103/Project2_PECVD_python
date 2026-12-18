"""STEP 06-1. Depo 시점별 설정값과 실측값을 원 단위로 비교한다."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# STEP 03과 동일한 로그 컬럼. 명목 레시피 값과 구분한다.
SIGNALS = {
    "Pressure": ("chA_VIR_APC_Setpoint", "chA_AI_Manometer_Pressure", "mTorr"),
    "RF Power": ("USER RF SET", "FORWARD POWER", "W"),
    "Si₂H₆": ("chA_AO_mfc2_setpoint_Si2H6", "chA_AI_mfc2_flow_Si2H6", "sccm"),
    "N₂O": ("chA_AO_mfc3_setpoint_N2O", "chA_AI_mfc3_flow_N2O", "sccm"),
    "TN₂": ("chA_AO_mfc10_setpoint_TN2", "chA_AI_mfc10_flow_TN2", "sccm"),
    "Temperature": ("chA_VIR_Heater_Temp_Set", "chA_VIR_Heater_Temp", "°C"),
}


def prepare(df_eqp, variable):
    sp, pv, _ = SIGNALS[variable]
    recipe = "chA_VIR_Recipe_Name"
    d = df_eqp.loc[df_eqp["chA_VIR_Step_Name"].eq("Depo"),
                   ["id", "datetime", recipe, sp, pv]].copy()
    d["Run"] = d[recipe].str.extract(r"(?i)^TES_oxide_run_(\d+)$")[0]
    d = d.dropna(subset=["Run"])
    if d.empty:
        raise ValueError("TES_oxide_run의 Depo 기록이 없습니다.")
    d["Run"] = d["Run"].astype(int)
    d["datetime"] = pd.to_datetime(d["datetime"])
    if d["datetime"].isna().any():
        raise ValueError("Depo 기록에 시각이 비어 있습니다.")
    d = d.sort_values(["Run", "datetime", "id"]).reset_index(drop=True)
    t = d.groupby("Run")["datetime"]
    d["초"] = (d["datetime"] - t.transform("min")).dt.total_seconds()
    d["남은초"] = (t.transform("max") - d["datetime"]).dt.total_seconds()
    setting = d[sp]
    if variable == "Pressure":
        # 예시 AUTO 2250 0 에서 첫 압력값 2250만 사용
        setting = setting.astype(str).str.extract(r"^\s*(?:AUTO\s+)?([+-]?[\d.]+)(?:\s|$)")[0]
    d["설정"] = pd.to_numeric(setting, errors="coerce")
    d["실측"] = pd.to_numeric(d[pv], errors="coerce")
    d["유효"] = np.isfinite(d["설정"]) & np.isfinite(d["실측"])
    d["오차"] = d["실측"] - d["설정"]
    return d


def evaluate(d, start=0, end=0):
    # 양 끝에서 실제 경과 시간으로 자른다. 누락값은 대체하지 않는다.
    use = d["유효"] & d["초"].ge(start) & d["남은초"].ge(end)
    v = d.loc[use].copy()
    v["제곱"] = v["오차"] ** 2
    out = v.groupby("Run").agg(
        유효점=("오차", "size"), 설정평균=("설정", "mean"), 실측평균=("실측", "mean"),
        Bias=("오차", "mean"), RMSE=("제곱", "mean"), 실측SD=("실측", "std"))
    out["RMSE"] = np.sqrt(out["RMSE"])
    out = out.reindex(sorted(d["Run"].unique()))
    out["유효점"] = out["유효점"].fillna(0).astype(int)
    return out


def chart(table, metric, unit, trimmed):
    fig = go.Figure()
    for label, data, color in [
        ("전체 Depo", table, "#a3b4cb" if trimmed is not None else "#167c80"),
        ("선택 구간", trimmed, "#167c80")
    ]:
        if data is not None:
            fig.add_bar(x=["R"+str(n) for n in data.index], y=data[metric].tolist(),
                        name=label, marker_color=color, hovertemplate="%{x} · %{y:.4f} "+unit+"<extra>"+label+"</extra>")
    fig.update_layout(height=315, barmode="group", yaxis_title=f"{metric} ({unit})",
                      legend=dict(orientation="h", y=1.15), showlegend=trimmed is not None,
                      margin=dict(t=38, b=35, l=40, r=15))
    return fig


def trace(d, run, unit, start, end):
    x = d.loc[d.Run.eq(run)].set_index("초")
    last = x.index.max()
    if x.index.is_unique and (x.index % 1 == 0).all():
        x = x.reindex(range(int(last)+1))
    fig = go.Figure()
    for key, color, dash in [("설정", "#d16b25", "dash"), ("실측", "#007678", "solid")]:
        fig.add_scatter(x=x.index.tolist(), y=x[key].tolist(), name=key, connectgaps=False,
                        mode="lines+markers", marker_size=5, line=dict(color=color, dash=dash))
    for a, b in [(0, start), (last-end, last)]:
        if b > a:
            fig.add_vrect(x0=a, x1=b, fillcolor="#8796ae", opacity=.19, line_width=0)
    fig.update_layout(height=290, xaxis_title="첫 Depo 기록 이후 경과 시간(초)",
                      yaxis_title=unit, hovermode="x unified", legend=dict(orientation="h"),
                      margin=dict(t=12, b=35, l=40, r=12))
    return fig


def render(df_eqp, df_thk=None, df_coord=None):
    st.header("STEP 06. 설비 제어 특성 분석")
    st.subheader("1. Run별 설정값 추종 오차와 실측 변동")
    a, b = st.columns(2)
    variable = a.selectbox("공정 변수", list(SIGNALS), key="control06_var")
    metric = b.radio("비교 지표", ["RMSE", "Bias", "실측SD"], horizontal=True)
    unit = SIGNALS[variable][2]
    st.caption({"RMSE": "시점별 오차를 제곱해 평균한 뒤 제곱근을 구합니다. 큰 오차의 영향을 많이 받습니다.",
                "Bias": "실측값에서 같은 시점의 설정값을 뺀 평균입니다. 음수는 평균적으로 설정값보다 낮다는 뜻입니다.",
                "실측SD": "실측값의 표본 표준편차입니다. 설정값이 변하면 그에 따른 움직임도 포함됩니다."}[metric])
    try:
        d = prepare(df_eqp, variable)
    except (KeyError, ValueError) as exc:
        st.error(f"설비 로그를 확인해 주세요. {exc}")
        return
    start = end = 0
    if st.checkbox("시작·종료 구간을 제외해 전체와 비교", key="control06_trim"):
        a, b = st.columns(2)
        start = a.slider("시작에서 제외할 시간(초)", 0, 10, 3)
        end = b.slider("마지막에서 제외할 시간(초)", 0, 10, 1)
        st.caption(f"첫 기록 +{start}초부터 마지막 기록 −{end}초까지 양 끝을 포함합니다. 초기 선택값은 비교 예시이며 정상상태 판정 기준은 아닙니다.")
    full = evaluate(d)
    trimmed = evaluate(d, start, end) if start or end else None
    active = trimmed if trimmed is not None else full
    st.caption(f"{len(full)}개 Run · Depo {len(d)}행 · 전체 유효 {full['유효점'].sum()}점 · 현재 구간 {active['유효점'].sum()}점 · 단위 {unit}")
    st.plotly_chart(chart(full, metric, unit, trimmed))
    st.caption("각 시점의 설비 설정값을 사용합니다. RF는 USER RF SET 기준입니다. 설정값 0도 포함하며 결측은 보간하지 않습니다. 유효점은 기록 수이며 지속 시간과 다릅니다.")
    table = active.copy()
    if trimmed is not None:
        table.insert(0, "전체 유효점", full["유효점"])
        table["전체 "+metric] = full[metric]
        table[metric+" 변화량"] = active[metric] - full[metric]
        st.caption("표는 선택 구간 기준입니다. 변화량은 선택 구간에서 전체 구간 값을 뺀 결과입니다.")
    st.dataframe(table.round(4).reset_index(), hide_index=True, height=300)
    st.download_button("현재 표 CSV 저장", table.reset_index().to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"STEP06_{variable}_{start}_{end}.csv", mime="text/csv")
    runs = full.index.tolist()
    all_runs = st.checkbox("Select All · 전체 Run 보기", key="control06_all")
    run = st.selectbox("시계열로 확인할 Run", runs, format_func=lambda n: f"Run {n}",
                       disabled=all_runs, key="control06_run")
    if trimmed is not None:
        st.caption("회색은 제외한 구간입니다. 경계점은 계산에 포함합니다.")
    if all_runs:
        st.caption(f"전체 {len(runs)}개 Run · 주황 점선은 설정값, 청록 실선은 실측값입니다. 세로축 범위는 Run마다 다릅니다.")
        xmax = d["초"].max()
        for i, n in enumerate(runs):
            if i % 3 == 0:
                columns = st.columns(3)
            fig = trace(d, n, unit, start, end)
            fig.update_layout(height=225, showlegend=False,
                              title=dict(text=f"Run {n}", x=0.05, font_size=15),
                              margin=dict(t=38, b=36, l=45, r=16))
            fig.update_xaxes(range=[-0.5, xmax+0.5], title_text="경과 시간(초)")
            columns[i % 3].plotly_chart(fig, key=f"control06_grid_{n}")
    else:
        st.plotly_chart(trace(d, run, unit, start, end), key="control06_detail")
    gaps = d.loc[d.groupby("Run")["초"].diff().gt(1), "Run"].unique()
    affected = [n for n in gaps if all_runs or n == run]
    if affected:
        labels = ", ".join(f"Run {n}" for n in affected)
        st.caption(f"{labels}에서 1초보다 긴 기록 간격이 있습니다. 빈 시점은 계산에서 제외했습니다.")

    st.divider()
    try:
        signals, window = show_comparison(df_eqp, start, end)
    except (KeyError, ValueError) as exc:
        st.error(f"6개 변수의 원본 데이터를 확인해 주세요. {exc}")
        return
    if df_thk is not None and df_coord is not None:
        st.divider()
        try:
            show_link(df_eqp, df_thk, df_coord, signals, window, start, end)
        except (ValueError, KeyError) as exc:
            st.error(f"Run과 두께 데이터 연결을 확인해 주세요. {exc}")


# STEP 06-2. 시점별 오차를 먼저 계산한 뒤 Run별 대표 설정값으로 나눈다.
METRICS = ["RMSE", "Bias", "실측SD"]


def compare_signals(df_eqp, start=0, end=0):
    rows = []
    for name, (_, _, unit) in SIGNALS.items():
        d = prepare(df_eqp, name)
        # 시간 구간을 조정해도 기준 크기는 유지한다. 0 설정 행도 오차 계산에는 포함한다.
        target = d["설정"] + (273.15 if name == "Temperature" else 0)
        base = target.where(target.gt(0) & np.isfinite(target)).groupby(d["Run"]).median()
        full = evaluate(d)
        active = evaluate(d, start, end) if start or end else full
        result = pd.DataFrame(index=full.index)
        result["변수"] = name
        result["원 단위"] = unit
        result["기준값"] = base
        result["기준 단위"] = "K" if name == "Temperature" else unit
        for label, frame in [("전체", full), ("선택", active)]:
            result[label+" 유효점"] = frame["유효점"]
            for metric in METRICS:
                result[label+" "+metric] = frame[metric]
                result[f"{label} {metric}(%)"] = frame[metric].div(base).mul(100)
        rows.append(result.reset_index())
    return pd.concat(rows, ignore_index=True)


def heatmap(data, metric, window):
    def matrix(col):
        return data.pivot(index="Run", columns="변수", values=col).reindex(columns=list(SIGNALS))

    key = window+" "+metric
    values = matrix(key+"(%)")
    z = values.to_numpy(dtype=float)
    signed = metric == "Bias"
    limit = max(0.001, float(np.nanmax(np.abs(z))) if np.isfinite(z).any() else 0)
    details = np.stack([matrix(k).to_numpy() for k in
                        (key, "원 단위", "기준값", "기준 단위", window+" 유효점")], axis=2)
    colors = ["#427cba", "#f8fafc", "#ed9054"] if signed else ["#f6fafc", "#a7d6dc", "#409eac"]
    fig = go.Figure(go.Heatmap(
        x=values.columns.tolist(), y=[f"R{n}" for n in values.index],
        z=z.tolist(), customdata=details.tolist(), colorscale=colors,
        zmin=-limit if signed else 0, zmax=limit, xgap=2, ygap=2,
        texttemplate="%{z:.3f}", textfont=dict(color="#0e273e", size=12),
        colorbar=dict(title="%", thickness=13), hoverongaps=False,
        hovertemplate=("%{y} · %{x}<br>"+metric+" %{z:.4f}%"
                       "<br>원 단위 %{customdata[0]:.4f} %{customdata[1]}"
                       "<br>기준값 %{customdata[2]:.2f} %{customdata[3]}"
                       "<br>유효점 %{customdata[4]}<extra></extra>")))
    fig.update_layout(height=100+31*len(values), margin=dict(l=48, r=20, t=48, b=10),
                      xaxis=dict(side="top", fixedrange=True),
                      yaxis=dict(autorange="reversed", fixedrange=True, dtick=1))
    return fig


def show_comparison(df_eqp, start, end):
    st.subheader("2. 전체 Run의 변수별 추종 오차와 실측 변동 비교")
    data = compare_signals(df_eqp, start, end)
    metric = st.radio("비교할 지표 · 대표 설정값 대비 %", METRICS,
                      horizontal=True, key="control62_metric")
    window = "전체"
    if start or end:
        window = st.radio("히트맵 구간", ["전체", "선택"], index=1, horizontal=True,
                          format_func=lambda x: "전체 Depo" if x == "전체" else
                          f"선택 구간 (시작 {start}초 · 종료 {end}초 제외)", key="control62_window")
    else:
        st.caption("현재 전체 Depo 구간입니다. 6-1에서 구간 비교를 켜면 선택 구간으로 전환할 수 있습니다.")
    st.caption("6-1의 지표 ÷ 해당 Run의 대표 설정값 × 100입니다. 셀에 마우스를 올리면 원 단위 값과 유효점 수를 볼 수 있습니다.")
    st.caption({"RMSE": "색이 진할수록 설정값과의 차이가 큽니다.",
                "Bias": "파랑은 평균적으로 설정값 미만, 주황은 설정값 초과입니다.",
                "실측SD": "색이 진할수록 실측값이 많이 변했습니다. 설정값 변경도 포함됩니다."}[metric]
               + " 색 범위는 현재 화면의 6개 변수에 공통으로 적용되며 구간마다 바뀝니다.")
    st.plotly_chart(heatmap(data, metric, window), key="control62_heatmap")
    st.caption("대표 설정값은 전체 Depo의 양수 설정값 중앙값입니다. 0 설정 기록도 지표 계산에 포함합니다. 온도는 절대온도(K)를 기준으로 나눕니다. 빈칸은 계산 불가입니다.")
    st.caption("이 비율은 점검할 Run을 찾는 참고값입니다. 변수별 허용오차와 두께 영향은 별도로 확인해야 합니다.")
    st.markdown("**변수별 비교 요약**")
    key = f"{window} {metric}(%)"
    summary = []
    for name, group in data.groupby("변수", sort=False):
        valid = group.dropna(subset=[key])
        if valid.empty:
            continue
        peak = valid.loc[valid[key].abs().idxmax()]
        ties = valid.loc[np.isclose(valid[key].abs(), abs(peak[key])), "Run"]
        label = f"R{int(ties.iloc[0])}" if len(ties)==1 else f"{len(ties)}개 Run 동률"
        row = {"변수": name, "전체 구간 중앙값(%)": group[f"전체 {metric}(%)"].median()}
        if start or end:
            row["선택 구간 중앙값(%)"] = group[f"선택 {metric}(%)"].median()
        row.update({"현재 최대 절댓값 Run": label, "해당 지표(%)": peak[key]})
        summary.append(row)
    st.dataframe(pd.DataFrame(summary).round(4), hide_index=True)
    st.caption("중앙값은 각 변수의 Run별 지표에서 계산합니다. Bias는 부호를 유지하며 동률이면 첫 Run의 값을 표시합니다.")
    st.download_button("6개 변수 전체 결과 CSV 저장", data.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"STEP06_2_{start}_{end}.csv", mime="text/csv")
    return data, window


# STEP 06-3. STEP 02의 명목 레시피와 계측 데이터를 Run 단위로 연결
PARAM = dict(zip(SIGNALS, ["Pressure", "Power", "Si2H6", "N2O", "TN2", "Temp"]))
BASE = {"Si2H6": 200, "N2O": 4000, "TN2": 3000, "Pressure": 2250,
        "Power": 400, "Temp": 400, "Time": 30}
MEAN = "평균 두께 (Å)"
NU = "WIW NU (%)"
SPAN = "공간 편차 Range (Å)"
TARGET = "평균−목표 (Å)"
REF = "평균−Ref (Å)"


def wafer_results(eqp, thk, coord):
    from steps.step02_dataset import extract_pecvd, extract_recipe, extract_waf
    depo = extract_pecvd(eqp.copy())
    recipe = extract_recipe(depo.copy()).copy()
    recipe = recipe[["Run", *BASE]].apply(pd.to_numeric, errors="raise")
    if recipe.Run.duplicated().any() or not np.isfinite(recipe.to_numpy()).all():
        raise ValueError("레시피 중복 또는 결측")
    recipe = recipe.set_index("Run")
    time = prepare(eqp, "Pressure").groupby("Run").datetime.min()
    waf = extract_waf(thk.copy(), coord.copy()).copy()
    waf = waf[["Site", "Run", "Thickness"]].apply(pd.to_numeric, errors="raise")
    points = waf.pivot(index="Site", columns="Run", values="Thickness")
    if (set(points.index) != set(range(1, 50)) or set(points.columns) != set(recipe.index)
            or set(time.index) != set(recipe.index) or len(recipe) != 18
            or not np.isfinite(points.values).all() or (points <= 0).any().any()):
        raise ValueError("18개 Run의 49개 측정 위치와 두께를 확인해 주세요.")
    recipe = recipe.loc[time.sort_values().index].copy()
    recipe["조건"] = recipe.apply(lambda row: " / ".join(
        f"{key} {row[key]:g}" for key, value in BASE.items() if row[key] != value
    ) or "Reference", axis=1)
    refs = recipe.index[recipe["조건"].eq("Reference")]
    if set(refs) != {2, 4, 6, 10, 13, 16}:
        raise ValueError("STEP 05와 Reference Run이 다릅니다. 명목 Power와 설정값을 확인해 주세요.")
    ref = points[refs].mean(axis=1)
    delta = points.sub(ref, axis=0)
    centered = delta.sub(delta.mean(), axis=1)
    recipe[MEAN] = points.mean()
    recipe[TARGET] = recipe[MEAN] - 3300
    recipe[REF] = recipe[MEAN] - ref.mean()
    recipe[NU] = 100 * (points.max()-points.min()) / (points.max()+points.min())
    recipe[SPAN] = centered.max() - centered.min()
    return recipe.reset_index()


def linked_table(results, signals, variable, window):
    kpi = signals.loc[signals["변수"].eq(variable)].copy()
    fields = {f"{window} {m}{suffix}": m+suffix for m in METRICS for suffix in ("", "(%)")}
    fields[window+" 유효점"] = "유효점"
    right = kpi[["Run", "변수", "원 단위", *fields]].rename(columns=fields)
    if set(results.Run) != set(right.Run):
        raise ValueError("설비와 계측 Run 번호 불일치")
    t = results.merge(right, on="Run", validate="one_to_one", sort=False)
    t["명목 설정"] = t[PARAM[variable]]
    return t


def relation_plot(t, x, y, xlabel, trend):
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2 if trend else 1, cols=1, shared_xaxes=True,
                        vertical_spacing=.1)
    colors = ["#087f76" if c=="Reference" else "#4367b0" for c in t["조건"]]
    labels = [f"R{n}" for n in t.Run]
    info = [[label, c, float(s), float(a), float(b)] for label,c,s,a,b in
            zip(labels, t["조건"], t["명목 설정"], t[x], t[y])]
    for i, field in enumerate([x, y] if trend else [y], 1):
        fig.add_scatter(row=i, col=1, x=labels if trend else t[x].tolist(),
                        y=t[field].tolist(), mode="markers", marker=dict(size=11, color=colors),
                        customdata=info,
                        hovertemplate=("%{customdata[0]} · %{customdata[1]}<br>명목 설정 %{customdata[2]:g}"
                                       "<br>"+xlabel+" %{customdata[3]:.4f}<br>"+y+
                                       " %{customdata[4]:.3f}<extra></extra>"))
        fig.update_yaxes(title_text=xlabel if trend and i==1 else y, row=i, col=1)
    if trend:
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=labels)
        fig.update_xaxes(title_text="Depo 시작 시각 순서", row=2, col=1)
    else:
        fig.update_xaxes(title_text=xlabel)
    # 목표선이 지나치게 멀어 축이 늘어지는 경우에도 두께 목표는 표에서 확인 가능하다.
    if y in (MEAN, TARGET):
        fig.add_hline(y=3300 if y==MEAN else 0, line_dash="dash", line_color="#cf732b",
                      row=2 if trend else 1, col=1)
    fig.update_layout(height=470 if trend else 365, showlegend=False,
                      margin=dict(l=55, r=25, t=24, b=48))
    return fig


def show_link(eqp, thk, coord, signals, window, start, end):
    st.subheader("3. 설비 제어 특성과 증착 결과 비교")
    results = wafer_results(eqp, thk, coord)
    a, b = st.columns(2)
    group = a.radio("비교 대상", ["전체 Run", "Reference 6장"], horizontal=True, key="g63")
    name = b.selectbox("설비 변수", list(SIGNALS), key="v63")
    t = linked_table(results, signals, name, window)
    if group != "전체 Run":
        t = t[t["조건"]=="Reference"].copy()
    period = "전체 Depo" if window=="전체" else f"시작 {start}초 · 종료 {end}초 제외"
    st.caption(f"6-2와 같은 구간 · {period}  |  {len(t)}장 · Prerun 제외  |  설정 및 원 단위 지표는 {SIGNALS[name][2]}")
    a, b, c = st.columns([1, 1, 1.5])
    metric = a.selectbox("설비 지표", METRICS, key="m63")
    scale = b.radio("표시 단위", ["원 단위", "정규화 (%)"], horizontal=True, key="s63")
    y = c.selectbox("증착 결과", [MEAN, NU, SPAN, TARGET, REF], key="y63")
    x = metric if scale=="원 단위" else metric+"(%)"
    xlabel = name+" "+(f"{metric} ({SIGNALS[name][2]})" if x==metric else x)
    st.caption("청록색은 Reference, 파란색은 변경 조건입니다. 평균 두께와 목표 편차 그래프의 주황 점선은 목표 3,300 Å에 해당합니다.")
    kind = st.radio("그래프 보기", ["공정 순서 비교", "산점도"], horizontal=True, key="chart63")
    if t[x].nunique() <= 1:
        st.info("선택한 설비 지표에 Run 간 차이가 없어 증착 결과와의 관계를 구분하기 어렵습니다.")
    st.plotly_chart(relation_plot(t, x, y, xlabel, kind=="공정 순서 비교"), key="link63")
    if group=="전체 Run":
        st.caption("전체 Run에는 서로 다른 레시피가 섞여 있습니다. 설정값 변화와 추종 오차의 영향을 따로 해석하기 어렵습니다.")
    else:
        st.caption("같은 명목 레시피를 반복한 6장입니다. 공정 순서에 따른 변화가 함께 반영될 수 있습니다.")
    if y==SPAN:
        st.caption("공간 편차 Range는 Reference와의 위치별 두께 차이의 최대−최소입니다. Reference 각 장은 본인을 포함한 평균과 비교합니다.")
    first = list(dict.fromkeys(["Run", "조건", "명목 설정", x, y, MEAN, TARGET, REF, NU, SPAN, "유효점"]))
    order = first + [k for k in t if k not in first]
    table = t[order]
    st.dataframe(table.round(4), hide_index=True, height=285)
    st.caption("명목 설정은 STEP 02 레시피 값입니다. 오차는 각 시점의 설비 설정값을 기준으로 계산하며 RF는 USER RF SET을 사용합니다.")
    export = table.assign(평가구간=period)
    st.download_button("통합 결과 CSV 저장", export.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"STEP06_3_{PARAM[name]}_{len(t)}runs.csv", mime="text/csv")
