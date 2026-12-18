"""STEP 05. 측정 위치, 두께 분포, Reference 평균 및 위치별 편차."""
import io
import math
import re

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.patches import Circle
from matplotlib.cm import ScalarMappable
from scipy.interpolate import CloughTocher2DInterpolator
from scipy.spatial import Delaunay

COMMON = "전체 공통 범위 · 연속 히트맵"
LOCAL = "웨이퍼별 범위 · 등고선"
PALETTE = LinearSegmentedColormap.from_list(
    "thickness", ["#24449b", "#508ad6", "#a6d4ed", "#f6f5e9", "#fac499", "#e36b51", "#a01430"])


REF_RUNS = (2, 4, 6, 10, 13, 16)
REF = [f"Run#{n}" for n in REF_RUNS]
DIFF = "Reference 대비 두께 편차"
CENTERED = "평균 두께 차이를 제거한 공간 편차"
DIVERGING = LinearSegmentedColormap.from_list(
    "deviation", ["#164895", "#80b6e7", "#ffffff", "#f19477", "#ad1937"], N=257)


def compare(points):
    """행은 Site, 열은 웨이퍼. 모든 통계량을 보간 전에 계산한다."""
    reference = points[REF].mean(axis=1)
    diff = points.sub(reference, axis=0)
    mean_diff = diff.mean(axis=0)
    centered = diff.sub(mean_diff, axis=1)
    return reference, diff, centered


def symmetric_limit(values):
    # Run 선택과 무관하게 해당 모드의 전체 데이터에 같은 범위를 적용한다.
    return max(10, math.ceil(np.abs(values.to_numpy()).max() / 10) * 10)


def prepare(df_thk, df_coord):
    # 엑셀 행 순서에 의존하지 않고 No와 site로 연결한다.
    c, t = df_coord.copy(), df_thk.copy()
    c.columns = c.columns.str.strip().str.lower()
    t.columns = t.columns.str.strip()
    c = c[["site", "x", "y"]].apply(pd.to_numeric, errors="raise")
    t["No"] = pd.to_numeric(t["No"], errors="raise")
    for ids in (c.site, t.No):
        if len(ids) != 49 or set(ids) != set(range(1, 50)):
            raise ValueError("측정 위치 1~49의 중복이나 누락을 확인해 주세요.")
    if c.duplicated(["x","y"]).any() or not np.isfinite(c.values).all():
        raise ValueError("측정 좌표에 중복 또는 누락이 있습니다.")
    names = [f"Run#{i}" for i in range(1,19)]
    pre = [col for col in t if re.fullmatch(r"prerun\s*#?1", col, re.I)]
    if pre:
        t = t.rename(columns={pre[0]:"Prerun1"})
        names.append("Prerun1")
    sites = c.sort_values("site").set_index("site")
    points = t.set_index("No").loc[sites.index,names].apply(pd.to_numeric,errors="raise")
    if not np.isfinite(points.values).all() or (points <= 0).any().any():
        raise ValueError("49점 두께에 결측 또는 0 이하 값이 있습니다.")
    return sites, points


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=155, facecolor="white")
    return buf.getvalue()


def axes_xy(ax, coords=False):
    ax.set_aspect("equal")
    ax.set(xlim=(-164,164),ylim=(-164,164))
    ticks = [-150,-100,-50,0,50,100,150] if coords else [-100,0,100]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(length=0, labelsize=9 if coords else 7, colors="#516378", pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(color="#8394aa", alpha=.22, linewidth=.6)
    ax.add_patch(Circle((0,0),150, fill=False, edgecolor="#74899d", linewidth=.85))


@st.cache_data(show_spinner=False, max_entries=3)
def locations(sites):
    fig = Figure(figsize=(6.1,6.1),layout="constrained")
    ax = fig.subplots()
    axes_xy(ax, True)
    ax.set(xlabel="X (mm)", ylabel="Y (mm)")
    for site, row in sites.iterrows():
        ax.text(row.x,row.y,str(int(site)),ha="center",va="center",
                color="#12496a",fontsize=9,weight="bold",
                bbox=dict(boxstyle="circle,pad=0.35",fc="#def1fa",ec="#3983a5",lw=.85))
    return png(fig)


@st.cache_data(show_spinner=False, max_entries=10)
def maps(sites, points, selected, common, mode=None, mean_diff=None):
    # 공통 범위는 선택 변경과 무관하게 전체 실측값을 100 Å 단위로 바깥쪽 반올림한다.
    low = math.floor(points.values.min()/100)*100
    high = max(low+100,math.ceil(points.values.max()/100)*100)
    palette = PALETTE
    label = "Thickness (Å)"
    if mode in (DIFF, CENTERED):
        high = symmetric_limit(points)
        low = -high
        palette = DIVERGING
        label = "Thickness difference (Å)" if mode == DIFF else "Mean-centered difference (Å)"
    norm = Normalize(low, high)
    cols = min(5,len(selected))
    rows = math.ceil(len(selected)/cols)
    size = {1:5.5,2:4.3,3:3.7,4:3.25,5:3.05}[cols]
    top = .82 if common else .2
    height = rows*(size+0.89)+top
    width = cols*size
    fig = Figure(figsize=(width,height))
    grid = fig.add_gridspec(rows,cols,top=1-(top+.60)/height,bottom=.34/height,
                            left=.30/width,right=1-.12/width,hspace=.49,wspace=.19)
    if common:
        bar = fig.add_axes([.15,1-.49/height,.70,.14/height])
        scale = fig.colorbar(ScalarMappable(norm=norm,cmap=palette),cax=bar,orientation="horizontal")
        if mode:
            scale.set_ticks(np.linspace(low, high, 5))
        scale.ax.tick_params(labelsize=8,length=2)
        scale.outline.set_visible(False)
        bar.set_title(label,fontsize=10,pad=5)
    xy = sites[["x","y"]].to_numpy()
    tri = Delaunay(xy)
    axis = np.linspace(-150,150,241)
    xx,yy = np.meshgrid(axis,axis)
    for i,name in enumerate(selected):
        ax = fig.add_subplot(grid[i//cols,i%cols])
        z = points[name].to_numpy(dtype=float)
        lo,hi = z.min(),z.max()
        # 보간은 측정점으로 둘러싸인 영역에서만 수행한다. 과도한 극값은 표시하지 않는다.
        image = CloughTocher2DInterpolator(tri,z)(xx,yy).clip(lo,hi)
        if common:
            ax.imshow(image,origin="lower",extent=(-150,150,-150,150),
                      norm=norm,cmap=palette,interpolation="nearest")
        else:
            levels = np.linspace(lo,hi,11) if lo < hi else np.linspace(lo-1,hi+1,11)
            ax.contourf(xx,yy,image,levels=levels,cmap="RdYlBu_r")
            if hi > lo:
                lines=ax.contour(xx,yy,image,levels=levels[1:-1],colors="#303e4d",linewidths=.48,alpha=.72)
                if cols <= 2:
                    ax.clabel(lines,lines.levels[::2],fmt="%.0f",fontsize=8)
            ax.scatter(sites.x,sites.y,s=6 if cols>2 else 12,facecolors="white",
                       edgecolors="#435469",linewidths=.36,zorder=4)
        axes_xy(ax)
        if mode:
            tag = " (Ref)" if name in REF else ""
            title = (f"{name}{tag}   ·   Δavg {mean_diff[name]:+.1f} Å\n"
                     f"Range {hi-lo:.2f} Å")
        else:
            nu = 100 * (hi - lo) / (hi + lo)
            metric = "Map NU" if name == "Reference" else "WIW NU"
            title = f"{name}   ·   {z.mean():,.1f} Å\n{metric} {nu:.3f}%"
        ax.set_title(title, fontsize=10, weight="bold", color="#193551", pad=5)
        if not common:
            ax.set_xlabel(f"{lo:,.1f} – {hi:,.1f} Å",fontsize=8,color="#435469",labelpad=3)
    return png(fig)


def select_runs(key, names):
    st.session_state[key] = list(names)


def picker(points, prefix):
    names = list(points.columns)
    key = prefix + "_runs"
    if key not in st.session_state:
        select_runs(key, names)
    a, b, _ = st.columns([1, 1, 4])
    a.button("전체 선택", on_click=select_runs, args=(key, names), key=prefix+"_all")
    b.button("선택 해제", on_click=select_runs, args=(key, []), key=prefix+"_clear")
    return tuple(st.multiselect("표시할 웨이퍼", names, key=key))


def show_map(result, count, filename):
    st.image(result, width=min(1500, 640 if count == 1 else 440*count))
    st.download_button("현재 맵 PNG 저장", result, file_name="PECVD_"+filename+".png",
                       mime="image/png", key="save05_"+filename)


def show_thickness(sites, points):
    st.subheader("2. Run별 두께 분포")
    chosen = picker(points, "wafer05")
    mode = st.radio("색상 기준", [COMMON, LOCAL], horizontal=True, key="wafer05_mode")
    if not chosen:
        st.info("웨이퍼를 한 장 이상 선택해 주세요.")
        return
    common = mode == COMMON
    if common:
        st.caption("전체 웨이퍼에 같은 색상 범위를 적용합니다. 파란색은 얇은 곳, 빨간색은 두꺼운 곳입니다.")
    else:
        st.caption("각 장의 최소~최대 두께를 10구간으로 나눕니다. 흰 점은 실측 위치이며 하단은 실측 범위입니다.")
    st.caption("제목은 49점 실측 평균과 WIW NU입니다. NU = 100 × (최대−최소)/(최대+최소)이며 낮을수록 균일합니다.")
    show_map(maps(sites, points, chosen, common), len(chosen), "heatmap" if common else "contour")


def show_reference(sites, points, reference):
    st.subheader("3. Reference 평균 맵")
    st.caption("STEP 02 기준 조건 · Run " + ", ".join(map(str, REF_RUNS)) +
               "의 같은 위치끼리 평균을 내어 49점으로 표시합니다. 왼쪽 맵은 웨이퍼별 등고선과 같은 방식입니다.")
    left, right = st.columns([1, 1])
    with left:
        show_map(maps(sites, reference.to_frame("Reference"), ("Reference",), False), 1, "reference")
    with right:
        ref = points[REF]
        nu = 100 * (ref.max() - ref.min()) / (ref.max() + ref.min())
        st.metric("Reference 평균 두께", f"{reference.mean():,.2f} Å")
        st.metric("6장 개별 WIW NU의 평균", f"{nu.mean():.3f}%")
        st.caption("STEP 04와 같이 웨이퍼마다 NU를 구한 뒤 평균한 값입니다.")
        map_nu = 100 * (reference.max()-reference.min()) / (reference.max()+reference.min())
        st.metric("평균 맵의 NU", f"{map_nu:.3f}%")
        st.caption("좌표별 평균 49개로 계산한 값입니다. 각 장의 극값 위치가 다르면 평균 과정에서 차이가 줄어들 수 있습니다.")


def show_deviations(sites, points, diff, centered):
    st.subheader("4. Reference 대비 전체 웨이퍼 편차")
    chosen = picker(points, "diff05")
    mode = st.radio("편차 계산 방식", [DIFF, CENTERED], horizontal=True, key="diff05_mode")
    if not chosen:
        st.info("편차를 볼 웨이퍼를 선택해 주세요.")
        return
    raw = mode == DIFF
    values = diff if raw else centered
    if raw:
        st.caption("각 위치의 두께에서 같은 위치의 Reference 평균을 뺍니다. 빨강은 기준보다 두껍고 파랑은 얇습니다.")
    else:
        st.caption("각 위치의 편차에서 해당 웨이퍼의 평균 두께 차이를 뺍니다. 빨강은 평균 변화보다 큰 곳, 파랑은 작은 곳입니다. 파란 곳도 기준보다 두꺼울 수 있습니다.")
    st.caption(f"흰색은 0 Å입니다. 이 모드의 공통 범위는 ±{symmetric_limit(values)} Å이며 선택을 바꿔도 유지됩니다.")
    st.caption("Δavg는 원래 평균 두께 차이입니다. Range는 49점 편차의 최댓값과 최솟값 차이로, 평균을 빼도 같습니다. (Ref)는 본인을 포함한 6장 평균과 비교하므로 편차가 작게 나타날 수 있습니다.")
    result = maps(sites, values, chosen, True, mode, diff.mean())
    show_map(result, len(chosen), "difference" if raw else "centered")
    with st.expander("선택한 웨이퍼의 편차와 측정 위치 확인"):
        view = values.loc[:, list(chosen)]
        table = pd.DataFrame({
            "평균 두께 차이 (Å)": diff[list(chosen)].mean(),
            "편차 범위 (Å)": view.max()-view.min(),
            "최소 편차 (Å)": view.min(), "최소 Site": view.idxmin(),
            "최대 편차 (Å)": view.max(), "최대 Site": view.idxmax(),
        })
        st.dataframe(table.round(2).rename_axis("웨이퍼").reset_index(), hide_index=True)


def render(df_thk, df_coord):
    st.header("STEP 05. 웨이퍼 맵")
    try:
        sites, points = prepare(df_thk, df_coord)
    except (KeyError, ValueError) as exc:
        st.error(f"좌표 및 두께 원본 파일을 확인해 주세요. {exc}")
        return
    reference, diff, centered = compare(points)
    st.caption("통계량은 49개 실측점에서 계산합니다. 맵은 측정점 사이만 보간하고 최외곽 측정점 바깥은 비웁니다. Prerun은 비교용입니다.")
    with st.expander("1. 웨이퍼 측정 좌표 · 49개 Site", expanded=True):
        st.image(locations(sites), width=540)
        st.caption("숫자는 Site 번호입니다. 중심은 (0, 0)이고 위쪽이 +Y, 오른쪽이 +X입니다.")
    show_thickness(sites, points)
    st.divider()
    show_reference(sites, points, reference)
    st.divider()
    show_deviations(sites, points, diff, centered)
