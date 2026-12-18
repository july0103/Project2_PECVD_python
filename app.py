import streamlit as st
from data_loader import load_data
from steps import step01_eda, step02_dataset, step03_equipment, step04_thickness, step05_wafermap, step06_control

st.set_page_config(page_title="PECVD 공정 데이터 분석", layout="wide")


@st.cache_data
def get_data():
    return load_data()


df_eqp, df_thk, df_coord = get_data()
st.title("PECVD SiO₂ 공정 데이터 분석")
st.sidebar.title("분석 단계")
pages = [
    "STEP 01. 데이터 탐색 및 전처리",
    "STEP 02. 분석용 데이터프레임 구축",
    "STEP 03. 설비 시계열 분석",
    "STEP 04. 두께 및 균일도 분석",
    "STEP 05. 웨이퍼 맵",
    "STEP 06. 설비 제어 특성 분석",
]
menu = st.sidebar.radio("분석 메뉴 선택", pages)
if menu == pages[0]:
    step01_eda.render(df_eqp, df_thk, df_coord)
elif menu == pages[1]:
    step02_dataset.render(df_eqp, df_thk, df_coord)
elif menu == pages[2]:
    step03_equipment.render(df_eqp)
elif menu == pages[3]:
    step04_thickness.render(df_eqp, df_thk, df_coord)

elif menu == pages[4]:
    step05_wafermap.render(df_thk, df_coord)
else:
    step06_control.render(df_eqp, df_thk, df_coord)
