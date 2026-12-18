import pandas as pd
from pathlib import Path


# %% 1. 데이터 경로 설정

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


# %% 2. 원본 데이터 불러오기

def load_data():

    df_eqp = pd.read_excel(
        DATA_DIR / "pjt2_eqp_parameters.xlsx"
    )

    df_thk = pd.read_excel(
        DATA_DIR / "pjt2_thickness.xlsx"
    )

    df_coord = pd.read_excel(
        DATA_DIR / "pjt2_coordinate.xlsx"
    )

    return df_eqp, df_thk, df_coord
# %%
