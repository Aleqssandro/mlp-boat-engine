import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from pathlib import Path


# ============================================================
# ARQUIVOS
# ============================================================

PROJECT_PATH = Path(__file__).parent.resolve()
ARQUIVO_DADOS = PROJECT_PATH / "dados" / "DadosEZboalt.xls"

MODEL_PATH = PROJECT_PATH / "model" / "modelo_final_cv.keras"
SCALER_PATH = PROJECT_PATH / "model" / "scaler_X_final.pkl"

RESULTS_PATH = PROJECT_PATH / "results"
RESULTS = RESULTS_PATH / "dados_campo_com_inferencia.csv"

RESULTS_PATH.mkdir(parents=True, exist_ok=True)

# ============================================================
# CARREGAMENTO
# ============================================================

modelo = tf.keras.models.load_model(
    MODEL_PATH
)

scaler = joblib.load(
    SCALER_PATH
)

df = pd.read_excel(
    ARQUIVO_DADOS, 
    sheet_name='Sport 3'
)

df["Volt(v)"] = pd.to_numeric(
    df["Volt(v)"],
    errors="coerce"
)

df["Current(a)"] = pd.to_numeric(
    df["Current(a)"],
    errors="coerce"
)

df["Motor Speed(rpm)"] = pd.to_numeric(
    df["Motor Speed(rpm)"],
    errors="coerce"
)


# ============================================================
# GRANDEZAS DE ENTRADA
# ============================================================

df["Pdc_W"] = (
    df["Volt(v)"]
    *
    df["Current(a)"]
)

df["Speed_rpm"] = (
    df["Motor Speed(rpm)"]
)


# ============================================================
# FILTRAGEM
# ============================================================

mascara_valida = (
    np.isfinite(df["Pdc_W"])
    &
    np.isfinite(df["Speed_rpm"])
    &
    (df["Pdc_W"] > 0)
    &
    (df["Speed_rpm"] > 0)
)

df_validos = df.loc[
    mascara_valida
].copy()


# ============================================================
# ENTRADA DA RNA
# ============================================================

X = df_validos[
    [
        "Pdc_W",
        "Speed_rpm"
    ]
].to_numpy(
    dtype=np.float32
)


# ============================================================
# MESMO SCALER DO TREINAMENTO
# ============================================================

X_scaled = scaler.transform(X)


# ============================================================
# INFERENCIA
# ============================================================

eta_pred = modelo(
    X_scaled,
    training=False
).numpy().reshape(-1)


eta_pred = np.clip(
    eta_pred,
    0.0,
    1.0
)


# ============================================================
# RESULTADOS
# ============================================================

df_validos["eta_pred"] = eta_pred

df_validos["Eff_pred_percent"] = (eta_pred * 100.0)

df_validos["Pout_pred_W"] = (df_validos["Pdc_W"]*df_validos["eta_pred"])

df_validos["Torque_pred_Nm"] = ((30 * df_validos["Pout_pred_W"]) / (np.pi*df_validos["Speed_rpm"]))


# ============================================================
# SALVAR
# ============================================================

df_validos.to_csv(
    RESULTS,
    index=False
)


print(
    df_validos[
        [
            "Pdc_W",
            "Speed_rpm",
            "Eff_pred_percent",
            "Pout_pred_W",
            "Torque_pred_Nm"
        ]
    ].head(20)
)