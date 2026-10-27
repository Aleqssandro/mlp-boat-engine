import numpy as np
import joblib
import tensorflow as tf
from pathlib import Path


# ============================================================
# CAMINHOS
# ============================================================

PROJECT_PATH = Path(__file__).parent.resolve()
MODEL_PATH = PROJECT_PATH / "model" / "modelo_final_cv.keras"
SCALER_PATH = PROJECT_PATH / "model" / "scaler_X_final.pkl"
# RESULT_PATH = PROJECT_PATH / "results"

# RESULT_PATH.mkdir(parents=True, exist_ok=True)


# ============================================================
# CARREGAMENTO
# ============================================================

modelo = tf.keras.models.load_model(
    MODEL_PATH
)

scaler = joblib.load(
    SCALER_PATH
)


# ============================================================
# EXEMPLO DE DADO MEDIDO
# ============================================================

Vdc = float(input("Insira a tensão DC [V] e pressione enter: ")) # 48.0       # V
Idc = float(input("Insira a corrente DC [A] e pressione enter: ")) # 120.0      # A
rpm = float(input("Insira a velocidade de rotação [rpm] e pressione enter: ")) # 3200.0     # rpm


# ============================================================
# CALCULO DE Pdc
# ============================================================

Pdc = Vdc * Idc


# ============================================================
# ENTRADA DA RNA
#
# Ordem obrigatoria:
# [Pdc_W, Speed_rpm]
# ============================================================

X = np.array(
    [[Pdc, rpm]],
    dtype=np.float32
)


# ============================================================
# NORMALIZACAO
# ============================================================

X_scaled = scaler.transform(X)


# ============================================================
# INFERENCIA
# ============================================================

eta_pred = modelo(
    X_scaled,
    training=False
).numpy()[0, 0]


# seguranca numerica
eta_pred = np.clip(
    eta_pred,
    0.0,
    1.0
)


# ============================================================
# GRANDEZAS FINAIS
# ============================================================

eficiencia_percent = (
    eta_pred * 100.0
)

Pout_pred = (
    Pdc * eta_pred
)

Torque_mec = (
    (30 * Pout_pred)/(np.pi*rpm)
)


# ============================================================
# RESULTADO
# ============================================================

print("=" * 60)
print("INFERENCIA DA RNA")
print("=" * 60)

print(f"Vdc                  : {Vdc:.2f} V")
print(f"Idc                  : {Idc:.2f} A")
print(f"Velocidade           : {rpm:.2f} rpm")
print(f"Pdc                  : {Pdc:.2f} W")

print("-" * 60)

print(
    f"Eficiencia estimada  : "
    f"{eficiencia_percent:.2f} %"
)

print(
    f"Pout estimada        : "
    f"{Pout_pred:.2f} W"
)

print(
    f"Torque estimado      : "
    f"{Torque_mec:.2f} N/m"
)

print("=" * 60)