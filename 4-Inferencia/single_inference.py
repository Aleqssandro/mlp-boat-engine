import numpy as np
import joblib
import tensorflow as tf
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "0-Dados" / "modelo_final_cv.keras"
SCALER_PATH = ROOT / "0-Dados" / "scaler_X_final.pkl"

for path in (MODEL_PATH, SCALER_PATH):
    if not path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")

model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

Vdc = float(input("Insira a tensão DC [V]: "))
Idc = float(input("Insira a corrente DC [A]: "))
rpm = float(input("Insira a velocidade de rotação [rpm]: "))

Pdc = Vdc * Idc
if Pdc <= 0 or rpm <= 0:
    raise ValueError("Pdc e rotação devem ser positivas para operação motora.")

X = np.array([[Pdc, rpm]], dtype=np.float32)
eta = float(model(scaler.transform(X), training=False).numpy()[0, 0])
eta = float(np.clip(eta, 0.0, 1.0))

Pmech = Pdc * eta
torque = 30.0 * Pmech / (np.pi * rpm)

print(f"Pdc = {Pdc:.3f} W")
print(f"Eficiência estimada = {100*eta:.3f} %")
print(f"Potência mecânica estimada = {Pmech:.3f} W")
print(f"Torque estimado = {torque:.3f} N m")
