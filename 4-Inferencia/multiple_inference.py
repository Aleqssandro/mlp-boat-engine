import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from pathlib import Path
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "0-Dados"
STAGE1_DIR = ROOT / "1-EscolhaBanco" / "escolhaBanco_Pdc_rpm"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATA_FILE = DATA_DIR / "DadosEZboalt.xls"
MODEL_FILE = DATA_DIR / "modelo_final_cv.keras"
SCALER_FILE = DATA_DIR / "scaler_X_final.pkl"
MANUFACTURER_FILE = STAGE1_DIR / "dados_processados" / "fabricante_limpo.csv"
OUTPUT_FILE = RESULTS_DIR / "dados_campo_com_inferencia.csv"

SHEET_NAME = "Sport 3"
FEATURES = ["Pdc_W", "Speed_rpm"]

for path in (DATA_FILE, MODEL_FILE, SCALER_FILE, MANUFACTURER_FILE):
    if not path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")

model = tf.keras.models.load_model(MODEL_FILE)
model_scaler = joblib.load(SCALER_FILE)

df = pd.read_excel(DATA_FILE, sheet_name=SHEET_NAME, engine="xlrd")

def find_column(columns, candidates):
    normalized = {str(c).strip().lower(): c for c in columns}
    for candidate in candidates:
        key = candidate.strip().lower()
        if key in normalized:
            return normalized[key]
    raise KeyError(f"Nenhuma das colunas {candidates} foi encontrada.")

col_v = find_column(df.columns, ["Volt(v)", "Volt(V)", "Voltage(V)", "Voltage"])
col_i = find_column(df.columns, ["Current(a)", "Current(A)", "Current"])
col_n = find_column(df.columns, ["Motor Speed(rpm)", "Speed_rpm", "RPM"])

for col in (col_v, col_i, col_n):
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["Pdc_W"] = df[col_v] * df[col_i]
df["Speed_rpm"] = df[col_n]

valid = (
    np.isfinite(df["Pdc_W"])
    & np.isfinite(df["Speed_rpm"])
    & (df["Pdc_W"] > 0)
    & (df["Speed_rpm"] > 0)
)

field = df.loc[valid].copy().reset_index(drop=True)
X = field[FEATURES].to_numpy(dtype=np.float32)

eta_pred = model(
    model_scaler.transform(X),
    training=False,
).numpy().reshape(-1)

eta_pred = np.clip(eta_pred, 0.0, 1.0)

field["eta_pred"] = eta_pred
field["Eff_pred_percent"] = 100.0 * eta_pred
field["Pmech_pred_W"] = field["Pdc_W"] * eta_pred
field["Pout_pred_W"] = field["Pmech_pred_W"]
field["Torque_pred_Nm"] = (
    30.0 * field["Pmech_pred_W"]
    / (np.pi * field["Speed_rpm"])
)

manufacturer = pd.read_csv(MANUFACTURER_FILE, encoding="utf-8-sig")
X_fab = manufacturer[FEATURES].to_numpy(dtype=float)

domain_scaler = StandardScaler()
X_fab_norm = domain_scaler.fit_transform(X_fab)

nn_self = NearestNeighbors(n_neighbors=2, metric="euclidean")
nn_self.fit(X_fab_norm)
dist_self, _ = nn_self.kneighbors(X_fab_norm)
threshold = float(np.percentile(dist_self[:, 1], 95))

nn_domain = NearestNeighbors(n_neighbors=1, metric="euclidean")
nn_domain.fit(X_fab_norm)
dist_field, _ = nn_domain.kneighbors(
    domain_scaler.transform(field[FEATURES].to_numpy(dtype=float))
)

field["Domain_distance_Pdc_rpm"] = dist_field[:, 0]
field["Domain_threshold_P95"] = threshold
field["In_Domain_Pdc_rpm"] = field["Domain_distance_Pdc_rpm"] <= threshold

field.to_csv(OUTPUT_FILE, index=False)

print(f"Ensaio: {SHEET_NAME}")
print(f"Amostras válidas: {len(field)}")
print(f"Limiar P95 do domínio: {threshold:.6f}")
print(
    "In-domain: "
    f"{int(field['In_Domain_Pdc_rpm'].sum())}/{len(field)} "
    f"({100*field['In_Domain_Pdc_rpm'].mean():.2f} %)"
)
print(f"Eficiência média: {field['Eff_pred_percent'].mean():.3f} %")
print(f"Potência mecânica média: {field['Pmech_pred_W'].mean()/1000:.3f} kW")
print(f"Torque médio: {field['Torque_pred_Nm'].mean():.3f} N m")
print(f"Resultado salvo em: {OUTPUT_FILE}")
