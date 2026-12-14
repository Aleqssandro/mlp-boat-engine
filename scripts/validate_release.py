from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

required_files = [
    ROOT / "0-Dados" / "DadosEZboalt.xls",
    ROOT / "0-Dados" / "full_complete_dataset_51pts.csv",
    ROOT / "0-Dados" / "modelo_final_cv.keras",
    ROOT / "0-Dados" / "scaler_X_final.pkl",
    ROOT / "1-EscolhaBanco" / "escolhaBanco_Pdc_rpm" / "ranking_similaridade_Pdc_rpm.csv",
    ROOT / "3-EscolhendoArquitetura" / "resultado_cv_top5_Pdc_rpm_eta" / "configuracao_modelo_final.json",
    ROOT / "4-Inferencia" / "results" / "dados_campo_com_inferencia.csv",
]

for path in required_files:
    if not path.exists():
        raise FileNotFoundError(f"Arquivo obrigatório ausente: {path}")

ranking = pd.read_csv(required_files[4], encoding="utf-8-sig").sort_values("Ranking")
sport3 = ranking.iloc[0]

if str(sport3["Ensaio"]) != "Sport 3":
    raise AssertionError("Sport 3 não ocupa o primeiro lugar no ranking de similaridade.")

if not np.isclose(float(sport3["In_domain_percent"]), 94.0, atol=0.01):
    raise AssertionError(
        f"In-domain de Sport 3 divergente do artigo: {sport3['In_domain_percent']} %"
    )

if not np.isclose(float(sport3["Cobertura_fabricante_percent"]), 16.0, atol=0.01):
    raise AssertionError("Cobertura do fabricante para Sport 3 deveria ser 16 %.")

config = json.loads(required_files[5].read_text(encoding="utf-8"))
if config.get("arquitetura") != "2-5-4-2-1":
    raise AssertionError("Arquitetura final divergente de 2-5-4-2-1.")

field = pd.read_csv(required_files[6], encoding="utf-8-sig")

if len(field) != 100:
    raise AssertionError(f"Sport 3 deveria conter 100 amostras válidas; encontrado: {len(field)}")

if "In_Domain_Pdc_rpm" not in field.columns:
    raise AssertionError("Classificação de domínio ausente na inferência.")

if int(field["In_Domain_Pdc_rpm"].sum()) != 94:
    raise AssertionError(
        f"Sport 3 deveria conter 94 amostras in-domain; encontrado: "
        f"{int(field['In_Domain_Pdc_rpm'].sum())}"
    )

checks = {
    "Eff_pred_percent": (82.576, 0.05),
    "Pmech_pred_W": (8284.0, 20.0),
    "Torque_pred_Nm": (29.538, 0.05),
}

for col, (target, atol) in checks.items():
    value = float(field[col].mean())
    if not np.isclose(value, target, atol=atol):
        raise AssertionError(f"Média de {col} divergente: {value} (esperado ~{target})")

print("Release validation: OK")
print(f"Sport 3 similarity score: {float(sport3['Similarity_Score']):.6f}")
print(f"Sport 3 in-domain: {float(sport3['In_domain_percent']):.2f} %")
print(f"Arquitetura final: {config['arquitetura']}")
print(f"Eficiência média Sport 3: {field['Eff_pred_percent'].mean():.3f} %")
