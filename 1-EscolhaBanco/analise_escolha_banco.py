# ============================================================
# SELEÇÃO DO DATASET DE CAMPO POR SIMILARIDADE OPERACIONAL
# Espaço de comparação: X = [Pdc, Speed_rpm], com Pdc = Vdc * Idc
# ============================================================

from pathlib import Path
import re
import unicodedata
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scienceplots
from scipy.stats import wasserstein_distance
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


# ============================================================
# 1. CONFIGURAÇÕES
# ============================================================

PATH_PROJECT = Path(__file__).parent.resolve()
PATH_DATA = PATH_PROJECT.parent / "0-Dados"
FABRICANTE_CSV = PATH_DATA / "full_complete_dataset_51pts.csv"
ENSAIOS_XLS = PATH_DATA / "DadosEZboalt.xls"
DIRETORIO_SAIDA = PATH_PROJECT / "escolhaBanco_Pdc_rpm"

ABAS_ENSAIOS = [
    "Eco 1", "Eco 2", "Eco 3",
    "Normal 1", "Normal 2", "Normal 3",
    "Sport 1", "Sport 2", "Sport 3"
]

cmap = plt.get_cmap("turbo")
cores_ensaios = cmap(np.linspace(0, 1, len(ABAS_ENSAIOS)))
mapa_cores = dict(zip(ABAS_ENSAIOS, cores_ensaios))

# Fonte de Pdc no fabricante:
# "Power_W" = usa potência fornecida pelo fabricante
# "VI" = calcula Pdc = Voltage_V * Current_A
FONTE_PDC_FABRICANTE = "VI"

FEATURES_SIMILARIDADE = ["Pdc_W", "Speed_rpm"]
TOLERANCIA_EFICIENCIA = 0.02
ACEITAR_REGENERACAO = False

PESO_DIST_MEDIA = 0.20
PESO_DIST_P95 = 0.20
PESO_FORA_DOMINIO = 0.20
PESO_FALTA_COBERTURA = 0.20
PESO_WASSERSTEIN = 0.20
PERCENTIL_DOMINIO = 95


# ============================================================
# 2. DIRETÓRIOS
# ============================================================

DIRETORIO_SAIDA.mkdir(parents=True, exist_ok=True)
DIR_GRAFICOS = DIRETORIO_SAIDA / "graficos"
DIR_INDIVIDUAIS = DIR_GRAFICOS / "ensaios_individuais"
DIR_DADOS = DIRETORIO_SAIDA / "dados_processados"
DIR_DESCARTADOS = DIRETORIO_SAIDA / "dados_descartados"

for diretorio in [DIR_GRAFICOS, DIR_INDIVIDUAIS, DIR_DADOS, DIR_DESCARTADOS]:
    diretorio.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. FUNÇÕES AUXILIARES
# ============================================================

def normalizar_nome_coluna(nome):
    nome = unicodedata.normalize("NFKD", str(nome).strip())
    nome = "".join(c for c in nome if not unicodedata.combining(c))
    nome = nome.lower().replace("º", "").replace("°", "")
    return re.sub(r"[^a-z0-9]+", "", nome)


def localizar_coluna(df, aliases):
    mapa = {normalizar_nome_coluna(col): col for col in df.columns}
    for alias in aliases:
        alias_norm = normalizar_nome_coluna(alias)
        if alias_norm in mapa:
            return mapa[alias_norm]
    return None


def converter_numerico(serie):
    if pd.api.types.is_numeric_dtype(serie):
        return pd.to_numeric(serie, errors="coerce")
    serie = serie.astype(str).str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(serie, errors="coerce")


def minmax_seguro(serie):
    serie = pd.Series(serie, dtype=float)
    minimo, maximo = serie.min(), serie.max()
    if np.isclose(minimo, maximo):
        return pd.Series(np.zeros(len(serie)), index=serie.index)
    return (serie - minimo) / (maximo - minimo)


def range_overlap_percent(referencia, teste):
    ref_min, ref_max = np.min(referencia), np.max(referencia)
    teste_min, teste_max = np.min(teste), np.max(teste)
    intersecao = max(0, min(ref_max, teste_max) - max(ref_min, teste_min))
    largura_ref = ref_max - ref_min
    return np.nan if np.isclose(largura_ref, 0) else intersecao / largura_ref


def salvar_figura(fig, nome, diretorio=DIR_GRAFICOS):
    fig.tight_layout()
    fig.savefig(diretorio / nome, dpi=300, bbox_inches="tight")
    plt.close(fig)


def boxplot_compativel(ax, dados, nomes):
    try:
        ax.boxplot(dados, tick_labels=nomes, showfliers=True)
    except TypeError:
        ax.boxplot(dados, labels=nomes, showfliers=True)


def adicionar_motivo(motivos, mascara, texto):
    for idx in motivos.index[mascara]:
        motivos.loc[idx] = texto if motivos.loc[idx] == "" else motivos.loc[idx] + "; " + texto


# ============================================================
# 4. FABRICANTE
# ============================================================

print("\n" + "=" * 80)
print("LEITURA E LIMPEZA DO DATASET DO FABRICANTE")
print("=" * 80)

if not FABRICANTE_CSV.exists():
    raise FileNotFoundError(f"Arquivo não encontrado: {FABRICANTE_CSV.resolve()}")

fabricante_raw = pd.read_csv(FABRICANTE_CSV)
print("\nColunas encontradas:")
for col in fabricante_raw.columns:
    print(f"  - {col}")

colunas_fabricante = ["Voltage_V", "Current_A", "Power_W", "Speed_rpm", "Pout_W"]
faltantes = [col for col in colunas_fabricante if col not in fabricante_raw.columns]
if faltantes:
    raise ValueError(f"Colunas ausentes no fabricante: {faltantes}")

fabricante = fabricante_raw.copy()
for col in colunas_fabricante:
    fabricante[col] = converter_numerico(fabricante[col])

fabricante["Linha_original"] = np.arange(1, len(fabricante) + 1)
fabricante["Pdc_calc_VI_W"] = fabricante["Voltage_V"] * fabricante["Current_A"]

if FONTE_PDC_FABRICANTE == "Power_W":
    fabricante["Pdc_W"] = fabricante["Power_W"]
elif FONTE_PDC_FABRICANTE == "VI":
    fabricante["Pdc_W"] = fabricante["Pdc_calc_VI_W"]
else:
    raise ValueError("FONTE_PDC_FABRICANTE deve ser 'Power_W' ou 'VI'.")

fabricante["Erro_Power_vs_VI_percent"] = np.where(
    fabricante["Power_W"].abs() > 1e-12,
    100 * (fabricante["Pdc_calc_VI_W"] - fabricante["Power_W"]).abs() / fabricante["Power_W"].abs(),
    np.nan,
)

fabricante["Eta_global_calc"] = np.where(
    fabricante["Pdc_W"] > 0,
    fabricante["Pout_W"] / fabricante["Pdc_W"],
    np.nan,
)

motivos = pd.Series("", index=fabricante.index, dtype="object")
for coluna in ["Voltage_V", "Current_A", "Pdc_W", "Speed_rpm", "Pout_W"]:
    adicionar_motivo(motivos, ~np.isfinite(fabricante[coluna]), f"{coluna} inválido")

adicionar_motivo(motivos, fabricante["Voltage_V"] <= 0, "tensão <= 0")
if not ACEITAR_REGENERACAO:
    adicionar_motivo(motivos, fabricante["Current_A"] <= 0, "corrente <= 0 / fora do modo motor")
adicionar_motivo(motivos, fabricante["Speed_rpm"] <= 0, "rpm <= 0")
adicionar_motivo(motivos, fabricante["Pdc_W"] <= 0, "Pdc <= 0")
adicionar_motivo(motivos, fabricante["Pout_W"] < 0, "Pout < 0")

mascara_eficiencia_impossivel = (
    (fabricante["Pdc_W"] > 0)
    & (fabricante["Pout_W"] > fabricante["Pdc_W"] * (1 + TOLERANCIA_EFICIENCIA))
)
adicionar_motivo(motivos, mascara_eficiencia_impossivel, "Pout > Pdc - eficiência global > 100%")

fabricante["Motivo_exclusao"] = motivos
fabricante_descartado = fabricante[fabricante["Motivo_exclusao"] != ""].copy()
fabricante = fabricante[fabricante["Motivo_exclusao"] == ""].copy().reset_index(drop=True)

fabricante.to_csv(DIR_DADOS / "fabricante_limpo.csv", index=False)
fabricante_descartado.to_csv(DIR_DESCARTADOS / "fabricante_descartados.csv", index=False)

print(f"\nPontos originais: {len(fabricante_raw)}")
print(f"Pontos válidos: {len(fabricante)}")
print(f"Pontos descartados: {len(fabricante_descartado)}")
print(f"\nFonte da Pdc no fabricante:\n  {FONTE_PDC_FABRICANTE}")
print("\nFaixa da referência limpa:")
print(f"Pdc: {fabricante['Pdc_W'].min():.2f} a {fabricante['Pdc_W'].max():.2f} W")
print(f"rpm: {fabricante['Speed_rpm'].min():.2f} a {fabricante['Speed_rpm'].max():.2f} rpm")


# ============================================================
# 5. LEITURA DO EXCEL
# ============================================================

print("\n" + "=" * 80)
print("LEITURA E LIMPEZA DOS ENSAIOS DE CAMPO")
print("=" * 80)

if not ENSAIOS_XLS.exists():
    raise FileNotFoundError(f"Arquivo não encontrado: {ENSAIOS_XLS.resolve()}")

xls = pd.ExcelFile(ENSAIOS_XLS, engine="xlrd")
print("\nAbas encontradas:")
for aba in xls.sheet_names:
    print(f"  - {aba}")


# ============================================================
# 6. CARREGA CADA ENSAIO
# ============================================================

ensaios = {}
resumo_limpeza = []

for nome_aba in ABAS_ENSAIOS:
    if nome_aba not in xls.sheet_names:
        warnings.warn(f"Aba '{nome_aba}' não encontrada.")
        continue

    df = pd.read_excel(ENSAIOS_XLS, sheet_name=nome_aba, engine="xlrd")

    col_ord = localizar_coluna(df, ["Ord.", "Ord", "Order"])
    col_tempo = localizar_coluna(df, ["Record Time", "RecordTime", "Time"])
    col_rpm = localizar_coluna(df, ["Motor Speed(rpm)", "MotorSpeed(rpm)", "Motor Speed"])
    col_voltage = localizar_coluna(df, ["Volt(V)", "Voltage(V)", "Volt", "Voltage"])
    col_current = localizar_coluna(df, ["Current(A)", "Current(a)", "Current"])
    col_speed_kmh = localizar_coluna(df, ["Speed(km/h)", "Speed km/h"])
    col_temp_motor = localizar_coluna(df, ["Motor Temp(°C)", "Motor Temp(C)", "Motor Temp"])
    col_temp_ctrl = localizar_coluna(df, ["Ctrl Temp(°C)", "Ctrl Temp(C)", "Ctrl Temp"])
    col_speed_mode = localizar_coluna(df, ["Speed Mode", "SpeedMode", "Mode"])

    obrigatorias = {"Motor Speed(rpm)": col_rpm, "Volt(V)": col_voltage, "Current(A)": col_current}
    problemas = [nome for nome, valor in obrigatorias.items() if valor is None]
    if problemas:
        raise ValueError(
            f"\nAba '{nome_aba}': faltam as colunas {problemas}\n"
            f"Encontradas: {list(df.columns)}"
        )

    pad = pd.DataFrame()
    pad["Linha_original"] = np.arange(1, len(df) + 1)
    if col_ord is not None:
        pad["Ord"] = df[col_ord]
    if col_tempo is not None:
        pad["Record_Time"] = df[col_tempo]

    pad["Speed_rpm"] = converter_numerico(df[col_rpm])
    pad["Voltage_V"] = converter_numerico(df[col_voltage])
    pad["Current_A"] = converter_numerico(df[col_current])

    if col_speed_kmh is not None:
        pad["Vehicle_Speed_kmh"] = converter_numerico(df[col_speed_kmh])
    if col_temp_motor is not None:
        pad["Motor_Temp_C"] = converter_numerico(df[col_temp_motor])
    if col_temp_ctrl is not None:
        pad["Ctrl_Temp_C"] = converter_numerico(df[col_temp_ctrl])
    if col_speed_mode is not None:
        pad["Speed_Mode"] = df[col_speed_mode]

    pad["Ensaio"] = nome_aba
    pad["Pdc_W"] = pad["Voltage_V"] * pad["Current_A"]
    total_original = len(pad)

    motivos = pd.Series("", index=pad.index, dtype="object")
    for coluna in ["Voltage_V", "Current_A", "Speed_rpm", "Pdc_W"]:
        adicionar_motivo(motivos, ~np.isfinite(pad[coluna]), f"{coluna} inválido")

    adicionar_motivo(motivos, pad["Voltage_V"] <= 0, "tensão <= 0")
    if not ACEITAR_REGENERACAO:
        adicionar_motivo(motivos, pad["Current_A"] <= 0, "corrente <= 0 / regeneração ou coasting")
    adicionar_motivo(motivos, pad["Speed_rpm"] <= 0, "rpm <= 0")
    adicionar_motivo(motivos, pad["Pdc_W"] <= 0, "Pdc <= 0")

    pad["Motivo_exclusao"] = motivos
    descartados = pad[pad["Motivo_exclusao"] != ""].copy()
    pad_limpo = pad[pad["Motivo_exclusao"] == ""].copy().reset_index(drop=True)

    # Pontos fora da faixa do fabricante NÃO são removidos, pois isso faz parte da análise de similaridade.
    ensaios[nome_aba] = pad_limpo

    nome_base = nome_aba.replace(" ", "_")
    pad_limpo.to_csv(DIR_DADOS / f"{nome_base}_limpo.csv", index=False)
    descartados.to_csv(DIR_DESCARTADOS / f"{nome_base}_descartados.csv", index=False)

    resumo_limpeza.append({
        "Ensaio": nome_aba,
        "N_original": total_original,
        "N_valido": len(pad_limpo),
        "N_descartado": len(descartados),
        "Descartado_percent": 100 * len(descartados) / total_original if total_original > 0 else np.nan,
    })

    print(f"{nome_aba:10s}: {len(pad_limpo):4d} válidos | {len(descartados):3d} descartados")

if not ensaios:
    raise RuntimeError("Nenhum ensaio válido foi carregado.")

resumo_limpeza_df = pd.DataFrame(resumo_limpeza)
resumo_limpeza_df.to_csv(DIRETORIO_SAIDA / "resumo_limpeza.csv", index=False)
resumo_limpeza_df.to_excel(DIRETORIO_SAIDA / "resumo_limpeza.xlsx", index=False)


# ============================================================
# 7. NORMALIZAÇÃO - scaler treinado SOMENTE no fabricante
# ============================================================

scaler = StandardScaler()
X_fab = fabricante[FEATURES_SIMILARIDADE].to_numpy()
X_fab_norm = scaler.fit_transform(X_fab)

print("\n" + "=" * 80)
print("PARÂMETROS DE NORMALIZAÇÃO")
print("=" * 80)
print("\nVariáveis efetivamente utilizadas:")
for feature in FEATURES_SIMILARIDADE:
    print(f"  - {feature}")

print("\nParâmetros calculados no fabricante:")
for i, feature in enumerate(FEATURES_SIMILARIDADE):
    print(f"{feature:12s}: média = {scaler.mean_[i]:.6f} | desvio = {scaler.scale_[i]:.6f}")

scaler_df = pd.DataFrame({"Feature": FEATURES_SIMILARIDADE, "Media": scaler.mean_, "Desvio": scaler.scale_})
scaler_df.to_csv(DIRETORIO_SAIDA / "parametros_normalizacao.csv", index=False)


# ============================================================
# 8. LIMIAR DO DOMÍNIO
# ============================================================

knn_fabricante = NearestNeighbors(n_neighbors=2, metric="euclidean")
knn_fabricante.fit(X_fab_norm)
dist_fab, _ = knn_fabricante.kneighbors(X_fab_norm)
dist_vizinho_fabricante = dist_fab[:, 1]
limiar_dominio = np.percentile(dist_vizinho_fabricante, PERCENTIL_DOMINIO)

print("\n" + "=" * 80)
print("LIMIAR DO DOMÍNIO")
print("=" * 80)
print("Espaço operacional: [Pdc_W, Speed_rpm]")
print(f"Percentil: P{PERCENTIL_DOMINIO}")
print(f"Limiar normalizado: {limiar_dominio:.6f}")


# ============================================================
# 9. NEAREST NEIGHBOR
# ============================================================

nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
nn.fit(X_fab_norm)


# ============================================================
# 10. ANÁLISE DOS 9 ENSAIOS
# ============================================================

resultados = []
distancias_por_ensaio = {}

for nome_aba, campo in ensaios.items():
    print("\n" + "-" * 80)
    print(f"Analisando: {nome_aba}")
    print("-" * 80)

    X_campo = campo[FEATURES_SIMILARIDADE].to_numpy()
    X_campo_norm = scaler.transform(X_campo)

    # Campo -> fabricante
    distancias, indices = nn.kneighbors(X_campo_norm)
    distancias, indices = distancias[:, 0], indices[:, 0]

    campo = campo.copy()
    campo["NN_distance_Pdc_rpm"] = distancias
    campo["Fabricante_NN_index"] = indices
    campo["In_Domain_Pdc_rpm"] = campo["NN_distance_Pdc_rpm"] <= limiar_dominio

    dist_media = np.mean(distancias)
    dist_mediana = np.median(distancias)
    dist_p95 = np.percentile(distancias, 95)
    dist_max = np.max(distancias)
    in_domain_rate = np.mean(campo["In_Domain_Pdc_rpm"])

    # Fabricante -> campo (cobertura)
    nn_campo = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn_campo.fit(X_campo_norm)
    dist_fab_para_campo, _ = nn_campo.kneighbors(X_fab_norm)
    dist_fab_para_campo = dist_fab_para_campo[:, 0]
    cobertura_fabricante = np.mean(dist_fab_para_campo <= limiar_dominio)

    # Wasserstein
    wasserstein_pdc = wasserstein_distance(X_fab_norm[:, 0], X_campo_norm[:, 0])
    wasserstein_rpm = wasserstein_distance(X_fab_norm[:, 1], X_campo_norm[:, 1])
    wasserstein_media = np.mean([wasserstein_pdc, wasserstein_rpm])

    # Sobreposição de faixas
    overlap_pdc = range_overlap_percent(fabricante["Pdc_W"], campo["Pdc_W"])
    overlap_rpm = range_overlap_percent(fabricante["Speed_rpm"], campo["Speed_rpm"])
    overlap_medio = np.nanmean([overlap_pdc, overlap_rpm])

    resultados.append({
        "Ensaio": nome_aba,
        "N_pontos": len(campo),
        "Dist_media": dist_media,
        "Dist_mediana": dist_mediana,
        "Dist_P95": dist_p95,
        "Dist_max": dist_max,
        "In_domain_percent": 100 * in_domain_rate,
        "Out_domain_percent": 100 * (1 - in_domain_rate),
        "Cobertura_fabricante_percent": 100 * cobertura_fabricante,
        "Wasserstein_Pdc": wasserstein_pdc,
        "Wasserstein_rpm": wasserstein_rpm,
        "Wasserstein_media": wasserstein_media,
        "Range_overlap_Pdc_percent": 100 * overlap_pdc,
        "Range_overlap_rpm_percent": 100 * overlap_rpm,
        "Range_overlap_medio_percent": 100 * overlap_medio,
        "Pdc_min_W": campo["Pdc_W"].min(),
        "Pdc_max_W": campo["Pdc_W"].max(),
        "Pdc_media_W": campo["Pdc_W"].mean(),
        "Pdc_std_W": campo["Pdc_W"].std(),
        "rpm_min": campo["Speed_rpm"].min(),
        "rpm_max": campo["Speed_rpm"].max(),
        "rpm_media": campo["Speed_rpm"].mean(),
        "rpm_std": campo["Speed_rpm"].std(),
        "V_media": campo["Voltage_V"].mean(),
        "I_media": campo["Current_A"].mean(),
    })

    distancias_por_ensaio[nome_aba] = distancias

    nome_base = nome_aba.replace(" ", "_")
    campo.to_csv(DIR_DADOS / f"{nome_base}_distancias_Pdc_rpm.csv", index=False)

    # Gráfico individual principal: Pdc x rpm
    pparam = dict(xlabel="Motor Speed [rpm]", ylabel="DC Input Power [kW]")
    with plt.style.context(["science", "ieee", "no-latex"]):
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        ax.scatter(fabricante["Speed_rpm"], fabricante["Pdc_W"] / 1000, s=18, label="Manufacturer")
        ax.scatter(campo["Speed_rpm"], campo["Pdc_W"] / 1000, s=8, alpha=0.65, label=nome_aba)
        ax.set(**pparam)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize="xx-small")
        salvar_figura(fig, f"{nome_base}_Pdc_rpm.jpg", DIR_INDIVIDUAIS)


# ============================================================
# 11. RESULTADOS E SCORE
# ============================================================

resultado_df = pd.DataFrame(resultados)
resultado_df["Score_dist_media"] = minmax_seguro(resultado_df["Dist_media"])
resultado_df["Score_dist_P95"] = minmax_seguro(resultado_df["Dist_P95"])
resultado_df["Score_out_domain"] = minmax_seguro(resultado_df["Out_domain_percent"])
resultado_df["Falta_cobertura_percent"] = 100 - resultado_df["Cobertura_fabricante_percent"]
resultado_df["Score_falta_cobertura"] = minmax_seguro(resultado_df["Falta_cobertura_percent"])
resultado_df["Score_wasserstein"] = minmax_seguro(resultado_df["Wasserstein_media"])

resultado_df["Similarity_Score"] = (
    PESO_DIST_MEDIA * resultado_df["Score_dist_media"]
    + PESO_DIST_P95 * resultado_df["Score_dist_P95"]
    + PESO_FORA_DOMINIO * resultado_df["Score_out_domain"]
    + PESO_FALTA_COBERTURA * resultado_df["Score_falta_cobertura"]
    + PESO_WASSERSTEIN * resultado_df["Score_wasserstein"]
)

resultado_df = resultado_df.sort_values("Similarity_Score", ascending=True).reset_index(drop=True)
resultado_df["Ranking"] = np.arange(1, len(resultado_df) + 1)
colunas = ["Ranking"] + [col for col in resultado_df.columns if col != "Ranking"]
resultado_df = resultado_df[colunas]

resultado_df.to_csv(DIRETORIO_SAIDA / "ranking_similaridade_Pdc_rpm.csv", index=False)
resultado_df.to_excel(DIRETORIO_SAIDA / "ranking_similaridade_Pdc_rpm.xlsx", index=False)


# ============================================================
# 12. GRÁFICOS GERAIS
# ============================================================

# Pdc x RPM
pparam = dict(xlabel="Motor Speed [rpm]", ylabel="DC Input Power [kW]")
with plt.style.context(["science", "ieee", "no-latex"]):
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.scatter(fabricante["Speed_rpm"], fabricante["Pdc_W"] / 1000, s=10, label="Manufacturer")
    for nome_aba in ABAS_ENSAIOS:
        if nome_aba in ensaios:
            campo = ensaios[nome_aba]
            ax.scatter(campo["Speed_rpm"], campo["Pdc_W"] / 1000, s=3, alpha=0.45, color=mapa_cores[nome_aba], label=nome_aba)
    ax.set(**pparam)

    # Tamanho dos rótulos dos eixos
    ax.set_xlabel("Motor Speed [rpm]", fontsize=11)
    ax.set_ylabel("DC Input Power [kW]", fontsize=11)

    # Tamanho dos números dos eixos
    ax.tick_params(axis="both", labelsize=9)

    # Legenda dentro da área do gráfico
    ax.legend(
        loc="upper left",
        fontsize=6,
        ncol=1,
        frameon=True
    )

    # ax.grid(alpha=0.25)
    
    salvar_figura(fig, "01_all_Pdc_rpm.jpg")

# Boxplot das distâncias
nomes_ranking = resultado_df["Ensaio"].tolist()
dados_boxplot = [distancias_por_ensaio[nome] for nome in nomes_ranking]
pparam = dict(xlabel="Field Test", ylabel=r"Normalized Distance in [$P_{dc}$, rpm]")
with plt.style.context(["science", "ieee", "no-latex"]):
    fig, ax = plt.subplots(figsize=(7.16, 4.2))
    boxplot_compativel(ax, dados_boxplot, nomes_ranking)
    ax.axhline(limiar_dominio, linestyle="--", linewidth=1.0, label=f"Domain threshold (P{PERCENTIL_DOMINIO})")
    ax.set(**pparam)
    ax.tick_params(axis="x", labelrotation=45)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize="xx-small")
    salvar_figura(fig, "02_boxplot_distances_Pdc_rpm.jpg")

# Ranking de similaridade
ranking_plot = resultado_df.sort_values("Similarity_Score", ascending=False)
pparam = dict(xlabel="Similarity Score", ylabel="Field Test")
with plt.style.context(["science", "ieee", "no-latex"]):
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.barh(ranking_plot["Ensaio"], ranking_plot["Similarity_Score"])
    ax.set(**pparam)
    ax.grid(axis="x", alpha=0.25)
    salvar_figura(fig, "03_similarity_ranking_Pdc_rpm.jpg")

# In-domain
ranking_domain = resultado_df.sort_values("In_domain_percent", ascending=True)
pparam = dict(xlabel=r"In-domain Points [\%]", ylabel="Field Test")
with plt.style.context(["science", "ieee", "no-latex"]):
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.barh(ranking_domain["Ensaio"], ranking_domain["In_domain_percent"])
    ax.set_xlim(0, 100)
    ax.set(**pparam)
    ax.grid(axis="x", alpha=0.25)
    salvar_figura(fig, "04_in_domain_Pdc_rpm.jpg")

# Cobertura
ranking_cobertura = resultado_df.sort_values("Cobertura_fabricante_percent", ascending=True)
pparam = dict(xlabel=r"Manufacturer Coverage [\%]", ylabel="Field Test")
with plt.style.context(["science", "ieee", "no-latex"]):
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.barh(ranking_cobertura["Ensaio"], ranking_cobertura["Cobertura_fabricante_percent"])
    ax.set_xlim(0, 100)
    ax.set(**pparam)
    ax.grid(axis="x", alpha=0.25)
    salvar_figura(fig, "05_manufacturer_coverage_Pdc_rpm.jpg")


# ============================================================
# 13. ANÁLISE AGREGADA POR MODO
# ============================================================

modo_resultados = []

for modo in ["Eco", "Normal", "Sport"]:
    abas_modo = [nome for nome in ensaios if nome.startswith(modo)]
    if not abas_modo:
        continue

    dados_modo = pd.concat([ensaios[nome] for nome in abas_modo], ignore_index=True)
    X_modo = dados_modo[FEATURES_SIMILARIDADE].to_numpy()
    X_modo_norm = scaler.transform(X_modo)

    dist_modo, _ = nn.kneighbors(X_modo_norm)
    dist_modo = dist_modo[:, 0]

    nn_modo = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn_modo.fit(X_modo_norm)
    dist_fab_modo, _ = nn_modo.kneighbors(X_fab_norm)
    dist_fab_modo = dist_fab_modo[:, 0]
    cobertura_modo = np.mean(dist_fab_modo <= limiar_dominio)

    w_pdc = wasserstein_distance(X_fab_norm[:, 0], X_modo_norm[:, 0])
    w_rpm = wasserstein_distance(X_fab_norm[:, 1], X_modo_norm[:, 1])

    modo_resultados.append({
        "Modo": modo,
        "N_pontos": len(dados_modo),
        "Dist_media": np.mean(dist_modo),
        "Dist_mediana": np.median(dist_modo),
        "Dist_P95": np.percentile(dist_modo, 95),
        "Dist_max": np.max(dist_modo),
        "In_domain_percent": 100 * np.mean(dist_modo <= limiar_dominio),
        "Cobertura_fabricante_percent": 100 * cobertura_modo,
        "Wasserstein_Pdc": w_pdc,
        "Wasserstein_rpm": w_rpm,
        "Wasserstein_media": np.mean([w_pdc, w_rpm]),
    })

modo_df = pd.DataFrame(modo_resultados)
modo_df.to_csv(DIRETORIO_SAIDA / "comparacao_por_modo_Pdc_rpm.csv", index=False)
modo_df.to_excel(DIRETORIO_SAIDA / "comparacao_por_modo_Pdc_rpm.xlsx", index=False)


# ============================================================
# 14. RELATÓRIO TXT
# ============================================================

melhor = resultado_df.iloc[0]
relatorio_path = DIRETORIO_SAIDA / "relatorio_escolha_banco_Pdc_rpm.txt"

with open(relatorio_path, "w", encoding="utf-8") as arquivo:
    arquivo.write("ANÁLISE DE SIMILARIDADE Pdc × VELOCIDADE\n")
    arquivo.write("=" * 70 + "\n\n")
    arquivo.write("Espaço utilizado:\n  - Pdc_W\n  - Speed_rpm\n\n")
    arquivo.write("Campo:\nPdc = Vdc * Idc\n\n")
    arquivo.write(f"Fabricante:\nPdc obtida por: {FONTE_PDC_FABRICANTE}\n\n")
    arquivo.write(
        "Critérios de limpeza:\n"
        "  - valores não finitos removidos\n"
        "  - tensão <= 0 removida\n"
        "  - corrente <= 0 removida\n"
        "  - rpm <= 0 removido\n"
        "  - Pdc <= 0 removida\n"
        "  - operação regenerativa fora do escopo\n"
        "  - fabricante: Pout > Pdc incompatível removido\n\n"
    )
    arquivo.write(f"Limiar do domínio: {limiar_dominio:.6f}\n\n")
    arquivo.write("RANKING\n" + "-" * 70 + "\n")

    for _, linha in resultado_df.iterrows():
        arquivo.write(
            f"{int(linha['Ranking']):2d}. {linha['Ensaio']:10s} | "
            f"Score={linha['Similarity_Score']:.4f} | Dmean={linha['Dist_media']:.4f} | "
            f"P95={linha['Dist_P95']:.4f} | In-domain={linha['In_domain_percent']:.2f}% | "
            f"Cobertura={linha['Cobertura_fabricante_percent']:.2f}% | W={linha['Wasserstein_media']:.4f}\n"
        )

    arquivo.write("\nMELHOR ENSAIO\n" + "=" * 70 + "\n")
    arquivo.write(f"Ensaio: {melhor['Ensaio']}\n")
    arquivo.write(f"Similarity Score: {melhor['Similarity_Score']:.6f}\n")
    arquivo.write(f"Distância média: {melhor['Dist_media']:.6f}\n")
    arquivo.write(f"Distância P95: {melhor['Dist_P95']:.6f}\n")
    arquivo.write(f"In-domain: {melhor['In_domain_percent']:.2f}%\n")
    arquivo.write(f"Cobertura: {melhor['Cobertura_fabricante_percent']:.2f}%\n")


# ============================================================
# 15. TERMINAL
# ============================================================

print("\n" + "=" * 100)
print("RANKING FINAL - SIMILARIDADE [Pdc_W, SPEED_RPM]")
print("=" * 100)

colunas_terminal = [
    "Ranking", "Ensaio", "N_pontos", "Similarity_Score", "Dist_media", "Dist_P95",
    "In_domain_percent", "Cobertura_fabricante_percent", "Wasserstein_media",
]
print(resultado_df[colunas_terminal].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n" + "=" * 100)
print(f"MELHOR ENSAIO: {melhor['Ensaio']}")
print(f"Similarity Score: {melhor['Similarity_Score']:.6f}")
print(f"Distância média: {melhor['Dist_media']:.6f}")
print(f"Distância P95: {melhor['Dist_P95']:.6f}")
print(f"In-domain: {melhor['In_domain_percent']:.2f}%")
print(f"Cobertura: {melhor['Cobertura_fabricante_percent']:.2f}%")
print("=" * 100)

print("\nCOMPARAÇÃO POR MODO")
print("=" * 100)
print(modo_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\n" + "=" * 100)
print("Resumo da limpeza:")
print(resumo_limpeza_df.to_string(index=False))
print("\nResultados salvos em:")
print(DIRETORIO_SAIDA.resolve())
