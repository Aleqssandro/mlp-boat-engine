from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

try:
    import scienceplots  # noqa: F401
    PLOT_STYLE = ["science", "ieee", "no-latex"]
except ImportError:
    PLOT_STYLE = ["default"]

try:
    import tensorflow as tf
except ImportError as exc:
    raise ImportError(
        "TensorFlow é necessário para gerar a Figura 13."
    ) from exc


# ============================================================
# CAMINHOS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "graficos"
OUT.mkdir(parents=True, exist_ok=True)

CV_BASE = (
    ROOT
    / "3-EscolhendoArquitetura"
    / "resultado_cv_top5_Pdc_rpm_eta"
)

MODEL = (
    ROOT
    / "0-Dados"
    / "modelo_final_cv.keras"
)

SCALER = (
    ROOT
    / "0-Dados"
    / "scaler_X_final.pkl"
)

CONFIG = (
    CV_BASE
    / "configuracao_modelo_final.json"
)

MANUFACTURER = (
    ROOT
    / "1-EscolhaBanco"
    / "escolhaBanco_Pdc_rpm"
    / "dados_processados"
    / "fabricante_limpo.csv"
)

INFERENCE = (
    ROOT
    / "4-Inferencia"
    / "results"
    / "dados_campo_com_inferencia.csv"
)

for path in (
    MODEL,
    SCALER,
    MANUFACTURER,
    INFERENCE,
):
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}"
        )


# ============================================================
# DADOS E MODELO
# ============================================================

selected = "2-5-4-2-1"

if CONFIG.exists():
    selected = json.loads(
        CONFIG.read_text(encoding="utf-8")
    )["arquitetura"]

model = tf.keras.models.load_model(
    MODEL
)

model_scaler = joblib.load(
    SCALER
)

fab = pd.read_csv(
    MANUFACTURER,
    encoding="utf-8-sig",
)

field = pd.read_csv(
    INFERENCE,
    encoding="utf-8-sig",
)

for col in ("Pdc_W", "Speed_rpm"):
    if col not in fab.columns:
        raise KeyError(
            f"Coluna '{col}' ausente em "
            f"{MANUFACTURER.name}."
        )

    if col not in field.columns:
        raise KeyError(
            f"Coluna '{col}' ausente em "
            f"{INFERENCE.name}."
        )


# ============================================================
# DOMÍNIO OPERACIONAL
# Mesma definição da Etapa 1:
# StandardScaler ajustado no fabricante + distância ao vizinho
# mais próximo + limiar P95 das distâncias NN do fabricante.
# ============================================================

FEATURES = [
    "Pdc_W",
    "Speed_rpm",
]

X_fab = fab[
    FEATURES
].to_numpy(dtype=float)

domain_scaler = StandardScaler()

X_fab_norm = domain_scaler.fit_transform(
    X_fab
)

knn_fab = NearestNeighbors(
    n_neighbors=2,
    metric="euclidean",
)

knn_fab.fit(
    X_fab_norm
)

dist_fab, _ = knn_fab.kneighbors(
    X_fab_norm
)

dist_nn_fab = dist_fab[:, 1]

threshold_recomputed = float(
    np.percentile(
        dist_nn_fab,
        95,
    )
)

# O CSV da inferência contém o limiar usado na Etapa 4.
# Compara-se esse valor ao reconstruído para detectar divergências.

threshold = threshold_recomputed

if "Domain_threshold_P95" in field.columns:
    threshold_values = pd.to_numeric(
        field["Domain_threshold_P95"],
        errors="coerce",
    ).dropna()

    if not threshold_values.empty:
        threshold_inference = float(
            threshold_values.median()
        )

        if not np.isclose(
            threshold_inference,
            threshold_recomputed,
            rtol=0,
            atol=1e-6,
        ):
            warnings.warn(
                "O limiar reconstruído na Figura 13 "
                f"({threshold_recomputed:.8f}) difere "
                "do limiar salvo na inferência "
                f"({threshold_inference:.8f}). "
                "Será usado o valor da Etapa 4."
            )

        threshold = threshold_inference


# ============================================================
# GRADE PARA O MAPA
# ============================================================

rpm_all = np.concatenate([
    fab["Speed_rpm"].to_numpy(dtype=float),
    field["Speed_rpm"].to_numpy(dtype=float),
])

pdc_all = np.concatenate([
    fab["Pdc_W"].to_numpy(dtype=float),
    field["Pdc_W"].to_numpy(dtype=float),
])

rpm_min = float(np.nanmin(rpm_all))
rpm_max = float(np.nanmax(rpm_all))

pdc_min = float(np.nanmin(pdc_all))
pdc_max = float(np.nanmax(pdc_all))

rpm_pad = 0.02 * (
    rpm_max - rpm_min
)

pdc_pad = 0.02 * (
    pdc_max - pdc_min
)

rpm_grid = np.linspace(
    rpm_min - rpm_pad,
    rpm_max + rpm_pad,
    360,
)

pdc_grid = np.linspace(
    pdc_min - pdc_pad,
    pdc_max + pdc_pad,
    300,
)

RPM, PDC = np.meshgrid(
    rpm_grid,
    pdc_grid,
)

X_grid = np.column_stack([
    PDC.ravel(),
    RPM.ravel(),
]).astype(np.float32)


# ============================================================
# PREDIÇÃO DA EFICIÊNCIA NA GRADE
# ============================================================

eta_grid = model.predict(
    model_scaler.transform(
        X_grid
    ),
    verbose=0,
).reshape(
    PDC.shape
) * 100.0


# ============================================================
# MÁSCARA PELO MESMO CRITÉRIO NN DA METODOLOGIA
# ============================================================

nn_domain = NearestNeighbors(
    n_neighbors=1,
    metric="euclidean",
)

nn_domain.fit(
    X_fab_norm
)

X_grid_domain_norm = domain_scaler.transform(
    X_grid.astype(float)
)

dist_grid, _ = nn_domain.kneighbors(
    X_grid_domain_norm
)

dist_grid = dist_grid[:, 0].reshape(
    PDC.shape
)

inside_domain = (
    dist_grid <= threshold
)

eta_masked = np.ma.array(
    eta_grid,
    mask=~inside_domain,
)

valid_eta = eta_grid[
    inside_domain
]

if valid_eta.size == 0:
    raise RuntimeError(
        "Nenhum ponto da grade foi classificado "
        "como pertencente ao domínio."
    )


# ============================================================
# CLASSIFICAÇÃO DOS PONTOS DE CAMPO
# ============================================================

def to_bool(series):
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(
            {"true", "1", "yes", "sim"}
        )
        .to_numpy(dtype=bool)
    )


if "In_Domain_Pdc_rpm" in field.columns:
    in_field = to_bool(
        field["In_Domain_Pdc_rpm"]
    )
else:
    X_field = field[
        FEATURES
    ].to_numpy(dtype=float)

    X_field_norm = domain_scaler.transform(
        X_field
    )

    dist_field, _ = nn_domain.kneighbors(
        X_field_norm
    )

    in_field = (
        dist_field[:, 0] <= threshold
    )

out_field = ~in_field


# ============================================================
# FIGURA
# ============================================================

with plt.style.context(PLOT_STYLE):
    fig, ax = plt.subplots(
        figsize=(7.0, 3.8),
        constrained_layout=True,
    )

    levels = np.linspace(
        float(np.nanmin(valid_eta)),
        float(np.nanmax(valid_eta)),
        16,
    )

    contour = ax.contourf(
        RPM,
        PDC / 1000.0,
        eta_masked,
        levels=levels,
        cmap="viridis",
    )

    # Pontos do fabricante
    ax.scatter(
        fab["Speed_rpm"],
        fab["Pdc_W"] / 1000.0,
        s=18,
        marker="o",
        facecolors="none",
        edgecolors="black",
        linewidths=0.7,
        label="Manufacturer points",
        zorder=4,
    )

    # Sport 3 - pontos dentro do domínio
    ax.scatter(
        field.loc[
            in_field,
            "Speed_rpm",
        ],
        field.loc[
            in_field,
            "Pdc_W",
        ] / 1000.0,
        s=11,
        marker="x",
        linewidths=0.7,
        label="Sport 3 - in-domain",
        zorder=5,
    )

    # Sport 3 - pontos fora do domínio
    # Marcador geométrico distinto e maior para que os seis pontos
    # sejam identificáveis mesmo em escala de cinza.
    if np.any(out_field):
        ax.scatter(
            field.loc[
                out_field,
                "Speed_rpm",
            ],
            field.loc[
                out_field,
                "Pdc_W",
            ] / 1000.0,
            s=30,
            marker="D",
            facecolors="none",
            edgecolors="black",
            linewidths=1.0,
            label="Sport 3 - out-of-domain",
            zorder=7,
        )

    cbar = fig.colorbar(
        contour,
        ax=ax,
        pad=0.02,
    )

    cbar.set_label(
        "Estimated efficiency [%]"
    )

    ax.set_xlabel(
        "Motor speed [rpm]"
    )

    ax.set_ylabel(
        "DC input power [kW]"
    )

    ax.legend(
        loc="best",
        fontsize=5.8,
        frameon=True,
    )

    ax.grid(False)

    # --------------------------------------------------------
    # Exportação
    # --------------------------------------------------------

    for ext in ("pdf", "png"):
        fig.savefig(
            OUT
            / (
                f"Figura13_mapa_eficiencia_"
                f"{selected}.{ext}"
            ),
            dpi=600 if ext == "png" else None,
            bbox_inches="tight",
        )

    plt.close(fig)


# ============================================================
# TERMINAL
# ============================================================

print(f"Arquitetura usada: {selected}")

print(
    f"Limiar de domínio P95: "
    f"{threshold:.6f}"
)

print(
    f"Sport 3 in-domain: "
    f"{int(np.sum(in_field))}/"
    f"{len(field)} "
    f"({100*np.mean(in_field):.2f} %)"
)

print(
    f"Sport 3 out-of-domain: "
    f"{int(np.sum(out_field))}/"
    f"{len(field)} "
    f"({100*np.mean(out_field):.2f} %)"
)

print(
    "Mapa limitado pelo critério de domínio NN "
    "definido na metodologia."
)

print(
    "Marcadores: x = in-domain; "
    "diamante = out-of-domain."
)

print(
    f"Figura 13 salva em: {OUT}"
)