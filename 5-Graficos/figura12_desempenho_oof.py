from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import scienceplots  # noqa: F401
    PLOT_STYLE = ["science", "ieee", "no-latex"]
except ImportError:
    PLOT_STYLE = ["default"]


# ============================================================
# CAMINHOS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "graficos"
OUT.mkdir(parents=True, exist_ok=True)

BASE = (
    ROOT
    / "3-EscolhendoArquitetura"
    / "resultado_cv_top5_Pdc_rpm_eta"
)

PRED = BASE / "predicoes_oof.csv"
CONFIG = BASE / "configuracao_modelo_final.json"
DATASET = BASE / "dataset_limpo.csv"

for path in (PRED, DATASET):
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}"
        )


# ============================================================
# DADOS
# ============================================================

selected = "2-5-4-2-1"
if CONFIG.exists():
    selected = json.loads(
        CONFIG.read_text(encoding="utf-8")
    )["arquitetura"]

df = pd.read_csv(
    PRED,
    encoding="utf-8-sig",
)

required_pred = [
    "arquitetura",
    "Amostra_ID",
    "eta_real_percent",
    "eta_pred_percent",
    "Pout_real_W",
    "Pout_pred_W",
    "Speed_rpm",
]
missing_pred = [
    col for col in required_pred
    if col not in df.columns
]
if missing_pred:
    raise KeyError(
        f"Colunas ausentes em {PRED.name}: "
        f"{missing_pred}"
    )

df = df[
    df["arquitetura"] == selected
].copy()

if df.empty:
    raise ValueError(
        f"Não há previsões OOF para "
        f"a arquitetura {selected}."
    )

manufacturer = pd.read_csv(
    DATASET,
    encoding="utf-8-sig",
)

if "Torque_Nm" not in manufacturer.columns:
    raise KeyError(
        "A coluna Torque_Nm não está presente "
        "em dataset_limpo.csv."
    )

if "Amostra_ID" not in manufacturer.columns:
    raise KeyError(
        "A coluna Amostra_ID não está presente "
        "em dataset_limpo.csv."
    )

torque_ref = manufacturer.set_index(
    "Amostra_ID"
)["Torque_Nm"]

df["Torque_real_Nm"] = df[
    "Amostra_ID"
].map(torque_ref)

if df["Torque_real_Nm"].isna().any():
    raise ValueError(
        "Há amostras OOF sem torque de referência."
    )

# Torque previsto derivado fisicamente da potência mecânica
# prevista e da rotação.
df["Torque_pred_Nm"] = (
    30.0
    * df["Pout_pred_W"]
    / (np.pi * df["Speed_rpm"])
)


# ============================================================
# AGREGAÇÃO DAS 10 REPETIÇÕES OOF
# ============================================================

# Cada amostra possui uma previsão OOF em cada repetição.
# A figura utiliza a média dessas previsões e o desvio-padrão
# entre repetições.
agg = df.groupby(
    "Amostra_ID",
    as_index=False,
).agg(
    eta_real_percent=(
        "eta_real_percent", "first"
    ),
    eta_pred_mean=(
        "eta_pred_percent", "mean"
    ),
    eta_pred_std=(
        "eta_pred_percent", "std"
    ),
    Pout_real_W=(
        "Pout_real_W", "first"
    ),
    Pout_pred_mean_W=(
        "Pout_pred_W", "mean"
    ),
    Pout_pred_std_W=(
        "Pout_pred_W", "std"
    ),
    Torque_real_Nm=(
        "Torque_real_Nm", "first"
    ),
    Torque_pred_mean_Nm=(
        "Torque_pred_Nm", "mean"
    ),
    Torque_pred_std_Nm=(
        "Torque_pred_Nm", "std"
    ),
    N_OOF=(
        "eta_pred_percent", "size"
    ),
)

if (agg["N_OOF"] < 2).any():
    raise ValueError(
        "Há amostras com menos de duas previsões OOF."
    )


# ============================================================
# MÉTRICAS
# ============================================================

def metrics(real, pred):
    real = np.asarray(real, dtype=float)
    pred = np.asarray(pred, dtype=float)

    rmse = np.sqrt(
        np.mean((real - pred) ** 2)
    )

    ss_res = np.sum(
        (real - pred) ** 2
    )
    ss_tot = np.sum(
        (real - np.mean(real)) ** 2
    )

    r2 = (
        1.0 - ss_res / ss_tot
        if ss_tot > 0
        else np.nan
    )

    return rmse, r2


def identity_panel(
    ax,
    x,
    y,
    yerr,
    xlabel,
    ylabel,
    panel,
    unit_scale=1.0,
):
    x = np.asarray(
        x, dtype=float
    ) / unit_scale
    y = np.asarray(
        y, dtype=float
    ) / unit_scale
    yerr = np.asarray(
        yerr, dtype=float
    ) / unit_scale

    rmse, r2 = metrics(x, y)

    # Marcadores e barras de erro discretos para reduzir
    # sobreposição na região de alta densidade de pontos.
    ax.errorbar(
        x,
        y,
        yerr=yerr,
        fmt="o",
        ms=2.5,
        capsize=1.2,
        alpha=0.58,
        linewidth=0.45,
        elinewidth=0.45,
    )

    lo = min(
        np.nanmin(x),
        np.nanmin(y),
    )
    hi = max(
        np.nanmax(x),
        np.nanmax(y),
    )

    pad = 0.04 * (
        hi - lo
        if hi > lo
        else 1.0
    )

    lo -= pad
    hi += pad

    ax.plot(
        [lo, hi],
        [lo, hi],
        linestyle="--",
        linewidth=0.8,
    )

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    ax.text(
        0.04,
        0.96,
        panel,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontweight="bold",
    )

    ax.text(
        0.96,
        0.05,
        (
            f"RMSE$_{{mean\\ OOF}}$ = "
            f"{rmse:.3f}\n"
            f"$R^2_{{mean\\ OOF}}$ = "
            f"{r2:.3f}"
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.8,
    )

    ax.grid(
        True,
        which="major",
        alpha=0.16,
    )

    return rmse, r2


# ============================================================
# FIGURA
# ============================================================

with plt.style.context(PLOT_STYLE):
    fig, axes = plt.subplots(
        1, 3,
        figsize=(7.2, 2.65),
        constrained_layout=True,
    )

    eta_metrics = identity_panel(
        axes[0],
        agg["eta_real_percent"],
        agg["eta_pred_mean"],
        agg["eta_pred_std"],
        "Reference efficiency [%]",
        "Mean OOF estimated efficiency [%]",
        "(a)",
    )

    pmech_metrics = identity_panel(
        axes[1],
        agg["Pout_real_W"],
        agg["Pout_pred_mean_W"],
        agg["Pout_pred_std_W"],
        "Reference mechanical power [kW]",
        "Mean OOF estimated mechanical power [kW]",
        "(b)",
        unit_scale=1000.0,
    )

    torque_metrics = identity_panel(
        axes[2],
        agg["Torque_real_Nm"],
        agg["Torque_pred_mean_Nm"],
        agg["Torque_pred_std_Nm"],
        "Reference torque [N m]",
        "Mean OOF estimated torque [N m]",
        "(c)",
    )

    for ext in ("pdf", "png"):
        fig.savefig(
            OUT
            / f"Figura12_desempenho_OOF_"
              f"{selected}.{ext}",
            dpi=600 if ext == "png" else None,
            bbox_inches="tight",
        )

    plt.close(fig)


# ============================================================
# RASTREABILIDADE
# ============================================================

agg.to_csv(
    OUT
    / f"Figura12_dados_OOF_agregados_"
      f"{selected}.csv",
    index=False,
)

print(f"Arquitetura analisada: {selected}")
print(
    f"Eficiência: RMSE(mean OOF)="
    f"{eta_metrics[0]:.6f} p.p. | "
    f"R2={eta_metrics[1]:.6f}"
)
print(
    f"Potência mecânica: "
    f"RMSE(mean OOF)="
    f"{pmech_metrics[0]:.6f} kW | "
    f"R2={pmech_metrics[1]:.6f}"
)
print(
    f"Torque: RMSE(mean OOF)="
    f"{torque_metrics[0]:.6f} N m | "
    f"R2={torque_metrics[1]:.6f}"
)
print(f"Figura 12 salva em: {OUT}")