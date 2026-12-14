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

CV_BASE = (
    ROOT
    / "3-EscolhendoArquitetura"
    / "resultado_cv_top5_Pdc_rpm_eta"
)

CONFIG = (
    CV_BASE
    / "configuracao_modelo_final.json"
)

INFERENCE = (
    ROOT
    / "4-Inferencia"
    / "results"
    / "dados_campo_com_inferencia.csv"
)

if not INFERENCE.exists():
    raise FileNotFoundError(
        f"Arquivo não encontrado: {INFERENCE}\n"
        "Execute primeiro a Etapa 4 de inferência."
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
    INFERENCE,
    encoding="utf-8-sig",
)

required = [
    "Pdc_W",
    "Eff_pred_percent",
    "Pmech_pred_W",
    "Torque_pred_Nm",
]

missing = [
    col for col in required
    if col not in df.columns
]
if missing:
    raise KeyError(
        f"Colunas ausentes em "
        f"{INFERENCE.name}: {missing}"
    )

for col in required:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce",
    )

valid = np.ones(
    len(df),
    dtype=bool,
)

for col in required:
    valid &= np.isfinite(
        df[col].to_numpy(dtype=float)
    )

valid &= (
    df["Pdc_W"].to_numpy(dtype=float)
    > 0
)

df = df.loc[
    valid
].copy().reset_index(drop=True)

if df.empty:
    raise ValueError(
        "Nenhuma amostra válida encontrada "
        "no arquivo de inferência."
    )


# ============================================================
# EIXO TEMPORAL
# ============================================================

def first_existing(columns, candidates):
    for name in candidates:
        if name in columns:
            return name
    return None


time_col = first_existing(
    df.columns,
    [
        "Record_Time",
        "Record Time",
        "RecordTime",
    ],
)

xlabel = "Sample"
x = np.arange(
    len(df),
    dtype=float,
)

if time_col is not None:
    t = pd.to_datetime(
        df[time_col],
        errors="coerce",
    )

    if (
        t.notna().all()
        and len(t) > 1
    ):
        x = (
            t - t.iloc[0]
        ).dt.total_seconds().to_numpy() / 60.0

        xlabel = "Elapsed time [min]"


# ============================================================
# CLASSIFICAÇÃO IN/OUT-DOMAIN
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


if "In_Domain_Pdc_rpm" in df.columns:
    in_domain = to_bool(
        df["In_Domain_Pdc_rpm"]
    )
else:
    in_domain = np.ones(
        len(df),
        dtype=bool,
    )

out_domain = ~in_domain


# ============================================================
# FIGURA
# ============================================================

with plt.style.context(PLOT_STYLE):
    fig, axes = plt.subplots(
        1, 3,
        figsize=(7.2, 2.65),
        constrained_layout=True,
    )

    # --------------------------------------------------------
    # (a) Eficiência estimada
    # --------------------------------------------------------
    axes[0].plot(
        x,
        df["Eff_pred_percent"],
        linewidth=1.0,
    )

    if np.any(out_domain):
        axes[0].scatter(
            x[out_domain],
            df.loc[
                out_domain,
                "Eff_pred_percent",
            ],
            s=18,
            marker="x",
            label="Out-of-domain",
            zorder=4,
        )

    axes[0].set_xlabel(
        xlabel
    )
    axes[0].set_ylabel(
        "Estimated efficiency [%]"
    )
    axes[0].text(
        0.03, 0.97, "(a)",
        transform=axes[0].transAxes,
        ha="left",
        va="top",
        fontweight="bold",
    )

    if np.any(out_domain):
        axes[0].legend(
            loc="best",
            fontsize=5.5,
            frameon=True,
        )

    # --------------------------------------------------------
    # (b) Potência elétrica e mecânica de uma unidade
    # --------------------------------------------------------
    axes[1].plot(
        x,
        df["Pdc_W"] / 1000.0,
        linewidth=0.9,
        linestyle="-",
        label="$P_{dc,1}$",
    )

    axes[1].plot(
        x,
        df["Pmech_pred_W"] / 1000.0,
        linewidth=0.9,
        linestyle="--",
        label="$\\hat{P}_{mech,1}$",
    )

    if np.any(out_domain):
        axes[1].scatter(
            x[out_domain],
            df.loc[
                out_domain,
                "Pdc_W",
            ] / 1000.0,
            s=16,
            marker="x",
            zorder=4,
        )

    axes[1].set_xlabel(
        xlabel
    )
    axes[1].set_ylabel(
        "Power [kW]"
    )
    axes[1].legend(
        loc="best",
        fontsize=5.8,
        frameon=True,
    )
    axes[1].text(
        0.03, 0.97, "(b)",
        transform=axes[1].transAxes,
        ha="left",
        va="top",
        fontweight="bold",
    )

    # --------------------------------------------------------
    # (c) Torque estimado de uma unidade
    # --------------------------------------------------------
    axes[2].plot(
        x,
        df["Torque_pred_Nm"],
        linewidth=1.0,
    )

    if np.any(out_domain):
        axes[2].scatter(
            x[out_domain],
            df.loc[
                out_domain,
                "Torque_pred_Nm",
            ],
            s=18,
            marker="x",
            zorder=4,
        )

    axes[2].set_xlabel(
        xlabel
    )
    axes[2].set_ylabel(
        "Estimated torque [N m]"
    )
    axes[2].text(
        0.03, 0.97, "(c)",
        transform=axes[2].transAxes,
        ha="left",
        va="top",
        fontweight="bold",
    )

    # --------------------------------------------------------
    # Formatação comum
    # --------------------------------------------------------
    for ax in axes:
        ax.grid(
            True,
            which="major",
            alpha=0.16,
        )

        if len(x):
            ax.set_xlim(
                np.nanmin(x),
                np.nanmax(x),
            )

    for ext in ("pdf", "png"):
        fig.savefig(
            OUT
            / f"Figura14_inferencia_Sport3_"
              f"{selected}.{ext}",
            dpi=600 if ext == "png" else None,
            bbox_inches="tight",
        )

    plt.close(fig)


# ============================================================
# RESUMO
# ============================================================

print(f"Arquitetura usada: {selected}")
print(f"Amostras: {len(df)}")
print(
    f"In-domain: "
    f"{int(np.sum(in_domain))}/"
    f"{len(df)} "
    f"({100*np.mean(in_domain):.2f} %)"
)
print(
    f"Out-of-domain: "
    f"{int(np.sum(out_domain))}/"
    f"{len(df)} "
    f"({100*np.mean(out_domain):.2f} %)"
)
print(
    f"Eficiência média: "
    f"{df['Eff_pred_percent'].mean():.3f} %"
)
print(
    f"Potência mecânica média: "
    f"{df['Pmech_pred_W'].mean()/1000:.3f} kW"
)
print(
    f"Torque médio: "
    f"{df['Torque_pred_Nm'].mean():.3f} N m"
)
print(f"Figura 14 salva em: {OUT}")