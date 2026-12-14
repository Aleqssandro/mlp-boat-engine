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

METRICS = BASE / "metricas_por_repeticao.csv"
SUMMARY = BASE / "resumo_cv.csv"
CONFIG = BASE / "configuracao_modelo_final.json"

for path in (METRICS, SUMMARY):
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}"
        )


# ============================================================
# DADOS
# ============================================================

metrics = pd.read_csv(
    METRICS,
    encoding="utf-8-sig",
)

summary = pd.read_csv(
    SUMMARY,
    encoding="utf-8-sig",
).sort_values(
    "ranking_cv"
).reset_index(drop=True)

required_metrics = [
    "arquitetura",
    "eta_rmse_pp",
]

required_summary = [
    "arquitetura",
    "parametros_treinaveis",
    "eta_rmse_pp_mean",
    "eta_rmse_pp_se",
]

missing_metrics = [
    col
    for col in required_metrics
    if col not in metrics.columns
]

missing_summary = [
    col
    for col in required_summary
    if col not in summary.columns
]

if missing_metrics:
    raise KeyError(
        f"Colunas ausentes em {METRICS.name}: "
        f"{missing_metrics}"
    )

if missing_summary:
    raise KeyError(
        f"Colunas ausentes em {SUMMARY.name}: "
        f"{missing_summary}"
    )

selected = "2-5-4-2-1"

if CONFIG.exists():
    selected = json.loads(
        CONFIG.read_text(encoding="utf-8")
    )["arquitetura"]

if selected not in summary["arquitetura"].values:
    raise ValueError(
        f"Arquitetura final {selected} não encontrada "
        f"em {SUMMARY.name}."
    )

order = summary["arquitetura"].astype(str).tolist()

data_box = [
    metrics.loc[
        metrics["arquitetura"] == arch,
        "eta_rmse_pp",
    ].to_numpy(dtype=float)
    for arch in order
]

for arch, values in zip(order, data_box):
    if len(values) == 0:
        raise ValueError(
            f"Não há métricas por repetição para {arch}."
        )

best = summary.iloc[0]

threshold_1se = float(
    best["eta_rmse_pp_mean"]
    + best["eta_rmse_pp_se"]
)

selected_row = summary[
    summary["arquitetura"] == selected
].iloc[0]

candidates = summary[
    summary["arquitetura"] != selected
].copy()


# ============================================================
# FIGURA
# ============================================================

with plt.style.context(PLOT_STYLE):
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(7.15, 3.35),
        constrained_layout=True,
    )

    # --------------------------------------------------------
    # (a) Distribuição do RMSE por repetição
    # --------------------------------------------------------

    ax1.boxplot(
        data_box,
        tick_labels=order,
        showmeans=False,
        showfliers=True,
    )

    ticklabels = [
        f"{arch}*" if arch == selected else arch
        for arch in order
    ]

    ax1.set_xticklabels(
        ticklabels,
        rotation=35,
        ha="right",
    )

    ax1.set_ylabel("RMSE of efficiency [p.p.]")

    ax1.text(
        0.02,
        0.98,
        "(a)",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontweight="bold",
    )

    ax1.grid(
        axis="y",
        which="major",
        alpha=0.16,
    )

    # --------------------------------------------------------
    # (b) Complexidade vs desempenho
    #
    # Candidatas não selecionadas:
    #   círculo + barra de erro
    #
    # Arquitetura final:
    #   estrela + barra de erro
    #
    # As séries são desenhadas separadamente para que a legenda
    # tenha significado gráfico inequívoco.
    # --------------------------------------------------------

    ax2.errorbar(
        candidates["parametros_treinaveis"].to_numpy(dtype=float),
        candidates["eta_rmse_pp_mean"].to_numpy(dtype=float),
        yerr=candidates["eta_rmse_pp_se"].to_numpy(dtype=float),
        fmt="o",
        linestyle="none",
        markersize=4.8,
        capsize=2.5,
        elinewidth=0.8,
        label="Candidate architectures: mean $\\pm$ SE",
        zorder=3,
    )

    ax2.errorbar(
        [float(selected_row["parametros_treinaveis"])],
        [float(selected_row["eta_rmse_pp_mean"])],
        yerr=[float(selected_row["eta_rmse_pp_se"])],
        fmt="*",
        linestyle="none",
        markersize=9.0,
        capsize=2.8,
        elinewidth=0.9,
        label="Final selected architecture",
        zorder=4,
    )

    ax2.axhline(
        threshold_1se,
        linestyle="--",
        linewidth=1.0,
        label=(
            f"1SE threshold = "
            f"{threshold_1se:.3f} p.p."
        ),
        zorder=2,
    )

    # Rótulos das arquiteturas
    x_mid = (
        summary["parametros_treinaveis"].min()
        + summary["parametros_treinaveis"].max()
    ) / 2

    for _, row in summary.iterrows():
        arch = str(row["arquitetura"])
        x = float(row["parametros_treinaveis"])
        y = float(row["eta_rmse_pp_mean"])

        if x > x_mid:
            offset = (-4, 6)
            ha = "right"
        else:
            offset = (4, 6)
            ha = "left"

        ax2.annotate(
            arch,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=5.5,
            ha=ha,
            va="bottom",
        )

    ax2.set_xlabel("Trainable parameters")
    ax2.set_ylabel("Mean RMSE [p.p.]")

    ax2.text(
        0.02,
        0.98,
        "(b)",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontweight="bold",
    )

    ax2.grid(
        True,
        which="major",
        alpha=0.18,
    )

    ax2.legend(
        loc="upper right",
        fontsize=5.2,
        frameon=True,
    )

    # --------------------------------------------------------
    # Exportação
    # --------------------------------------------------------

    for ext in ("pdf", "png"):
        fig.savefig(
            OUT / f"Figura11_validacao_cruzada_1SE.{ext}",
            dpi=600 if ext == "png" else None,
            bbox_inches="tight",
        )

    plt.close(fig)


# ============================================================
# TERMINAL
# ============================================================

print(f"Arquitetura final: {selected}")
print(
    f"RMSE médio da arquitetura final: "
    f"{selected_row['eta_rmse_pp_mean']:.6f} p.p."
)
print(
    f"SE da arquitetura final: "
    f"{selected_row['eta_rmse_pp_se']:.6f} p.p."
)
print(
    f"Limiar 1SE: "
    f"{threshold_1se:.6f} p.p."
)
print("(*) identifica a arquitetura final no painel (a).")
print(f"Figura 11 salva em: {OUT}")