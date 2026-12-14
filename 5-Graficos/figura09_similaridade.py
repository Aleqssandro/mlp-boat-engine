from pathlib import Path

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

CSV = (
    ROOT
    / "1-EscolhaBanco"
    / "escolhaBanco_Pdc_rpm"
    / "ranking_similaridade_Pdc_rpm.csv"
)

if not CSV.exists():
    raise FileNotFoundError(
        f"Arquivo não encontrado: {CSV}\n"
        "Execute primeiro a Etapa 1 de seleção do ensaio."
    )


# ============================================================
# DADOS
# ============================================================

df = pd.read_csv(CSV, encoding="utf-8-sig")

required = [
    "Ranking",
    "Ensaio",
    "Similarity_Score",
    "In_domain_percent",
    "Cobertura_fabricante_percent",
]

missing = [col for col in required if col not in df.columns]
if missing:
    raise KeyError(f"Colunas ausentes em {CSV.name}: {missing}")

df = df.sort_values("Ranking").reset_index(drop=True)

selected_trial = str(df.iloc[0]["Ensaio"])

labels = [
    f"{ensaio}*" if str(ensaio) == selected_trial else str(ensaio)
    for ensaio in df["Ensaio"]
]

y = np.arange(len(df), dtype=float)

score = df["Similarity_Score"].to_numpy(dtype=float)
in_domain = df["In_domain_percent"].to_numpy(dtype=float)
coverage = df["Cobertura_fabricante_percent"].to_numpy(dtype=float)


# ============================================================
# FIGURA
# ============================================================

with plt.style.context(PLOT_STYLE):
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(7.15, 3.25),
        constrained_layout=True,
    )

    # --------------------------------------------------------
    # (a) Similarity score
    # Menor valor = maior compatibilidade.
    # --------------------------------------------------------

    bars1 = ax1.barh(
        y,
        score,
        edgecolor="black",
        linewidth=0.5,
    )

    ax1.set_yticks(y, labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Similarity score [-]")
    ax1.set_ylabel("Field trial")

    ax1.text(
        0.02,
        0.98,
        "(a)",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontweight="bold",
    )

    xmax = max(float(np.nanmax(score)) * 1.16, 0.05)
    ax1.set_xlim(0.0, xmax)

    for yi, (bar, ensaio, value) in enumerate(
        zip(bars1, df["Ensaio"].astype(str), score)
    ):
        # O ensaio selecionado é identificado pelo asterisco no rótulo
        # e por contorno ligeiramente mais espesso, sem hachura.
        if ensaio == selected_trial:
            bar.set_linewidth(1.1)

        ax1.text(
            value + 0.012 * xmax,
            yi,
            f"{value:.3f}",
            va="center",
            ha="left",
            fontsize=6,
        )

    ax1.grid(axis="x", which="major", alpha=0.18)

    # --------------------------------------------------------
    # (b) In-domain e cobertura do fabricante
    # Barras paralelas evitam interpretação como empilhamento.
    # --------------------------------------------------------

    h = 0.34

    bars_in = ax2.barh(
        y - h / 2,
        in_domain,
        height=h,
        label="In-domain",
        edgecolor="black",
        linewidth=0.4,
    )

    bars_cov = ax2.barh(
        y + h / 2,
        coverage,
        height=h,
        label="Manufacturer coverage",
        edgecolor="black",
        linewidth=0.4,
    )

    ax2.set_yticks(y, labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Percentage [%]")

    ax2.text(
        0.02,
        0.98,
        "(b)",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontweight="bold",
    )

    for bar, ensaio in zip(bars_in, df["Ensaio"].astype(str)):
        if ensaio == selected_trial:
            bar.set_linewidth(1.1)

    for bar, ensaio in zip(bars_cov, df["Ensaio"].astype(str)):
        if ensaio == selected_trial:
            bar.set_linewidth(1.1)

    # Valores numéricos:
    # - quando ambos são zero, mostra apenas um "0";
    # - quando há valor, apresenta cada barra separadamente.
    for yi, (value_in, value_cov) in enumerate(zip(in_domain, coverage)):
        both_zero = np.isclose(value_in, 0.0) and np.isclose(value_cov, 0.0)

        if both_zero:
            ax2.text(
                1.0,
                yi,
                "0",
                va="center",
                ha="left",
                fontsize=5.5,
            )
        else:
            if not np.isclose(value_in, 0.0):
                ax2.text(
                    value_in + 1.0,
                    yi - h / 2,
                    f"{value_in:.0f}",
                    va="center",
                    ha="left",
                    fontsize=5.5,
                )

            if not np.isclose(value_cov, 0.0):
                ax2.text(
                    value_cov + 1.0,
                    yi + h / 2,
                    f"{value_cov:.0f}",
                    va="center",
                    ha="left",
                    fontsize=5.5,
                )

    ax2.grid(axis="x", which="major", alpha=0.18)
    ax2.legend(
        loc="lower right",
        fontsize=5.8,
        frameon=True,
    )

    # --------------------------------------------------------
    # Exportação
    # --------------------------------------------------------

    for ext in ("pdf", "png"):
        fig.savefig(
            OUT / f"Figura09_ranking_similaridade.{ext}",
            dpi=600 if ext == "png" else None,
            bbox_inches="tight",
        )

    plt.close(fig)


# ============================================================
# TERMINAL
# ============================================================

print(f"Ensaio selecionado: {selected_trial}")
print(
    f"Similarity score: "
    f"{df.iloc[0]['Similarity_Score']:.6f}"
)
print(
    f"In-domain: "
    f"{df.iloc[0]['In_domain_percent']:.2f} %"
)
print(
    f"Cobertura do fabricante: "
    f"{df.iloc[0]['Cobertura_fabricante_percent']:.2f} %"
)
print("(*) identifica o ensaio selecionado.")
print(f"Figura 9 salva em: {OUT}")