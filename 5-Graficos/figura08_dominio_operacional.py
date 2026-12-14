from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

try:
    import scienceplots  # noqa: F401
    PLOT_STYLE = ["science", "ieee", "no-latex"]
except ImportError:
    PLOT_STYLE = ["default"]

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "graficos"
OUT.mkdir(parents=True, exist_ok=True)

BASE = ROOT / "1-EscolhaBanco" / "escolhaBanco_Pdc_rpm" / "dados_processados"
FAB = BASE / "fabricante_limpo.csv"

TRIALS = [
    "Eco_1", "Eco_2", "Eco_3",
    "Normal_1", "Normal_2", "Normal_3",
    "Sport_1", "Sport_2", "Sport_3",
]

if not FAB.exists():
    raise FileNotFoundError(
        f"Arquivo não encontrado: {FAB}\n"
        "Execute primeiro 1-EscolhaBanco/analise_escolha_banco.py."
    )

fab = pd.read_csv(FAB, encoding="utf-8-sig")

with plt.style.context(PLOT_STYLE):
    fig, ax = plt.subplots(figsize=(7.0, 3.8), constrained_layout=True)

    ax.scatter(
        fab["Speed_rpm"],
        fab["Pdc_W"] / 1000.0,
        s=26,
        marker="o",
        facecolors="none",
        edgecolors="black",
        linewidths=0.8,
        label="Manufacturer",
        zorder=5,
    )

    for trial in TRIALS:
        path = BASE / f"{trial}_limpo.csv"
        if not path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {path}")

        df = pd.read_csv(path, encoding="utf-8-sig")
        label = trial.replace("_", " ")

        ax.scatter(
            df["Speed_rpm"],
            df["Pdc_W"] / 1000.0,
            s=8,
            alpha=0.55,
            label=label,
        )

    ax.set_xlabel("Motor speed [rpm]")
    ax.set_ylabel("DC input power [kW]")
    ax.grid(True, which="major", alpha=0.18)
    ax.legend(loc="best", fontsize=5.3, ncol=2, frameon=True)

    for ext in ("pdf", "png"):
        fig.savefig(
            OUT / f"Figura08_dominio_operacional_fabricante_campo.{ext}",
            dpi=600 if ext == "png" else None,
            bbox_inches="tight",
        )

    plt.close(fig)

print(f"Figura 8 salva em: {OUT}")
