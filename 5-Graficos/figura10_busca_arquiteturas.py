from pathlib import Path
import json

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
    / "2-ClassificandoArquiteturas"
    / "resultado_arquitetura_Pdc_rpm_eficiencia"
    / "resultados_arquiteturas_mlp_Pdc_rpm_eta.csv"
)

FINAL_CONFIG = (
    ROOT
    / "3-EscolhendoArquitetura"
    / "resultado_cv_top5_Pdc_rpm_eta"
    / "configuracao_modelo_final.json"
)

if not CSV.exists():
    raise FileNotFoundError(f"Arquivo não encontrado: {CSV}")


# ============================================================
# DADOS
# ============================================================

df = pd.read_csv(CSV, encoding="utf-8-sig")

required = [
    "ranking",
    "arquitetura_completa",
    "parametros_treinaveis",
    "val_rmse_pp",
]
missing = [col for col in required if col not in df.columns]
if missing:
    raise KeyError(f"Colunas ausentes em {CSV.name}: {missing}")

df = df.sort_values("ranking").reset_index(drop=True)

if len(df) != 258:
    print(
        f"Aviso: eram esperadas 258 arquiteturas, "
        f"mas o CSV contém {len(df)}."
    )

top5 = df[df["ranking"] <= 5].copy()
if len(top5) != 5:
    raise ValueError(
        f"O Top 5 deveria conter 5 arquiteturas; "
        f"foram encontradas {len(top5)}."
    )

best_initial = str(top5.iloc[0]["arquitetura_completa"])

selected_final = "2-5-4-2-1"
if FINAL_CONFIG.exists():
    selected_final = json.loads(
        FINAL_CONFIG.read_text(encoding="utf-8")
    )["arquitetura"]

row_best = df[
    df["arquitetura_completa"] == best_initial
]
if row_best.empty:
    raise ValueError(
        f"Arquitetura inicial {best_initial} não encontrada."
    )
row_best = row_best.iloc[0]

row_final = df[
    df["arquitetura_completa"] == selected_final
]
if row_final.empty:
    raise ValueError(
        f"Arquitetura final {selected_final} não encontrada."
    )
row_final = row_final.iloc[0]

# Os demais candidatos Top 5 são mostrados separadamente para
# evitar sobreposição visual com o melhor inicial e o final.
other_top5 = top5[
    ~top5["arquitetura_completa"].isin(
        {best_initial, selected_final}
    )
].copy()


# ============================================================
# FIGURA
# ============================================================

with plt.style.context(PLOT_STYLE):
    fig, ax = plt.subplots(
        figsize=(7.0, 3.7),
        constrained_layout=True,
    )

    # Todas as arquiteturas
    ax.scatter(
        df["parametros_treinaveis"],
        df["val_rmse_pp"],
        s=12,
        alpha=0.32,
        label="All evaluated architectures",
    )

    # Demais integrantes do Top 5
    if not other_top5.empty:
        ax.scatter(
            other_top5["parametros_treinaveis"],
            other_top5["val_rmse_pp"],
            s=42,
            marker="o",
            facecolors="none",
            linewidths=1.0,
            label="Other Top-5 candidates",
        )

    # Melhor candidato da busca inicial
    ax.scatter(
        row_best["parametros_treinaveis"],
        row_best["val_rmse_pp"],
        s=60,
        marker="D",
        label=f"Best initial: {best_initial}",
        zorder=4,
    )

    # Arquitetura selecionada após CV + 1SE
    if selected_final != best_initial:
        ax.scatter(
            row_final["parametros_treinaveis"],
            row_final["val_rmse_pp"],
            s=100,
            marker="*",
            label=f"Final selected: {selected_final}",
            zorder=5,
        )

    ax.set_xlabel("Trainable parameters")
    ax.set_ylabel("Validation RMSE [p.p.]")
    ax.grid(True, which="major", alpha=0.18)
    ax.legend(loc="best", fontsize=5.8, frameon=True)

    for ext in ("pdf", "png"):
        fig.savefig(
            OUT / f"Figura10_busca_258_arquiteturas.{ext}",
            dpi=600 if ext == "png" else None,
            bbox_inches="tight",
        )

    plt.close(fig)


print(f"Arquiteturas avaliadas: {len(df)}")
print(f"Melhor da busca inicial: {best_initial}")
print(f"Arquitetura final selecionada: {selected_final}")
print(f"Figura 10 salva em: {OUT}")