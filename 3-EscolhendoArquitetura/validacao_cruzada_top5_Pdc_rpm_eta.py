from __future__ import annotations

import gc
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import t as student_t
from scipy.stats import wilcoxon
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers, regularizers

# ============================================================
# CONFIGURACOES
# ============================================================
RUN_PATH = Path(__file__).parent.resolve()
PATH_DATA = RUN_PATH.parent / "0-Dados"
ARQUIVO_CSV = PATH_DATA / "full_complete_dataset_51pts.csv"
DIRETORIO_SAIDA = RUN_PATH / "resultado_cv_top5_Pdc_rpm_eta"
DIR_GRAFICOS = DIRETORIO_SAIDA / "graficos"

COLUNA_VDC = "Voltage_V"
COLUNA_IDC = "Current_A"
COLUNA_VELOCIDADE = "Speed_rpm"
COLUNA_POUT = "Pout_W"
COLUNA_ID_AMOSTRA = "Number"

# Apenas as camadas ocultas. Entrada=2 e saida=1 sao fixas.
ARQUITETURAS = {
    "2-6-6-2-1": (6, 6, 2),
    "2-6-4-2-1": (6, 4, 2),
    "2-4-2-3-1": (4, 2, 3),
    "2-5-4-2-1": (5, 4, 2),
    "2-5-6-2-1": (5, 6, 2),
}

N_SPLITS = 5
SEEDS_REPETICOES = [15, 42, 73, 101, 202, 303, 404, 505, 606, 707]
FRACAO_VALIDACAO_INTERNA = 0.20

EPOCHS_MAX = 1000
BATCH_SIZE = 8
PATIENCE = 30
TAXA_APRENDIZADO = 0.01
L2_REG = 1e-4
ATIVACAO_OCULTA = "tanh"
ATIVACAO_SAIDA = "sigmoid"

# Regra final: "1SE" ou "MENOR_RMSE"
REGRA_MODELO_FINAL = "1SE"
TREINAR_MODELO_FINAL = True
SEED_MODELO_FINAL = 20260909

DIRETORIO_SAIDA.mkdir(parents=True, exist_ok=True)
DIR_GRAFICOS.mkdir(parents=True, exist_ok=True)


def configurar_tensorflow():
    print("\n" + "=" * 78)
    print("HARDWARE TENSORFLOW")
    print("=" * 78)
    print(f"TensorFlow: {tf.__version__}")
    gpus = tf.config.list_physical_devices("GPU")
    print(f"GPUs detectadas: {len(gpus)}")
    for i, gpu in enumerate(gpus):
        print(f"  GPU {i}: {gpu}")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as exc:
                print("Aviso memory_growth:", exc)
        print(">>> GPU disponivel para TensorFlow.")
    else:
        print(">>> Nenhuma GPU detectada. Execucao em CPU.")


def converter_numerico(serie):
    if pd.api.types.is_numeric_dtype(serie):
        return pd.to_numeric(serie, errors="coerce")
    return pd.to_numeric(
        serie.astype(str).str.strip().str.replace(",", ".", regex=False),
        errors="coerce",
    )


def add_motivo(motivos, mascara, texto):
    for idx in motivos.index[mascara]:
        motivos.loc[idx] = texto if motivos.loc[idx] == "" else motivos.loc[idx] + "; " + texto


def carregar_dados():
    if not ARQUIVO_CSV.exists():
        raise FileNotFoundError(f"Arquivo nao encontrado: {ARQUIVO_CSV.resolve()}")

    raw = pd.read_csv(ARQUIVO_CSV)
    obrigatorias = [COLUNA_VDC, COLUNA_IDC, COLUNA_VELOCIDADE, COLUNA_POUT]
    faltantes = [c for c in obrigatorias if c not in raw.columns]
    if faltantes:
        raise ValueError(f"Colunas ausentes: {faltantes}")

    df = raw.copy()
    for c in obrigatorias:
        df[c] = converter_numerico(df[c])

    df["Linha_original"] = np.arange(1, len(df) + 1)
    df["Amostra_ID"] = df[COLUNA_ID_AMOSTRA] if COLUNA_ID_AMOSTRA in df.columns else df["Linha_original"]

    # Mesma definicao que sera usada em campo.
    df["Pdc_W"] = df[COLUNA_VDC] * df[COLUNA_IDC]
    df["eta"] = np.where(df["Pdc_W"] > 0, df[COLUNA_POUT] / df["Pdc_W"], np.nan)
    df["eta_percent"] = 100.0 * df["eta"]

    if "Power_W" in df.columns:
        df["Power_W"] = converter_numerico(df["Power_W"])
        df["Erro_Pdc_VI_vs_Power_percent"] = np.where(
            np.abs(df["Power_W"]) > 1e-12,
            100.0 * np.abs(df["Pdc_W"] - df["Power_W"]) / np.abs(df["Power_W"]),
            np.nan,
        )

    motivos = pd.Series("", index=df.index, dtype="object")
    for c in [COLUNA_VDC, COLUNA_IDC, COLUNA_VELOCIDADE, COLUNA_POUT, "Pdc_W", "eta"]:
        add_motivo(motivos, ~np.isfinite(df[c]), f"{c} invalido")

    add_motivo(motivos, df[COLUNA_VDC] <= 0, "Vdc <= 0")
    add_motivo(motivos, df[COLUNA_IDC] <= 0, "Idc <= 0 / fora do modo motor")
    add_motivo(motivos, df[COLUNA_VELOCIDADE] <= 0, "rpm <= 0")
    add_motivo(motivos, df["Pdc_W"] <= 0, "Pdc <= 0")
    add_motivo(motivos, df[COLUNA_POUT] <= 0, "Pout <= 0")
    add_motivo(motivos, df["eta"] <= 0, "eta <= 0")
    add_motivo(motivos, df["eta"] > 1.0, "eta > 1 / eficiencia global > 100%")

    df["Motivo_exclusao"] = motivos
    descartado = df[df["Motivo_exclusao"] != ""].copy()
    limpo = df[df["Motivo_exclusao"] == ""].copy().reset_index(drop=True)
    limpo["Indice_CV"] = np.arange(len(limpo))
    return limpo, descartado, raw


def criar_modelo(camadas_ocultas):
    model = keras.Sequential([layers.Input(shape=(2,))])
    for n in camadas_ocultas:
        model.add(
            layers.Dense(
                n,
                activation=ATIVACAO_OCULTA,
                kernel_regularizer=regularizers.l2(L2_REG),
            )
        )
    model.add(layers.Dense(1, activation=ATIVACAO_SAIDA))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=TAXA_APRENDIZADO),
        loss="mse",
    )
    return model


def prever_eta(model, X_scaled):
    x = tf.convert_to_tensor(X_scaled, dtype=tf.float32)
    return model(x, training=False).numpy().reshape(-1)


def metricas(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    erro_max = float(np.max(np.abs(y_true - y_pred)))
    mask = np.abs(y_true) > 1e-12
    mape = float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / np.abs(y_true[mask])) * 100.0) if np.any(mask) else np.nan
    return dict(rmse=rmse, mae=mae, r2=r2, erro_max=erro_max, mape_percent=mape)


def determinar_melhor_epoca(camadas, X_tr, y_tr, X_val, y_val, seed):
    tf.keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = criar_modelo(camadas)
    hist = model.fit(
        X_tr,
        y_tr,
        validation_data=(X_val, y_val),
        epochs=EPOCHS_MAX,
        batch_size=BATCH_SIZE,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=PATIENCE,
                restore_best_weights=True,
                mode="min",
            ),
            keras.callbacks.TerminateOnNaN(),
        ],
        verbose=0,
        shuffle=True,
    )
    vals = np.asarray(hist.history["val_loss"], dtype=float)
    melhor_epoca = int(np.nanargmin(vals) + 1)
    epocas_executadas = len(hist.history["loss"])
    melhor_val_loss = float(np.nanmin(vals))
    del model
    gc.collect()
    return melhor_epoca, epocas_executadas, melhor_val_loss


def treinar_outer(camadas, X_tr, y_tr, epocas, seed):
    tf.keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = criar_modelo(camadas)
    model.fit(
        X_tr,
        y_tr,
        epochs=epocas,
        batch_size=BATCH_SIZE,
        callbacks=[keras.callbacks.TerminateOnNaN()],
        verbose=0,
        shuffle=True,
    )
    return model


def executar_cv(df):
    X = df[["Pdc_W", COLUNA_VELOCIDADE]].to_numpy(dtype=np.float32)
    eta = df["eta"].to_numpy(dtype=np.float32)
    pout = df[COLUNA_POUT].to_numpy(dtype=np.float32)
    pdc = df["Pdc_W"].to_numpy(dtype=np.float32)
    ids = df["Amostra_ID"].to_numpy()

    folds_out = []
    oof_out = []
    total = len(SEEDS_REPETICOES) * N_SPLITS * len(ARQUITETURAS)
    contador = 0

    for repeticao, seed_split in enumerate(SEEDS_REPETICOES, start=1):
        print("\n" + "=" * 78)
        print(f"REPETICAO {repeticao}/{len(SEEDS_REPETICOES)} | seed={seed_split}")
        print("=" * 78)
        kfold = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed_split)

        for fold, (idx_outer_tr, idx_outer_te) in enumerate(kfold.split(X), start=1):
            X_outer_tr, X_outer_te = X[idx_outer_tr], X[idx_outer_te]
            eta_outer_tr, eta_outer_te = eta[idx_outer_tr], eta[idx_outer_te]
            pout_outer_te, pdc_outer_te = pout[idx_outer_te], pdc[idx_outer_te]

            seed_fold = seed_split * 100 + fold
            idx_local = np.arange(len(idx_outer_tr))
            idx_inner_tr, idx_inner_val = train_test_split(
                idx_local,
                test_size=FRACAO_VALIDACAO_INTERNA,
                random_state=seed_fold,
                shuffle=True,
            )

            # Scaler do piloto: apenas inner train.
            scaler_inner = StandardScaler()
            X_inner_tr = scaler_inner.fit_transform(X_outer_tr[idx_inner_tr])
            X_inner_val = scaler_inner.transform(X_outer_tr[idx_inner_val])
            eta_inner_tr = eta_outer_tr[idx_inner_tr]
            eta_inner_val = eta_outer_tr[idx_inner_val]

            # Scaler do modelo realmente avaliado: todo outer train.
            scaler_outer = StandardScaler()
            X_outer_tr_s = scaler_outer.fit_transform(X_outer_tr)
            X_outer_te_s = scaler_outer.transform(X_outer_te)

            for nome, camadas in ARQUITETURAS.items():
                contador += 1
                print(f"[{contador:03d}/{total}] rep={repeticao:02d} fold={fold} {nome}", end="", flush=True)

                melhor_epoca, epocas_piloto, melhor_val_loss = determinar_melhor_epoca(
                    camadas,
                    X_inner_tr,
                    eta_inner_tr,
                    X_inner_val,
                    eta_inner_val,
                    seed_fold,
                )

                model = treinar_outer(camadas, X_outer_tr_s, eta_outer_tr, melhor_epoca, seed_fold)
                eta_pred = np.clip(prever_eta(model, X_outer_te_s), 0.0, 1.0)
                pout_pred = pdc_outer_te * eta_pred
                met_eta = metricas(eta_outer_te, eta_pred)
                met_pout = metricas(pout_outer_te, pout_pred)

                folds_out.append({
                    "repeticao": repeticao,
                    "seed_split": seed_split,
                    "fold": fold,
                    "arquitetura": nome,
                    "parametros_treinaveis": model.count_params(),
                    "n_train_outer": len(idx_outer_tr),
                    "n_test_outer": len(idx_outer_te),
                    "n_inner_train": len(idx_inner_tr),
                    "n_inner_val": len(idx_inner_val),
                    "melhor_epoca": melhor_epoca,
                    "epocas_piloto": epocas_piloto,
                    "melhor_val_loss_interna": melhor_val_loss,
                    "eta_rmse_pp": 100.0 * met_eta["rmse"],
                    "eta_mae_pp": 100.0 * met_eta["mae"],
                    "eta_mape_percent": met_eta["mape_percent"],
                    "eta_r2": met_eta["r2"],
                    "eta_erro_max_pp": 100.0 * met_eta["erro_max"],
                    "pout_rmse_W": met_pout["rmse"],
                    "pout_mae_W": met_pout["mae"],
                    "pout_mape_percent": met_pout["mape_percent"],
                    "pout_r2": met_pout["r2"],
                    "pout_erro_max_W": met_pout["erro_max"],
                })

                for pos, idx_global in enumerate(idx_outer_te):
                    oof_out.append({
                        "repeticao": repeticao,
                        "seed_split": seed_split,
                        "fold": fold,
                        "arquitetura": nome,
                        "Indice_CV": int(idx_global),
                        "Amostra_ID": ids[idx_global],
                        "Pdc_W": float(pdc[idx_global]),
                        "Speed_rpm": float(X[idx_global, 1]),
                        "eta_real": float(eta[idx_global]),
                        "eta_pred": float(eta_pred[pos]),
                        "eta_real_percent": float(100.0 * eta[idx_global]),
                        "eta_pred_percent": float(100.0 * eta_pred[pos]),
                        "Pout_real_W": float(pout[idx_global]),
                        "Pout_pred_W": float(pout_pred[pos]),
                    })

                print(
                    f" | epoch={melhor_epoca:4d}"
                    f" | eta RMSE={100.0 * met_eta['rmse']:.4f} p.p."
                    f" | Pout RMSE={met_pout['rmse']:.2f} W"
                )
                del model
                gc.collect()

    return pd.DataFrame(folds_out), pd.DataFrame(oof_out)


def metricas_por_repeticao(oof, params):
    linhas = []
    for (arq, rep, seed), g in oof.groupby(["arquitetura", "repeticao", "seed_split"]):
        g = g.sort_values("Indice_CV")
        me = metricas(g["eta_real"], g["eta_pred"])
        mp = metricas(g["Pout_real_W"], g["Pout_pred_W"])
        linhas.append({
            "arquitetura": arq,
            "repeticao": rep,
            "seed_split": seed,
            "parametros_treinaveis": params[arq],
            "N_predicoes": len(g),
            "eta_rmse_pp": 100.0 * me["rmse"],
            "eta_mae_pp": 100.0 * me["mae"],
            "eta_mape_percent": me["mape_percent"],
            "eta_r2": me["r2"],
            "eta_erro_max_pp": 100.0 * me["erro_max"],
            "pout_rmse_W": mp["rmse"],
            "pout_mae_W": mp["mae"],
            "pout_mape_percent": mp["mape_percent"],
            "pout_r2": mp["r2"],
            "pout_erro_max_W": mp["erro_max"],
        })
    return pd.DataFrame(linhas)


def ci95(valores):
    valores = np.asarray(valores, dtype=float)
    valores = valores[np.isfinite(valores)]
    n = len(valores)
    if n < 2:
        return np.nan, np.nan, np.nan
    mean = np.mean(valores)
    std = np.std(valores, ddof=1)
    se = std / np.sqrt(n)
    margem = student_t.ppf(0.975, df=n - 1) * se
    return se, mean - margem, mean + margem


def resumir(metricas_rep):
    met = [
        "eta_rmse_pp", "eta_mae_pp", "eta_mape_percent", "eta_r2", "eta_erro_max_pp",
        "pout_rmse_W", "pout_mae_W", "pout_mape_percent", "pout_r2", "pout_erro_max_W",
    ]
    linhas = []
    for arq, g in metricas_rep.groupby("arquitetura"):
        linha = {
            "arquitetura": arq,
            "parametros_treinaveis": int(g["parametros_treinaveis"].iloc[0]),
            "n_repeticoes": len(g),
        }
        for m in met:
            v = g[m].to_numpy(dtype=float)
            se, lo, hi = ci95(v)
            linha.update({
                f"{m}_mean": np.mean(v),
                f"{m}_std": np.std(v, ddof=1),
                f"{m}_median": np.median(v),
                f"{m}_se": se,
                f"{m}_ci95_low": lo,
                f"{m}_ci95_high": hi,
            })
        linhas.append(linha)

    resumo = pd.DataFrame(linhas).sort_values(
        ["eta_rmse_pp_mean", "eta_rmse_pp_std", "parametros_treinaveis"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    resumo.insert(0, "ranking_cv", np.arange(1, len(resumo) + 1))

    best = resumo.iloc[0]
    limite_1se = float(best["eta_rmse_pp_mean"] + best["eta_rmse_pp_se"])
    resumo["dentro_1SE"] = resumo["eta_rmse_pp_mean"] <= limite_1se
    return resumo, limite_1se


def holm(pvals):
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    ordem = np.argsort(pvals)
    out = np.empty(m)
    prev = 0.0
    for pos, idx in enumerate(ordem):
        adj = min(1.0, (m - pos) * pvals[idx])
        adj = max(prev, adj)
        out[idx] = adj
        prev = adj
    return out


def comparar_wilcoxon(metricas_rep, referencia):
    ref = metricas_rep[metricas_rep["arquitetura"] == referencia].sort_values("repeticao")
    linhas = []
    for arq in ARQUITETURAS:
        if arq == referencia:
            continue
        alt = metricas_rep[metricas_rep["arquitetura"] == arq].sort_values("repeticao")
        x = ref["eta_rmse_pp"].to_numpy()
        y = alt["eta_rmse_pp"].to_numpy()
        try:
            stat, p = wilcoxon(x, y, alternative="two-sided")
        except ValueError:
            stat, p = np.nan, 1.0
        linhas.append({
            "arquitetura_referencia": referencia,
            "arquitetura_comparada": arq,
            "rmse_ref_mean_pp": np.mean(x),
            "rmse_comp_mean_pp": np.mean(y),
            "delta_comp_menos_ref_pp": np.mean(y - x),
            "wilcoxon_stat": stat,
            "p_value": p,
        })
    out = pd.DataFrame(linhas)
    if not out.empty:
        out["p_holm"] = holm(out["p_value"].to_numpy())
        out["significativo_0_05"] = out["p_holm"] < 0.05
    return out


def gerar_graficos(metricas_rep, resumo):
    ordem = resumo["arquitetura"].tolist()
    dados = [metricas_rep.loc[metricas_rep["arquitetura"] == a, "eta_rmse_pp"].to_numpy() for a in ordem]
    plt.figure(figsize=(11, 7))
    try:
        plt.boxplot(dados, tick_labels=ordem, showfliers=True)
    except TypeError:
        plt.boxplot(dados, labels=ordem, showfliers=True)
    plt.ylabel("RMSE da eficiencia (p.p.)")
    plt.xlabel("Arquitetura")
    plt.title("Repeated 5-fold CV - RMSE da eficiencia")
    plt.xticks(rotation=30)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(DIR_GRAFICOS / "01_boxplot_eta_rmse.png", dpi=300, bbox_inches="tight")
    plt.close()

    p = resumo.sort_values("eta_rmse_pp_mean", ascending=False)
    plt.figure(figsize=(10, 7))
    plt.barh(p["arquitetura"], p["eta_rmse_pp_mean"], xerr=p["eta_rmse_pp_std"], capsize=4)
    plt.xlabel("RMSE medio da eficiencia (p.p.)")
    plt.ylabel("Arquitetura")
    plt.title("Repeated 5-fold CV - RMSE medio +/- desvio-padrao")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(DIR_GRAFICOS / "02_eta_rmse_media_std.png", dpi=300, bbox_inches="tight")
    plt.close()

    p = resumo.sort_values("pout_rmse_W_mean", ascending=False)
    plt.figure(figsize=(10, 7))
    plt.barh(p["arquitetura"], p["pout_rmse_W_mean"], xerr=p["pout_rmse_W_std"], capsize=4)
    plt.xlabel("RMSE medio de Pout (W)")
    plt.ylabel("Arquitetura")
    plt.title("Repeated 5-fold CV - erro da potencia mecanica estimada")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(DIR_GRAFICOS / "03_pout_rmse_media_std.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(9, 7))
    plt.scatter(resumo["parametros_treinaveis"], resumo["eta_rmse_pp_mean"], s=70)
    for _, row in resumo.iterrows():
        plt.annotate(row["arquitetura"], (row["parametros_treinaveis"], row["eta_rmse_pp_mean"]), xytext=(5, 5), textcoords="offset points")
    plt.xlabel("Parametros treinaveis")
    plt.ylabel("RMSE medio da eficiencia (p.p.)")
    plt.title("Complexidade da MLP x desempenho em CV")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(DIR_GRAFICOS / "04_complexidade_vs_rmse.png", dpi=300, bbox_inches="tight")
    plt.close()


def selecionar_final(resumo):
    if REGRA_MODELO_FINAL.upper() == "MENOR_RMSE":
        return resumo.iloc[0], "MENOR_RMSE"
    candidatos = resumo[resumo["dentro_1SE"]].sort_values(
        ["parametros_treinaveis", "eta_rmse_pp_mean"], ascending=[True, True]
    )
    return candidatos.iloc[0], "1SE"


def treinar_modelo_final(df, resultados_folds, arq_nome):
    camadas = ARQUITETURAS[arq_nome]
    epocas_cv = resultados_folds.loc[resultados_folds["arquitetura"] == arq_nome, "melhor_epoca"].to_numpy(dtype=int)
    epocas = int(max(1, round(np.median(epocas_cv))))

    X = df[["Pdc_W", COLUNA_VELOCIDADE]].to_numpy(dtype=np.float32)
    y = df["eta"].to_numpy(dtype=np.float32)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    tf.keras.backend.clear_session()
    keras.utils.set_random_seed(SEED_MODELO_FINAL)
    model = criar_modelo(camadas)
    model.fit(Xs, y, epochs=epocas, batch_size=BATCH_SIZE, verbose=0, shuffle=True, callbacks=[keras.callbacks.TerminateOnNaN()])
    model.save(DIRETORIO_SAIDA / "modelo_final_cv.keras")
    model.save(PATH_DATA / "modelo_final_cv.keras")
    joblib.dump(scaler, DIRETORIO_SAIDA / "scaler_X_final.pkl")
    joblib.dump(scaler, PATH_DATA / "scaler_X_final.pkl")

    config = {
        "arquitetura": arq_nome,
        "camadas_ocultas": list(camadas),
        "entradas": ["Pdc_W", "Speed_rpm"],
        "saida": "eta",
        "formula_Pdc": "Pdc_W = Voltage_V * Current_A",
        "formula_Pout": "Pout_pred_W = Pdc_W * eta_pred",
        "epocas_finais": epocas,
        "batch_size": BATCH_SIZE,
        "learning_rate": TAXA_APRENDIZADO,
        "l2": L2_REG,
        "seed_final": SEED_MODELO_FINAL,
    }
    (DIRETORIO_SAIDA / "configuracao_modelo_final.json").write_text(json.dumps(config, indent=4, ensure_ascii=False), encoding="utf-8")
    return epocas, model.count_params()


def main():
    configurar_tensorflow()
    df, descartado, raw = carregar_dados()

    print("\n" + "=" * 78)
    print("DATASET")
    print("=" * 78)
    print(f"Amostras originais   : {len(raw)}")
    print(f"Amostras validas     : {len(df)}")
    print(f"Amostras descartadas : {len(descartado)}")

    df.to_csv(DIRETORIO_SAIDA / "dataset_limpo.csv", index=False)
    descartado.to_csv(DIRETORIO_SAIDA / "dataset_descartado.csv", index=False)

    resultados_folds, oof = executar_cv(df)
    resultados_folds.to_csv(DIRETORIO_SAIDA / "resultados_por_fold.csv", index=False)
    oof.to_csv(DIRETORIO_SAIDA / "predicoes_oof.csv", index=False)

    params = resultados_folds.groupby("arquitetura")["parametros_treinaveis"].first().to_dict()
    rep = metricas_por_repeticao(oof, params)
    rep.to_csv(DIRETORIO_SAIDA / "metricas_por_repeticao.csv", index=False)

    resumo, limite_1se = resumir(rep)
    resumo.to_csv(DIRETORIO_SAIDA / "resumo_cv.csv", index=False)
    resumo.to_excel(DIRETORIO_SAIDA / "resumo_cv.xlsx", index=False)

    referencia = resumo.iloc[0]["arquitetura"]
    w = comparar_wilcoxon(rep, referencia)
    w.to_csv(DIRETORIO_SAIDA / "comparacao_wilcoxon.csv", index=False)
    gerar_graficos(rep, resumo)

    selecionado, regra = selecionar_final(resumo)
    epocas_finais = None
    n_params = None
    if TREINAR_MODELO_FINAL:
        epocas_finais, n_params = treinar_modelo_final(df, resultados_folds, selecionado["arquitetura"])

    print("\n" + "=" * 110)
    print("RESULTADO FINAL - REPEATED 5-FOLD CROSS-VALIDATION")
    print("=" * 110)
    colunas = [
        "ranking_cv", "arquitetura", "parametros_treinaveis",
        "eta_rmse_pp_mean", "eta_rmse_pp_std", "eta_mae_pp_mean", "eta_r2_mean",
        "pout_rmse_W_mean", "pout_r2_mean", "dentro_1SE",
    ]
    print(resumo[colunas].to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    best = resumo.iloc[0]
    print("\nMelhor media de RMSE:")
    print(f"  arquitetura : {best['arquitetura']}")
    print(f"  eta RMSE    : {best['eta_rmse_pp_mean']:.6f} +/- {best['eta_rmse_pp_std']:.6f} p.p.")
    print(f"  eta R2      : {best['eta_r2_mean']:.6f} +/- {best['eta_r2_std']:.6f}")
    print(f"  Pout RMSE   : {best['pout_rmse_W_mean']:.3f} +/- {best['pout_rmse_W_std']:.3f} W")
    print(f"  IC95 RMSE   : [{best['eta_rmse_pp_ci95_low']:.6f}; {best['eta_rmse_pp_ci95_high']:.6f}] p.p.")

    print(f"\nLimite 1-SE: {limite_1se:.6f} p.p.")
    print(f"Modelo selecionado pela regra {regra}: {selecionado['arquitetura']}")
    print(f"  parametros: {int(selecionado['parametros_treinaveis'])}")
    print(f"  eta RMSE medio: {selecionado['eta_rmse_pp_mean']:.6f} p.p.")
    if TREINAR_MODELO_FINAL:
        print(f"  epocas finais: {epocas_finais}")
        print(f"  parametros modelo final: {n_params}")

    print("\nWilcoxon pareado vs melhor media:")
    if not w.empty:
        print(w.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print(f"\nResultados salvos em: {DIRETORIO_SAIDA.resolve()}")


if __name__ == "__main__":
    main()
