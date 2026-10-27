import itertools
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers, regularizers

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# ============================================================
# CONFIGURAÇÕES
# ============================================================
PROJECT_PATH = Path(__file__).parent.resolve()
PATH_DATA = PROJECT_PATH.parent / "0-Dados"
ARQUIVO_CSV = PATH_DATA / "full_complete_dataset_51pts.csv"

COLUNA_VDC = "Voltage_V"
COLUNA_IDC = "Current_A"
COLUNA_POTENCIA_FABRICANTE = "Power_W"
COLUNA_VELOCIDADE = "Speed_rpm"
COLUNA_POUT = "Pout_W"
COLUNA_EFICIENCIA_FABRICANTE = "Eff_percent"

# ------------------------------------------------------------
# Definição da potência DC usada como entrada da RNA.
#
# "VI"      -> Pdc = Voltage_V * Current_A
#               Recomendado quando a aplicação de campo também
#               calcula Pdc = Vdc * Idc.
#
# "Power_W" -> usa diretamente a coluna Power_W do fabricante.
# ------------------------------------------------------------
FONTE_PDC = "VI"

SEED = 15

EPOCHS = 1000
BATCH_SIZE = 8
PATIENCE = 30

TAXA_APRENDIZADO = 0.01
L2_REG = 1e-4

# Limites físicos usados na limpeza do dataset
EFICIENCIA_MIN_PERCENT = 0.0
EFICIENCIA_MAX_PERCENT = 100.0

# Diretório de saída
DIRETORIO_SAIDA = PROJECT_PATH / "resultado_arquitetura_Pdc_rpm_eficiencia"
DIRETORIO_SAIDA.mkdir(parents=True, exist_ok=True)

ARQUIVO_RESULTADOS = DIRETORIO_SAIDA / "resultados_arquiteturas_mlp_Pdc_rpm_eta.csv"
ARQUIVO_MELHOR_MODELO = DIRETORIO_SAIDA / "melhor_modelo_eficiencia.keras"
ARQUIVO_SCALER_X = DIRETORIO_SAIDA / "scaler_X_Pdc_rpm.pkl"
ARQUIVO_DADOS_LIMPOS = DIRETORIO_SAIDA / "dataset_treinamento_limpo.csv"
ARQUIVO_DADOS_DESCARTADOS = DIRETORIO_SAIDA / "dataset_descartado.csv"
ARQUIVO_TESTE_FINAL = DIRETORIO_SAIDA / "teste_final_melhor_modelo.csv"
ARQUIVO_RESUMO_FINAL = DIRETORIO_SAIDA / "resumo_melhor_arquitetura.txt"


# ============================================================
# REPRODUTIBILIDADE
# ============================================================
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass


# ============================================================
# LEITURA, ENGENHARIA DE VARIÁVEIS E LIMPEZA
# ============================================================
def carregar_dados(arquivo_csv):
    # CORREÇÃO 1: Adicionado encoding='utf-8' para ler o arquivo de dados original sem quebras
    df = pd.read_csv(arquivo_csv, encoding="utf-8").copy()

    colunas_necessarias = [
        COLUNA_VDC,
        COLUNA_IDC,
        COLUNA_VELOCIDADE,
        COLUNA_POUT,
    ]

    if FONTE_PDC == "Power_W":
        colunas_necessarias.append(COLUNA_POTENCIA_FABRICANTE)

    for col in colunas_necessarias:
        if col not in df.columns:
            raise ValueError(
                f"Coluna '{col}' não encontrada. "
                f"Colunas disponíveis: {list(df.columns)}"
            )

    # Converte as colunas relevantes para numérico.
    colunas_numericas = list(set(colunas_necessarias + [COLUNA_POTENCIA_FABRICANTE]))
    if COLUNA_EFICIENCIA_FABRICANTE in df.columns:
        colunas_numericas.append(COLUNA_EFICIENCIA_FABRICANTE)

    for col in colunas_numericas:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Identificador original para rastreabilidade.
    if "Number" in df.columns:
        df["Amostra_original"] = df["Number"]
    else:
        df["Amostra_original"] = np.arange(1, len(df) + 1)

    # --------------------------------------------------------
    # Pdc de entrada
    # --------------------------------------------------------
    df["Pdc_calc_VI_W"] = df[COLUNA_VDC] * df[COLUNA_IDC]

    if FONTE_PDC == "VI":
        df["Pdc_W"] = df["Pdc_calc_VI_W"]
    elif FONTE_PDC == "Power_W":
        df["Pdc_W"] = df[COLUNA_POTENCIA_FABRICANTE]
    else:
        raise ValueError("FONTE_PDC deve ser 'VI' ou 'Power_W'.")

    # --------------------------------------------------------
    # Eficiência-alvo
    # eta = Pout / Pdc
    # --------------------------------------------------------
    df["Efficiency_fraction"] = np.where(
        df["Pdc_W"] > 0,
        df[COLUNA_POUT] / df["Pdc_W"],
        np.nan,
    )

    df["Efficiency_percent_calc"] = 100.0 * df["Efficiency_fraction"]

    # Auditoria contra a eficiência global informada pelo fabricante.
    if COLUNA_EFICIENCIA_FABRICANTE in df.columns:
        df["Erro_eta_reportada_pp"] = (
            df["Efficiency_percent_calc"] - df[COLUNA_EFICIENCIA_FABRICANTE]
        )

    # --------------------------------------------------------
    # Marca pontos inconsistentes sem alterar silenciosamente
    # o dataset original.
    # --------------------------------------------------------
    motivos = pd.Series("", index=df.index, dtype="object")

    def adicionar_motivo(mask, texto):
        for idx in df.index[mask.fillna(False)]:
            if motivos.loc[idx] == "":
                motivos.loc[idx] = texto
            else:
                motivos.loc[idx] += "; " + texto

    # Não finitos / ausentes
    for col in [
        COLUNA_VDC,
        COLUNA_IDC,
        COLUNA_VELOCIDADE,
        COLUNA_POUT,
        "Pdc_W",
        "Efficiency_fraction",
    ]:
        adicionar_motivo(~np.isfinite(df[col]), f"{col} inválido")

    # Operação motora válida para o modelo
    adicionar_motivo(df[COLUNA_VDC] <= 0, "Vdc <= 0")
    adicionar_motivo(df[COLUNA_IDC] <= 0, "Idc <= 0 / fora do modo motor")
    adicionar_motivo(df[COLUNA_VELOCIDADE] <= 0, "rpm <= 0")
    adicionar_motivo(df["Pdc_W"] <= 0, "Pdc <= 0")
    adicionar_motivo(df[COLUNA_POUT] < 0, "Pout < 0")

    # Eficiência fisicamente incompatível com operação motora.
    adicionar_motivo(
        df["Efficiency_percent_calc"] <= EFICIENCIA_MIN_PERCENT,
        "eficiência <= 0%",
    )
    adicionar_motivo(
        df["Efficiency_percent_calc"] > EFICIENCIA_MAX_PERCENT,
        "eficiência > 100%",
    )

    df["Motivo_exclusao"] = motivos

    descartados = df[df["Motivo_exclusao"] != ""].copy()
    limpos = df[df["Motivo_exclusao"] == ""].copy()

    limpos.reset_index(drop=True, inplace=True)

    # Entradas da nova RNA:
    #   1) Pdc
    #   2) velocidade n
    X = limpos[["Pdc_W", COLUNA_VELOCIDADE]].values.astype(np.float32)

    # Saída em FRAÇÃO.
    # O modelo usa sigmoid para preservar o limite físico.
    y = limpos[["Efficiency_fraction"]].values.astype(np.float32)

    return X, y, limpos, descartados


# ============================================================
# CRIAÇÃO DO MODELO
# ============================================================
def criar_modelo(n_entradas, neuronios_por_camada):
    """
    MLP para:

        [Pdc, rpm] -> eficiência global

    Entrada:
        2 neurônios

    Saída:
        1 neurônio com sigmoid
        => eficiência em fração entre 0 e 1.
    """

    model = keras.Sequential()

    model.add(layers.Input(shape=(n_entradas,)))

    for n_neuronios in neuronios_por_camada:
        model.add(
            layers.Dense(
                n_neuronios,
                activation="tanh",
                kernel_regularizer=regularizers.l2(L2_REG),
            )
        )

    # Saída física: 0 <= eta <= 1
    model.add(layers.Dense(1, activation="sigmoid"))

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=TAXA_APRENDIZADO
        ),
        loss="mse",
        metrics=["mae"],
    )

    return model


# ============================================================
# MÉTRICAS
# ============================================================
def calcular_metricas(y_real_fraction, y_pred_fraction):
    """
    Calcula as métricas em PORCENTAGEM de eficiência.

    Exemplo:
        eta_real = 0.85 -> 85%

    RMSE e MAE ficam em pontos percentuais (p.p.).
    """

    y_real_percent = np.asarray(y_real_fraction).reshape(-1) * 100.0
    y_pred_percent = np.asarray(y_pred_fraction).reshape(-1) * 100.0

    mse = mean_squared_error(y_real_percent, y_pred_percent)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_real_percent, y_pred_percent)
    r2 = r2_score(y_real_percent, y_pred_percent)

    erro_abs = np.abs(y_real_percent - y_pred_percent)
    erro_max = np.max(erro_abs)

    epsilon = 1e-9
    mape = np.mean(
        erro_abs / (np.abs(y_real_percent) + epsilon)
    ) * 100.0

    return {
        "mse_percent2": mse,
        "rmse_pp": rmse,
        "mae_pp": mae,
        "r2": r2,
        "mape_percent": mape,
        "erro_max_pp": erro_max,
    }


# ============================================================
# PREVISÃO
# ============================================================
def prever_eficiencia(model, X_scaled):
    y_pred_fraction = model.predict(X_scaled, verbose=0)
    return y_pred_fraction


# ============================================================
# CONTAGEM DE PARÂMETROS
# ============================================================
def contar_parametros_modelo(model):
    return model.count_params()


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================
def main():
    X, y, df, descartados = carregar_dados(ARQUIVO_CSV)

    # CORREÇÃO 2: Salvando arquivos com codificação utf-8-sig (UTF-8 com assinatura de BOM).
    # Isso evita que o Microsoft Excel quebre palavras como "eficiência" ou "inválido".
    df.to_csv(ARQUIVO_DADOS_LIMPOS, index=False, encoding="utf-8-sig")
    descartados.to_csv(ARQUIVO_DADOS_DESCARTADOS, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print("DADOS PARA SELEÇÃO DA ARQUITETURA")
    print("=" * 72)
    print(f"Fonte da Pdc                    : {FONTE_PDC}")
    print("Entradas da RNA                 : [Pdc_W, Speed_rpm]")
    print("Saída da RNA                    : eficiência global")
    print("Unidade usada internamente      : fração")
    print("Unidade das métricas            : pontos percentuais")
    print(f"Amostras originais              : {len(df) + len(descartados)}")
    print(f"Amostras válidas                : {len(df)}")
    print(f"Amostras descartadas            : {len(descartados)}")

    if len(descartados) > 0:
        print("\nPontos descartados:")
        print(
            descartados[
                [
                    "Amostra_original",
                    COLUNA_VDC,
                    COLUNA_IDC,
                    COLUNA_VELOCIDADE,
                    "Pdc_W",
                    COLUNA_POUT,
                    "Efficiency_percent_calc",
                    "Motivo_exclusao",
                ]
            ].to_string(index=False)
        )

    print("\nFaixa do dataset limpo:")
    print(f"Pdc       : {df['Pdc_W'].min():.3f} a {df['Pdc_W'].max():.3f} W")
    print(
        f"Velocidade: {df[COLUNA_VELOCIDADE].min():.3f} "
        f"a {df[COLUNA_VELOCIDADE].max():.3f} rpm"
    )
    print(
        f"Eficiência: {df['Efficiency_percent_calc'].min():.3f}% "
        f"a {df['Efficiency_percent_calc'].max():.3f}%"
    )

    if "Erro_eta_reportada_pp" in df.columns:
        erro_eta = df["Erro_eta_reportada_pp"].dropna()
        if len(erro_eta) > 0:
            print("\nAuditoria da eficiência calculada vs. Eff_percent:")
            print(
                f"Erro absoluto médio: "
                f"{np.mean(np.abs(erro_eta)):.4f} p.p."
            )
            print(
                f"Erro absoluto máximo: "
                f"{np.max(np.abs(erro_eta)):.4f} p.p."
            )

    # --------------------------------------------------------
    # Divisão fixa dos dados
    # --------------------------------------------------------
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=SEED,
        shuffle=True,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=SEED,
        shuffle=True,
    )

    print("\nDivisão dos dados:")
    print(f"Treino    : {len(X_train)} amostras")
    print(f"Validação : {len(X_val)} amostras")
    print(f"Teste     : {len(X_test)} amostras")

    # --------------------------------------------------------
    # Normalização SOMENTE das entradas.
    # A eficiência não precisa de StandardScaler porque é
    # representada em fração e a saída é sigmoid.
    # --------------------------------------------------------
    scaler_X = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)
    X_test_scaled = scaler_X.transform(X_test)

    joblib.dump(scaler_X, ARQUIVO_SCALER_X)

    print("\nParâmetros do StandardScaler de entrada:")
    print(
        f"Pdc_W     : média={scaler_X.mean_[0]:.6f}, "
        f"desvio={scaler_X.scale_[0]:.6f}"
    )
    print(
        f"Speed_rpm : média={scaler_X.mean_[1]:.6f}, "
        f"desvio={scaler_X.scale_[1]:.6f}"
    )

    resultados = []

    melhor_val_rmse = np.inf
    melhor_arquitetura = None

    contador = 0

    # ========================================================
    # BUSCA DE ARQUITETURA
    #
    # 1, 2 ou 3 camadas ocultas
    # 1 a 6 neurônios em cada camada
    #
    # Total:
    #   6 + 36 + 216 = 258 arquiteturas
    # ========================================================
    for numero_camadas in [1, 2, 3]:

        combinacoes = itertools.product(
            range(1, 7),
            repeat=numero_camadas,
        )

        for neuronios_por_camada in combinacoes:
            contador += 1

            print("\n" + "=" * 64)
            print(f"Arquitetura {contador}")
            print("Entrada                   : 2 neurônios [Pdc, rpm]")
            print(f"Camadas ocultas           : {numero_camadas}")
            print(f"Neurônios por camada      : {neuronios_por_camada}")
            print("Saída                     : 1 neurônio [eficiência]")

            tf.keras.backend.clear_session()

            np.random.seed(SEED)
            tf.keras.utils.set_random_seed(SEED)

            model = criar_modelo(
                n_entradas=X_train.shape[1],
                neuronios_por_camada=neuronios_por_camada,
            )

            n_parametros = contar_parametros_modelo(model)

            early_stop = keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=PATIENCE,
                restore_best_weights=True,
            )

            history = model.fit(
                X_train_scaled,
                y_train,
                validation_data=(X_val_scaled, y_val),
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                callbacks=[early_stop],
                verbose=0,
                shuffle=True,
            )

            # ------------------------------------------------
            # Durante a busca usamos TREINO e VALIDAÇÃO.
            # O conjunto de TESTE fica reservado para uma única
            # avaliação depois que a arquitetura for escolhida.
            # ------------------------------------------------
            y_train_pred = prever_eficiencia(
                model,
                X_train_scaled,
            )

            y_val_pred = prever_eficiencia(
                model,
                X_val_scaled,
            )

            metricas_train = calcular_metricas(
                y_train,
                y_train_pred,
            )

            metricas_val = calcular_metricas(
                y_val,
                y_val_pred,
            )

            epocas_treinadas = len(history.history["loss"])
            melhor_val_loss = np.min(history.history["val_loss"])

            h1 = neuronios_por_camada[0] if numero_camadas >= 1 else 0
            h2 = neuronios_por_camada[1] if numero_camadas >= 2 else 0
            h3 = neuronios_por_camada[2] if numero_camadas >= 3 else 0

            arquitetura_completa = (
                "2-"
                + "-".join(map(str, neuronios_por_camada))
                + "-1"
            )

            linha = {
                "numero_entradas": 2,
                "numero_camadas_ocultas": numero_camadas,
                "neuronios_camada_1": h1,
                "neuronios_camada_2": h2,
                "neuronios_camada_3": h3,
                "numero_saidas": 1,
                "arquitetura_oculta": "-".join(map(str, neuronios_por_camada)),
                "arquitetura_completa": arquitetura_completa,
                "parametros_treinaveis": n_parametros,
                "epocas_treinadas": epocas_treinadas,
                "melhor_val_loss": melhor_val_loss,

                "train_mse_percent2": metricas_train["mse_percent2"],
                "train_rmse_pp": metricas_train["rmse_pp"],
                "train_mae_pp": metricas_train["mae_pp"],
                "train_r2": metricas_train["r2"],
                "train_mape_percent": metricas_train["mape_percent"],
                "train_erro_max_pp": metricas_train["erro_max_pp"],

                "val_mse_percent2": metricas_val["mse_percent2"],
                "val_rmse_pp": metricas_val["rmse_pp"],
                "val_mae_pp": metricas_val["mae_pp"],
                "val_r2": metricas_val["r2"],
                "val_mape_percent": metricas_val["mape_percent"],
                "val_erro_max_pp": metricas_val["erro_max_pp"],
            }

            resultados.append(linha)

            print(f"Arquitetura completa     : {arquitetura_completa}")
            print(f"Parâmetros treináveis    : {n_parametros}")
            print(f"Épocas treinadas         : {epocas_treinadas}")
            print(f"Val RMSE                 : {metricas_val['rmse_pp']:.6f} p.p.")
            print(f"Val MAE                  : {metricas_val['mae_pp']:.6f} p.p.")
            print(f"Val MAPE                 : {metricas_val['mape_percent']:.6f} %")
            print(f"Val R²                   : {metricas_val['r2']:.6f}")

            # Critério de escolha: menor RMSE de validação
            if metricas_val["rmse_pp"] < melhor_val_rmse:
                melhor_val_rmse = metricas_val["rmse_pp"]
                melhor_arquitetura = neuronios_por_camada

                model.save(ARQUIVO_MELHOR_MODELO)

                print(">>> Nova melhor arquitetura encontrada.")
                print(f">>> Modelo salvo em: {ARQUIVO_MELHOR_MODELO}")

    # ========================================================
    # RESULTADOS DA BUSCA
    # ========================================================
    df_resultados = pd.DataFrame(resultados)

    df_resultados = df_resultados.sort_values(
        by=[
            "val_rmse_pp",
            "val_mae_pp",
            "parametros_treinaveis",
        ],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    df_resultados.insert(
        0,
        "ranking",
        np.arange(1, len(df_resultados) + 1),
    )

    # CORREÇÃO 3: Salva o arquivo CSV detalhado das arquiteturas em utf-8-sig
    df_resultados.to_csv(
        ARQUIVO_RESULTADOS,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # TESTE FINAL
    #
    # Só agora o conjunto de teste é utilizado.
    # ========================================================
    melhor_modelo = keras.models.load_model(
        ARQUIVO_MELHOR_MODELO
    )

    y_test_pred = prever_eficiencia(
        melhor_modelo,
        X_test_scaled,
    )

    metricas_test = calcular_metricas(
        y_test,
        y_test_pred,
    )

    # Tabela do teste final
    teste_final = pd.DataFrame(
        {
            "Pdc_W": X_test[:, 0],
            "Speed_rpm": X_test[:, 1],
            "Efficiency_real_percent": y_test.reshape(-1) * 100.0,
            "Efficiency_pred_percent": y_test_pred.reshape(-1) * 100.0,
        }
    )

    teste_final["Erro_pp"] = (
        teste_final["Efficiency_pred_percent"]
        - teste_final["Efficiency_real_percent"]
    )

    teste_final["Erro_abs_pp"] = np.abs(
        teste_final["Erro_pp"]
    )

    # A potência mecânica estimada pode ser recuperada por:
    #
    #       Pout_est = Pdc * eta_est
    #
    teste_final["Pout_est_W"] = (
        teste_final["Pdc_W"]
        * teste_final["Efficiency_pred_percent"]
        / 100.0
    )

    # CORREÇÃO 4: Salva o log em formato CSV do teste final com utf-8-sig
    teste_final.to_csv(
        ARQUIVO_TESTE_FINAL,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # RESUMO
    # ========================================================
    melhor_linha = df_resultados.iloc[0]

    resumo = []
    resumo.append("SELEÇÃO DE ARQUITETURA MLP - EFICIÊNCIA DO MOTOR")
    resumo.append("=" * 72)
    resumo.append(f"Pdc do fabricante: {FONTE_PDC}")
    resumo.append("Entradas: Pdc_W e Speed_rpm")
    resumo.append("Saída: eficiência global em fração [0,1]")
    resumo.append("")
    resumo.append(f"Amostras válidas: {len(df)}")
    resumo.append(f"Amostras descartadas: {len(descartados)}")
    resumo.append("")
    resumo.append(f"Melhor arquitetura completa: {melhor_linha['arquitetura_completa']}")
    resumo.append(f"Camadas ocultas: {int(melhor_linha['numero_camadas_ocultas'])}")
    resumo.append(f"Neurônios ocultos: {melhor_linha['arquitetura_oculta']}")
    resumo.append(f"Parâmetros treináveis: {int(melhor_linha['parametros_treinaveis'])}")
    resumo.append(f"Val RMSE: {melhor_linha['val_rmse_pp']:.6f} p.p.")
    resumo.append(f"Val MAE: {melhor_linha['val_mae_pp']:.6f} p.p.")
    resumo.append(f"Val R²: {melhor_linha['val_r2']:.6f}")
    resumo.append("")
    resumo.append("TESTE FINAL - utilizado somente após a escolha da arquitetura")
    resumo.append(f"Test RMSE: {metricas_test['rmse_pp']:.6f} p.p.")
    resumo.append(f"Test MAE: {metricas_test['mae_pp']:.6f} p.p.")
    resumo.append(f"Test MAPE: {metricas_test['mape_percent']:.6f} %")
    resumo.append(f"Test R²: {metricas_test['r2']:.6f}")
    resumo.append(f"Test erro máximo: {metricas_test['erro_max_pp']:.6f} p.p.")

    # CORREÇÃO 5: O parâmetro encoding='utf-8' já estava presente aqui e foi blindado.
    with open(
        ARQUIVO_RESUMO_FINAL,
        "w",
        encoding="utf-8",
    ) as f:
        f.write("\n".join(resumo))

    # ========================================================
    # TERMINAL
    # ========================================================
    print("\n" + "=" * 72)
    print("BUSCA FINALIZADA")
    print("=" * 72)
    print(f"Resultados salvos em: {ARQUIVO_RESULTADOS}")

    print("\nMelhor arquitetura encontrada:")
    print(f"Arquitetura completa   : {melhor_linha['arquitetura_completa']}")
    print(f"Camadas ocultas        : {int(melhor_linha['numero_camadas_ocultas'])}")
    print(f"Neurônios por camada   : {melhor_linha['arquitetura_oculta']}")
    print(f"Val RMSE               : {melhor_linha['val_rmse_pp']:.6f} p.p.")
    print(f"Modelo salvo em        : {ARQUIVO_MELHOR_MODELO}")
    print(f"Scaler salvo em        : {ARQUIVO_SCALER_X}")

    print("\nTeste final da melhor arquitetura:")
    print(f"Test RMSE              : {metricas_test['rmse_pp']:.6f} p.p.")
    print(f"Test MAE               : {metricas_test['mae_pp']:.6f} p.p.")
    print(f"Test MAPE              : {metricas_test['mape_percent']:.6f} %")
    print(f"Test R²                : {metricas_test['r2']:.6f}")
    print(f"Test erro máximo       : {metricas_test['erro_max_pp']:.6f} p.p.")

    print("\nTop 10 arquiteturas:")
    print(
        df_resultados[
            [
                "ranking",
                "arquitetura_completa",
                "parametros_treinaveis",
                "epocas_treinadas",
                "val_rmse_pp",
                "val_mae_pp",
                "val_mape_percent",
                "val_r2",
            ]
        ].head(10).to_string(index=False)
    )

    print("\nInterpretação da saída:")
    print("  eta_pred = saída da RNA, em fração")
    print("  eficiência (%) = eta_pred * 100")
    print("  Pout estimada (W) = Pdc_W * eta_pred")


if __name__ == "__main__":
    main()
