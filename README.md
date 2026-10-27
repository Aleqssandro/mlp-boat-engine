# NESA Voadeiras — Estimação de Desempenho de Embarcação Elétrica

Este repositório reúne os dados, scripts e resultados utilizados no desenvolvimento de uma metodologia baseada em **Multilayer Perceptron (MLP)** para análise do desempenho de uma embarcação elétrica fluvial.

O fluxo de processamento utiliza dados experimentais da embarcação e dados de referência do fabricante do motor para selecionar o ensaio de campo mais compatível, avaliar diferentes arquiteturas de redes neurais, selecionar o modelo com melhor compromisso entre desempenho e complexidade e realizar a inferência das grandezas eletromecânicas.

A MLP utiliza como entradas:

\[
P_{dc}=V_{dc}I_{dc}
\]

e a velocidade de rotação do motor \(n\), estimando a eficiência global do conjunto controlador--motor. A partir dessa estimativa são calculadas a potência mecânica e o torque.

## Estrutura do repositório

```text
mlp-boat-engine/
│
├── 0-Dados/
│   ├── DadosEZboalt.xls
│   ├── DadosHioki.xlsx
│   ├── full_complete_dataset_51pts.csv
│   ├── modelo_final_cv.keras
│   └── scaler_X_final.pkl
│
├── 1-EscolhaBanco/
│   ├── analise_escolha_banco.py
│   ├── execucao.log
│   └── escolhaBanco_Pdc_rpm/
│       ├── dados_processados/
│       ├── dados_descartados/
│       ├── graficos/
│       ├── ranking_similaridade_Pdc_rpm.csv
│       └── relatorio_escolha_banco_Pdc_rpm.txt
│
├── 2-ClassificandoArquiteturas/
│   ├── escolha_de_arquitetura.py
│   ├── execucao.log
│   └── resultado_arquitetura_Pdc_rpm_eficiencia/
│       ├── resultados_arquiteturas_mlp_Pdc_rpm_eta.csv
│       ├── melhor_modelo_eficiencia.keras
│       ├── scaler_X_Pdc_rpm.pkl
│       └── teste_final_melhor_modelo.csv
│
├── 3-EscolhendoArquitetura/
│   ├── validacao_cruzada_top5_Pdc_rpm_eta.py
│   ├── execucao.log
│   └── resultado_cv_top5_Pdc_rpm_eta/
│       ├── modelo_final_cv.keras
│       ├── scaler_X_final.pkl
│       ├── predicoes_oof.csv
│       ├── resultados_por_fold.csv
│       ├── metricas_por_repeticao.csv
│       ├── comparacao_wilcoxon.csv
│       ├── resumo_cv.csv
│       └── graficos/
│
├── 4-Inferencia/
│   ├── single_inference.py
│   └── multiple_inference.py
│
└── README.md
```

## Fluxo de execução

### 1. Seleção do ensaio experimental

```bash
python 1-EscolhaBanco/analise_escolha_banco.py
```

Compara os ensaios **Eco**, **Normal** e **Sport** com o domínio operacional do fabricante no espaço \(P_{dc}\times RPM\), utilizando métricas de distância, cobertura e similaridade.

### 2. Busca de arquiteturas MLP

```bash
python 2-ClassificandoArquiteturas/escolha_de_arquitetura.py
```

Avalia diferentes configurações de MLP para estimação da eficiência a partir de \(P_{dc}\) e RPM.

### 3. Validação cruzada e seleção final

```bash
python 3-EscolhendoArquitetura/validacao_cruzada_top5_Pdc_rpm_eta.py
```

As cinco melhores arquiteturas são avaliadas por **Repeated 5-Fold Cross-Validation**, comparação estatística pelo teste de Wilcoxon e seleção pela regra **1SE**.

A arquitetura final selecionada é:

```text
2-5-4-2-1
```

com 52 parâmetros treináveis.

### 4. Inferência

Para uma única condição de operação:

```bash
python 4-Inferencia/single_inference.py
```

Para processamento de múltiplas amostras:

```bash
python 4-Inferencia/multiple_inference.py
```

As principais grandezas obtidas são:

- eficiência estimada;
- potência mecânica;
- torque.

## Modelo final

Os arquivos necessários para utilização do modelo treinado estão disponíveis em:

```text
0-Dados/modelo_final_cv.keras
0-Dados/scaler_X_final.pkl
```

## Tecnologias utilizadas

- Python
- TensorFlow / Keras
- scikit-learn
- pandas
- NumPy
- SciPy
- Matplotlib
- joblib

## Observação

Este repositório faz parte de um estudo de avaliação experimental e modelagem do sistema propulsivo de uma embarcação elétrica fluvial.

## Citation

If you use the software, methodology, or results derived from this repository in academic work, please cite this repository and the associated scientific publication.

Citation metadata are available in:

- [`CITATION.cff`](CITATION.cff)

The preferred scientific citation will be updated when the associated article is published.

## License and Data Usage

The original source code, algorithms, and software implementation developed in this repository are licensed under the **MIT License**.

Experimental datasets and third-party materials are **not covered by the MIT License** and remain subject to the rights of their respective owners.

Trained model weights and serialized preprocessing artifacts are subject to the conditions described in `DATA_NOTICE.md`.

For details, see:

- [`LICENSE`](LICENSE) — software license.
- [`DATA_NOTICE.md`](DATA_NOTICE.md) — experimental data, trained artifacts, and third-party materials.
- [`CITATION.cff`](CITATION.cff) — recommended academic citation.