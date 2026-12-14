# MLP Boat Engine

Repositório de dados, código e artefatos de reprodutibilidade do estudo **MLP-Assisted Estimation of Electromechanical Efficiency, Torque, and Mechanical Power in an Amazonian Electric River Boat**.

A metodologia utiliza uma Multilayer Perceptron (MLP) para estimar a eficiência eletromecânica global do conjunto controlador–motor a partir de duas variáveis:

```text
Pdc_W
Speed_rpm
```

A potência DC é reconstruída de forma consistente no conjunto de referência e nos ensaios de campo:

```text
Pdc_W = Voltage_V * Current_A
```

A MLP estima diretamente a eficiência. A potência mecânica e o torque são derivados posteriormente:

```text
Pmech = Pdc * eta
T = 30 * Pmech / (pi * rpm)
```

## Estrutura

```text
mlp-boat-engine/
├── 0-Dados/
│   ├── DadosEZboalt.xls
│   ├── DadosHioki.xlsx
│   ├── full_complete_dataset_51pts.csv
│   ├── modelo_final_cv.keras
│   ├── scaler_X_final.pkl
│   └── README.md
├── 1-EscolhaBanco/
│   ├── analise_escolha_banco.py
│   └── escolhaBanco_Pdc_rpm/
├── 2-ClassificandoArquiteturas/
│   ├── escolha_de_arquitetura.py
│   └── resultado_arquitetura_Pdc_rpm_eficiencia/
├── 3-EscolhendoArquitetura/
│   ├── validacao_cruzada_top5_Pdc_rpm_eta.py
│   └── resultado_cv_top5_Pdc_rpm_eta/
├── 4-Inferencia/
│   ├── single_inference.py
│   ├── multiple_inference.py
│   └── results/
├── 5-Graficos/
│   ├── figura08_dominio_operacional.py
│   ├── figura09_similaridade.py
│   ├── figura10_busca_arquiteturas.py
│   ├── figura11_validacao_1se.py
│   ├── figura12_desempenho_oof.py
│   ├── figura13_mapa_eficiencia.py
│   ├── figura14_inferencia_sport3.py
│   └── gerar_figuras_08_14.py
├── scripts/
│   └── validate_release.py
├── DATA_DICTIONARY.md
├── DATA_NOTICE.md
├── CITATION.cff
├── .zenodo.json
├── CHANGELOG.md
├── RELEASE_CHECKLIST.md
├── requirements.txt
└── LICENSE
```

## Instalação

Python 3.11 é recomendado para a release reproduzível.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

No Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Pipeline reproduzível

### 1. Compatibilidade entre domínio de referência e ensaios de campo

```bash
python 1-EscolhaBanco/analise_escolha_banco.py
```

A análise utiliza `Pdc = Vdc * Idc` para fabricante e campo, padronização pelo `StandardScaler` ajustado no fabricante, distância euclidiana ao vizinho mais próximo, limiar P95, cobertura, Wasserstein e o Similarity Score composto.

O ensaio selecionado para inferência é **Sport 3**.

### 2. Busca exaustiva das arquiteturas MLP

```bash
python 2-ClassificandoArquiteturas/escolha_de_arquitetura.py
```

São avaliadas 258 arquiteturas no espaço de uma a três camadas ocultas e um a seis neurônios por camada.

### 3. Validação cruzada repetida e seleção final

```bash
python 3-EscolhendoArquitetura/validacao_cruzada_top5_Pdc_rpm_eta.py
```

As cinco melhores arquiteturas são avaliadas em 10 repetições de 5-fold cross-validation. A seleção final emprega a regra de um erro-padrão (1SE).

Arquitetura final:

```text
2-5-4-2-1
```

com 52 parâmetros treináveis.

### 4. Inferência no ensaio Sport 3

```bash
python 4-Inferencia/multiple_inference.py
```

A rotina usa os arquivos:

```text
0-Dados/modelo_final_cv.keras
0-Dados/scaler_X_final.pkl
```

e grava:

```text
4-Inferencia/results/dados_campo_com_inferencia.csv
```

incluindo a classificação `In_Domain_Pdc_rpm` calculada pelo mesmo critério P95 da Etapa 1.

Para uma condição individual:

```bash
python 4-Inferencia/single_inference.py
```

### 5. Figuras do artigo

```bash
python 5-Graficos/gerar_figuras_08_14.py
```

As Figuras 8–14 são gravadas em `graficos/` em PDF e PNG.

## Validação da release

Após executar as Etapas 1, 4 e 5:

```bash
python scripts/validate_release.py
```

O teste verifica, entre outros pontos:

- Sport 3 como ensaio mais compatível;
- 94% das amostras de Sport 3 classificadas como in-domain;
- 16% de cobertura do domínio do fabricante;
- arquitetura final 2-5-4-2-1;
- 100 amostras válidas na inferência;
- consistência das médias de eficiência, potência mecânica e torque com o manuscrito.

## Resultados principais

A arquitetura final 2-5-4-2-1 apresentou RMSE médio de aproximadamente **5.605 pontos percentuais** para a eficiência na validação cruzada repetida.

No ensaio Sport 3, os valores médios obtidos para o motor instrumentado são aproximadamente:

- eficiência: **82.576%**;
- potência mecânica: **8.284 kW**;
- torque: **29.538 N m**.

A interpretação dos resultados deve respeitar o domínio operacional validado.

## Reprodutibilidade automatizada

O workflow `.github/workflows/rebuild-release-artifacts.yml` reexecuta a análise de domínio, a inferência e as Figuras 8–14 e executa o teste de consistência da release.

## Dados e licença

O código-fonte original está sob a **MIT License**.

Os arquivos de dados, materiais de referência e artefatos derivados possuem condições próprias e não são automaticamente cobertos pela MIT. Consulte:

- `DATA_NOTICE.md`;
- `DATA_DICTIONARY.md`.

## Citação

Os metadados de citação estão em `CITATION.cff`. A release `v1.0.0` será arquivada no Zenodo e receberá um DOI. Após a geração do DOI, o identificador deverá ser incluído neste README e no manuscrito.

## Arquivamento

A versão vinculada ao artigo deve ser citada pelo DOI específico da release Zenodo correspondente, garantindo que código, dados e artefatos permaneçam associados ao estado exato utilizado no estudo.
