# Dados e artefatos do modelo

Esta pasta contém os dados de referência, os dados experimentais de campo e os artefatos necessários para executar a inferência da MLP utilizada no artigo associado ao repositório.

## Arquivos

- `DadosEZboalt.xls`: registros do sistema do motor durante os ensaios de navegação. As abas Eco 1–3, Normal 1–3 e Sport 1–3 são utilizadas na análise de compatibilidade de domínio.
- `DadosHioki.xlsx`: registros provenientes da cadeia de instrumentação elétrica utilizada na campanha experimental.
- `full_complete_dataset_51pts.csv`: conjunto de 51 pontos de referência do sistema propulsor utilizado para treinamento e validação. Um ponto residual com corrente nula é descartado pelas rotinas de pré-processamento.
- `modelo_final_cv.keras`: MLP final selecionada pela validação cruzada repetida e regra 1SE.
- `scaler_X_final.pkl`: `StandardScaler` ajustado às duas entradas do modelo final, na ordem `[Pdc_W, Speed_rpm]`.

## Grandezas principais

A potência elétrica de entrada é reconstruída por

`Pdc_W = Voltage_V * Current_A`

tanto para o conjunto de referência quanto para os ensaios de campo.

A MLP estima a eficiência eletromecânica global controlador–motor. A potência mecânica e o torque são derivados posteriormente:

`Pmech = Pdc * eta`

`T = 30 * Pmech / (pi * rpm)`

## Licenciamento e reutilização

A licença MIT do repositório se aplica ao código-fonte original. Os conjuntos de dados e materiais de terceiros possuem condições próprias, descritas em `../DATA_NOTICE.md`.


## Nota sobre timestamps dos arquivos de campo

Os campos de data/hora presentes nos arquivos de aquisição refletem o relógio interno/configuração do sistema de registro e não devem ser utilizados isoladamente como referência documental da data da campanha. Para o manuscrito associado, a data oficial dos ensaios é **8 e 9 de maio de 2024**, conforme o relatório experimental. As rotinas de análise utilizam a sequência temporal relativa das amostras e não dependem da data absoluta gravada pelo logger.
