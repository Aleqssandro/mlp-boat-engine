# Data Dictionary

## Manufacturer/reference dataset

Arquivo: `0-Dados/full_complete_dataset_51pts.csv`

| Campo | Unidade | Descrição |
|---|---:|---|
| `Voltage_V` | V | Tensão DC de entrada |
| `Current_A` | A | Corrente DC de entrada |
| `Power_W` | W | Potência registrada no conjunto de referência; mantida para auditoria |
| `Speed_rpm` | rpm | Velocidade de rotação |
| `Pout_W` | W | Potência mecânica de saída de referência |
| `Torque_Nm` | N m | Torque de referência |
| `Eff_percent` | % | Eficiência reportada no conjunto original |

Para o artigo e para o pipeline reproduzível, a potência DC utilizada é sempre recalculada como `Voltage_V * Current_A`.

## Field dataset

Arquivo: `0-Dados/DadosEZboalt.xls`

Abas utilizadas: `Eco 1`, `Eco 2`, `Eco 3`, `Normal 1`, `Normal 2`, `Normal 3`, `Sport 1`, `Sport 2`, `Sport 3`.

As rotinas localizam as colunas equivalentes a tensão DC, corrente DC e velocidade do motor e geram as variáveis padronizadas:

| Campo derivado | Unidade | Definição |
|---|---:|---|
| `Pdc_W` | W | `Vdc * Idc` |
| `Speed_rpm` | rpm | velocidade do motor |
| `Eff_pred_percent` | % | eficiência estimada pela MLP |
| `Pmech_pred_W` | W | `Pdc_W * eta_pred` |
| `Torque_pred_Nm` | N m | `30 * Pmech_pred_W / (pi * Speed_rpm)` |
| `Domain_distance_Pdc_rpm` | - | distância normalizada ao vizinho de referência mais próximo |
| `Domain_threshold_P95` | - | limiar P95 definido a partir das distâncias NN do fabricante |
| `In_Domain_Pdc_rpm` | boolean | indica se a amostra está dentro do domínio validado |
