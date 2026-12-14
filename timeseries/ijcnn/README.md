# Resultados com os 19 preditores corrigidos

Esta pasta contém os resultados dos 19 preditores individuais e das cinco
combinações (média, mediana, DBA, FFORMA e ADE) com o mesmo pool de 19 modelos.

## Estrutura

```
ijcnn/
├── ARIMA/normal/<DATASET>.csv
├── ETS/normal/<DATASET>.csv
├── ...
├── NaiveMovingAverage/normal/<DATASET>.csv
├── mean/<DATASET>.csv
├── median/<DATASET>.csv
├── dba/<DATASET>.csv
├── FFORMA/<DATASET>.csv
├── ADE/<DATASET>.csv
├── summary.csv
├── summary_smape.csv
├── summary_pocid.csv
├── tabela_baselines_smape.md
└── tabela_baselines_pocid.md
```

Os datasets são `ANP_MONTHLY`, `NN5_WEEKLY_DATASET`, `M4_WEEKLY_DATASET`,
`ETTH1`, `ETTH2`, `ETTM1` e `ETTM2`.

## Origem dos 19 modelos

- **ETTm1 e ETTm2:** as cinco variantes que estavam desalinhadas
  (`ONLY_CWT_catboost`, `ONLY_DWT_catboost`, `ONLY_DWT_rf`, `ONLY_FT_catboost`
  e `ONLY_FT_rf`) foram regeradas na grade de 30 minutos e vêm de
  `timeseries/mestrado/resultados_ett_fix`. As outras 14 vêm dos resultados
  originais. O `ONLY_CWT_rf` em ETTm é o do conjunto original de 14.
- **ETTh1 e ETTh2:** os seis `ONLY_*` tinham apenas o rótulo de tempo errado.
  Os valores são os originais, e os timestamps foram corrigidos para a grade
  horária da referência.
- **ANP, NN5 e M4:** os 19 modelos originais.

## Baselines

As cinco combinações foram geradas com os 19 modelos e com
`drop_misaligned=True`. Os logs mostram `modelos=19` em todos os datasets, sem
nenhum descarte. Foi usado o mesmo código dos resultados da tese:

- média, mediana e DBA com `combinations` no ambiente `agno`;
- FFORMA no ambiente `fforma-combinations`;
- ADE no ambiente `ade-combinations`.

## Resumo

- `summary.csv`: formato longo, uma linha por método e dataset, mais `MEAN_7` e
  `ALL_680`.
- `summary_smape.csv` e `summary_pocid.csv`: formato largo, métodos nas linhas e
  datasets nas colunas.
- `MEAN_7` é a média dos sete datasets. `ALL_680` é a média ponderada pelas 680
  séries.

A média e o DBA ficam em 200% no ETTh1 e no ETTm1 por causa do CatBoost
Original, que tem SMAPE de 200%. Não é erro de cálculo.
