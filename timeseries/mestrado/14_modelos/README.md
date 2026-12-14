# Validação com o pool de 14 modelos

Esta pasta compara o CARTE e os baselines de combinação usando **14 modelos** nos
dois conjuntos ETTm. Nos demais conjuntos, o pool continua com **19 modelos**,
porque lá não há modelos com janela de teste desalinhada.

## Estrutura

- `mean/`, `median/`, `dba/`, `FFORMA/`, `ADE/`: resultados de ETTm1 e ETTm2
  gerados com `drop_misaligned=True`. Apenas os 14 modelos alinhados entram na
  combinação.
- `CARTE/`: resultados do CARTE para os sete datasets. Em ETTm1 e ETTm2 é a
  média das dez execuções com 14 modelos. Nos demais, é a média com 19.
- `table_smape.csv`: SMAPE médio por dataset, média dos 7 e agregado das 680
  séries.
- `table_pocid.csv`: POCID médio nas mesmas agregações.
- `tabela.md`: as duas tabelas formatadas.

## Como os resultados foram gerados

Os cinco baselines de ETTm1 e ETTm2 foram regerados com o código atual e com o
descarte automático dos modelos desalinhados:

```bash
conda run -n agno python -m combinations.mean   --dataset ETTM1 --exp-name 14_modelos/mean
conda run -n agno python -m combinations.median --dataset ETTM1 --exp-name 14_modelos/median
conda run -n agno python -m combinations.dba    --dataset ETTM1 --exp-name 14_modelos/dba
conda run -n fforma-combinations python -m combinations.fforma --dataset ETTM1 --exp-name 14_modelos/FFORMA
conda run -n ade-combinations     python -m combinations.ade   --dataset ETTM1 --exp-name 14_modelos/ADE
```

O mesmo foi feito para ETTM2. Os resultados antigos em
`timeseries/mestrado/resultados/{mean,median,dba,FFORMA,ADE}` não foram
sobrescritos.

## Leitura

- Em ETTm1 e ETTm2, todos os métodos usam os mesmos 14 modelos.
- Em ANP, NN5, M4, ETTh1 e ETTh2, todos usam os mesmos 19 modelos.
- A média e o DBA ficam em 200% no ETTh1 e no ETTm1 por causa do CatBoost
  Original, que tem SMAPE de 200% e puxa a média. Não é erro de cálculo.
