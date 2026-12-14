# Comparação sem ETTm1 e ETTm2

Esta pasta remove os dois conjuntos ETTm da comparação. Restam ANP, NN5, M4,
ETTh1 e ETTh2, com 666 séries.

Como o problema dos 14 modelos só existe em ETTm1 e ETTm2, os cinco conjuntos
restantes usam os 19 modelos corretos. Portanto, a comparação com os resultados
já existentes é justa e não exige rerodar o CARTE.

- `table_smape.csv`: SMAPE médio por dataset, média dos 5 e agregado das 666
  séries.
- `table_pocid.csv`: POCID médio nas mesmas agregações.
- `tabela_smape.md` e `tabela_pocid.md`: as tabelas formatadas.

A média dos 5 dá o mesmo peso a cada conjunto. O agregado das 666 séries dá o
mesmo peso a cada série e é dominado por M4 e ANP.

A média e o DBA ficam em 200% no ETTh1 por causa do CatBoost Original, que tem
SMAPE de 200% e puxa a média. Não é erro de cálculo.
