# Plano de simplificação da proposta

Objetivo: reduzir o tamanho e a carga de notação do capítulo de método com o menor número possível de substituições. Este arquivo é só um plano; `overleaf/proposta.tex` não foi alterado.

## Como usar

1. Faça as substituições do **Núcleo mínimo** primeiro.
2. Depois, se ainda achar o texto pesado, faça as **Opcionais**.
3. Em cada bloco, copie o conteúdo de `ANTES` e substitua pelo conteúdo de `DEPOIS`.
4. Não faça substituição global de símbolos. Várias letras têm mais de um significado no capítulo.

## Resumo

### Núcleo mínimo

| # | Onde | O que reduz |
|---|---|---|
| 1 | Parágrafo de notação da Seção 3 | Remove `G_i`, `margem` e a lista longa de símbolos definidos antes do uso |
| 2 | Algoritmo 1 | Remove a linha de `G_i` e troca `margem` por `0,10` |
| 3 | Subseção 4.4 | Remove `F_i`/`G_i` da prosa e divide as frases |
| 4 | Introdução da Seção 5 | Remove a repetição da lista de contexto e a ambiguidade das “quatro representações” |
| 5 | Seção 6.1 | Divide os três parágrafos longos de ações em frases curtas |
| 6 | Seção 7.1 | Divide o parágrafo de admissibilidade e informa o limite de dez candidatos |

### Opcionais

| # | Onde | O que reduz |
|---|---|---|
| 7 | Seção 3, primeira frase | Corrige a frase sem objeto direto |
| 8 | Legenda da Figura 1 | Troca “combina” por “mantém ou substitui” |
| 9 | Seção 5.3 | Encurta a lista de riscos |
| 10 | Seção 6.1, meta-modelo | Corrige a promessa do meta-modelo de série |
| 11 | Seção 6.2 | Suaviza a exigência de “exatamente três linhas” |
| 12 | Seção 7.1, fórmulas | Explicita a média sobre passos finitos e a restrição de `s_i*` |

---

# Núcleo mínimo

## 1. Parágrafo de notação da Seção 3

**Onde:** logo antes do Algoritmo 1.

**Antes:**

```latex
O Algoritmo~\ref{alg:carte} apresenta a visão geral do método proposto. O mecanismo de pontuação é detalhado no Algoritmo~\ref{alg:pontuar}, e o diagnóstico interpretativo, no Algoritmo~\ref{alg:diagnostico}. A notação empregada é a da formulação da Seção~\ref{sec:formulacao}, complementada por: $\mathbf{z}_i$, o perfil da série $\mathcal{S}_i$; $\mathcal{E}_i$, a avaliação do pool de preditores nas janelas de validação; $\mathcal{C}_i$, o diagnóstico interpretativo; $\mathcal{F}_i$, a representação da forma das previsões entregue ao agente, com o último trecho real de validação e as previsões de teste normalizadas por vetor; $\mathcal{G}_i$, a representação da forma usada na decisão final, com escala comum, referência sazonal e características dos candidatos; $\mathcal{H}_i$, o histórico de tentativas da série $i$, formado por pares $(s, \text{score}_i(s))$; $\mathcal{M}_{i,s}^{(w)}$ e $\mathbf{p}_{i,s}^{(w)}$, o subconjunto de preditores e os pesos usados por $s$ na janela $w$; $\ell_i$, o líder de validação; $\mathcal{K}_i$, a shortlist de famílias de estratégias; $d_i(s)$, a distância entre a previsão de teste de $s$ e a referência sazonal ingênua; $s_i^{\star}$, o candidato da shortlist com menor distância sazonal; $c_i$, a estratégia final escolhida; $\text{margem}$, a margem fixa para troca do líder; $\mathcal{A}$, o conjunto de ações disponíveis; e $\hat{\mathbf{Y}}_i^{(\mathrm{teste})}$, a coleção das previsões de teste dos $M$ preditores. Em cada iteração, o agente responde exclusivamente com um \textit{Thought}, uma \textit{Action} e uma \textit{Action Input}. O ciclo usa um orçamento fixo de avaliações e de turnos e termina quando esse orçamento se esgota.
```

**Depois:**

```latex
O Algoritmo~\ref{alg:carte} apresenta a visão geral do método proposto. O mecanismo de pontuação é detalhado no Algoritmo~\ref{alg:pontuar}, e o diagnóstico interpretativo, no Algoritmo~\ref{alg:diagnostico}. Além da notação da Seção~\ref{sec:formulacao}, o capítulo usa $\mathbf{z}_i$ para o perfil, $\mathcal{E}_i$ para a avaliação do pool, $\mathcal{C}_i$ para o diagnóstico, $\mathcal{F}_i$ para a forma das previsões entregue ao agente, $\mathcal{H}_i$ para o histórico de tentativas e $\ell_i$ para o líder de validação. Os símbolos $\mathcal{M}_{i,s}^{(w)}$ e $\mathbf{p}_{i,s}^{(w)}$ são definidos na Seção~\ref{sec:pontuacao}; $\mathcal{K}_i$, $d_i(s)$, $s_i^{\star}$ e $c_i$ são definidos na Seção~\ref{subsec:decisao-final}. As ações disponíveis e a coleção de previsões de teste são denotadas por $\mathcal{A}$ e $\hat{\mathbf{Y}}_i^{(\mathrm{teste})}$. Em cada iteração, o agente responde com um \textit{Thought}, uma \textit{Action} e uma \textit{Action Input}; o ciclo termina quando o orçamento de avaliações e turnos se esgota.
```

**Ganho:** o leitor deixa de receber 16 definições de uma vez. `G_i`, `margem` e as descrições longas saem do parágrafo; os símbolos restantes são remetidos às seções em que aparecem.

> Observação: este bloco pressupõe que os blocos 2 e 3 também sejam aplicados, porque `G_i` e `margem` deixam de ser definidos.

---

## 2. Algoritmo 1: remover `G_i` e `margem`

**Onde:** Algoritmo 1, depois do teste de histórico vazio.

**Antes:**

```latex
  $\mathcal{G}_i \gets \Act{FormaPrevisaoDecisao}(i)$
  $\mathcal{K}_i \gets \Act{ShortlistFamilias}(\mathcal{H}_i)$
```

**Depois:**

```latex
  $\mathcal{K}_i \gets \Act{ShortlistFamilias}(\mathcal{H}_i)$
```

**Onde:** Algoritmo 1, condição de troca do líder.

**Antes:**

```latex
      \If{$d_i(\ell_i)$ \textbf{e} $d_i(s_i^{\star})$ definidos \textbf{e}
          $d_i(\ell_i) - d_i(s_i^{\star}) > \text{margem}$}{
```

**Depois:**

```latex
      \If{$d_i(\ell_i)$ \textbf{e} $d_i(s_i^{\star})$ definidos \textbf{e}
          $d_i(\ell_i) - d_i(s_i^{\star}) > 0{,}10$}{
```

**Ganho:** elimina dois símbolos que não precisam existir no algoritmo. A margem já aparece como `0,10` na fórmula da Seção 7.1.

---

## 3. Subseção 4.4: remover `F_i` e `G_i` da prosa

**Onde:** primeiro parágrafo da Subseção 4.4.

**Antes:**

```latex
A forma das previsões é usada em dois momentos, com recortes distintos. Durante o ciclo, o agente recebe uma representação $\mathcal{F}_i$ construída para comparar trajetórias sem revelar o alvo. Após o ciclo, a decisão final usa uma representação $\mathcal{G}_i$, com escala comum e referência sazonal, para calcular as distâncias e as características de plausibilidade dos candidatos. Ambas derivam das previsões de teste e da última janela de validação; nenhuma acessa $\mathbf{y}_i^{(\mathrm{teste})}$.
```

**Depois:**

```latex
A forma das previsões é usada em dois momentos. Durante o ciclo, o agente recebe uma representação construída para comparar trajetórias sem revelar o alvo. Após o ciclo, a decisão final usa outra representação, com escala comum e referência sazonal, para calcular as distâncias e a plausibilidade dos candidatos. Ambas derivam das previsões de teste e da última janela de validação; nenhuma acessa $\mathbf{y}_i^{(\mathrm{teste})}$.
```

**Onde:** início do segundo parágrafo da Subseção 4.4.

**Antes:**

```latex
No ciclo, $\mathcal{F}_i$ normaliza o vetor de valores reais da última janela de validação por escore $z$ e resume cada previsão de teste por inclinação, volatilidade e posição do último passo, além do SMAPE das janelas de validação e do grupo de correlação formado a partir das previsões de teste.
```

**Depois:**

```latex
No ciclo, essa representação normaliza o vetor de valores reais da última janela de validação por escore $z$ e resume cada previsão de teste por inclinação, volatilidade e posição do último passo, além do SMAPE das janelas de validação e do grupo de correlação formado a partir das previsões de teste.
```

**Onde:** início do terceiro parágrafo da Subseção 4.4.

**Antes:**

```latex
Na decisão final, $\mathcal{G}_i$ usa uma escala comum, o desvio-padrão do trecho recente do histórico, com fallback para o desvio-padrão de todo o histórico e, se ainda inválido, para o maior valor absoluto entre a última observação e a unidade.
```

**Depois:**

```latex
Na decisão final, a segunda representação usa uma escala comum, o desvio-padrão do trecho recente do histórico, com fallback para o desvio-padrão de todo o histórico e, se ainda inválido, para o maior valor absoluto entre a última observação e a unidade.
```

**Onde:** ainda no terceiro parágrafo da Subseção 4.4.

**Antes:**

```latex
A partir de $\mathcal{G}_i$, calculam-se para cada previsão candidata o nível no primeiro passo do horizonte, a inclinação média, a amplitude, a volatilidade, a distância ao último valor observado, a distância à referência sazonal ingênua, a distância à mediana do pool e a fração de pontos fora da banda de previsões do pool.
```

**Depois:**

```latex
A partir dela, calculam-se para cada previsão candidata o nível no primeiro passo do horizonte, a inclinação média, a amplitude, a volatilidade, a distância ao último valor observado, a distância à referência sazonal ingênua, a distância à mediana do pool e a fração de pontos fora da banda de previsões do pool.
```

**Onde:** ainda no terceiro parágrafo da Subseção 4.4.

**Antes:**

```latex
Para o conjunto de preditores, $\mathcal{G}_i$ inclui a mediana das previsões de teste em cada passo do horizonte, uma banda entre os quantis inferior e superior e uma medida de dispersão entre os modelos, além do último trecho do histórico na mesma escala.
```

**Depois:**

```latex
Para o conjunto de preditores, essa representação inclui a mediana das previsões de teste em cada passo do horizonte, uma banda entre os quantis inferior e superior e uma medida de dispersão entre os modelos, além do último trecho do histórico na mesma escala.
```

**Onde:** último parágrafo da Subseção 4.4.

**Antes:**

```latex
As características de $\mathcal{G}_i$ permitem comparar a plausibilidade das trajetórias sem consultar o valor real de teste.
```

**Depois:**

```latex
As características dessa representação permitem comparar a plausibilidade das trajetórias sem consultar o valor real de teste.
```

**Onde:** último parágrafo da Subseção 4.4.

**Antes:**

```latex
A representação $\mathcal{F}_i$ é usada durante o ciclo como evidência de forma para o agente escolher pools e ponderações; $\mathcal{G}_i$ é usada após o ciclo pela condição determinística que decide entre o líder de validação e um candidato da shortlist, descrita na Seção~\ref{subsec:decisao-final}.
```

**Depois:**

```latex
A representação do ciclo é usada como evidência de forma para o agente escolher pools e ponderações; a representação da decisão final é usada após o ciclo pela condição determinística que decide entre o líder de validação e um candidato da shortlist, descrita na Seção~\ref{subsec:decisao-final}.
```

**Onde:** fim do segundo parágrafo da Subseção 4.4.

**Antes:**

```latex
A normalização por vetor preserva a forma e remove a escala; a comparação de nível é feita dentro de cada trajetória.
```

**Depois:**

```latex
A normalização por vetor preserva a forma e remove a escala.
```

**Ganho:** a prosa deixa de carregar dois símbolos que só servem para nomear as duas visões e remove uma frase que se contradizia (se a escala é removida, não há comparação de nível entre modelos). `F_i` permanece apenas no Algoritmo 1, onde é útil.

---

## 4. Introdução da Seção 5

**Onde:** primeiro parágrafo da Seção “Contexto por série”.

**Antes:**

```latex
Antes de o agente propor qualquer estratégia de combinação para a série $i$, o CARTE constrói um contexto específico dessa série, sem participação de modelo de linguagem. Esse contexto reúne o perfil $\mathbf{z}_i$ do histórico $\mathcal{S}_i$; a avaliação $\mathcal{E}_i$ do desempenho dos preditores nas janelas de validação; o diagnóstico interpretativo $\mathcal{C}_i$; e a representação $\mathcal{F}_i$ da forma das previsões entregue ao agente. O perfil, a avaliação e o diagnóstico são calculados antes do ciclo; a representação $\mathcal{F}_i$ é derivada das mesmas previsões e entregue ao agente a cada turno. Após o ciclo, uma segunda visão da forma das previsões, $\mathcal{G}_i$, é construída para a decisão final, com escala comum, referência sazonal e características dos candidatos. No contexto do turno, as quatro representações correspondem aos blocos \texttt{series\_profile}, \texttt{model\_pool}, \texttt{diagnosis} e \texttt{forecast\_shape}, registrados na Tabela~\ref{tab:blocos_contexto}. Nenhuma delas utiliza os valores reais da janela de teste.
```

**Depois:**

```latex
Antes do ciclo, o CARTE constrói o perfil $\mathbf{z}_i$ do histórico, a avaliação $\mathcal{E}_i$ do pool, o diagnóstico $\mathcal{C}_i$ e a representação da forma das previsões. O perfil, a avaliação e o diagnóstico são calculados uma vez; a forma das previsões é derivada das mesmas previsões e entregue ao agente a cada turno. Após o ciclo, uma segunda representação da forma é usada na decisão final, com escala comum e referência sazonal. No prompt, as quatro representações aparecem nos blocos \texttt{series\_profile}, \texttt{model\_pool}, \texttt{diagnosis} e \texttt{forecast\_shape}, registrados na Tabela~\ref{tab:blocos_contexto}. Nenhuma delas utiliza os valores reais da janela de teste.
```

**Ganho:** remove a repetição da lista de componentes e a ambiguidade de “as quatro representações” (que eram quatro, mas `G_i` era uma quinta).

---

## 5. Seção 6.1: dividir os três parágrafos de ações

### 5.1. Ações de seleção

**Antes:**

```latex
As ações de preparação dividem-se em dois grupos. As ações de seleção de pool produzem um subconjunto de $\mathcal{M}$, referenciado por um identificador que pode ser usado como argumento de ações posteriores. As ações de seleção oferecidas são a seleção dos $k$ preditores de menor erro segundo uma métrica e um conjunto de janelas indicados pelo agente; a seleção dos $k$ preditores mais estáveis, que combina a posição média no \textit{ranking} com sua variação entre janelas; e a seleção gulosa, que adiciona iterativamente o preditor que mais reduz o erro da média corrente. O valor de $k$ e a métrica são escolhas do agente; a seleção por erro também aceita um conjunto de janelas.
```

**Depois:**

```latex
As ações de preparação dividem-se em dois grupos. As ações de seleção de pool produzem um subconjunto de $\mathcal{M}$. Há três ações: selecionar os $k$ preditores de menor erro; selecionar os $k$ mais estáveis; e selecionar de forma gulosa, acrescentando o preditor que mais reduz o erro da média corrente. O agente escolhe $k$, a métrica e, na primeira ação, as janelas.
```

### 5.2. Ações de pesos

**Antes:**

```latex
As ações de cálculo de pesos produzem um vetor de pesos sobre um pool, também referenciado por um identificador. As ações de pesos oferecidas são o peso pelo erro inverso, o peso pela tendência do erro ao longo das janelas, o peso pelo melhor preditor em cada passo do horizonte, o peso pela média dos melhores preditores em cada passo, o peso pela contagem de seleções da busca gulosa e o peso pelo meta-modelo. A ação de peso por top-k em cada passo do horizonte atribui peso igual aos $k$ preditores de menor erro naquele passo e zero aos demais, produzindo uma matriz de pesos de ordem $|\mathcal{M}_{i,s}^{(w)}| \times h$. O agente escolhe $k$ e a métrica. Essa ação permite que preditores diferentes sejam usados em passos diferentes do horizonte, quando o melhor preditor muda ao longo dele.
```

**Depois:**

```latex
As ações de pesos produzem pesos sobre um pool. As opções são erro inverso, tendência do erro, melhor preditor por passo, média dos $k$ melhores por passo, busca gulosa e meta-modelo. A ação por passo atribui peso igual aos $k$ melhores em cada passo e zero aos demais, produzindo pesos por modelo e por passo. O agente escolhe $k$ e a métrica.
```

### 5.3. Ação de avaliação

**Antes:**

```latex
A ação de avaliação é a única por meio da qual uma estratégia passa a integrar o histórico $\mathcal{H}_i$. Ela monta a estratégia especificada, executa o procedimento de \textit{backtest} descrito na Seção~\ref{sec:pontuacao} e devolve ao agente a posição da tentativa no histórico, a pontuação obtida e o RMSE por janela. Os métodos de combinação disponibilizados por essa ação são a média, a mediana, a média aparada, a combinação ponderada e o DBA; toda combinação usa pelo menos dois preditores. O subconjunto e, quando aplicável, os pesos, são informados como argumentos, por identificador de pool ou por lista de modelos; os pesos podem ser um identificador ou o nome de um método. Se a estratégia já tiver sido avaliada, a ação devolve a tentativa existente e sinaliza que não houve nova tentativa, evitando duplicatas no histórico.
```

**Depois:**

```latex
A ação de avaliação é a única que insere uma estratégia no histórico. Ela monta a estratégia, executa o \textit{backtest} e devolve a posição, a pontuação e o RMSE por janela. Os métodos disponíveis são média, mediana, média aparada, combinação ponderada e DBA, sempre com pelo menos dois preditores. O pool pode ser indicado por identificador ou lista de modelos; os pesos, por identificador ou nome de método. Estratégias repetidas não geram nova tentativa.
```

**Ganho:** os três parágrafos ficam com frases curtas, sem a cadeia de “referenciado por um identificador que pode ser usado como argumento de ações posteriores” e sem a colisão “vetor” versus “matriz”.

---

## 6. Seção 7.1: dividir o parágrafo de admissibilidade

**Antes:**

```latex
Para cada família, seleciona-se a estratégia de menor pontuação cuja previsão de teste satisfaça os critérios de admissibilidade: apresentar valores finitos, respeitar o limite de magnitude estabelecido a partir do histórico recente e não duplicar uma trajetória já incluída na lista. O limite de magnitude é cem vezes o maior valor entre o último valor observado, o desvio-padrão recente e a unidade. A duplicata é identificada por trajetórias quase idênticas ou por correlação acima de $0{,}9999$ com a mesma forma padronizada. A lista é limitada a um número predefinido de candidatos. Quando o líder não integra a lista e há candidatos admissíveis, adota-se como líder efetivo o primeiro candidato admissível da lista, registrando-se a substituição. Se a lista for vazia, mantém-se o líder e registra-se o caso.
```

**Depois:**

```latex
Para cada família, seleciona-se a estratégia de menor pontuação com previsão admissível. São três critérios: pelo menos um valor finito, magnitude até cem vezes o maior valor absoluto entre o último valor observado, o desvio-padrão recente e a unidade, e não duplicar uma trajetória já aceita. A lista é limitada a dez candidatos. Se o líder não estiver na lista, usa-se o primeiro candidato admissível; se a lista estiver vazia, mantém-se o líder.
```

**Ganho:** o parágrafo cai quase pela metade, informa o limite real de dez candidatos e troca “valores finitos” por “pelo menos um valor finito”, que é o que o código faz.

---

# Opcionais

## 7. Seção 3: corrigir a frase sem objeto direto

**Antes:**

```latex
O agente não escolhe entre estratégias previamente definidas. Em vez disso, constrói por meio de ações que definem \textit{pools} de modelos candidatos, procedimentos de cálculo dos pesos e regras de combinação.
```

**Depois:**

```latex
O agente não se limita a escolher entre estratégias prontas: ele constrói a estratégia por meio de ações que definem \textit{pools} de preditores, procedimentos de ponderação e regras de combinação.
```

## 8. Legenda da Figura 1

**Antes:**

```latex
a decisão final combina o líder de validação com uma condição sazonal determinística.
```

**Depois:**

```latex
a decisão final mantém ou substitui o líder de validação por um candidato mais próximo da referência sazonal.
```

## 9. Seção 5.3: encurtar a lista de riscos

**Antes:**

```latex
Por fim, o diagnóstico reúne até três riscos, construídos a partir de condições independentes: instabilidade do \textit{ranking} entre janelas; existência de algum grupo de preditores com erro correlacionado; previsibilidade baixa, sob o risco de que pesos ajustados a uma série próxima do ruído resultem em sobreajuste; e a limitação de haver apenas três janelas de validação para fundamentar qualquer estimativa. Como a lista é truncada nos três primeiros, o risco das três janelas entra quando os demais não o deslocam. As categorias e os riscos são sintetizados em uma narrativa textual curta, entregue ao agente como leitura qualitativa e não como regra.
```

**Depois:**

```latex
Por fim, o diagnóstico reúne até três riscos: instabilidade do \textit{ranking}, redundância entre preditores e sobreajuste por previsibilidade baixa. A limitação das três janelas de validação é incluída quando há espaço, pois a lista é truncada nos três primeiros. As categorias e os riscos são resumidos em uma narrativa curta, entregue ao agente como leitura qualitativa.
```

## 10. Seção 6.1: corrigir a promessa do meta-modelo de série

**Antes:**

```latex
A ação de peso pelo meta-modelo cria um identificador de pesos sobre o pool indicado. No escopo de série, ajusta o modelo às janelas da própria série, com fallback para softmax quando a amostra é insuficiente; no escopo de conjunto, usa um modelo treinado nas demais séries e só fica disponível quando o conjunto tem séries suficientes.
```

**Depois:**

```latex
A ação de peso pelo meta-modelo cria um identificador de pesos. No escopo de conjunto, usa um modelo treinado nas demais séries e só fica disponível quando há séries suficientes. No escopo de série, usa um meta-modelo simples; com apenas três janelas, recorre ao softmax do erro.
```

**Na tabela `tab:metodos_pesos`.**

**Antes:**

```latex
Meta-modelo ajustado à série & \texttt{feature\_based} \\
```

**Depois:**

```latex
Meta-modelo de série (softmax com três janelas) & \texttt{feature\_based} \\
```

**Onde:** frase imediatamente após a Tabela `tab:metodos_pesos`.

**Antes:**

```latex
O método \texttt{pooled\_meta\_model} só está disponível quando o conjunto tem séries suficientes para treinar o meta-modelo entre séries. O nome \texttt{feature\_based} corresponde ao escopo de série do mesmo meta-modelo, e \texttt{meta\_model} é um atalho para \texttt{pooled\_meta\_model}.
```

**Depois:**

```latex
O método \texttt{pooled\_meta\_model} só está disponível quando o conjunto tem séries suficientes para treinar o meta-modelo entre séries. O nome \texttt{feature\_based} corresponde ao escopo de série, que com três janelas recorre ao softmax do erro; \texttt{meta\_model} é um atalho para \texttt{pooled\_meta\_model}.
```

**Ganho:** o texto deixa de prometer um ajuste que, com três janelas, nunca acontece. A tabela e a frase seguinte passam a dizer o que o método realmente faz.

## 11. Seção 6.2: suavizar “exatamente três linhas”

**Antes:**

```latex
A cada iteração, ele recebe um conjunto de informações textuais sobre o estado atual da decisão e deve produzir, em resposta, exatamente três linhas: um \textit{Thought}, em que verbaliza seu raciocínio sobre o que fazer a seguir; uma \textit{Action}, que identifica qual ação deseja invocar; e uma \textit{Action Input}, que especifica os argumentos dessa ação. Nenhum conteúdo além dessas três linhas é aceito como parte da decisão do agente.
```

**Depois:**

```latex
A cada iteração, ele recebe um conjunto de informações textuais sobre o estado atual da decisão e deve produzir um \textit{Thought}, em que verbaliza seu raciocínio sobre o que fazer a seguir; uma \textit{Action}, que identifica qual ação deseja invocar; e uma \textit{Action Input}, que especifica os argumentos dessa ação. O formato esperado é de três linhas.
```

## 12. Seção 7.1: explicitar a média finita e a restrição de `s_i*`

**Onde:** depois da fórmula de `d_i(s)`.

**Antes:**

```latex
em que $\sigma_i$ é o desvio-padrão do trecho recente do histórico, com comprimento $\max(2,\min(n_i,\max(2p_i,2h,2)))$. Se esse desvio-padrão for nulo ou inválido, utiliza-se o desvio-padrão de todo o histórico. Persistindo a condição, adota-se
$\sigma_i=\max(|x_{i,n_i}|,1)$. Na implementação, a média é calculada sobre os passos com previsão finita.
```

**Depois:**

```latex
em que $\sigma_i$ é o desvio-padrão do trecho recente do histórico, com comprimento $\max(2,\min(n_i,\max(2p_i,2h,2)))$. Se esse desvio-padrão for nulo ou inválido, utiliza-se o desvio-padrão de todo o histórico. Persistindo a condição, adota-se
$\sigma_i=\max(|x_{i,n_i}|,1)$. A fórmula supõe todos os passos finitos; na implementação, a média ignora passos não finitos.
```

**Onde:** depois da fórmula de `s_i*`.

**Antes:**

```latex
A estratégia final $c_i$ é definida por
```

**Depois:**

```latex
O mínimo é tomado apenas entre os candidatos $s$ para os quais $d_i(s)$ está definida. A estratégia final $c_i$ é definida por
```

---

# O que não mexer

Para manter o corte pequeno, não altere:

- as equações de SMAPE, POCID, `score`, `d_i`, `q_i` e `sigma_i`;
- os Algoritmos 2 e 3;
- as tabelas de resultados;
- a estrutura das Seções 2 e 7;
- a Tabela `tab:acoes_carte` e a Tabela `tab:blocos_contexto`;
- os nomes `CARTE`, `FFORMA`, `ADE`, `DBA`, `SMAPE` e `POCID`.

# Ordem recomendada

1. Blocos 1, 2 e 3 juntos (notação, algoritmo e prosa de `F_i`/`G_i`).
2. Bloco 4 (introdução da Seção 5).
3. Blocos 5 e 6 (parágrafos longos das Seções 6 e 7).
4. Se ainda estiver grande, blocos 7–12.

# Verificação depois de aplicar

Busque no `proposta.tex` por:

```text
\mathcal{G}_i
\text{margem}
exatamente três linhas
Nenhum conteúdo além dessas três linhas
valores finitos
Meta-modelo ajustado à série
```

Se `\mathcal{G}_i` ou `\text{margem}` ainda aparecerem, alguma substituição do núcleo ficou incompleta.
