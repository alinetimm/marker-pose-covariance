# Fase E: figuras, tabelas e texto (16 de dezembro de 2026)

| Entregável | Arquivo |
|---|---|
| Artigo | `paper/deck5.tex`, `paper/refs_deck.bib` |
| Números (macros geradas) | `paper/numbers_deck.tex`, por `scripts/deck/16_numbers.py` |
| Figuras | `figures/deck5/`, por `scripts/deck/17_figures.py` |
| Pacote para o Overleaf | `paper/overleaf_deck5.zip` (fora do git), por `scripts/deck/18_overleaf.py` |

`paper/main.tex` e `revision/original/` não foram alterados.

## Falta

- **PDF, contagem de páginas e latexdiff.** Não há LaTeX nesta máquina. O texto corrido tem cerca de 3200 palavras,
  com 5 figuras e 3 tabelas. Se passar de 6 páginas, os primeiros candidatos a corte (D5) são a Seção VI-E (cantos e
  tempo), a figura `one_marker` e a linha "Deck with filter" da Tabela II.

## Figuras que ligam o resultado ao momento gravado

Pedido da Aline em 16 de dezembro de 2026. `moments` tem uma coluna por gravação de teste: a foto do instante, os erros nos 3 s
antes e depois, e o resultado da gravação inteira. Ela substitui `ablation` no artigo (o arquivo continua na pasta).
`one_marker` ganhou dois quadros da E2, e `visible`, quadros com 2 a 5 marcadores. **Os momentos foram escolhidos a dedo para
ilustrar cada condição**, e a legenda diz isso. A comparação se apoia nos números da gravação inteira.

## Termo k3 na Seção III

A câmera do estudo antigo foi calibrada sem k3, e a do deque precisou dele. Com k3 (`15_k3_baseline.py`):

| | sem k3 (artigo) | com k3 |
|---|---|---|
| Fator de inflação em E1 | 3.97 | 3.65 |
| NEES mediano em E2, modelo de velocidade | 5.8 | 7.1 |
| NEES mediano em Far, modelo de velocidade | 8.2 | 10.4 |

A conclusão não muda. O artigo mantém os números sem k3 e informa o 3.65.

## Referências novas

Oito, com DOI, autores, veículo e páginas conferidos na Crossref: Muñoz-Salinas 2018, Romero-Ramirez 2018, Mallon 2007,
Hinderer 2025, Lv 2024, Ch'ng 2020, Li e Waslander 2019, Kim 2024. **Os artigos não foram lidos por inteiro:** o que o texto
diz deles vem de resumos. Kim 2024 é o trabalho mais próximo (descarta marcadores que discordam) e precisa ser lido.

## Decisões para a Aline

- **D3, título:**
  1. How Much Can a Fiducial Deck Be Trusted? A Bench Study With One and Five Markers (em uso)
  2. From One Marker to Five: Pose Error and Consistency of a Fiducial Deck on the Bench
  3. A Fiducial Deck That Checks Its Own Pose: A Bench Study Toward HUAUV Deck Landing
- **D5, cortes:** só depois da contagem de páginas.
- **D6:** nome do repositório ou release com DOI.
- `% TODO(Aline)` no `.tex`: título, limites de 15° e 20 mm, repositório, agradecimentos.
- As fotos de oclusão mostram o seu braço e a sua mão. Os rostos foram cortados.
