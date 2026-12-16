# Fase C: gravações do deque

Conferência de cada gravação. A tabela de qualidade completa sai quando D0 a D8 estiverem prontas.

## D0, quase parada (16 de dezembro de 2026)

Três tomadas: `D0_take01`, `02` e `03`, com 14 564 quadros, 15 ms de exposição e nenhum quadro atrasado.

- As 12 faixas de distância e inclinação têm 5 s ou mais de quadros com até 2 px/quadro.
- Referência válida em 66%, 94% e 91% dos quadros. Na tomada 01, 18% dos quadros não mostram nenhum marcador.
- Deque contra a referência, por tomada e faixa: na pior, mediana de 1.35° (longe, 20°) e 2.52 mm (longe, de frente);
  percentil 95 de até 3.02° e 7.41 mm. Ruído provisório, sem ajuste da Fase D.
- Perto, em boa parte da tomada 02, o alvo saiu da imagem: 3.9 a 4.3 marcadores em média.
- **Confusão a declarar:** todas as faixas de 40° e 60° vêm da tomada 03, a mais clara (cinza mediano de 204,
  contra 114 e 144). O resíduo dos marcadores é maior nela (0.45 a 0.68 px, contra 0.29 a 0.48 px), e com estes
  dados não dá para separar a luz da inclinação. No alvo, 1% ou menos dos pixels passa de 250.

## D1, balanço lento (16 de dezembro de 2026)

Três tomadas: `D1_take01`, `02` e `03`, com 5730 quadros (191 s), 15 ms de exposição e nenhum quadro atrasado.

- Referência válida em 98.9%, 95.6% e 94.2% dos quadros. Cada marcador foi visto em 95% a 99.9%.
- Distância de 0.81 a 1.33 m (percentis 5 a 95). No início das tomadas 02 e 03 a Aline ainda posiciona o alvo.
- O balanço principal é em torno da vertical. Em janelas de 15 s, a amplitude vai de 9° a 23°, acima da meta de
  10°, e o período fica em geral entre 4 e 6 s. O movimento para cima e para baixo é menor, de 1° a 14°.
- Deque contra a referência, mediana por tomada: 0.22° a 0.30° e 0.26 a 0.77 mm. Percentil 95: até 0.66° e 3.25 mm.
- O erro cresce com a velocidade: acima de 10 px/quadro, mediana de 0.55° a 0.75° e 1.9 a 4.2 mm (109 quadros).

Serve para o ajuste da Fase D. O artigo deve informar a amplitude medida, e não a meta.

## D1_take04

Quarta tomada da D1 (1882 quadros), gravada antes da D2 e conferida depois das outras três. Referência em
todos os quadros até 5 px/quadro. Entra no ajuste com as demais.

## D2 a D5 (16 de dezembro de 2026)

Nenhum quadro atrasado. Exposição de 15 ms, e de 4 ms na D3.

| Tomada | Quadros | Referência | Uso |
|---|---|---|---|
| D2_take01 | 1894 | 95.4% | usar; ±17° a 28°, período de 1.7 a 2.2 s |
| D3_take01 | 874 | 33.9% | **descartar**: escura, alvo cortado em 44% dos quadros com referência |
| D3_take02 | 1866 | 84.5% | usar; ±14° a 18°, período de 1.4 a 2.4 s |
| D4_take01 | 2136 | 94.1% | usar |
| D4_take02 | 8790 | 85.1% | usar, sem o trecho de 268 a 276 s |
| D5_take01 | 884 | 35.9% | ensaio: 2 oclusões totais válidas |
| D5_take02 | 2668 | 39.9% | usar; 22 oclusões totais de 0.5 a 3 s |

Taxa da referência por velocidade dos marcadores (px/quadro):

| Tomada | até 1 | 1 a 3 | 3 a 5 | 5 a 10 | 10 a 20 | acima de 20 |
|---|---|---|---|---|---|---|
| D2_take01 | 100% | 100% | 99.8% | 99.5% | 71.1% (83 quadros) | 15.4% (39) |
| D3_take02 | 99.4% | 97.1% | 95.2% | 83.7% | 66.5% (248) | 4.2% (48) |

- Acima de 10 px/quadro faltam referências, então o erro nessa faixa sai só dos quadros mais fáceis.
  O artigo deve informar a taxa ao lado do erro.
- **D4_take02, 270.2 a 274.2 s:** o papel usado para cobrir era outra cópia impressa do alvo, com os mesmos
  códigos. Em 75 quadros há dois marcadores com o mesmo número. O deque ou a referência pode seguir a cópia
  errada. Nesse trecho estão os 7 quadros com diferença acima de 27 mm, e em todos o deque não deu a pose
  como verificada. O trecho sai da avaliação.
- D4, oclusões contadas pelo guia nas duas tomadas: 1 marcador, 54; 2, 14; 3, 11; 4, nenhuma. Com só um
  marcador visível, a referência também está coberta (2 quadros válidos em 236). Esse caso pode ser feito por
  software, apagando detecções da D2, com a referência inteira.
- Dois quadros da D4_take02 (394 e 395), com o alvo cortado na borda e 12 cantos de referência, diferem
  6.0° e 7.8° com a pose verificada. A investigar na Fase D.

## Escopo final das gravações

A Aline cortou D7, D8 e D9. Há 33 398 quadros com referência em D0 a D5 (sem `D3_take01`), até 2.2 m. Com
menos de 10° de inclinação são 4249, dos quais 312 além de 1.3 m. Falta só a D6.

O guia da D6 contava brilho só acima de 250 de 255, mas com a luz da sala o branco do papel fica perto de 125.
Agora ele conta também a célula preta que clareou. Em 5 tomadas sem brilho, deu falso aviso em 3 de 1082 quadros.

## D6, brilho

`D6_take01`: 4439 quadros (148 s), nenhum atrasado, referência em 94.7%. O brilho cobriu 1 marcador em 746 quadros e
2 em 2298 (medida do guia). Marcadores sem brilho têm erro mediano do pior canto de 0.58 px contra a referência; com 10% a 30% das
células pretas clareadas, 1.10 px. Acima de 30%, o marcador quase nunca é detectado. Dos 208 marcadores com erro
acima de 2 px, os limites provisórios rejeitaram 92; dos 17 249 com erro até 1 px, 21. Os limites ainda serão
ajustados em D0 e D1. O brilho também atinge a referência.

## Tabela de qualidade (fim da Fase C)

Gerada por `scripts/deck/10_process.py` em `results/deck5/quality.csv`. As tabelas por quadro ficam em
`data/proc/deck5/`, fora do git. 13 tomadas usadas, 43 728 quadros, 37 171 com referência.

| Tomada | Usada | Quadros | Exp. (ms) | Referência | Marcadores 0 a 4 (%) | Acima de 10 px/quadro |
|---|---|---|---|---|---|---|
| D0_take01 | sim | 6478 | 15 | 65.9% | 79 / 79 / 80 / 81 / 80 | 620 |
| D0_take02 | sim | 6233 | 15 | 93.6% | 93 / 97 / 60 / 75 / 99 | 335 |
| D0_take03 | sim | 1853 | 15 | 91.4% | 99 / 99 / 98 / 99 / 99 | 40 |
| D1_take01 | sim | 1903 | 15 | 99.0% | 100 / 99 / 99 / 100 / 99 | 42 |
| D1_take02 | sim | 1931 | 15 | 95.7% | 97 / 98 / 99 / 97 / 97 | 69 |
| D1_take03 | sim | 1896 | 15 | 94.2% | 96 / 96 / 96 / 95 / 96 | 57 |
| D1_take04 | sim | 1882 | 15 | 97.3% | 99 / 99 / 98 / 99 / 99 | 58 |
| D2_take01 | sim | 1894 | 15 | 95.3% | 98 / 98 / 97 / 97 / 98 | 121 |
| D3_take01 | não | 874 | 4 | 33.9% | 77 / 74 / 23 / 29 / 83 | 101 |
| D3_take02 | sim | 1866 | 4 | 84.5% | 97 / 96 / 93 / 98 / 98 | 295 |
| D4_take01 | sim | 2136 | 15 | 94.1% | 73 / 88 / 81 / 67 / 91 | 115 |
| D4_take02 | sim | 8549 | 15 | 86.1% | 72 / 80 / 61 / 68 / 78 | 282 |
| D5_take01 | não | 884 | 15 | 35.9% | 41 / 42 / 41 / 34 / 38 | 35 |
| D5_take02 | sim | 2668 | 15 | 39.9% | 41 / 47 / 50 / 33 / 38 | 78 |
| D6_take01 | sim | 4439 | 15 | 94.7% | 96 / 94 / 92 / 96 / 96 | 60 |

Taxa da referência por velocidade dos marcadores (px/quadro), com o número de quadros:

| Tomada | 0-1 | 1-3 | 3-5 | 5-10 | 10-20 | 20+ |
|---|---|---|---|---|---|---|
| D0_take01 | 78% (2225) | 99% (1584) | 100% (416) | 87% (450) | 44% (329) | 6% (291) |
| D0_take02 | 100% (2479) | 100% (2063) | 97% (710) | 79% (634) | 41% (268) | 4% (67) |
| D0_take03 | 94% (1395) | 89% (236) | 97% (88) | 88% (80) | 42% (36) | 0% (4) |
| D1_take01 | 100% (478) | 100% (882) | 98% (281) | 96% (217) | 100% (42) | sem quadros |
| D1_take02 | 100% (989) | 99% (620) | 93% (122) | 79% (109) | 72% (64) | 20% (5) |
| D1_take03 | 100% (577) | 100% (966) | 100% (159) | 91% (68) | 50% (42) | 7% (15) |
| D1_take04 | 100% (718) | 100% (962) | 100% (92) | 98% (42) | 49% (37) | 0% (21) |
| D2_take01 | 100% (112) | 100% (415) | 100% (644) | 99% (575) | 71% (83) | 13% (38) |
| D3_take01 | 49% (248) | 40% (218) | 46% (135) | 16% (129) | 4% (84) | 6% (17) |
| D3_take02 | 99% (165) | 97% (377) | 95% (353) | 84% (650) | 66% (246) | 6% (49) |
| D4_take01 | 100% (1479) | 100% (342) | 100% (73) | 84% (88) | 55% (74) | 2% (41) |
| D4_take02 | 97% (4354) | 89% (2408) | 91% (625) | 88% (382) | 55% (168) | 6% (114) |
| D5_take01 | 85% (197) | 79% (80) | 89% (36) | 90% (52) | 38% (13) | 14% (22) |
| D5_take02 | 68% (961) | 59% (501) | 57% (90) | 97% (33) | 68% (38) | 18% (40) |
| D6_take01 | 100% (2891) | 99% (978) | 100% (210) | 98% (116) | 37% (43) | 12% (17) |

Os quadros rápidos incluem o alvo entrando e saindo da imagem no começo e no fim das tomadas. Acima de
10 px/quadro a referência falta em boa parte deles, e o artigo informa a taxa ao lado do erro.

A Aline aprovou a Fase C em 16 de dezembro de 2026, aceitando a falta de referência acima de 10 px/quadro.
