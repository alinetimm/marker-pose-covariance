# Fase D: um marcador contra cinco (16 de dezembro de 2026)

Scripts: `scripts/deck/11_fit.py` (ajuste), `12_ablation.py`, `13_tests.py`, `14_bias_time.py`.
Resultados: `results/deck5/fit.json`, `gate_grid.csv`, `ablation.csv`, `tests.json`, `bias_time.json`.
Ajuste só com D0 e D1 (19 149 quadros com referência). Teste com D2 a D6 (18 022 quadros).

## Ajuste

| Parâmetro | σ0 (px) | c | Uso |
|---|---|---|---|
| Marcador | 0.288 | 0.063 | limites de rejeição |
| Marcador central | 0.259 | 0.027 | linha de base A |
| Pose do deque | 0.379 | 0.093 | covariância do deque |

A pose do deque pede mais ruído que a de um marcador: os erros da folha não se cancelam entre marcadores.
O ruído lido no resíduo do próprio quadro é multiplicado por 2.10.

Limites: rejeitar pelo menos 98% dos marcadores deslocados 5 px, com a menor rejeição de marcadores bons.
Resultado: RSS/σ² até 41.4 e distância de consenso até 38.3 (χ² com p = 1 - 1e-9 e 1 - 1e-6). Marcadores
rejeitados em D0 e D1 sem deslocamento: 2.4%, contra 13.4% com os limites provisórios (99% e 99.9%).

## Ablação em D2 a D6

Usável: pose oferecida, com erro abaixo de 15° e 20 mm. A porcentagem é sobre os quadros com referência.

| Variante | Oferecida | Usável | Erro mediano | Percentil 95 | NEES mediano [IC 95%] | ANEES | Dentro de χ²₆ 95% |
|---|---|---|---|---|---|---|---|
| A: marcador central | 93.8% | 90.0% | 1.03°, 1.76 mm | 3.36°, 13.6 mm | 5.02 [4.4, 5.8] | 58.8 | 72.9% |
| Ag: A + gates da Seção III | 37.0% | 36.7% | 0.88°, 1.57 mm | 2.47°, 13.7 mm | 3.78 [3.2, 4.4] | 16.5 | 66.7% |
| B: 5 marcadores, PnP conjunto | 100% | 100% | 0.28°, 0.54 mm | 0.76°, 1.91 mm | 4.00 [3.8, 4.2] | 4.90 | 92.0% |
| C: B + consenso e gates | 100% | 100% (1 quadro fora) | 0.28°, 0.55 mm | 0.78°, 1.99 mm | 4.00 [3.8, 4.2] | 4.82 | 91.9% |
| D: C + covariância online | igual a C | igual a C | igual a C | igual a C | 3.02 [2.9, 3.2] | 3.71 | 88.7% |
| Dc: C + covariância combinada | igual a C | igual a C | igual a C | igual a C | 3.10 [3.0, 3.2] | 3.70 | 90.0% |
| E: D + filtro | 100% | 100% (3 fora) | 0.29°, 0.60 mm | 0.85°, 2.43 mm | 4.17 [4.0, 4.3] | 5.34 | 91.7% |
| F: C + curvatura estimada | 100% | 99.9% (4 fora) | 0.28°, 0.50 mm | 1.08°, 2.23 mm | 2.47 [2.3, 2.6] | 3.57 | 79.5% |

"100%" é arredondado. Os números por gravação estão em `ablation.csv`.

O marcador central tem 50 mm e os dos cantos, 70 mm. O melhor marcador de 70 mm sozinho dá pose usável em
91.6% dos quadros, com erro no próprio centro. Parte da vantagem do deque é ver algum marcador em cada quadro.

## Rejeição de marcadores

- **Nos vídeos como foram gravados, C não melhora B.** Marcador detectado e muito errado é raro: 31 de 79 349 têm
  um canto a mais de 5 px da referência. Desses, 28 foram rejeitados.
- Com o critério do plano (pose do marcador sozinho além de 15° ou 20 mm): 973 marcadores além, 599 rejeitados
  (revocação de 62%), em 1353 rejeições (precisão de 44%).
- Com um marcador da D2 deslocado por software, o ganho aparece:

| Deslocamento | B: erro, NEES, usável | C: erro, NEES, usável | Rejeitado |
|---|---|---|---|
| 0 px | 0.31°, 2.9, 100% | 0.31°, 3.0, 100% | 0.3% |
| 3 px | 0.96°, 54, 100% | 0.41°, 3.6, 100% | 91.2% |
| 5 px | 1.53°, 140, 100% | 0.38°, 3.3, 100% | 99.3% |
| 10 px | 3.01°, 561, 96.7% | 0.38°, 3.3, 100% | 100% |
| 20 px | 6.28°, 2393, 68.7% | 0.39°, 3.3, 100% | 100% |

## Luz e exposição

- Na D3 (4 ms, escura), a borda dos marcadores cresce de 0.31 a 0.55 px. O marcador central parece maior e o erro
  mediano vai a 12.8 mm (1.4 mm na D2). O deque erra 0.68 mm, porque a escala vem do espaço entre os marcadores.
- Na D6 (brilho), o marcador central é usável em 86.1% dos quadros e o deque, em todos menos 1.
- A exposição de 4 ms não reduziu o erro do deque nos quadros de 5 a 10 px: 0.50°, contra 0.43° com 15 ms.
  A D3 também é mais escura, então o teste não separa borrão de falta de luz.

## Oclusão

- D2 com k marcadores (apagados por software), variante C: 1 marcador, 0.77° e oferecida em 85.6%; 2, 0.49°; 3, 0.43°;
  4, 0.38°; 5, 0.31°. Com 2 ou mais, sempre oferecida e usável.
- **Filtro:** não melhora a pose quando há detecção. Sem detecção, a previsão é usável em 88.6% dos casos após
  0.25 s e em 55.7% após 0.5 s no balanço lento (D1). No rápido (D2), 19.7% após 0.25 s e 4.2% após 0.5 s. A covariância
  da previsão cobre 52% a 65% dos casos dentro do intervalo de 95%.
- Perdas reais em D4 e D5: 28 casos, poucos para conclusão. De 1 a 1.5 s, 8 de 18 usáveis.

## Canto em L (ArUco) contra canto em X (ChArUco), D0

O canto em L treme menos (0.04 a 0.15 px, contra 0.10 a 0.17 px), mas tem erro estático maior em todas as faixas com dados
(0.22 a 0.71 px, contra 0.11 a 0.28 px). O erro estático do L cresce com a inclinação.

## Tempo por quadro

Um núcleo de um Ryzen 7 8700G, mediana: detecção 10.0 ms; A 0.6; B 2.5; C 6.6; C com filtro 6.7; F 10.1 ms.
Detecção mais C somam 16.6 ms. Não foi medido em computador embarcado.

## O que muda nas conclusões do plano

1. O ganho vem de usar 5 marcadores juntos. É o resultado principal.
2. O consenso e os gates são uma proteção: não custam precisão e só aparecem com marcador errado.
3. A covariância online não supera o ruído fixo. Em D0 e D1 ela foi melhor (89.7% contra 84.9%), mas em D2 a D6 foi pior
   (88.7% contra 91.9%), e na D3 caiu para 72.3%.
4. O filtro só serve para perdas de até cerca de 0.25 s em movimento lento.
5. Estimar a curvatura não ajuda nesta placa quase plana e piora a covariância.

## Limites do estudo

- A referência usa a mesma câmera e a mesma calibração da folha que o deque. Erros comuns aos dois não aparecem.
- Só entram quadros com referência, e ela falta acima de 10 px/quadro em boa parte dos casos.
- Uma câmera, um alvo, uma sala, até 2 m, movimento manual.

## Decisões para a Aline

- **D7, covariância:** ruído fixo com termo de velocidade (recomendado), online ou combinada.
- **D8, limites:** 41.4 e 38.3 (recomendado), ou outro ponto de `gate_grid.csv`.
- **Filtro:** resultado curto sobre perdas (recomendado), ou fora do artigo.
- **Curvatura (F):** fora do artigo (recomendado), ou no material suplementar.

## Decisões da Aline (16 de dezembro de 2026)

Todas as recomendações foram aceitas: ruído fixo com termo de velocidade (D7), limites 41.4 e 38.3 (D8), filtro
só como resultado curto sobre perdas, curvatura fora do artigo, e artigo centrado no ganho de cinco marcadores,
com a verificação como proteção. A demo (`live_deck.py`) passou a usar esses parâmetros.
