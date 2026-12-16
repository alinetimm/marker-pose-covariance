# Fase 1: resultados e decisões

Todos os valores saem de `results/rev1/`. A lista completa de números está em `numbers_old_new.csv`.
"Bins" é o modelo de velocidade publicado, ajustado pela mediana de cada faixa. "ML" é o mesmo modelo
ajustado por máxima verossimilhança.

## O que foi reproduzido

`scripts/rev1/12_reproduce.py` reescreve as análises e as compara com os valores do artigo. De 173, 132
são iguais, 19 diferem na última casa, 13 ficam dentro de 5% e 9 divergem. As divergências são os cantos
correlacionados (5) e as regressões do rolling shutter (4). A oclusão se reproduz com a margem de 13 px e o
Levenberg-Marquardt, que o texto descreve e o repositório não tinha.

## Resultados por tarefa

**1.1 Calibração (M1).** Faixa das medianas nas cinco calibrações:

| | Erro (deg) | Erro (mm) | NEES fixed | Effective | Bins |
|---|---|---|---|---|---|
| E1 | 0.52 a 0.57 | 1.89 a 2.41 | 78 a 93 | 4.9 a 5.9 | 4.8 a 5.7 |
| Far | 2.12 a 2.22 | 8.89 a 9.50 | 183 a 187 | 11.6 a 11.9 | 12.0 a 12.2 |
| E2 | 0.47 a 0.48 | 1.28 a 1.67 | 92 a 100 | 10.1 a 10.9 | 9.0 a 9.8 |
| E3 | 0.42 a 0.45 | 1.13 a 1.48 | 85 a 96 | 9.4 a 10.5 | 7.6 a 8.8 |
| E5 | 0.25 a 0.40 | 0.84 a 1.37 | 21 a 28 | 2.3 a 3.3 | 2.7 a 3.6 |

Entre calibrações, a posição absoluta do marcador varia 0.6 a 1.8 mm (desvio mediano) e o erro relativo
varia 0.2 a 0.3 mm. A maior parte do erro de calibração se cancela em `e`, então o erro publicado é um
limite inferior. A covariância dos intrínsecos não sai do otimizador usado, e não foi propagada.

**1.2 Piso estático (M2).**
- Pseudo-marcador justo: NEES 18.1 em E1, 14.5 em E2 e 16.4 em E3. A inflação é 1.6 a 1.8, e 1.5 a 2.0
  com outros dois quadrados do tabuleiro. O marcador precisa de 4.0 a 4.2. A conclusão se mantém.
- Undistort antes das retas: os cantos mudam 0.01 a 0.10 px, o ruído não muda e o NEES fixed varia até 6%.
- Erro por pose em E1: a média no referencial do marcador explica 1% da rotação e 41% da translação. A
  parte constante está na normal do marcador (-1.5 mm). A rotação muda com a pose, como um viés de canto.
  Ela cresce com a distância (ρ = 0.37, p = 0.04) e cai com a inclinação (ρ = -0.47, p = 0.008). Não há
  relação clara com a posição na imagem. São 31 poses, sem correção para testes múltiplos.
- Incerteza do posicionamento (bootstrap das 155 fotos com marcador): desvios de até 0.02 deg e 0.02 mm. O
  NEES fixed cai 2 a 13%. Não explica o piso.

**1.3 Seleção (M3).** Quadros com marcador e sem tabuleiro: E1 4.0%, Far 8.6%, E2 3.2%, E3 10.7%, E5
0.4%. Acima de 10 px/quadro, a perda sobe para 15% em E1 (206 de 1394) e 26% em Far (80 de 304), e é 0 de
35 em E2 e 9 de 93 em E3. Em E3, as perdas se concentram acima de 30° de inclinação. Duas frases para o
texto: os quadros excluídos são mais rápidos em E1, Far e E2 e mais inclinados em E3. Se eles também forem
os mais borrados, o termo de velocidade ajustado em E1 fica subestimado.

**1.4 Atraso da bancada (M4).** A fórmula pedida, v τ (y − ȳb) em cada canto, remove também o cisalhamento
dentro do marcador, que deveria ficar. Por isso há três variantes, todas com τ de E1 (32.5 µs):

| Variante | c (bins) | E2 | E3 | Far | E5 |
|---|---|---|---|---|---|
| Sem correção | 0.068 | 9.3 | 8.1 | 12.0 | 3.0 |
| Fórmula pedida | 0.082 | 6.9 | 6.2 | 10.0 | 3.4 |
| Só o atraso marcador-tabuleiro | 0.091 | 8.9 | 7.4 | 10.7 | 3.4 |
| Só o atraso, tabuleiro corrigido | 0.058 | 6.8 | 6.4 | 10.7 | 3.3 |

O termo de velocidade não desaparece em nenhuma variante, logo não é só artefato da bancada. Acima de 10
px/quadro a correção não reduz o erro mediano de E2 e E3 de forma consistente. São só 35 e 84 quadros. A
variante na direção do movimento dá 8.5 em E2 e 7.4 em E3.

**1.5 Ablação (M5).** Mediana do NEES [IC 95%] e % no intervalo. Tabela completa em `ablation.csv`.

| Modelo | E1 (ajuste) | Far | E2 | E3 | E5 |
|---|---|---|---|---|---|
| Fixed | 84.3, 6% | 185.4, 0% | 95.3, 2% | 89.0, 3% | 23.4, 18% |
| Effective | 5.3, 70% | 11.8 [5.1, 38.9], 53% | 10.4 [8.2, 13.2], 65% | 9.8 [7.1, 14.7], 60% | 2.6 [2.1, 3.5], 83% |
| Bins | 5.3, 75% | 12.0 [6.0, 47.2], 54% | 9.3 [7.7, 11.4], 72% | 8.1 [6.2, 10.5], 73% | 3.0 [2.5, 3.5], 93% |
| ML | 3.8, 75% | 8.2 [4.6, 38.0], 60% | 5.8 [4.8, 7.3], 85% | 4.8 [3.8, 6.1], 86% | 2.1 [1.8, 2.5], 85% |
| Baseline A (área e ângulo)* | 5.3, 77% | 10.6 [3.4, 13.3], 63% | 5.1 [4.3, 6.2], 84% | 4.2 [3.2, 5.3], 75% | 1.5 [1.3, 2.2], 53% |
| Baseline B (só distância)* | 5.3, 77% | 19.5 [3.5, 39.3], 41% | 5.5 [4.6, 6.7], 83% | 4.5 [3.4, 5.9], 75% | 1.6 [1.3, 2.3], 55% |

\* Escala única ajustada para a mediana de E1. Sem essa escala, os dois ficam conservadores demais.

O baseline A adapta as Eqs. (6) e (8) de Adámek et al., conferidas no PDF. O robô deles é planar. Aqui a Eq.
(6) cobre as duas rotações no plano do marcador, e a (8) a rotação na normal e a translação. O texto deles
descreve uma gaussiana em φ e a equação impressa tem exp(−φ/p3). Usei a gaussiana.

**Atenção à referência do baseline B.** Hinderer, Scheffler e Yang (arXiv 2509.17345) adaptam a variância ao
**número de marcadores detectados** (Tabela I deles), e não à distância. O baseline B não pode ser atribuído
a eles.

**1.6 Quadros correlacionados (M6).** Com grupos por pose, E1 tem 56 grupos e Far tem 13. Amostras efetivas
pelo log do NEES: E1 12, Far 6, E2 54, E3 21 e E5 172. Blocos de 1 s bastam em E2 e E5. Em E3 o intervalo de
bins vai de [6.2, 10.5] com 1 s a [5.3, 11.6] com 5 s. Para o ruído residual com Σe, a referência por Monte
Carlo em E2 tem mediana 7.09 e intervalo [0.94, 102]. A fração de E2 no intervalo cai de 94% para 80%.

**1.7 Gates (M7).** Resíduo com o σ do modelo de velocidade:

| Gate | Removido em E1 / E2 / E3 | E5: perto de perda / resto | ANEES de E5 (bins) | ANEES de E5 (ML) |
|---|---|---|---|---|
| Nenhum | 0 / 0 / 0 | 0 / 0 | 141.4 | 71.4 |
| Resíduo 95%, σ bins | 0% / 1% / 11% | 35% / 0% | 3.3 | 2.3 |
| Resíduo 99%, σ bins | 0% / 0% / 2% | 33% / 0% | 5.1 | 2.9 |
| Resíduo 95%, σ ML | 0% / 0% / 4% | 30% / 0% | 9.8 | 4.8 |
| Resíduo 99%, σ ML | 0% / 0% / 0% | 30% / 0% | 9.8 | 4.8 |
| Resíduo 99%, ruído entre quadros | 14% / 42% / 61% | 48% / 12% | 3.0 | 2.3 |

| Gate de ambiguidade | Far: solução errada / certa removidas | Far: mediana e % (ML) | Removido em E1 / E2 / E3 |
|---|---|---|---|
| Razão ≥ 2 | 37% / 20% | 5.7, 65% | 10% / 1% / 2% |
| Razão ≥ 3 | 68% / 31% | 4.9, 74% | 16% / 3% / 4% |
| Razão ≥ 5 | 90% / 39% | 4.5, 84% | 22% / 5% / 7% |

**1.8 Oclusão.** O critério de âncora usa só o marcador, e as 112 oclusões partem de uma detecção verificada.
Quadros até metade das janelas sintéticas perder a pose usável: no rastreamento pelo entorno, 11 (0.37 s)
com 1 deg / 5 mm e 18 (0.6 s) com 2 deg / 10 mm. Com "hold", 2 e 4. Os limiares são provisórios. Σ + k²Q
fica pior que Σ + kQ em "hold" (mediana 28.8 contra 9.8 em E2). Com um canto coberto, o detector falha
sempre, e os outros três cantos mantêm a pose em 85 a 90% dos quadros, com 0.7 a 1.0 deg e 1.9 a 2.1 mm. Com
dois cantos cobertos, não há pose.

**1.9 Lado em pixels (M8).** Com o marcador lento e a solução certa, o σ0 necessário fica entre 0.19 e 0.49
px para lados de 78 a 211 px, sem tendência clara. Em Far, a 67 px, sobe para 0.54 px. A faixa de 70 a 210
px sustenta um σ0 de 0.2 a 0.5 px. Abaixo de 70 px só há Far, que tem poucas poses.

## Conclusões do artigo que mudam

1. Far não sustenta comparação entre modelos: o intervalo de todos eles é largo demais.
2. O modelo publicado (bins) não é o melhor. O ML fica à frente em Far, E2 e E3, e perde em E5 (85 contra 93%).
3. Os baselines A e B superam o modelo publicado em E2 e ficam perto dele em E3. Perdem em E5 e, acima de 10
   px/quadro, têm NEES mediano de 25 a 168.
4. O NEES alto de E5 vem de poucos quadros com resíduo enorme, e um gate causal os remove.
5. O ruído residual fica fora do seu intervalo em 20% dos quadros de E2, e não em 6%.
6. O tempo de pose usável depende do limiar: 0.37 a 0.6 s.

## Decisões

**D1, modelo principal.** A regra (maior % no intervalo, média das quatro gravações de teste; empate até 1
ponto, menor |mediana − 5.35|) elege o ML: 79%, contra 76% da variante direcional, 73% do bins e 65% do
effective. A regra foi fixada antes desta tabela, mas não é cega, porque o artigo já trazia os números do
ML. Falta decidir se a correção do atraso entra na avaliação: com ela, o ML vai de 79 a 81%.

**D4, gates.** Opções: resíduo a 99% com o σ do modelo escolhido e razão de ambiguidade 2, 3 ou 5.

**D2, pose usável.** Limiar em graus e mm ligado à tolerância de pouso do Hydrone.
