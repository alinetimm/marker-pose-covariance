# Fase A do deque de 5 marcadores: código antes da gravação

Todos os números abaixo vêm de imagem ou ruído sintético. Servem para conferir o código e o desenho do
alvo, e não entram no artigo.

## O que existe

| Tarefa | Arquivo | Conferência |
|---|---|---|
| A1 | `scripts/record_video.py`, `scripts/deck/guides.py` | `.json` por tomada com os controles lidos no início e no fim; guias D0 a D8 |
| A2 | `calib/calibrate.py --alvo deck5`, `src/deck/calibration.py` | emenda de +0.50/−0.20 mm medida como +0.502/−0.200 mm; cantos do deque a menos de 0.05 mm |
| A3 | `src/deck/estimator.py` | ANEES 6.03 com σ fixo e 6.41 com σ̂ online (o esperado é 6 e 6.375) |
| A4 | `src/deck/reference.py` | tabela de borrão abaixo |
| A5 | `src/deck/filter.py`, `src/deck/tracker.py` | em perda de até 0.9 s, NEES abaixo de 14.45 em 100% dos quadros, a ±10°/5 s e ±20°/1.5 s |
| A6 | `scripts/deck/live_deck.py`, `video/ROTEIRO_DECK5.md` | 2040 de 2040 quadros a 30 Hz, gravando |

Taxa de referência (`results/deck5/synthetic_reference_rate.json`):

| Borrão | Só decodificando | Com a semente | Erro de rotação dos semeados, mediana e p95 |
|---|---|---|---|
| 0 px | 100% | 100% | |
| 2 px | 99% | 100% | 1 quadro só |
| 4 px | 65% | 100% | 0.10° e 0.27° |
| 6 px | 47% | 100% | 0.14° e 0.50° |

## O que muda o plano

1. **A referência não é melhor que o deque.** Com o mesmo ruído por canto, o desvio de rotação da referência
   é 1.1 a 1.7 vez o do deque, porque são 28 cantos em 300 × 210 mm contra 20 em 340 × 250 mm. Nas imagens
   sintéticas ela errou mais que o deque em todas as vistas (`synthetic_reference_quality.json`). Para o
   marcador central sozinho ela serve, com erro 3 a 13 vezes menor.
2. **Sem referência a 3 m** se a sequência começa lá. Andando de perto para longe, a semente chegou a 3.2 m.
   D7 deve começar perto.
3. **A covariância de primeira ordem falha de frente e de longe** (`synthetic_frontal_limits.json`): de 0 a 3°,
   o NEES fica abaixo de 14.45 em 96 a 97% dos quadros a 2 m, 89 a 95% a 2.5 m e 79 a 86% a 3 m. Afeta D8.
4. **As fotos de calibração precisam do alvo girado 90°** em parte delas. Sem isso, o desvio da emenda em x
   errou até 0.36 mm. O `capture_stills.py --alvo deck5` pede 45 fotos giradas de 150.
5. **σ̂ online com um marcador não serve sozinho**: são 2 graus de liberdade. O padrão provisório combina σ̂
   com o σ fixo. A escolha é D7.

## Valores provisórios no código

- Ruído: σ0 = 0.362 px e c = 0.116 (modelo de velocidade por máxima verossimilhança da Fase 1).
- Gates: resíduo a 99%, consenso a 99.9%, razão de ambiguidade 3.
- Filtro: perdido depois de 1.5 s sem marcador.
- Balanço dos guias: ±10° em 4 a 6 s e ±20° em 1 a 2 s.

## O que não foi testado

- A câmera real, a leitura dos controles pelo `v4l2-ctl` (não está instalado nesta máquina) e a velocidade no
  notebook. Aqui o processamento levou 14.8 ms por quadro (mediana). Com 4 núcleos não perdeu quadros, e com 2
  não acompanhou.
- Rolling shutter: o renderizador não o simula.

## Decisões da Aline (15 dez.)

- Fase A aprovada. Alvo 2xA4 impresso.
- Não há captura de movimento nem braço robótico: só a webcam C270 e uma pessoa. A referência continua sendo o
  ChArUco. A covariância dela entra somada no NEES, e o artigo declara esse limite.
- D1: modelo de velocidade por máxima verossimilhança. D4: resíduo a 99% e razão de ambiguidade 3.
- D2: pose usável até 15° e 20 mm. Com esse limite, o tempo mediano de pose usável na oclusão (anel, E2 e E3) é
  37 quadros. `revision/numbers_old_new.csv` ainda traz os limites antigos e será refeito na Fase E.
- D9: valores provisórios do balanço, por enquanto.

## Mudança de alvo em 16 de dezembro de 2026

A Aline decidiu imprimir o alvo em A3 numa gráfica (`alvo/deck5/deck5_A3_grafica.pdf`). Nas duas
montagens com folhas A4 o papel enrugou e o RMS da calibração ficou em 0.27 px e 0.32 px.

- O A3 é uma folha só, sem emenda, com 44 cantos de referência em vez de 28. Os 5 marcadores têm os
  mesmos tamanhos; os dos cantos ficam 15 mm mais afastados do centro em x.
- O programa usa o A3 por padrão. `DECK5_LAYOUT=2xA4` volta ao alvo de duas folhas.
- Os resultados sintéticos de `results/deck5/synthetic_*.json` são do 2xA4 e precisam ser refeitos.
- A janela mínima do refinamento dos cantos do ChArUco subiu de 2 para 5 px: em 61 fotos reais, o
  resíduo além de 1.2 m caiu de 0.40 para 0.22 px.
- A busca de referência a partir dos quadros passados podia encaixar no quadrado vizinho no A3
  (10 de 22 casos com salto forçado). Agora o desenho dentro das casas confirma o encaixe (0 casos).

No mesmo dia a Aline avisou que não consegue imprimir em A3 agora. O 2xA4 voltou a ser o padrão, com
as fotos em `data/raw/D_stills_2xA4`. `DECK5_LAYOUT=A3` seleciona o alvo de uma folha, se ele sair.
Os resultados sintéticos do 2xA4 voltam a valer como desenho, mas são anteriores à janela de 5 px.

## Emenda aceita em 16 de dezembro de 2026

Terceira montagem do 2xA4, sobre isopor grosso, com 33 fotos de teste: RMS de 0.25 px, curvatura de
1.7 mm e emenda com desvio de 1.91 mm (x -1.84, y -0.54) e giro de -0.96°. O limite do plano era 1 mm.
A Aline aceitou a emenda. As posições medidas na calibração corrigem o desvio (em fotos fora do ajuste,
2.26 px com o desenho e 0.41 px com a medida), e o artigo deve informar o valor medido.

## Condições adversas em simulação (16 de dezembro de 2026)

`scripts/deck/04_adverse.py`: 200 vistas por nível, a 1 e 2 m, quadros independentes, sem filtro, com o
alvo 2xA4 do desenho. Números em `results/deck5/synthetic_adverse.json`, figura em `figures/deck5/adverse.pdf`.
"Honesta" é a pose oferecida cujo erro cabe na região de 99% da própria covariância.

- Brilho, sombra, pouca luz, borrão e inclinação: o deque fica igual ou melhor que o marcador único.
  Com brilho de 80 mm de raio a 1 m, pose honesta em 200 de 200 vistas, contra 64 de 200.
- Curvatura e ondulação: o deque supõe uma placa rígida. Com 10 mm de curvatura a 1 m, erro mediano de
  3.42° com a pose dada como verificada; o marcador central sozinho erra 0.03°.
- Alarme candidato (2 ou mais marcadores rejeitados): a 10 mm, acusa 181 de 200 vistas a 1 m e 41 de 200
  a 2 m. Sem defeito, nenhum alarme em 400 vistas. A decidir com D8.
- Não simulados: rolling shutter, rugas finas, reflexo que se move com a câmera, exposição automática.
