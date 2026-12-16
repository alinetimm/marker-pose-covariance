# Roteiro do vídeo: deque de 5 marcadores

Duração: cerca de 75 s, numa tomada só. À esquerda aparece o marcador central sozinho (linha de base do
artigo) e à direita o deque. A narração é uma sugestão. Os números da tela ficam no `.csv`, quadro a quadro.

## Preparação

1. Calibre antes: `python calib/calibrate.py --alvo deck5 --fotos data/raw/D_stills_2xA4`. Sem isso a demo usa o
   desenho e avisa. Erro e NEES não valem para o artigo nesse caso.
2. Rode `python scripts/deck/live_deck.py --exposure 40` (4 ms). Ponha luz forte e difusa. Se a imagem ficar
   escura, aumente a luz antes de aumentar a exposição.
3. Confira na tela: 5 de 5 aceitos, 30 Hz e menos de 33 ms por quadro.
4. Deixe à mão: um cartão opaco do tamanho de um marcador, outro igual, uma placa maior que o alvo e uma
   luminária pequena.
5. Aperte **R** para gravar e **R** de novo para parar.

## Cenas

| # | Tempo | O que fazer | O que a tela tem que mostrar | Narração |
|---|---|---|---|---|
| 1 | 0 a 6 s | Alvo parado, a 1.2 m, inclinado cerca de 25° | DETECTADO nos dois lados. Elipse do deque menor que a do centro | "O deque tem cinco marcadores. Cada um estima a pose, e eles se conferem." |
| 2 | 6 a 18 s | Balanço lento: ±10°, ida e volta em 5 s | Eixos acompanham. Erro do deque abaixo do erro do centro | "No balanço lento, os dois acompanham. O erro vem da referência ChArUco, que o estimador não usa." |
| 3 | 18 a 28 s | Balanço rápido: ±20°, ida e volta em 1.5 s | Sigma sobe com a velocidade e volta a cair | "Com movimento rápido a incerteza sobe sozinha." |
| 4 | 28 a 40 s | Recue para 2.3 a 2.5 m, de frente, menos de 10° de inclinação, balançando pouco | Os eixos do centro saltam entre duas inclinações. Os do deque não | "De frente, um marcador tem duas poses quase iguais. O consenso escolhe a certa." |
| 5a | 40 a 46 s | Volte para 1.1 m. Cubra o marcador 1 com o cartão | PARCIAL (4 de 5). Contorno cinza no lugar do marcador coberto | "Um marcador coberto." |
| 5b | 46 a 52 s | Cubra também o marcador 3 | PARCIAL (3 de 5) | "Dois cobertos. A pose continua." |
| 6 | 52 a 60 s | Descubra. Passe o reflexo da luminária sobre o marcador 2 | Marcador 2 em vermelho com o motivo, ou sem detecção. Pose do deque estável | "Um reflexo desloca os cantos. O marcador discorda dos outros e sai da conta." |
| 7 | 60 a 61 s | Cubra o alvo inteiro por 1 s | Centro: PERDIDO. Deque: RASTREADO, com a elipse crescendo | "Sem nenhum marcador, só o filtro. A incerteza cresce." |
| 8 | 61 a 68 s | Descubra de uma vez | DETECTADO, com a elipse pequena de novo | "Na volta, a pose se corrige na hora." |

Segure mais 5 s parado no fim, para o corte.

## Conferir depois de gravar

- `deck_takeNN_raw.mjpg`: todos os quadros da câmera, sem recompressão.
- `deck_takeNN.mp4`: a tela.
- `deck_takeNN.csv`: uma linha por quadro processado. `raw_frame` liga ao vídeo bruto e `mp4_frame` ao vídeo da
  tela. O erro e o NEES mostrados são os da última comparação pronta, e `check_raw_frame` diz de qual quadro.
- `deck_takeNN_raw.csv` e `deck_takeNN.json`: tempo de cada quadro bruto e controles da câmera.

Refaça a tomada se a cena 4 não mostrar nenhuma inversão do centro, se a cena 6 não mostrar rejeição ou perda
do marcador 2, ou se o estado do deque for PERDIDO em algum momento.

## Ensaio sem o alvo

```
python scripts/deck/render_demo.py
python scripts/deck/live_deck.py --source data/proc/deck5/synthetic_demo.mjpg
```

São as mesmas cenas, em imagem sintética, com 68 s. Serve para conhecer a tela. Não serve como resultado.
