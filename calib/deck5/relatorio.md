# Relatório de calibração do deque de 5 marcadores

## Avisos

- **AVISO:** RMS de 0.326 px, acima de 0.3 px: pare e refaça as fotos.
- **AVISO:** emenda com desvio de 1.95 mm, acima de 1 mm: refaça a montagem.

## Resumo

- Fotos: `data/raw/D_stills_2xA4`, 123 na pasta, 121 usadas (pelo menos 12 cantos de referência)
- Fotos fora por mostrarem o alvo montado diferente do desenho: 0
- RMS de reprojeção: 0.3256 px (pare se passar de 0.3 px)
- Cantos de referência descartados por erro acima de 5σ: 48 de 2735
- Fotos com o alvo girado cerca de 90°: 73% (mínimo 20%)
- Erro em fotos fora do ajuste: 0.293 a 0.358 px nos 5 grupos (70 de 2746 cantos descartados pelo mesmo limite)
- Distância: 456 a 1874 mm; inclinação até 72°
- Curvatura da placa (faixa de alturas em torno do melhor plano): 2.30 mm

## Câmera

| Parâmetro | Valor | Desvio entre os 5 ajustes |
|---|---|---|
| fx (px) | 1426.2708 | 0.5519 |
| fy (px) | 1426.4117 | 0.7903 |
| cx (px) | 630.4949 | 0.7703 |
| cy (px) | 466.2700 | 0.9420 |
| k1 | 0.0193 | 0.0041 |
| k2 | 0.9651 | 0.0381 |
| k3 | -3.3870 | 0.1141 |

## Emenda

Posição da metade direita em relação à esquerda, no meio do alvo, contra o desenho.

| | x (mm) | y (mm) | z (mm) |
|---|---|---|---|
| Desvio | -1.867 | -0.552 | +0.052 |
| Desvio entre os 5 ajustes | 0.015 | 0.017 | 0.032 |

Giro no plano: -0.912°. Dobra entre as metades: 0.139°.

## Cantos do deque

Erro de cada marcador previsto pela pose da referência (RMS dos 4 cantos).

| Marcador | Fotos | Mediana (px) | Percentil 95 (px) | Maior desvio do desenho (mm) |
|---|---|---|---|---|
| 0 | 115 | 0.452 | 1.079 | 2.92 |
| 1 | 121 | 0.372 | 1.202 | 2.14 |
| 2 | 121 | 0.382 | 1.334 | 1.00 |
| 3 | 121 | 0.426 | 1.345 | 1.51 |
| 4 | 120 | 0.417 | 0.900 | 4.74 |

Em fotos fora do ajuste, mediana de 2.079 px com o desenho e 0.423 px com a posição medida.
