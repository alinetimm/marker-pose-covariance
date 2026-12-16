# Fase B: montagem e calibração do alvo (16 de dezembro de 2026)

Relatório completo em `calib/deck5/relatorio.md`. Comando:
`.venv/bin/python calib/calibrate.py --alvo deck5 --fotos data/raw/D_stills_2xA4 --regua-mm 100`

| Item | Valor | Limite do plano | Situação |
|---|---|---|---|
| Fotos | 123 (121 usadas) | cerca de 150 | cobertura de 0.46 a 1.87 m, até 72° |
| Escala | régua 100 mm e marcadores 250 mm nas duas folhas, com paquímetro | | confirmada |
| RMS | 0.326 px | 0.3 px | **aceito pela Aline** |
| Erro fora do ajuste | 0.293 a 0.358 px | | |
| Emenda | 1.95 mm (x -1.87, y -0.55), giro de -0.91° | 1 mm | **aceita pela Aline** (era 1.99 mm com 71 fotos) |
| Curvatura da placa | 2.30 mm | | |
| Cantos do deque fora do ajuste | 0.423 px com a posição medida, 2.079 px com o desenho | | |

Resíduo de cada marcador (mediana / percentil 95, px): 0: 0.452 / 1.079; 1: 0.372 / 1.202;
2: 0.382 / 1.334; 3: 0.426 / 1.345; 4: 0.417 / 0.900.

Conferência com as mesmas fotos (não é teste independente): nas 115 fotos com as duas poses, o deque
difere da referência 0.17° e 0.66 mm na mediana, 0.95° e 3.86 mm no percentil 95. O estimador deu 108
poses como verificadas e aceitou 4.2 marcadores por foto em média. Os limites dos gates são provisórios
até a Fase D.

Para o artigo: informar o RMS e a emenda medidos, o paquímetro e o número de fotos.
Pendente: a câmera da Seção III usa só k1 e k2; o efeito nos números dela não foi verificado.

A Aline aprovou a Fase B em 16 de dezembro de 2026. Na D0, a distância maior passou de 2.2 para 1.8 m, porque a
referência deixa de ser decodificada com 60° além de 2 m.

## D0 sem apoio (16 de dezembro de 2026)

A Aline grava sozinha e segura a câmera na mão. A regra antiga (deriva máxima de 3 px em 5 s seguidos) não
era viável. Em `D0_take01`, a mediana do movimento foi de 1.28 px/quadro. Agora a D0 soma 5 s de quadros com
até 2 px/quadro em cada uma das 12 faixas, em qualquer ordem e em mais de uma tomada. A referência dá a pose
de cada quadro, então o alvo não precisa ficar imóvel. `D0_take01` completa 3 das 12 faixas.
O artigo deve chamar a D0 de "quase parada" e informar o limite de velocidade.

`D0_take02`: 6233 quadros, referência em 94%. A faixa "de frente" ia só até 12° e o guia insistia em
"va para PERTO" com o alvo já perto. Agora "de frente" vai até 15° e perto começa em 0.45 m. As duas tomadas
juntas completam 6 das 12 faixas (frente e 20° nas três distâncias). Faltam 40° e 60°. A soma fica em
`data/raw/D0_progress.json` e continua entre uma execução e outra.
