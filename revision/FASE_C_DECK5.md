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
