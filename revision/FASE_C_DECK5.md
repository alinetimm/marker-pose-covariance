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
