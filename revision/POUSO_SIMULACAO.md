# Simulação do pouso (16 de dezembro de 2026)

**Pergunta:** que alvo o Whiteboat precisa ter, e quando o Hydrone pode confiar nele para pousar?

| Entregável | Arquivo |
|---|---|
| Distância e proximidade emuladas com os vídeos | `scripts/deck/20_emulation.py` → `results/deck5/emulation.json` |
| Simulador do pouso | `src/deck/landing.py`, testes em `tests/test_deck_landing.py` |
| Comparação, 87 casos de 200 pousos | `scripts/deck/21_landing.py` → `results/deck5/landing.csv` |

Nada disto entrou no artigo.

## 1. O que os vídeos já gravados mostram

Quadros de D0 a D6 (um a cada 5, com os 5 marcadores visíveis) foram reduzidos para imitar distância.
Usável aqui: menos de 15° e menos de 2% da distância.

| Lado do marcador de 70 mm na imagem | Distância equivalente, C270 | Um marcador de 50 mm | Deque |
|---|---|---|---|
| 20 a 25 px | 4 a 5 m | 32% | 100% |
| 15 a 20 px | 5 a 6.7 m | 3% | 99.8% |
| 12 a 15 px | 6.7 a 8.3 m | 0.05% | 90% |
| 10 a 12 px | 8.3 a 10 m | 0% | 39% |

**É o tamanho que dá a precisão.** Os quatro cantos externos do deque, resolvidos como um marcador único de
400 × 277 mm, dão 0.25° de erro mediano. O deque inteiro dá 0.26° (marcadores de 60 a 100 px). O que os cinco
marcadores acrescentam é continuar com pose quando parte do alvo some ou sai da imagem.

## 2. O pouso simulado

Pousos bons: menos de 150 mm do centro, convés com menos de 8° no toque e velocidade lateral menor que 400 mm/s.
Partida de 5 m, sem nada cobrindo o alvo. Com 200 pousos, o intervalo de 95% é de cerca de ±3 pontos perto de 95% e de ±7
pontos perto de 50%.

| Alvo | Mar calmo (3°) | Moderado (8°) | Agitado (15°) |
|---|---|---|---|
| Um marcador de 50 mm | 99.5% | 94.5% | 45.0% |
| Um marcador de 260 mm | 97.5% | 93.0% | 52.5% |
| Um marcador de 520 mm | 94.5% | 84.5% | 48.5% |
| **Deque atual, 420 × 297 mm** | **99.0%** | **97.5%** | **55.5%** |
| Deque com o dobro do tamanho | 96.0% | 94.5% | 49.5% |
| Deque atual dentro de um maior, 9 marcadores | 97.0% | 91.0% | 51.5% |
| Pose perfeita (limite do controle) | 99.5% | 98.5% | 56.0% |

- O deque atual fica a no máximo 1 ponto da pose perfeita nos três mares.
- Nenhum alvo maior melhorou o pouso. O de 520 mm piora com mar moderado, porque sai da imagem e os últimos 1.9 s são às cegas.
- No mar agitado, o que reprova é a inclinação do convés no toque: 45% dos pousos do deque e 44% com pose perfeita.
- Esperar o convés nivelar leva os pousos bons de 45.5% para 53.3% no mar agitado (400 pousos, com cobertura, deque e
  alvo de 9 marcadores juntos). Nos mares calmo e moderado não há ganho.
- A 10 m, o marcador de 50 mm pousa bem em 61.5% dos casos, e o deque em 95%. A 12 m, o de 50 mm nunca pousa.
- **Até 8 m, a simulação não separa o deque do marcador de 50 mm.** Para centrar o veículo basta a posição, e ela sai razoável
  mesmo quando o ângulo está errado.
- Cobrir parte do alvo por 1 s a cada 5 s, em média, quase não mudou os resultados.

## 3. Limites

- **São suposições, sem medida do Hydrone nem do Whiteboat:** câmera a 250 mm do convés no toque, resposta e limites do veículo,
  vento, ondas, velocidade do barco, coberturas e o critério de pouso bom.
- As falhas de detecção são sorteadas quadro a quadro. No mar elas devem vir em sequência, o que torna otimistas os
  resultados de longe. Para dimensionar o alvo, vale a Seção 1, com 20 px por marcador, e não o alcance de 12 m da simulação.
- Reduzir a imagem mantém a perspectiva de perto, diminui o ruído do sensor e não tem névoa. Também é otimista.
- As ondas são somas de senos, e a previsão da inclinação ajusta senos. Com ondas reais, o ganho pode ser menor.
- Sol, água, vibração, desfoque de perto e efeito solo não foram simulados.

## 4. Defeitos encontrados no caminho

- O estimador parava o programa com uma matriz singular em quadros raros. Agora ele responde "sem pose" naquele quadro.
- Duas rodadas completas foram descartadas. A primeira parou nessa falha. A segunda encerrava pousos acima de 12 m e errava o
  instante do toque em cerca de 0.3 s.
- O controle e a regra foram ajustados com as sementes 1000 a 1199. A comparação usa as sementes 0 a 199.

## 5. Ainda precisa gravar

1. **Descida:** alvo no chão, câmera na mão de 2 m até quase encostar, 5 vezes. Testa o que a simulação supõe de perto: foco e
   perda dos marcadores externos.
2. **Distância:** câmera apoiada, alvo na parede, de 1 a 6 m na trena, 20 s por ponto. Confere a tabela da Seção 1.

O marcador único grande pode ficar só com os dados emulados.
