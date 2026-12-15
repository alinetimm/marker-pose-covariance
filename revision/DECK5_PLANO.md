# Plano do artigo único: deque com 5 ArUcos

Decisão da Aline (15 dez.): um artigo só. A revisão do estudo de um marcador vira a motivação e a linha
de base. A contribuição nova é um deque de 5 marcadores que verifica a própria pose.

## 1. Pergunta e contribuições

**Pergunta.** Um drone consegue saber, sem referência externa, quanto confiar na pose do deque a cada
quadro?

Com um marcador, não. O estudo atual mostra três razões:
- o resíduo de um quadro tem 2 graus de liberdade (8 medidas, 6 parâmetros), e o modelo (b) falha;
- a outra solução do IPPE estava mais perto da referência em 31.9% dos quadros de Far abaixo de 10°;
- a covariância é otimista por um fator de 3.97 no desvio-padrão, e só a referência mostrou isso.

Com 5 marcadores, o resíduo conjunto tem 34 graus de liberdade (40 medidas, 6 parâmetros). A
dispersão relativa da estimativa de σ² cai de 100% para 24% (√(2/k) para χ²ₖ). Os marcadores também
podem ser comparados entre si.

**Contribuições propostas** (a redação final segue D3):
1. Um teste quadro a quadro da covariância de um marcador contra uma referência por quadro em vídeo
   real, com a decomposição do erro em parte estática e parte de velocidade. É o artigo atual, enxugado.
2. Um estimador do deque com verificação cruzada entre marcadores. Ele resolve a ambiguidade por
   consenso, rejeita o marcador que discorda e calibra a covariância online pelo resíduo conjunto.
3. Uma avaliação sob perturbações controladas (balanço, borrão, oclusão parcial, brilho, distância,
   vista frontal), com ablação de 1 marcador até o estimador completo.

O "mais marcadores melhora a pose" não entra como contribuição, porque tabuleiros de marcadores já
existem. A contribuição é a confiança que se mede sem referência.

## 2. Alvo

Arquivos em `alvo/deck5/` (gerados por `gerar_deck.py`):

| | A3 paisagem (recomendado) | A4 paisagem (reserva) |
|---|---|---|
| Deque | ArUco DICT_4X4_50, ids 0 a 4 | igual |
| Marcadores dos cantos | 70 mm | 46 mm |
| Marcador central | 50 mm | 34 mm |
| Espalhamento dos centros | 300 × 180 mm | 200 × 120 mm |
| Referência | ChArUco 13 × 9, casa 30 mm, ids 5 em diante | casa 20 mm |
| Cantos de referência válidos (em X) | 44 de 96 | 44 de 96 |

O marcador central é menor que os dos cantos. Na aproximação final, os cantos saem do campo de visão e o
centro continua visível. O id 0 é o mesmo do estudo atual.

A referência ChArUco substitui o tabuleiro de xadrez. Ela tem três vantagens:
- os cantos ficam espalhados pela folha toda, com braço de alavanca maior que o do tabuleiro antigo;
- continua dando pose quando parte da folha está coberta (o tabuleiro antigo precisava de todos os
  cantos);
- os cantos são em X. Isso testa a hipótese do canto em L de M2 (ArUco em L contra ChArUco em X na mesma
  imagem).

### Checagem sintética (`conferir_deteccao.py`)

O script renderiza a página com o K de `calib/camera.yaml` em 4 distâncias (0.8, 1.2, 1.7, 2.5 m),
4 inclinações (0, 30, 50, 65°) e 3 borrões horizontais (0, 2, 4 px), com ruído. É uma checagem do
desenho, não um resultado do artigo.

| A3 | Deque 5/5 | Referência ≥ 30 cantos |
|---|---|---|
| sem borrão | 16/16 vistas | 14/16 |
| borrão 2 px | 16/16 | 7/16 |
| borrão 4 px | 10/16 | 2/16 |

| A4 | Deque 5/5 | Referência ≥ 30 cantos |
|---|---|---|
| sem borrão | 16/16 | 10/16 |
| borrão 2 px | 12/16 | 3/16 |
| borrão 4 px | 6/16 | 0/16 |

Sem borrão, no A3, o erro de rotação mediano é 0.55° com o marcador central sozinho (máximo 130°, uma
inversão do IPPE a 2.5 m e 65°) e 0.04° com os 5 marcadores (máximo 1.0°). No A4, 2.0° contra 0.13°.
Nenhum id fora dos dois conjuntos foi detectado.

**Problema encontrado: a referência é mais frágil que o deque sob borrão.** Os marcadores do ChArUco
têm módulos de 4 mm, e os do deque têm 12 mm. Com borrão, o ChArUco deixa de decodificar antes do
deque. Se nada for feito, os quadros rápidos ficam sem referência, que é o viés de seleção de M3 de novo.

Duas medidas, nesta ordem:
1. **Exposição curta e fixa** na gravação (ver seção 4). O borrão é a velocidade vezes o tempo de
   exposição, então 4 ms em vez de 15 ms reduz o borrão a cerca de um quarto.
2. **Referência semeada.** Quando o ChArUco não decodifica, as posições dos 44 cantos em X são previstas
   a partir da pose de referência do quadro anterior e refinadas com `cornerSubPix`. A pose só é aceita
   se o resíduo de PnP dos 44 cantos ficar abaixo de um limiar. A semente escolhe qual canto procurar.
   A posição final sai da imagem. A taxa de quadros com referência entra na tabela de cada gravação.

**Recomendação: imprimir em A3** (gráfica ou copiadora) e colar numa placa rígida (MDF de 6 mm ou mais).
Imprimir em dois A4 não serve: a emenda passaria pelo marcador central. A régua de 100 mm na margem
confere a escala.

## 3. Algoritmo

1. **Detecção por marcador.** Para cada marcador, os cantos refinados por retas (já existe), as duas
   soluções do IPPE e o resíduo.
2. **Desambiguação por consenso.** Entre as combinações de soluções dos marcadores visíveis, fica a de
   menor dispersão de pose do deque. Com 5 marcadores e 2 soluções cada, são 32 combinações.
3. **Gates por marcador.** O resíduo do marcador é testado contra χ²₂. A distância de Mahalanobis entre
   a pose do marcador e a pose de consenso é testada contra χ²₆. O marcador reprovado sai do passo 4.
4. **PnP conjunto** com os cantos dos marcadores aceitos e o layout medido pela calibração, refinado por
   Levenberg-Marquardt.
5. **Covariância online.** σ̂² = RSS / (2N − 6) do PnP conjunto, com N cantos aceitos, combinado com o
   termo de velocidade do estudo atual. Variante a comparar: σ fixo com inflação aprendida.
6. **Filtro temporal** (EKF em SE(3), velocidade constante) para atravessar perdas totais. A covariância
   cresce com o tempo sem detecção, como em III-E.

Os passos 2, 3 e 5 são a contribuição. Os passos 4 e 6 são conhecidos e entram com referência.

**Ablação:**
- A: só o marcador central (linha de base, igual ao estudo atual);
- B: 5 marcadores, PnP conjunto, sem gates;
- C: B + consenso e gates;
- D: C + covariância online;
- E: D + filtro.

**Métricas:**
- as do estudo atual: erro, NEES mediano com IC, ANEES e % no intervalo χ²₆;
- quadros com pose usável (limiar de D2);
- precisão e revocação dos gates: um marcador rejeitado está de fato errado contra a referência?

## 4. Protocolo de gravação (rascunho para a Aline)

### Antes de gravar
- Câmera C270 com `scripts/record_video.py`, MJPEG, um JPEG por quadro e sem codec entre quadros.
- Exposição, ganho e balanço de branco fixos. **Anotar o valor de exposição no nome do arquivo ou num
  `.json` ao lado do vídeo** (hoje ele só sai no console).
- Duas exposições: 4 ms (com mais luz na cena) e 15 ms (o valor padrão atual). A comparação separa o
  borrão do rolling shutter.
- **Calibração:** cerca de 150 fotos do alvo novo, de 0.5 a 2.5 m e até 70° de inclinação, como em
  `E0_stills`. Elas medem K, a forma da folha e a posição 3D de cada canto dos 5 marcadores.

### Gravações

Cada gravação tem pelo menos 60 s e uma descrição escrita antes.

| ID | Perturbação | Como | Objetivo |
|---|---|---|---|
| D0 | Parado | Alvo fixo, câmera em 12 poses (3 distâncias × 4 inclinações), 5 s cada | Erro estático por pose, comparação L × X |
| D1 | Balanço lento | Roll e pitch de ±10° com período de 4 a 6 s | Caso nominal do convés |
| D2 | Balanço rápido | Amplitude de ±20°, período de 1 a 2 s | Termo de velocidade, borrão |
| D3 | Exposição | D2 repetido com 4 ms e com 15 ms | Borrão × rolling shutter |
| D4 | Oclusão parcial | Cobrir 1, 2, 3 e 4 marcadores, 10 vezes cada | Gates e PnP com subconjuntos |
| D5 | Oclusão total | Cobrir a folha inteira por 0.5 a 3 s, 20 vezes | Filtro e crescimento de Σ |
| D6 | Brilho | Luminária ou filme plástico sobre 1 ou 2 marcadores | Gates sob reflexo |
| D7 | Distância | Aproximação contínua de 3 m até 0.4 m | Transição cantos → centro |
| D8 | Vista frontal | Inclinação abaixo de 10° a 1.5 e 2.5 m | Ambiguidade e consenso |

A amplitude e o período do balanço são provisórios. O ideal é usar valores do Whiteboat (roll e pitch
medidos em operação) e citá-los. Uma plataforma com servo daria repetibilidade. Sem ela, o movimento
é manual e isso vai para as limitações.

### Ajuste e teste
- Ajuste (σ0, c, limiares dos gates): só D0 e D1.
- Teste: D2 a D8, que nunca entram no ajuste.

## 5. Estrutura do artigo (6 páginas)

| Seção | Conteúdo | Origem |
|---|---|---|
| I. Introdução | Problema, HUAUV, por que confiança importa (EKF, gating, Inferência Ativa), contribuições | revisão |
| II. Trabalhos relacionados | Os 5 temas da revisão + tabuleiros e mapas de marcadores | revisão + novo |
| III. Um marcador não sabe o próprio erro | E1 a E5 enxutos: NEES 84 a 185, parte estática, velocidade, ambiguidade | artigo atual, cerca de 1 página |
| IV. Estimador do deque | Passos 1 a 6 | novo |
| V. Bancada e protocolo | Alvo A3, referência ChArUco, D0 a D8 | novo |
| VI. Resultados | Ablação A a E por perturbação, gates, oclusão | novo |
| VII. Discussão e limitações | Referência compartilhada, movimento manual, escala da bancada | revisão |

Os comentários M1 a M8 da revisão continuam valendo para a parte III. Vários passam a ter resposta
experimental:
- M2: L × X na mesma imagem;
- M3: referência semeada e taxa de referência por gravação;
- M4: exposição curta;
- M7: os gates viram parte do método.

## 6. O que falta da Aline

1. Prazo de submissão do CROS 2027.
2. Impressão em A3 e placa rígida.
3. Se há na FURG captura de movimento, braço robótico ou plataforma com servo.
4. Roll e pitch típicos do Whiteboat (amplitude e período), se existirem medidos.
5. D2: tolerância de pouso do Hydrone em graus e mm.

## 7. Próximos passos de código (depois do alvo impresso)

1. `record_video.py`: gravar a exposição e os controles num `.json` ao lado de cada vídeo.
2. `calib/calibrate.py`: aceitar o ChArUco do alvo novo e medir os 20 cantos do deque por interseção
   de raios.
3. `src/deck.py`: passos 1 a 5, com testes sintéticos primeiro (`tests/test_deck.py`). O teste usa o
   renderizador de `conferir_deteccao.py`.
4. Referência semeada e taxa de referência por gravação.
5. Filtro (passo 6) e ablação A a E.
