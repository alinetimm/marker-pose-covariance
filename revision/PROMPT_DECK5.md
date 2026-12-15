# Nova linha do artigo: deque de 5 ArUcos que verifica a própria pose

## Contexto

Você está no repositório `alinetimm/marker-pose-covariance`, com o código e os resultados do artigo
"How Much Can a Fiducial Marker Pose Be Trusted? A Bench Study for HUAUV Landing on a Moving Deck"
(conferência IEEE, 6 páginas, inglês, autora Aline Timm, FURG). O alvo é o CROS 2027.

A Aline decidiu fazer **um artigo só**, com uma linha nova:
- o estudo de um marcador (o artigo atual, já revisado na branch `revision-1`) vira a motivação e a linha
  de base, em cerca de 1 página;
- a contribuição nova é um **deque com 5 ArUcos** em que os marcadores se verificam entre si. O drone
  passa a saber quanto confiar na pose do deque sem referência externa.

Leia antes de começar:
- `revision/DECK5_PLANO.md`: pergunta, contribuições, alvo, algoritmo, protocolo D0 a D8 e estrutura do
  artigo;
- `revision/PHASE1_REPORT.md` e `revision/numbers_old_new.csv`: a reanálise do estudo de um marcador, que
  vira a Seção III;
- `alvo/deck5/`: o alvo de 3 folhas A4 (`gerar_deck.py`), a geometria nominal e a checagem sintética
  (`conferir_deteccao.py`);
- `CLAUDE.md`: regras de engenharia e de escrita do projeto.

Parte do trabalho exige gravação nova. A Aline imprime, monta e grava. Você escreve o código antes, testa
no sintético e processa os dados depois.

## Regras de trabalho

1. **Trabalhe em fases e pare ao fim de cada uma.** Mostre o que mudou e espere a aprovação da Aline.
2. **Nunca invente número.** Todo número do `.tex` sai de um arquivo de resultados gerado por script, via
   macros geradas (`paper/numbers_deck.tex`). Os números da Seção III continuam vindo de
   `numbers_old_new.csv`.
3. **Não sobrescreva o que existe.** Código novo em `src/deck/` e `scripts/deck/`, resultados em
   `results/deck5/`, figuras em `figures/deck5/`. Os scripts antigos e os de `rev1` continuam rodando.
4. **Teste primeiro no sintético.** Cada componente passa num teste com imagens renderizadas de pose
   conhecida antes de rodar em vídeo real. Use o renderizador de `alvo/deck5/conferir_deteccao.py`.
5. **Decisões metodológicas são da Aline.** Quando houver escolha (limiares, variante de covariância,
   cortes, título), apresente opções com números, prós e contras. A lista de decisões está no fim.
6. **Git.** Crie a branch `deck5` a partir de `revision-1`. Faça commits pequenos, um por tarefa. Nenhum
   commit pode ter `Co-Authored-By`, "Generated with Claude Code" ou menção a Claude como autor.
7. **Limite de 6 páginas.** Se passar, proponha o que vai para o material suplementar.
8. **Referências novas.** Confirme título, autores, venue, ano e DOI ou arXiv numa fonte primária antes
   de adicionar ao `.bib`. Se não conseguir, deixe `% TODO(Aline): verificar referência`.

## Regras de escrita para todo texto novo em inglês

- Frases de 10 a 22 palavras, com uma ideia por frase.
- O parágrafo abre com a afirmação principal e segue com explicação, evidência e implicação.
- Nada de travessão (— ou --) em prosa. Dois-pontos só quando for indispensável.
- Sem "Moreover", "Furthermore", "In addition", "It is worth noting", "In conclusion", "Overall" ou
  "This highlights".
- Sem "significant", "crucial", "novel", "robust", "state-of-the-art" ou "powerful". No lugar de
  "several" ou "various", use o número.
- Voz passiva em métodos e observações. Voz ativa em contribuições, decisões e conclusões.
- Nos resultados, observação e interpretação ficam em frases separadas.
- Evite "X, not Y" e frases que descrevam a estrutura do próprio texto.
- Toda afirmação técnica de peso leva referência ou número do próprio estudo.
- Ponto decimal e unidade SI com espaço (0.36 px, 80 mm). Preserve a voz da autora.

---

## Fase A: código antes da gravação

### A1. Gravação com exposição registrada
`scripts/record_video.py` grava, ao lado de cada vídeo, um `.json` com os controles lidos de volta da
câmera (exposição, ganho, balanço de branco, foco) e a versão do script. Acrescente guias na tela para
D0 a D8 (seção 4 de `DECK5_PLANO.md`), como os guias que já existem para E1 a E5.

### A2. Calibração com o alvo novo
`calib/calibrate.py` passa a aceitar o ChArUco do deque (`geometria_deck5_2xA4.json`). Ele estima K, a
distorção e a posição 3D de cada canto ChArUco válido. Os 20 cantos do deque saem por interseção de
raios, como no alvo antigo. Grava `calib/deck5/camera.yaml`, `calib/deck5/alvo_medido.json` e um
relatório. Teste com fotos sintéticas de um alvo levemente curvado e com a emenda deslocada 0.5 mm:
a calibração tem que recuperar esse deslocamento.

### A3. Estimador do deque (`src/deck/estimator.py`)
Implemente os passos 1 a 5 de `DECK5_PLANO.md`:
1. detecção por marcador, com refinamento por retas e as duas soluções do IPPE;
2. desambiguação por consenso entre os marcadores visíveis;
3. gates por marcador (resíduo χ²₂ e Mahalanobis contra o consenso, χ²₆);
4. PnP conjunto com Levenberg-Marquardt sobre os cantos aceitos;
5. covariância com σ̂² = RSS/(2N − 6) e a variante com σ fixo inflado.

Testes sintéticos obrigatórios:
- com ruído gaussiano de σ conhecido, o ANEES do PnP conjunto fica perto de 6;
- numa vista frontal em que o IPPE do marcador central inverte, o consenso escolhe a solução certa;
- com um marcador deslocado 2 px ou coberto pela metade, o gate o rejeita e o erro do deque não cresce;
- com 1, 2, 3 e 4 marcadores visíveis, a pose e a covariância continuam definidas.

### A4. Referência
Pose de referência pelos cantos ChArUco válidos. Quando o ChArUco não decodifica, use a **referência
semeada**: os cantos são previstos pela pose de referência do quadro anterior e refinados com
`cornerSubPix`. A pose só é aceita com resíduo abaixo de um limiar. Teste com borrão sintético de 2 e
4 px e reporte a taxa de referência por faixa de borrão, com e sem a semente.

### A5. Filtro temporal
EKF em SE(3) com velocidade constante, alimentado pela pose e pela covariância do passo 5. Na perda
total, a covariância cresce como em III-E. Teste com uma sequência sintética de balanço com oclusões.

### A6. Demonstração em tempo real
Escreva `scripts/deck/live_deck.py`, a partir de `scripts/live_demo.py`. Requisitos:
- roda na C270 a 30 quadros por segundo no notebook da Aline e mostra na tela o tempo de processamento
  por quadro em ms;
- desenha os 5 marcadores com id e estado (aceito em verde, rejeitado em vermelho com o motivo:
  resíduo, consenso ou ambiguidade);
- desenha os eixos do deque e a elipse 3σ da ponta da normal;
- mostra σ̂ online, o número de marcadores aceitos e o estado do deque: DETECTADO, PARCIAL (n de 5),
  RASTREADO (só o filtro) ou PERDIDO;
- tem um modo lado a lado com a estimativa do marcador central sozinho, a linha de base do artigo, para o
  vídeo mostrar a diferença;
- numa segunda thread, como na demo atual, compara com a referência ChArUco e mostra erro e NEES;
- tecla R grava três arquivos juntos: o vídeo bruto em MJPEG, o vídeo anotado em MP4 e um CSV por quadro
  com tudo o que apareceu na tela. Assim qualquer número do vídeo pode ser conferido.

Escreva também `video/ROTEIRO_DECK5.md`, com 60 a 90 s de cenas na ordem:
1. alvo parado;
2. balanço lento;
3. balanço rápido;
4. vista frontal com o centro sozinho invertendo e o deque não;
5. um marcador coberto, depois dois;
6. brilho sobre um marcador;
7. alvo todo coberto por 1 s;
8. reaparecimento.

**Pare e mostre:** testes passando, a demo rodando com o alvo sintético na tela (ou com a câmera, se a
Aline já tiver montado o alvo) e o roteiro.

## Fase B: impressão, montagem e calibração (Aline)

A Aline monta o alvo pelos passos de `DECK5_PLANO.md` e tira cerca de 150 fotos com `capture_stills.py`.
Rode a calibração da tarefa A2 e mostre:
- o RMS;
- o erro nas fotos fora do ajuste;
- o desvio da emenda;
- a curvatura da placa;
- o resíduo dos cantos do deque.

**Pare** se o RMS passar de 0.3 px ou se a emenda passar de 1 mm, e discuta com a Aline antes de gravar.

## Fase C: gravações e qualidade dos dados

A Aline grava D0 a D8 com `record_video.py`. Processe cada gravação para uma tabela por quadro em
`data/proc/deck5/`, com:
- os cantos e as duas soluções de cada marcador;
- o estado dos gates;
- a pose conjunta;
- a referência e de onde ela veio (decodificada ou semeada);
- a velocidade e o lado em pixels de cada marcador.

**Pare e mostre** uma tabela de qualidade por gravação:
- quadros;
- taxa de detecção de cada marcador;
- taxa de referência por faixa de velocidade;
- quadros acima de 10 px/quadro;
- exposição registrada.

Se a referência faltar nos quadros rápidos, a gravação precisa ser refeita antes da Fase D.

## Fase D: análise

- Ajuste σ0, c e os limiares dos gates só em D0 e D1. D2 a D8 são teste.
- Ablação A a E (`DECK5_PLANO.md`, seção 3) por gravação, com:
  - erro mediano em deg e mm;
  - NEES mediano com IC por bootstrap em blocos, ANEES e % no intervalo χ²₆;
  - quadros com pose usável (limiar de D2).
- Precisão e revocação dos gates. Um marcador rejeitado conta como acerto quando o erro dele contra a
  referência passa do limiar de D2.
- Canto em L contra canto em X na mesma imagem: o erro estático por pose dos cantos ArUco contra o dos
  cantos ChArUco (comentário M2 da revisão).
- Exposição de 4 ms contra 15 ms em D3: borrão separado do rolling shutter (M4).
- Oclusão parcial (D4) e total (D5): pose usável e NEES por número de marcadores visíveis.
- Tempo de processamento por quadro de cada variante, medido no notebook da gravação.

**Pare e mostre** a tabela de ablação, os números novos e a lista do que mudou de conclusão.

## Fase E: figuras, tabelas e texto

Estrutura do artigo em `DECK5_PLANO.md`, seção 5.
- Seção III (um marcador) usa os resultados de `revision-1`, condensados em uma figura e uma tabela.
  Os itens da revisão (M1 a M8) que continuam valendo entram nessa seção e na Discussão.
- Proponha 3 títulos que não prometam pouso real (D3).
- Figuras novas no estilo das atuais (paleta, fonte de 8 a 9 pt, PDF vetorial):
  - alvo e pipeline;
  - ablação por perturbação;
  - NEES contra velocidade com 1 e 5 marcadores;
  - pose usável contra número de marcadores visíveis;
  - um quadro anotado da demo.
- Compile, confira as 6 páginas e gere o `latexdiff` contra `revision/original/main.tex`.

**Pare e mostre** o PDF, o PDF do diff e a contagem de páginas.

## Fase F: vídeo e documentos

- Grave o vídeo pelo roteiro com `live_deck.py`. Junte o MP4 anotado e o CSV em `video/`, fora do git se
  passar de 50 MB.
- Escreva `revision/response_to_reviewers.md` (em inglês), ou atualize, se já existir. Diga como a linha nova responde a cada
  comentário M1 a M8 e o que ficou como limitação.

---

## Decisões da Aline

| ID | Decisão | Quando perguntar |
|----|---------|------------------|
| D1 | Modelo de ruído principal da Seção III (`PHASE1_REPORT.md`) | Início da Fase A |
| D2 | Limiar de pose usável em deg e mm (tolerância de pouso do Hydrone) | Início da Fase A |
| D3 | Título | Fase E |
| D4 | Limiares dos gates da Seção III | Início da Fase A |
| D5 | O que cortar ou mover para caber em 6 páginas | Fim da Fase E |
| D6 | Renomear o repositório ou criar release com DOI (a Aline faz) | Fase E |
| D7 | Variante de covariância do deque: σ̂ online, σ fixo inflado ou combinação | Fim da Fase D |
| D8 | Limiares dos gates do deque | Fim da Fase D |
| D9 | Amplitude e período do balanço (valores do Whiteboat, se houver) | Antes da Fase C |

## Entregáveis

- Branch `deck5`
- `src/deck/`, `scripts/deck/`, `tests/test_deck*.py`
- `calib/deck5/`, `results/deck5/`, `figures/deck5/`, `paper/numbers_deck.tex`
- `scripts/deck/live_deck.py`, `video/ROTEIRO_DECK5.md` e o vídeo gravado
- `.tex` revisado, PDF e PDF do `latexdiff`
- `revision/response_to_reviewers.md`
