# Revisão de 17/12/2026: relatório

Branch `revisao-2026-12-17`, criado a partir de `deck5`. Linha de base em `revisao/baseline.pdf` (6 páginas) e
`revisao/baseline.tex`. PDF final em `paper/landing.pdf` (6 páginas, a última quase cheia). Diferenças marcadas em
`revisao/antes_depois.pdf` (7 páginas por causa da marcação). Tabelas e figuras ficaram fora da marcação, porque o
latexdiff quebra dentro delas.

**Compilação.** Este computador não tem `latexmk` nem `pdflatex`. Compilei com o tectonic, a partir do pacote
`paper/overleaf_landing.zip` (gerado por `scripts/deck/18_overleaf.py landing`), com um clone do Times. No Overleaf o
pdfLaTeX usa o Times de verdade, então a quebra de linha pode mudar um pouco.

**Limite de páginas.** Não achei limite no template, no README nem no `.tex`. Usei 6 páginas, como pedido.

**Estilo.** A skill `meu-estilo-escrita-cientifica` não estava sincronizada. Usei o texto que você colou e o salvei
como skill local em `~/.claude/skills/meu-estilo-escrita-cientifica/SKILL.md`. A linha pedida foi acrescentada ao fim de
`~/.claude/CLAUDE.md`.

## Comentários

| ID | Status | O que mudou | Commit |
|---|---|---|---|
| C01 | feito | Título sem o subtítulo. O `.tex` não tem `pdftitle` (não usa hyperref). | ff570ef |
| C04 | feito, **a confirmar** | "Hybrid Unmanned Aerial Underwater Vehicle (HUAUV)" no abstract e na Introdução. "Unmanned Aerial Vehicle (UAV)" e "Unmanned Surface Vehicle (USV)" na Introdução. | 7245294 |
| C06 | feito | "We measure the heights at which each marker size is detected and derive what the landing requires from that size." | 3f921ea |
| C11 | feito | "...a working tolerance for the safe landing of the Hydrone." | 832d3df |
| C02 | feito, **leia** | O 1º parágrafo foi reescrito para o que as fontes sustentam (ver Referências). | 459fcb7 |
| C03 | feito | A frase agora descreve o que [1] e [3] fazem com a pose. | 459fcb7 |
| C05 | não inserido, **decisão sua** | Ver "Pontos para a Aline decidir". | |
| C07 | feito | A descrição bate com o artigo, com um ajuste: "over a set of markers seen in multiple views". A entrada bib confere (DOI 10.1109/ICRA40945.2020.9196902, pp. 9680–9686). | ea5b84d |
| C08 | feito | A Seção III abre citando a Fig. 1(b). O float vem depois dessa frase. | 33c690a |
| C09 | feito | A Table I virou Table III e aparece depois da citação. | 33c690a |
| C10 | feito | Nova Table I das gravações: ID, condição, gravações, tempo, quadros, referência (%), exposição e papel. Inclui a D9. | 34b3ac3 |
| C12 | feito | Sumário novo (abaixo). O protocolo saiu dos resultados. | 33c690a |
| C13 | feito | A Fig. 2 aparece na página 4. A primeira citação está na página 3. | 33c690a |
| C14, C15 | feito | A faixa da Fig. 3 vai do quadro mais alto (1.63 m) ao mais baixo (0.13 m), com 1.30, 0.80, 0.50 e 0.28 m no meio. As fotos ocupam a largura toda, e o eixo de (a) vai até 1.6 m. Legenda atualizada. | 9ab902c |
| C16 | feito | Fig. 4(d): altura em preto, balanço em roxo (#7b4fb0), sombreado em cinza claro. Nenhuma das três cores repete uma série de (a) a (c). A mudança no script está no commit de C14 e C15, por ser o mesmo arquivo. | 98d73bb |
| C17 | feito | Nova tabela de alvos por câmera a 10 m e nova Fig. 5, com o erro dos time stamps e a altura da última pose. A Fig. 3 ficou maior. | 1623580 |

### Ordem dos floats

O script `revisao/float_order.py` lê o PDF com `pdftotext -bbox-layout`. Ele compara a primeira menção de cada float
com a sua legenda, na ordem página, coluna, y. Foi rodado depois da Fase 3 e de novo no PDF final, e todos os floats
passaram.

Para isso entrou o pacote `flafter`, que impede um float de subir para antes do ponto em que foi definido.
`dbltopnumber` e `dbltopfraction` foram aumentados. Sem `[H]` e sem `\FloatBarrier`.

**Distâncias que ficaram.** A ordem está certa, mas três floats ficam longe da citação:

- A Fig. 3 é citada na página 3 e aparece na página 5. A Fig. 2 ocupa o topo da página 4, e as duas não cabem juntas.
- A Fig. 5 é citada na página 4 e aparece na página 6.
- A Table VI (câmeras) é citada na página 4 e aparece na página 6.

Uma Fig. 2 mais baixa resolveria a primeira distância.

## Sumário novo (C12)

I. Introduction. II. Related Work. III. A Deck That Checks Its Own Pose (método do estimador).
IV. Experimental Setup: A. Bench test (alvo, câmera, calibração, Table I, referência, pose usável, NEES, os dois testes
extras); B. Reach of the target (imagens reduzidas, descidas à mão); C. Simulated landings (modelo, regra de confiança,
fatores variados).
V. Results: A. What the five markers give; B. From how far and how close; C. Simulated landings.
VI. Requirements and Limits. VII. Conclusion.

Frases de protocolo que saíram dos resultados:

- o alvo emulado pelos cantos externos;
- o marcador deslocado 5 px na D2;
- a redução das imagens e o limite de 2% da distância;
- as cinco descidas à mão;
- a compensação do atraso;
- os marcadores escondidos abaixo de uma altura;
- as lentes comparadas a 10 m.

Para separar método de resultado, entraram três frases de transição:

- "Two further tests used the same frames."
- "The detected markers were counted by height over the deck."
- "Each factor was then varied for the deck of five from 5 m in the moderate sea."

Os números são os mesmos de antes. Confirmei por script que nenhuma macro de número sumiu do bloco movido.

## Fontes dos números novos

Todos os números entram por macro em `paper/numbers_deck.tex`, gerado por `.venv/bin/python scripts/deck/16_numbers.py`.

| Onde | Macros | Arquivo |
|---|---|---|
| Table I, gravações por cena | `\recD*Takes`, `\recD*Seconds`, `\recD*Frames`, `\recD*Reference`, `\recD*Exposure` | `results/deck5/quality.csv` |
| Table I, D9 | `\descSeconds`, `\descFrames`, `\descExposure` | `results/deck5/descent.json`; exposição no log `data/raw/D9_take01.json` (15 ms) |
| Table VI, câmeras | `\cam{Bench,Full,Four}{Small,Large,Deck,Double,Nested}Ten` | `results/deck5/requirements.csv`, teste `camera` |
| Texto e Fig. 5a, erro dos stamps 0.20 s | `\stampThree` | `results/deck5/requirements.csv`, teste `stamp` |
| Texto e Fig. 5b, mar agitado | `\blindRoughMin`, `\blindRoughMax` (54.5 e 58.0) | `results/deck5/requirements.csv`, teste `blind` |
| Fig. 3, alturas das fotos | 1.63 e 0.13 m (maior e menor altura com pose do deque na última descida) | `data/proc/deck5/descent/D9_take01.parquet`, por `scripts/deck/24_landing_figures.py` |

Figuras regeneradas com `.venv/bin/python scripts/deck/24_landing_figures.py`. Nenhuma simulação nova foi rodada.

## Referências adicionadas

| Chave | DOI | Frase citada | Trecho do resumo que a sustenta |
|---|---|---|---|
| `tusl2020` | 10.1177/1555343420948720 | "A helicopter pilot landing on a ship relies on external visual cues, in particular in the last phases of the landing." | "our findings suggest that external visual cueing is vital for a successful landing, in particular during the last phases of landing" |
| `thomas2023` | 10.1038/s41598-022-26770-2 | "The pilot must also judge whether the heave of the deck allows a safe touchdown, and when to start it." | "helicopter pilots must make sure that the helicopter can develop sufficient lift to be able to safely touchdown"; "the display of the optimal time for initiating the landing" |

Os metadados vieram do Crossref, e o resumo de Thomas et al. também foi lido no PubMed Central. Tušl et al. foi
conferido só pelo resumo, porque o site da SAGE bloqueou o acesso. Thomas et al. testaram participantes sem experiência
de pilotagem, num simulador. Por isso a frase fala do que o piloto precisa julgar, e não do que pilotos fazem na
prática.

**C03.** Nenhuma referência nova. Conferi o que [1] e [3] fazem com a pose:

- Polvara et al. [1], Seção 3.5, Algoritmo 1: enquanto o marcador está visível, a pose vai direto para o controlador. O
  EKF só entra quando o marcador some, e o artigo não diz como define a matriz R_k.
- Falanga et al. [3], Seção II-C: as detecções do alvo corrigem um EKF, e o texto não deriva uma incerteza por detecção.

Báča et al. [2] continua citado só na frase geral, porque não consegui ler o texto completo.

Avaliei uma revisão recente, Semerikov et al. (J. Intell. Robot. Syst. 111, 115, 2025, DOI
10.1007/s10846-025-02314-4). Ela não entrou, porque não consegui ler o texto para confirmar a frase.

Nenhuma macro `\refneeded` foi necessária, então ela não foi definida.

## Verificação (Fase 6)

- Compila sem erro. Não há referência nem citação indefinida, nem overfull box. Restam 3 underfull boxes, sem efeito
  visível.
- O script de ordem dos floats passa no PDF final.
- No diff não há travessão em prosa nem palavra ou clichê da lista proibida. Os dois-pontos em prosa continuam 0.
- O PDF final tem 6 páginas.

## Pontos para a Aline decidir

1. **C04.** Li as letras H, U, A, U, V como pedido de iniciais maiúsculas na expansão. O uso IEEE mais comum é em
   minúsculas ("hybrid unmanned aerial underwater vehicle (HUAUV)"). Se não era isso, o commit 7245294 pode ser
   revertido sozinho.
2. **C01 e a sigla.** O título que você definiu diz "Hybrid Aerial Underwater Vehicle", sem "Unmanned". O texto expande
   HUAUV com "Unmanned". Quer "Unmanned" também no título?
3. **C05, carros da Google/Waymo.** Não inseri. O Related Work trata de marcadores e de pouso, e nenhuma frase dele
   afirma algo que uma fonte da Waymo sustente de forma específica. A ideia mais próxima, conferir a medida antes de
   agir, já tem fonte: Li e Waslander [18], monitoramento de integridade em localização visual. As fontes da Waymo sobre
   segurança são relatórios da empresa. Elas tratam de metodologia de segurança do sistema inteiro, não da confiança em
   cada medida. Se quiser a analogia, ela cabe melhor na Introdução e pede uma fonte revisada por pares.
4. **C02.** O parágrafo de abertura mudou de sentido. Antes, o piloto "olhava de novo e esperava a cena assentar", e
   nenhuma das fontes que achei sustenta isso. Agora ele fala de pistas visuais e do momento do toque. Confira se o
   tom continua o seu.
5. **Distâncias dos floats.** Para aproximar a Fig. 3 da citação, a Fig. 2 precisaria ficar mais baixa (menos altura
   nos gráficos de erro). Faço se você quiser.
6. **Fig. 3.** As fotos a 1.63 e 1.30 m mostram o chão em volta do alvo, sem pessoas.
7. **`flafter`.** O pacote entrou no preâmbulo. Confira se o template do evento aceita pacotes extras.
