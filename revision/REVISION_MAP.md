# REVISION_MAP: Fase 0 (inventário, sem alterar nada)

Repositório de trabalho: `alinetimm/marker-pose-covariance`, branch `revision-1`, criada a partir de
`main` (62e5d5c, 6 dez.). O PDF cita `alinetimm/Robot_Perception_Exercise`. Os dois repositórios têm o
mesmo pipeline central e os mesmos `results/*.json`. O `marker-pose-covariance` tem a mais
`scripts/08_checks.py`, `src/checks.py` e `paper/numbers_checks.tex`. Nenhum script, resultado ou
figura foi alterado.

## 0. Estado da base (atualizado em 15 dez., depois da chegada dos dados)

1. **Os dados estão completos** em `data/raw` (fora do git): 298 fotos de `E0_stills`, E1 a E5 e os `.csv`.
   As contagens de quadros de E1, Far, E2, E3 e E5 são as da Tabela I.
2. **O `.tex`, o `.bib`, o `numbers.tex` e o `numbers_checks.tex` do PDF** estão em `revision/original/`.
   Juntos, definem todas as macros do artigo. São a fonte da coluna `old` de `numbers_old_new.csv` e o
   gabarito das análises a reescrever. Os scripts que os geraram não estão nesta máquina.
3. **O código que gerou o PDF não está no repositório.** Faltam as análises por trás dessas macros:
   pseudo-marcador (`\ppScatter`), reposição do marcador (`\plShiftMm`), cantos correlacionados
   (`\ecEtwo`), máxima verossimilhança (`\mlBase`), bootstrap em blocos (`\btSpeedEtwoLow`), 6F(6,2)
   (`\rfMedian`) e opções de refinamento de cantos (`\crEdgesLow`). `08_checks.py` cobre parte do
   rolling shutter e da ambiguidade, com macros `\chk...` de outros nomes.
4. **A base foi reproduzida.** O pipeline do repositório, rodado sem alterações numa cópia:
   - calibração: 156 fotos, RMS 0.2213 px, K igual até a terceira casa, dobras com 0.218 a 0.243 px;
   - `sigma.json` e `nees.json`: nenhuma entrada difere mais de 0.4%;
   - `checks.json`: 6 de 746 entradas diferem mais de 1%, com máximo de 2%.

   Falta no repositório o refinamento Levenberg-Marquardt depois do IPPE, descrito no artigo. Com ele, o
   fator vai a 3.97, o modelo de velocidade a σ0 = 0.33 px e c = 0.07, e a Tabela I do PDF se reproduz:

   | Com LM | Erro (deg / mm) | Fixed | Residual | Effective | Speed | ANEES | In 95% |
   |---|---|---|---|---|---|---|---|
   | E1 | 0.54 / 2.2 | 84.3 | 80.4 | 5.3 | 5.3 | 9.1 | 75 |
   | Far | 2.17 / 9.1 | 185.4 | 88.9 | 11.8 | 12.0 | 27.6 | 54 |
   | E2 | 0.47 / 1.4 | 95.3 | 36.3 | 10.4 | 9.3 | 12.0 | 72 |
   | E3 | 0.45 / 1.3 | 89.0 | 21.8 | 9.8 | 8.1 | 19.5 | 73 |
   | E5 | 0.31 / 1.0 | 23.4 | 15.0 | 2.6 | 3.0 | 141.4 | 93 |

   Duas células diferem do PDF na última casa: residual de E1 (80.3) e erro de rotação de Far (2.18).
5. **A oclusão não se reproduz por inteiro.** O resultado é determinístico nesta máquina, mas o
   rastreamento "ring" perde 37.8% dos quadros de ajuste contra 33.9% em `results/occlusion.json`. Isso
   muda o Q ajustado e o NEES do ring. A versão do OpenCV é uma causa possível, não confirmada. Com LM só na
   detecção, o ring dá 0.77 deg e 1.75 mm em E2 (PDF: 0.76 e 1.5) e 0.49 deg e 0.74 mm em E5 (PDF: 0.34 e
   1.0). "Hold" dá 7.70 deg e 13.1 mm, como no PDF. A diferença do ring ainda não foi identificada.

### Pontos em que o pedido de revisão não bate com o artigo

- "NEES mediano de 84 a 185 em todas as gravações" deixa E5 de fora. Na Tabela I, E5 tem 23.4 com
  ruído fixo. A faixa das cinco gravações é 23.4 a 185.4. A conclusão de otimismo continua valendo.
- O artigo diz que o σ fixo multiplicado no modelo (c) é "the noise of E1". Em `02_measure_sigma.py` o
  σ do grupo MJPEG junta E1 e Far, e o do VP8 junta E2, E3, E5 e E1_webm, ou seja, as próprias
  gravações de teste. Isso precisa ser dito no texto ou refeito.

## 1. Mapa: Tabela I e Figs. 3 a 6 → script e função

A numeração do PDF não segue os nomes dos arquivos: Fig. 4 = `fig5_tilt`, Fig. 5 = `fig7_speed`.
`fig4_nees` não entra no PDF.

| Item do PDF | Arquivo | Script : função | Origem dos dados | Disponível localmente? |
|---|---|---|---|---|
| Tabela I, Frames, Det. (%) | `numbers.tex` (`\EoneFrames`, `\EoneBoth`, ...) | `06_numbers.py : video_macros` | `nees.json → videos.*.detection` (de `03_nees.py : main`) | sim, versão antiga |
| Tabela I, Duration (s), Dist. (m), Tilt med/max | `\durEone`, `\distEone`, `\tiltMedEone`, `\tiltMaxEone` | **não existe** (só há `\EoneDistance` e `\EoneMaxTilt` em `video_macros`) | `nees.json → error.median_distance_mm, max_tilt_deg` | parcial |
| Tabela I, Median error deg/mm | `\EoneRot`, `\EoneTrans` | `06_numbers.py : video_macros` | `03_nees.py : main`, `error.median_rot_deg/trans_mm` | sim, versão antiga |
| Tabela I, Median NEES Fixed/Residual/Effective/Speed | `\EoneMedianFixed` ... | `06_numbers.py : video_macros` | `03_nees.py : frame_nees` + `summarise` | sim, versão antiga |
| Tabela I, ANEES e In 95% (speed) | `\EoneAneesSpeed`, `\EoneInsideSpeed` | `06_numbers.py : video_macros` | idem | sim, versão antiga |
| σ fixo (0.09 / 0.13 px), σ do tabuleiro | `\sigmaMarkerMjpg` ... | `06_numbers.py : sigma_macros` | `02_measure_sigma.py : difference_scale` | sim |
| Fator 3.97, σ0, c | `\sigmaFactor`, `\speedBase`, `\speedGain` | `06_numbers.py : sigma_macros` | `03_nees.py : main` + `covariance.fit_speed_sigma` | sim, versão antiga (4.00) |
| Fig. 3 (erro no tempo, E2) | `fig3_error_time` | `05_figures.py : error_over_time` | `data/proc/nees/E2.parquet` | sim, reprocessado em 15 dez. |
| Fig. 4 (inclinação, 3 painéis) | `fig5_tilt` | `05_figures.py : tilt` | `data/proc/nees/*.parquet`, colunas `err_rot_deg`, `nees_speed`, `second_closer` | sim, reprocessado em 15 dez. |
| Fig. 5 (NEES × velocidade) | `fig7_speed` | `05_figures.py : speed` | `data/proc/nees/{E2,E3,E5}.parquet` | sim, reprocessado em 15 dez. |
| Fig. 6 (oclusão) | `fig6_occlusion` | `05_figures.py : occlusion` | `data/proc/occlusion/` de `04_occlusion.py : run_window` | sim, reprocessado em 15 dez. |
| Números da oclusão (`\occRing...`) | `numbers.tex` | `06_numbers.py` (seção occlusion) | `results/occlusion.json` | sim, versão antiga |

## 2. Respostas 0.a a 0.g

### 0.a Retas das bordas: pixels distorcidos

As retas são ajustadas na imagem crua, em pixels distorcidos. `_reta_da_borda` amostra `gray` com
`cv2.remap` e ajusta a reta por SVD, sem chamar `undistortPoints`:

```python
# alvo/referencia.py, _refinar_pelas_bordas / _reta_da_borda
g = gray.astype(np.float32)                 # imagem crua
...
perfil = cv2.remap(gray, amostras[..., 0]..., cv2.INTER_LINEAR)
...
return np.linalg.svd(borda - centro)[2][1], centro   # reta ajustada em pixels distorcidos
```

A distorção é pequena (k1 = 0.074, k2 = 0.074), mas uma borda reta no mundo vira uma curva na imagem.
A variante "undistort, depois fit" da tarefa 1.2 faz sentido.

### 0.b Cantos do tabuleiro: `findChessboardCornersSB` + `cornerSubPix`

```python
# alvo/referencia.py, cantos_tabuleiro
ok, c = cv2.findChessboardCornersSB(gray, (nx, ny), cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY)
...
c = cv2.cornerSubPix(gray, c, (5, 5), (-1, -1), (EPS + MAX_ITER, 40, 1e-3))
```

O detector do ArUco usa `CORNER_REFINE_SUBPIX`, e depois `_refinar_pelas_bordas` substitui os cantos.

### 0.c Tempo de exposição: não está registrado

- E1 e Far (`.mjpg`) foram gravados com `scripts/record_video.py`. O padrão é
  `--exposure 150` (× 100 µs = 15 ms), aplicado por `lock_controls` via `v4l2-ctl` e conferido na
  leitura. O valor só é impresso no console. O `.csv` de cada gravação guarda apenas `frame,time_s`.
  ```python
  # scripts/record_video.py
  ap.add_argument("--exposure", type=int, default=150, help="exposure_time_absolute, in units of 100 us")
  self.times.write("frame,time_s\n")
  ```
- E2, E3 e E5 (`.webm`, VP8) vieram de outro aplicativo de gravação. Não há registro de exposição.
- Conclusão: o valor usado não está em disco. Vira limitação no texto, ou a Aline confirma se usou o
  padrão.

### 0.d Critério "clean, unambiguous": não usa o tabuleiro

```python
# src/occlusion.py
def trusted_anchor(table, start, back=10, min_ratio=5.0, max_rms=0.5):
    for frame in range(start - 1, start - 1 - back, -1):
        row = table[frame] if frame in table else None
        if row is not None and row["marker_ok"] and row["ippe_ratio"] >= min_ratio and row["m_rms_px"] <= max_rms:
            return frame
    return start - 1
```

O critério usa só o marcador: razão entre os erros de reprojeção das duas soluções do IPPE ≥ 5 e RMS
≤ 0.5 px, procurando até 10 quadros para trás. Ele já é um gate de ambiguidade causal. A tarefa 1.8
não precisa trocar o critério, só declará-lo e avaliá-lo junto dos limiares da 1.7.

Dois pontos de atenção:
- Se nenhum quadro passa, o código usa `start - 1` sem verificar nada. Essa queda silenciosa precisa
  ser contada.
  Contagem com LM: nenhuma das 105 janelas sintéticas nem das 7 oclusões de E5 caiu nesse caso. Sem LM,
  caiu 1 janela de E2.
- O tabuleiro entra em outros pontos da oclusão sintética. Ele posiciona a mancha cinza
  (`true_corners`) e decide quais quadros são pontuados (`if not row["board_ok"]`). Ele não entra na
  escolha da âncora.

### 0.e Segmentação de E1: poses paradas por deriva do tabuleiro

```python
# scripts/02_measure_sigma.py, still_stretches
MAX_DRIFT_PX = 3.0; MIN_STRETCH_S = 2.0; MIN_FRAMES = 20
# trecho máximo em que a média dos 40 cantos do tabuleiro fica a até 3 px do primeiro quadro
```

`results/sigma.json` lista 31 trechos parados em E1, 7 em Far e 1 em E1_webm. Os 31 trechos de E1 batem
com as "31 poses paradas" do artigo. Pela lista de trechos, são 4655 quadros (154.1 s) em E1 e 1746
(58.0 s) em Far. Logo, só cerca de 25% dos 607.4 s de E1 são poses paradas por esse critério.

Quadros de E1 acima de 10 px/quadro, segundo `nees.json` local (versão antiga, com marcador e tabuleiro
detectados): **1187 de 16 408 (7.2%)**. A fração de E1 em movimento, pelo critério de velocidade:
`0–0.3 px` = 6132 quadros (37%), ou seja, 63% dos quadros de E1 têm o marcador andando mais de 0.3 px
por quadro. A frase "E1 holds still poses" do PDF descreve a menor parte da gravação.

### 0.f Quadros por faixa (`nees.json` local, versão antiga; quadros com marcador e tabuleiro)

As faixas de velocidade desta tabela são as de `SPEED_BINS` em `03_nees.py`.

| Gravação | 0–0.3 | 0.3–1 | 1–3 | 3–10 | ≥10 px/quadro | Total |
|---|---|---|---|---|---|---|
| E1 | 6132 | 3093 | 3286 | 2710 | 1187 | 16 408 |
| Far | 2416 | 1347 | 526 | 478 | 224 | 4991 |
| E2 | 7 | 209 | 491 | 367 | 35 | 1109 |
| E3 | 60 | 276 | 496 | 470 | 84 | 1386 |
| E5 | 98 | 173 | 96 | 69 | 38 | 474 |

O PDF dá 35 e 84 quadros acima de 10 px/quadro em E2 e E3. Os números locais batem com isso.

As faixas de inclinação em `nees.json` (0–15, 15–30, 30–45, 45–60, 60–90) não são as da Fig. 4
(faixas de 10°, mínimo de 30 quadros).

| Gravação | 0–15° | 15–30° | 30–45° | 45–60° | 60–90° |
|---|---|---|---|---|---|
| E1 | 8514 | 4314 | 990 | 2590 | 0 |
| Far | 4664 | 306 | 17 | 3 | 1 |
| E2 | 342 | 515 | 229 | 23 | 0 |
| E3 | 468 | 240 | 198 | 377 | 103 |
| E5 | 0 | 468 | 5 | 1 | 0 |

Com o mínimo de 30 quadros por faixa, Far só entra na Fig. 4 abaixo de 30°. Isso limita o pedido de
"incluir Far nos três painéis".

Faixas exatas da Fig. 5 (px/quadro), lidas dos parquets disponíveis. A figura junta as três gravações:

| Gravação | 0–0.3 | 0.3–0.6 | 0.6–1 | 1–2 | 2–3 | 3–5 | 5–10 | 10–20 | 20–60 |
|---|---|---|---|---|---|---|---|---|---|
| E2 | 7 | 67 | 142 | 277 | 214 | 263 | 104 | 29 | 6 |
| E3 | 60 | 126 | 150 | 285 | 211 | 272 | 198 | 71 | 13 |
| E5 | 98 | 87 | 86 | 69 | 27 | 35 | 34 | 17 | 21 |
| Total | 165 | 280 | 378 | 631 | 452 | 570 | 336 | 117 | 40 |

Faixas de 10° da legenda da Fig. 4 de todas as gravações:

| Gravação | 0–10 | 10–20 | 20–30 | 30–40 | 40–50 | 50–60 | 60–70 |
|---|---|---|---|---|---|---|---|
| E1 | 2434 | 10036 | 358 | 651 | 1207 | 1722 | 0 |
| Far | 4251 | 586 | 134 | 16 | 2 | 2 | 1 |
| E2 | 138 | 389 | 330 | 176 | 76 | 0 | 0 |
| E3 | 192 | 356 | 160 | 126 | 259 | 190 | 103 |
| E5 | 0 | 392 | 76 | 3 | 3 | 0 | 0 |

O `05_figures.py` local usa faixas de 15° (`TILT_EDGES`), e a legenda do PDF diz 10°. É mais um sinal
de que o PDF saiu de outra versão do código.

Detecções do marcador sem o tabuleiro (base da tarefa 1.3): E1 683, Far 472, E2 37, E3 166, E5 2. Em
E2 esses 37 quadros têm velocidade mediana de 4.3 px/quadro, com máximo de 6.9.

### 0.g Calibrações da validação cruzada: não existem em disco

```python
# calib/calibrate.py, cross_validate
for k in range(FOLDS):
    test_ids = set(order[k::FOLDS].tolist())
    ...
return {"sd": np.std(params, axis=0), "held_out": held_out, ...}
```

Só o desvio dos parâmetros e o erro em fotos fora do ajuste são guardados (`camera.yaml → validation`,
`relatorio.md`). Os cinco K e as cinco distorções não são escritos. As dobras saem de
`order[k::FOLDS]` com semente fixa. As 156 fotos estão em `data/raw/E0_stills`, e o ajuste reproduz os
erros originais das dobras. As cinco calibrações podem ser regeradas na tarefa 1.1.

## 3. O que a Fase 1 precisa

1. Incluir o LM no pipeline antes de qualquer reanálise.
2. Reescrever as análises do item 0.3, caso os scripts do PDF não apareçam. Critério de aceite:
   reproduzir o número do PDF antes de mudar o método.
3. Achar a diferença do código de oclusão (item 0.5).

Ambiente: Python 3.10. O `venv` não funciona por falta do pacote `python3-venv`. Um `pip install --target`
com OpenCV 5.1.0 funciona e foi usado aqui. Não há LaTeX (`pdflatex`, `latexdiff`), necessário na Fase 3.
