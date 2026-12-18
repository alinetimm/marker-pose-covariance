# Artigo em torno do pouso (17 de dezembro de 2026)

| Entregável | Arquivo |
|---|---|
| Artigo novo, 6 páginas | `paper/landing.tex`, `paper/landing.pdf` |
| Versão anterior, guardada | `paper/deck5.tex`, `paper/deck5.pdf` |
| Exigências do pouso, 118 casos | `scripts/deck/22_requirements.py` → `results/deck5/requirements.csv` |
| Análise da descida D9 | `scripts/deck/23_descent.py` → `results/deck5/descent.json` |
| Figuras novas | `scripts/deck/24_landing_figures.py` → `reach` e `requirements` |
| Pacote para o Overleaf (fora do git) | `python scripts/deck/18_overleaf.py landing` |

## O que mudou no texto

- A pergunta passou a ser o que o alvo, a câmera e a conexão precisam cumprir para o pouso.
- O estudo de um marcador virou uma frase na Seção III. Saíram a Tabela I, as figuras `one_marker`, `speed` e `visible`, a tabela de
  marcadores deslocados, o filtro e a comparação de cantos.
- Entraram a distância emulada, a descida gravada, os pousos simulados e uma tabela de exigências.

## Descida (D9)

Os percentuais usam a altura sobre o plano do convés. A primeira conferência usava a profundidade até o centro, por isso os valores
perto do alvo mudaram um pouco (entre 25 e 30 cm, de 78% para 85%). Essa gravação não tem referência perto do alvo: ela diz se houve detecção, não o erro.

## Testes feitos para responder a um revisor

- **Atraso sem correção:** com metade do ganho do controle, 79.0% de pousos bons a 0.27 s, mas 92.5% sem atraso.
- **Correção imperfeita:** com 0.07 s de erro, 99.0%. Com 0.13 s, 82.0%.
- **Fim do pouso sem ver o alvo:** 98.0% abaixo de 0.4 m, 96.5% abaixo de 0.5 m e 94.5% abaixo de 0.6 m.

## Decisões para a Aline

1. Título (há outros dois no `.tex`).
2. Se 15° e 20 mm podem ser chamados de tolerância de trabalho do Hydrone.
3. Agradecimentos: a frase diz que você revisou o código, as figuras e cada afirmação.
4. Fotos de oclusão com o braço e a mão.
5. Nome do repositório ou release com DOI.
6. Ler Kim et al. (2024) e Lv et al. (2024) por inteiro. O texto se apoia nos resumos.
7. Confirmar as 6 páginas no Overleaf com pdfLaTeX.
