#!/usr/bin/env python3
"""Gera o alvo do deque com 5 ArUcos e uma referência ChArUco.

O alvo tem duas partes que não se misturam no processamento:
  - o deque: 5 marcadores ArUco (DICT_4X4_50, ids 0 a 4), um em cada canto e um no centro.
    É o que o algoritmo usa para estimar a pose do deque.
  - a referência: um tabuleiro ChArUco (DICT_4X4_100, ids 5 em diante) que ocupa o resto do alvo.
    Só mede o erro. Os cantos dele são em X, ao contrário dos cantos em L do ArUco, e ele continua
    dando pose quando parte do alvo está coberta, o que o tabuleiro de xadrez antigo não fazia.

Cada marcador do deque fica num "buraco" do ChArUco, com margem branca em volta. Os cantos do
ChArUco que encostam num buraco ou ficam sobre a emenda deixam de valer como referência (lista
"cantos_referencia_validos" no JSON).

Formatos:
  2xA4  (padrão) alvo de 420 x 297 mm montado com duas folhas A4 em retrato, emendadas no meio.
        A emenda cai numa divisa de colunas do ChArUco. O marcador central, que fica sobre a
        emenda, é impresso numa terceira folha, recortado e colado por cima.
  A3    o mesmo alvo numa folha A3 só (para quem tiver gráfica).
  A4    versão reduzida numa folha A4 paisagem (pior na checagem sintética; só de reserva).

Referencial do deque: origem no centro do marcador central, x para a direita, y para baixo,
z entrando na folha, em mm. As posições reais saem da calibração por fotos, que mede a posição
3D de cada canto, como no alvo antigo. Por isso pequenos desalinhamentos da emenda não importam.

Uso:
    python3 gerar_deck.py                  # gera 2xA4, A3 e A4
    python3 gerar_deck.py --formato 2xA4
Imprima em 100% (tamanho real, sem "ajustar à página") e confira a régua de 100 mm.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DPI = 600
MM = DPI / 25.4
A4 = (210.0, 297.0)                          # retrato

# Tamanho do alvo (mm), casa do ChArUco, casas (colunas, linhas), lado do marcador dentro da casa
# do ChArUco, lado dos ArUcos dos cantos e do centro, buracos (casas) dos cantos e do centro, e a
# posição x da emenda entre folhas (None numa folha só).
FORMATOS = {
    "2xA4": {"alvo": (420.0, 297.0), "casa": 30.0, "casas": (12, 9), "charuco_marcador": 24.0,
             "canto": 70.0, "centro": 50.0, "buraco_canto": (3, 3), "buraco_centro": (4, 3),
             "emenda_mm": 210.0},
    "A3": {"alvo": (420.0, 297.0), "casa": 30.0, "casas": (13, 9), "charuco_marcador": 24.0,
           "canto": 70.0, "centro": 50.0, "buraco_canto": (3, 3), "buraco_centro": (3, 3),
           "emenda_mm": None},
    "A4": {"alvo": (297.0, 210.0), "casa": 20.0, "casas": (13, 9), "charuco_marcador": 16.0,
           "canto": 46.0, "centro": 34.0, "buraco_canto": (3, 3), "buraco_centro": (3, 3),
           "emenda_mm": None},
}
DICT_DEQUE, DICT_REF = "DICT_4X4_50", "DICT_4X4_100"   # mesmo desenho de bits; ids separados
IDS_DEQUE = {"TL": 0, "TR": 1, "BR": 2, "BL": 3, "C": 4}   # id 0 é o marcador do estudo anterior
PRIMEIRO_ID_REF = 5                                          # o ChArUco usa os ids 5 em diante
SOBRA_ADESIVO = 10.0                         # margem branca do adesivo central em volta do marcador (mm)
MARGEM_FOLHA = 15.0                          # margem externa de cada folha A4 na montagem 2xA4 (mm)


def px(v):
    return int(round(v * MM))


def fonte(tamanho_mm):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", px(tamanho_mm))
    except OSError:
        return ImageFont.load_default()


def buracos(f):
    """Por marcador: (coluna, linha, largura, altura) do buraco, em casas."""
    nx, ny = f["casas"]
    cw, ch = f["buraco_canto"]
    mw, mh = f["buraco_centro"]
    return {"TL": (0, 0, cw, ch), "TR": (nx - cw, 0, cw, ch), "BR": (nx - cw, ny - ch, cw, ch),
            "BL": (0, ny - ch, cw, ch), "C": ((nx - mw) // 2, (ny - mh) // 2, mw, mh)}


def dentro_de_buraco(i, j, furos):
    return any(a <= i < a + w and b <= j < b + h for a, b, w, h in furos.values())


def cantos_validos(f, x0, furos):
    """Ids dos cantos internos do ChArUco com as 4 casas vizinhas fora dos buracos e fora da emenda."""
    nx, ny = f["casas"]
    validos = []
    for j in range(1, ny):
        for i in range(1, nx):
            vizinhas = [(i - 1, j - 1), (i, j - 1), (i - 1, j), (i, j)]
            na_emenda = f["emenda_mm"] is not None and abs(x0 + i * f["casa"] - f["emenda_mm"]) < 1e-6
            if not na_emenda and not any(dentro_de_buraco(a, b, furos) for a, b in vizinhas):
                validos.append((j - 1) * (nx - 1) + (i - 1))
    return validos


def desenhar(formato, com_centro=True):
    """Alvo inteiro (imagem PIL em DPI, coordenadas do alvo) e a geometria do deque.

    com_centro=False deixa o buraco central em branco, como nas folhas que recebem o adesivo.
    """
    f = FORMATOS[formato]
    W, H = f["alvo"]
    s, (nx, ny) = f["casa"], f["casas"]
    largura, altura = nx * s, ny * s
    x0, y0 = (W - largura) / 2, (H - altura) / 2           # canto externo do ChArUco no alvo
    furos = buracos(f)

    ref_dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT_REF))
    deque_dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT_DEQUE))
    ids_ref = np.arange(PRIMEIRO_ID_REF, PRIMEIRO_ID_REF + nx * ny // 2, dtype=np.int32)
    board = cv2.aruco.CharucoBoard((nx, ny), s, f["charuco_marcador"], ref_dic, ids_ref)
    tabuleiro = board.generateImage((px(largura), px(altura)), marginSize=0, borderBits=1)

    pagina = Image.new("L", (px(W), px(H)), 255)
    pagina.paste(Image.fromarray(tabuleiro), (px(x0), px(y0)))
    d = ImageDraw.Draw(pagina)

    a, b, w, h = furos["C"]
    ox, oy = x0 + (a + w / 2) * s, y0 + (b + h / 2) * s     # referencial do deque: centro do buraco central

    marcadores = {}
    for nome, (a, b, w, h) in furos.items():
        bx, by = x0 + a * s, y0 + b * s
        d.rectangle([px(bx), px(by), px(bx + w * s), px(by + h * s)], fill=255)
        lado = f["centro"] if nome == "C" else f["canto"]
        mx, my = bx + (w * s - lado) / 2, by + (h * s - lado) / 2
        if nome != "C" or com_centro:
            imagem = cv2.aruco.generateImageMarker(deque_dic, IDS_DEQUE[nome], px(lado), borderBits=1)
            pagina.paste(Image.fromarray(imagem), (px(mx), px(my)))
        cantos = [[mx - ox, my - oy, 0.0], [mx + lado - ox, my - oy, 0.0],
                  [mx + lado - ox, my + lado - oy, 0.0], [mx - ox, my + lado - oy, 0.0]]
        marcadores[nome] = {"id": IDS_DEQUE[nome], "lado_mm": lado, "cantos_mm": cantos,
                            "margem_branca_mm": [(w * s - lado) / 2, (h * s - lado) / 2]}

    cantos_ref = np.asarray(board.getChessboardCorners(), float)
    cantos_ref[:, 0] += x0 - ox
    cantos_ref[:, 1] += y0 - oy
    validos = cantos_validos(f, x0, furos)

    geo = {
        "unidade": "mm",
        "referencial": "origem no centro do marcador central; x direita, y baixo, z para dentro da folha",
        "formato": formato, "tamanho_alvo_mm": [W, H], "dpi_geracao": DPI, "opencv": cv2.__version__,
        "origem_do_alvo_no_referencial_do_deque_mm": [-ox, -oy, 0.0],
        "deque": {"dicionario": DICT_DEQUE, "ordem_cantos": "TL, TR, BR, BL (mesma do cv2.aruco)",
                  "marcadores": marcadores},
        "referencia": {"tipo": "ChArUco", "dicionario": DICT_REF, "casas": [nx, ny], "casa_mm": s,
                       "marcador_mm": f["charuco_marcador"], "ids": ids_ref.tolist(),
                       "origem_do_board_no_referencial_do_deque_mm": [x0 - ox, y0 - oy, 0.0],
                       "cantos_mm": cantos_ref.tolist(), "cantos_referencia_validos": validos},
    }
    if f["emenda_mm"] is not None:
        geo["montagem"] = {"folhas": "duas A4 em retrato, emenda vertical",
                           "emenda_x_no_referencial_do_deque_mm": f["emenda_mm"] - ox,
                           "adesivo_central_mm": f["centro"] + 2 * SOBRA_ADESIVO}
    return pagina, geo


def regua(d, x, y, texto):
    """Régua de 100 mm com legenda, em coordenadas da folha (mm)."""
    d.line([px(x), px(y), px(x + 100.0), px(y)], fill=0, width=px(0.4))
    for k in range(11):
        xk = x + 10.0 * k
        d.line([px(xk), px(y - (2 if k % 5 else 3.5)), px(xk), px(y)], fill=0, width=px(0.3))
    d.text((px(x), px(y + 1.2)), texto, fill=0, font=fonte(2.4))


def marcas_de_emenda(d, x, altura_alvo_mm, y0_board, y1_board):
    """Traços nas margens de cima e de baixo, na linha da emenda (fora do tabuleiro)."""
    for ya, yb in ((y0_board - 8.0, y0_board - 1.5), (y1_board + 1.5, y1_board + 8.0)):
        d.line([px(x), px(ya), px(x), px(yb)], fill=0, width=px(0.25))


def folhas_2xA4(pasta):
    """Folha esquerda, folha direita e folha do adesivo central, prontas para imprimir em A4."""
    f = FORMATOS["2xA4"]
    pagina, geo = desenhar("2xA4", com_centro=False)
    W, H = f["alvo"]
    e = f["emenda_mm"]
    y0 = (H - f["casas"][1] * f["casa"]) / 2
    y1 = H - y0
    x_ini = e - (A4[0] - MARGEM_FOLHA)                     # x do alvo na borda esquerda da folha esquerda

    # Folha esquerda: mostra o alvo de x_ini até a emenda; a emenda fica a MARGEM_FOLHA da borda direita.
    esquerda = Image.new("L", (px(A4[0]), px(A4[1])), 255)
    esquerda.paste(pagina.crop((px(x_ini), 0, px(e), px(H))), (0, 0))
    d = ImageDraw.Draw(esquerda)
    corte = A4[0] - MARGEM_FOLHA
    marcas_de_emenda(d, corte, H, y0, y1)
    d.text((px(corte - 60.0), px(y0 - 6.5)), "ESQUERDA: recorte na linha dos traços", fill=0, font=fonte(2.4))
    regua(d, MARGEM_FOLHA + 5.0, y1 + 4.5, "100 mm | deque 5 ArUcos, folha 1 de 3 | imprimir em 100%")

    # Folha direita: mostra o alvo a partir da emenda; a emenda fica a MARGEM_FOLHA da borda esquerda.
    direita = Image.new("L", (px(A4[0]), px(A4[1])), 255)
    direita.paste(pagina.crop((px(e), 0, px(min(W, e + A4[0] - MARGEM_FOLHA)), px(H))), (px(MARGEM_FOLHA), 0))
    d = ImageDraw.Draw(direita)
    marcas_de_emenda(d, MARGEM_FOLHA, H, y0, y1)
    d.text((px(MARGEM_FOLHA + 2.0), px(y0 - 6.5)), "DIREITA: a borda recortada da esquerda encosta nos traços",
           fill=0, font=fonte(2.4))
    regua(d, MARGEM_FOLHA + 20.0, y1 + 4.5, "100 mm | deque 5 ArUcos, folha 2 de 3 | imprimir em 100%")

    # Folha do adesivo: duas cópias do marcador central (uma de reserva), com marcas de corte.
    deque_dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT_DEQUE))
    adesivo = Image.new("L", (px(A4[0]), px(A4[1])), 255)
    d = ImageDraw.Draw(adesivo)
    lado, total = f["centro"], f["centro"] + 2 * SOBRA_ADESIVO
    for k, cy in enumerate((70.0, 190.0)):
        cx = A4[0] / 2
        marcador = cv2.aruco.generateImageMarker(deque_dic, IDS_DEQUE["C"], px(lado), borderBits=1)
        adesivo.paste(Image.fromarray(marcador), (px(cx - lado / 2), px(cy - lado / 2)))
        for sx in (-1, 1):                                   # marcas de corte nos 4 cantos, por fora
            for sy in (-1, 1):
                qx, qy = cx + sx * total / 2, cy + sy * total / 2
                d.line([px(qx), px(qy + sy * 2.0), px(qx), px(qy + sy * 8.0)], fill=0, width=px(0.25))
                d.line([px(qx + sx * 2.0), px(qy), px(qx + sx * 8.0), px(qy)], fill=0, width=px(0.25))
        d.text((px(cx - total / 2), px(cy + total / 2 + 9.0)),
               f"centro, id {IDS_DEQUE['C']}, {lado:.0f} mm; recortar em {total:.0f} x {total:.0f} mm"
               + (" (reserva)" if k else ""), fill=0, font=fonte(2.4))
    regua(d, MARGEM_FOLHA + 5.0, A4[1] - 12.0, "100 mm | deque 5 ArUcos, folha 3 de 3 | imprimir em 100%")

    for nome, folha in (("1_esquerda", esquerda), ("2_direita", direita), ("3_adesivo_centro", adesivo)):
        folha.save(pasta / f"deck5_2xA4_{nome}.pdf", resolution=DPI)
    return geo


def gerar(formato, pasta):
    pagina, geo = desenhar(formato)
    if formato == "2xA4":
        folhas_2xA4(pasta)
    else:
        d = ImageDraw.Draw(pagina)
        y1 = (geo["tamanho_alvo_mm"][1] + geo["referencia"]["casas"][1] * geo["referencia"]["casa_mm"]) / 2
        regua(d, (geo["tamanho_alvo_mm"][0] - geo["referencia"]["casas"][0] * geo["referencia"]["casa_mm"]) / 2,
              y1 + 4.5, f"100 mm | deque 5 ArUcos, {formato} | imprimir em 100%")
        pagina.save(pasta / f"deck5_{formato}.pdf", resolution=DPI)
    W, H = geo["tamanho_alvo_mm"]
    pagina.resize((px(W) // 6, px(H) // 6), Image.LANCZOS).save(pasta / f"deck5_{formato}_preview.png")
    (pasta / f"geometria_deck5_{formato}.json").write_text(json.dumps(geo, indent=1, ensure_ascii=False),
                                                         encoding="utf-8")
    ref = geo["referencia"]
    centros = np.array([np.mean(m["cantos_mm"], axis=0) for m in geo["deque"]["marcadores"].values()])
    print(f"{formato}: ChArUco {ref['casas'][0]}x{ref['casas'][1]}, {len(ref['cantos_referencia_validos'])} de "
          f"{(ref['casas'][0] - 1) * (ref['casas'][1] - 1)} cantos de referência válidos; centros dos marcadores "
          f"espalhados por {np.ptp(centros[:, 0]):.0f} x {np.ptp(centros[:, 1]):.0f} mm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--formato", choices=sorted(FORMATOS), nargs="*", default=["2xA4", "A3", "A4"])
    a = ap.parse_args()
    pasta = Path(__file__).resolve().parent
    for formato in a.formato:
        gerar(formato, pasta)


if __name__ == "__main__":
    main()
