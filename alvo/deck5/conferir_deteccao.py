#!/usr/bin/env python3
"""Confere, em imagens sintéticas, se o deque de 5 ArUcos e a referência ChArUco são detectados.

Renderiza a página com a câmera de calib/camera.yaml (sem distorção) em várias distâncias,
inclinações e borrões de movimento, detecta os marcadores do deque e os cantos ChArUco válidos,
e mede o erro dos cantos contra a projeção exata. Também estima a pose do deque com os 20 cantos
dos 5 marcadores e com o marcador central sozinho, para comparar a ambiguidade e o erro.

É uma checagem do desenho do alvo antes de imprimir, não um resultado do artigo.

Uso: python3 conferir_deteccao.py [--formato 2xA4]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import gerar_deck as gd  # noqa: E402

PX_POR_MM = 8.0                       # resolução da página renderizada (5.6x a da câmera a 1 m)
RNG = np.random.default_rng(0)
IDS = set(gd.IDS_DEQUE.values())


def camera():
    c = yaml.safe_load((AQUI.parents[1] / "calib/camera.yaml").read_text(encoding="utf-8"))
    return np.array(c["K"], float), (c["image_width"], c["image_height"])


def pose_de_vista(distancia_mm, inclinacao_deg, azimute_deg):
    """Deque no centro da imagem, a uma distância, inclinado em torno de um eixo no plano."""
    eixo = np.array([np.cos(np.radians(azimute_deg)), np.sin(np.radians(azimute_deg)), 0.0])
    R = cv2.Rodrigues(eixo * np.radians(inclinacao_deg))[0]
    return R, np.array([0.0, 0.0, distancia_mm])


def renderizar(pagina, geo, K, tamanho, R, t, borrao_px):
    """Imagem da câmera: homografia da página para a imagem, borrão de movimento e ruído."""
    x0, y0 = geo["origem_do_alvo_no_referencial_do_deque_mm"][:2]
    S = np.array([[1 / PX_POR_MM, 0, x0], [0, 1 / PX_POR_MM, y0], [0, 0, 1]])   # pixel da página -> mm
    Hplano = K @ np.column_stack([R[:, 0], R[:, 1], t])                       # mm no plano -> imagem
    fator = PX_POR_MM / (K[0, 0] / t[2])                  # pixels da página por pixel da câmera
    fonte = cv2.GaussianBlur(np.asarray(pagina), (0, 0), 0.45 * fator)   # evita serrilhado na redução
    img = cv2.warpPerspective(fonte, Hplano @ S, tamanho, flags=cv2.INTER_LINEAR, borderValue=128)
    if borrao_px > 0:
        k = np.zeros((int(2 * borrao_px) + 1,) * 2, np.float32)
        k[k.shape[0] // 2, :] = 1.0
        img = cv2.filter2D(img, -1, k / k.sum())
    img = img.astype(np.float32) * 0.8 + 25 + RNG.normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def projetar(pontos, R, t, K):
    p = (K @ (R @ np.asarray(pontos, float).T + t[:, None])).T
    return p[:, :2] / p[:, 2:]


def detectar(img, geo):
    deque_dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, geo["deque"]["dicionario"]))
    ref_dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, geo["referencia"]["dicionario"]))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    cantos, ids, _ = cv2.aruco.ArucoDetector(deque_dic, params).detectMarkers(img)
    achados = [] if ids is None else [(int(i), c.reshape(4, 2)) for c, i in zip(cantos, ids.ravel())]
    deque = {i: c for i, c in achados if i in IDS}
    falsos = sum(i not in IDS and i not in geo["referencia"]["ids"] for i, _ in achados)
    ref = geo["referencia"]
    board = cv2.aruco.CharucoBoard(tuple(ref["casas"]), ref["casa_mm"], ref["marcador_mm"], ref_dic,
                                  np.array(ref["ids"], np.int32))
    cc, ci, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(img)
    validos = set(ref["cantos_referencia_validos"])
    charuco = {} if ci is None else {int(i): c.ravel() for c, i in zip(cc, ci.ravel()) if int(i) in validos}
    return deque, charuco, falsos


def pose_pnp(pontos, imagem, K):
    ok, rvec, tvec = cv2.solvePnP(np.asarray(pontos, float), np.asarray(imagem, float), K, None,
                                  flags=cv2.SOLVEPNP_IPPE if len(pontos) == 4 else cv2.SOLVEPNP_ITERATIVE)
    return cv2.Rodrigues(rvec)[0], tvec.ravel()


def ambiguidade(pontos, imagem, K):
    """Razão entre os erros de reprojeção das duas soluções do IPPE (maior = menos ambíguo)."""
    n, _, _, erros = cv2.solvePnPGeneric(np.asarray(pontos, float), np.asarray(imagem, float), K, None,
                                         flags=cv2.SOLVEPNP_IPPE)
    e = np.sort(np.ravel(erros)[:n])
    return float(e[1] / max(e[0], 1e-9)) if n > 1 else np.inf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--formato", default="2xA4", choices=sorted(gd.FORMATOS))
    a = ap.parse_args()
    gd.DPI, gd.MM = PX_POR_MM * 25.4, PX_POR_MM
    pagina, geo = gd.desenhar(a.formato)
    K, tamanho = camera()
    marcadores = {m["id"]: np.array(m["cantos_mm"]) for m in geo["deque"]["marcadores"].values()}
    ref_pts = np.array(geo["referencia"]["cantos_mm"])
    todos = np.vstack([marcadores[i] for i in sorted(marcadores)])

    print(f"{a.formato}: dist(m) incl(deg) borrão(px) | deque detectados (+ ids fora do deque) | ChArUco válidos | "
          f"erro canto deque / ChArUco (px) | razão IPPE do centro | rot. centro / deque (deg)")
    for dist in (800, 1200, 1700, 2500):
        for incl in (0, 30, 50, 65):
            for borrao in (0, 2, 4):
                R, t = pose_de_vista(dist, incl, 30.0)
                img = renderizar(pagina, geo, K, tamanho, R, t, borrao)
                deque, charuco, falsos = detectar(img, geo)
                e_deque = [np.abs(c - projetar(marcadores[i], R, t, K)).max() for i, c in deque.items()]
                e_ref = [np.abs(c - projetar(ref_pts[[i]], R, t, K)[0]).max() for i, c in charuco.items()]
                linha = (f"  {dist / 1000:.1f} {incl:3d} {borrao:2d} | {len(deque)}/5 +{falsos} falsos "
                         f"| {len(charuco):2d}/{len(geo['referencia']['cantos_referencia_validos'])} | "
                         f"{max(e_deque, default=np.nan):.2f} / {max(e_ref, default=np.nan):.2f}")
                if 4 in deque and len(deque) == 5:
                    img_todos = np.vstack([deque[i] for i in sorted(deque)])
                    rc = ambiguidade(marcadores[4], deque[4], K)
                    Rc, _ = pose_pnp(marcadores[4], deque[4], K)
                    Rd, _ = pose_pnp(todos, img_todos, K)
                    erro = lambda Re: np.degrees(np.linalg.norm(cv2.Rodrigues(Re @ R.T)[0]))
                    linha += f" | {rc:7.1f} | {erro(Rc):.2f} / {erro(Rd):.2f}"
                print(linha)


if __name__ == "__main__":
    main()
