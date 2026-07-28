"""
src/figure_extraction.py
=========================
ÉTAPE 2 du pipeline : détection et extraction des figures, schémas et courbes,
AVEC leur échelle d'axes et leur légende d'origine.

Pourquoi cette version (v3) ?
-------------------------------
Dans beaucoup de PDF techniques, un graphique est en réalité composé de PLUSIEURS
objets superposés sur la page :
    - une image bitmap (le tracé de la courbe proprement dit), ET/OU des traits
      vectoriels (axes, grille)
    - du TEXTE dessiné séparément par-dessus : les nombres des axes, les unités,
      et la légende ("Figure 5 – Champ électrique en fonction de la distance")

Si on extrait uniquement le bitmap brut (doc.extract_image), on obtient la courbe
SANS les axes ni la légende, car ce sont des objets distincts de la page.

Cette version corrige cela en :
    1. Repérant la zone occupée par l'image/le graphique sur la PAGE (pas le
       bitmap isolé) via page.get_image_rects() et page.get_drawings().
    2. Élargissant légèrement cette zone (FIGURE_PADDING_PT) pour capturer les
       nombres d'axes juste à côté.
    3. Cherchant, juste en dessous (ou au-dessus) de la figure, un texte qui
       ressemble à une légende de figure ("Figure X", "Fig. X", etc.) et en
       l'associant à la figure (stocké en métadonnée + inclus dans le recadrage).
    4. Découpant la zone finale directement depuis le RENDU DE LA PAGE (donc
       image + axes + légende ensemble), pas depuis le bitmap brut.

Les tableaux restent exclus (gérés séparément par pdfplumber, voir chunking.py),
ainsi que les blocs de texte normal (paragraphes), pour éviter les faux positifs
rencontrés dans la version précédente.
"""

import re
import fitz
import pdfplumber
import cv2
import numpy as np
from pathlib import Path

from config import (
    FIGURES_DIR,
    MIN_FIGURE_WIDTH,
    MIN_FIGURE_HEIGHT,
    FIGURE_PADDING_PT,
    CAPTION_SEARCH_MARGIN_PT,
    OCR_FALLBACK_ENABLED,
    TESSERACT_CMD_PATH,
)

# OCR de secours (optionnel) : uniquement utilisé pour les figures dont le texte
# réel du PDF est absent ou trop court (voir _ocr_fallback ci-dessous). Si
# pytesseract ou le binaire Tesseract ne sont pas installés, on désactive
# silencieusement l'OCR plutôt que de faire planter tout le pipeline.
_OCR_AVAILABLE = False
if OCR_FALLBACK_ENABLED:
    try:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD_PATH
        _OCR_AVAILABLE = True
    except ImportError:
        print("⚠️ pytesseract non installé : l'OCR de secours sur les figures est désactivé "
              "(pip install pytesseract --break-system-packages, puis installer Tesseract-OCR).")

# Motifs de légende reconnus (multilingue : français/anglais/allemand), en début de bloc de texte
CAPTION_PATTERN = re.compile(
    r"^\s*(figure|fig\.?|abbildung|abb\.?)\s*\d+", re.IGNORECASE
)

TEXT_OVERLAP_THRESHOLD = 0.35  # au-delà, une zone détectée est considérée "texte", pas figure


# ------------------------------------------------------------------
# Utilitaires géométriques (tous en points PDF, sauf mention contraire)
# ------------------------------------------------------------------

def _rects_close_or_overlap(a: tuple, b: tuple, gap: float = 8.0) -> bool:
    """Vrai si deux rectangles se chevauchent ou sont à moins de `gap` points l'un de l'autre."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (
        ax1 + gap < bx0 or bx1 + gap < ax0 or
        ay1 + gap < by0 or by1 + gap < ay0
    )


def _merge_rect(a: tuple, b: tuple) -> tuple:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return (min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1))


def _cluster_rects(rects: list[tuple], gap: float = 8.0) -> list[tuple]:
    """
    Regroupe des rectangles proches/superposés en rectangles englobants uniques.
    Utilisé pour fusionner les nombreux petits traits vectoriels d'un même
    graphique (axes, grille, courbes) en UNE seule zone de figure cohérente.
    """
    clusters = list(rects)
    changed = True
    while changed:
        changed = False
        new_clusters = []
        used = [False] * len(clusters)
        for i in range(len(clusters)):
            if used[i]:
                continue
            current = clusters[i]
            for j in range(i + 1, len(clusters)):
                if used[j]:
                    continue
                if _rects_close_or_overlap(current, clusters[j], gap):
                    current = _merge_rect(current, clusters[j])
                    used[j] = True
                    changed = True
            new_clusters.append(current)
            used[i] = True
        clusters = new_clusters
    return clusters


def _overlap_ratio(box_a: tuple, box_b: tuple) -> float:
    """Proportion de box_a recouverte par box_b (0.0 à 1.0)."""
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    inter_x0, inter_y0 = max(ax0, bx0), max(ay0, by0)
    inter_x1, inter_y1 = min(ax1, bx1), min(ay1, by1)
    if inter_x1 <= inter_x0 or inter_y1 <= inter_y0:
        return 0.0
    inter_area = (inter_x1 - inter_x0) * (inter_y1 - inter_y0)
    area_a = (ax1 - ax0) * (ay1 - ay0)
    return inter_area / area_a if area_a > 0 else 0.0


def _pad_rect(rect: tuple, padding: float, page_width: float, page_height: float) -> tuple:
    """Élargit un rectangle de `padding` points, sans dépasser les bords de la page."""
    x0, y0, x1, y1 = rect
    return (
        max(0, x0 - padding),
        max(0, y0 - padding),
        min(page_width, x1 + padding),
        min(page_height, y1 + padding),
    )


# ------------------------------------------------------------------
# Récupération des zones de texte / tableaux / candidats figure
# ------------------------------------------------------------------

def _get_text_blocks(page: fitz.Page) -> list[dict]:
    """Retourne les blocs de texte de la page : [{"bbox": (x0,y0,x1,y1), "text": "..."}]."""
    blocks = []
    for b in page.get_text("blocks"):
        x0, y0, x1, y1, text, block_no, block_type = b
        if block_type == 0:
            blocks.append({"bbox": (x0, y0, x1, y1), "text": text.strip()})
    return blocks


def _get_table_boxes(pdf_path: str, page_index: int) -> list[tuple]:
    """Rectangles des tableaux détectés par pdfplumber (en points PDF)."""
    boxes = []
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_index]
        for table in page.find_tables():
            boxes.append(table.bbox)
    return boxes


def _get_candidate_figure_regions(page: fitz.Page) -> list[tuple]:
    """
    Repère les zones candidates pour une figure, à partir de DEUX sources fiables
    fournies directement par PyMuPDF (plutôt que de la détection de contours) :
        - les emplacements des images bitmap intégrées sur cette page
        - les dessins vectoriels (traits, courbes, formes) groupés par proximité
    """
    candidates = []

    # 1. Emplacements des images intégrées (bitmaps) sur la page
    for img in page.get_images(full=True):
        xref = img[0]
        rects = page.get_image_rects(xref)
        for r in rects:
            candidates.append((r.x0, r.y0, r.x1, r.y1))

    # 2. Dessins vectoriels (lignes/courbes/formes), groupés par proximité
    drawing_rects = []
    for d in page.get_drawings():
        r = d["rect"]
        if r.width > 2 and r.height > 2:  # ignorer les micro-segments négligeables
            drawing_rects.append((r.x0, r.y0, r.x1, r.y1))

    clustered = _cluster_rects(drawing_rects, gap=10.0)
    # Ne garder que les clusters de taille raisonnable (pas un simple filet de séparation)
    clustered = [c for c in clustered if (c[2] - c[0]) > 40 and (c[3] - c[1]) > 40]
    candidates.extend(clustered)

    # Fusionner les candidats qui se chevauchent entre eux (image + traits d'axes proches)
    return _cluster_rects(candidates, gap=15.0)


def _find_caption(page_height: float, region: tuple, text_blocks: list[dict]) -> str:
    """
    Cherche, juste en dessous puis juste au-dessus de `region`, un bloc de texte
    qui ressemble à une légende de figure ("Figure 5 – ...", "Fig. 3 :", etc.).
    Retourne le texte de la légende trouvée, ou "" si aucune ne correspond.
    """
    x0, y0, x1, y1 = region

    # 1. Chercher EN DESSOUS de la figure (cas le plus fréquent)
    below_candidates = [
        b for b in text_blocks
        if b["bbox"][1] >= y1 and b["bbox"][1] <= y1 + CAPTION_SEARCH_MARGIN_PT
        and b["bbox"][0] < x1 and b["bbox"][2] > x0  # chevauchement horizontal avec la figure
    ]
    below_candidates.sort(key=lambda b: b["bbox"][1])  # la plus proche d'abord

    for b in below_candidates:
        if CAPTION_PATTERN.match(b["text"]):
            return b["text"]

    # 2. Sinon, chercher AU-DESSUS (certains documents placent le titre avant la figure)
    above_candidates = [
        b for b in text_blocks
        if b["bbox"][3] <= y0 and b["bbox"][3] >= y0 - CAPTION_SEARCH_MARGIN_PT
        and b["bbox"][0] < x1 and b["bbox"][2] > x0
    ]
    above_candidates.sort(key=lambda b: -b["bbox"][3])

    for b in above_candidates:
        if CAPTION_PATTERN.match(b["text"]):
            return b["text"]

    return ""


def _is_mostly_paragraph_text(region: tuple, text_blocks: list[dict], table_boxes: list[tuple]) -> bool:
    """
    Vérifie si la zone candidate correspond en réalité à un simple bloc de texte
    ou à un tableau (faux positif), plutôt qu'à une vraie figure.
    """
    for b in text_blocks:
        if _overlap_ratio(region, b["bbox"]) > TEXT_OVERLAP_THRESHOLD and len(b["text"]) > 80:
            return True
    for t in table_boxes:
        if _overlap_ratio(region, t) > TEXT_OVERLAP_THRESHOLD:
            return True
    return False


def _extract_real_text_in_region(page: fitz.Page, region: tuple) -> str:
    """
    Extrait le texte RÉEL (garanti exact, tel qu'écrit dans le PDF) contenu
    dans la zone d'une figure : nombres d'axes, unités, étiquettes, légende.

    C'est fondamentalement différent d'une lecture par un modèle de vision :
    ce texte vient directement du PDF (un document numérique, pas scanné),
    donc il est fiable à 100%, sans aucun risque d'hallucination. On l'utilise
    ensuite comme contexte imposé au modèle de vision (voir vision_qa.py), pour
    qu'il n'ait plus besoin de "deviner" les valeurs numériques affichées.
    """
    rect = fitz.Rect(*region)
    text = page.get_text("text", clip=rect)
    # Nettoyer : lignes vides multiples, espaces en trop
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def _ocr_fallback(crop_image: np.ndarray) -> str:
    """
    OCR de SECOURS, appliqué uniquement à l'image recadrée d'UNE figure (jamais
    au document entier), et uniquement quand le texte réel du PDF est absent ou
    trop court (voir OCR_MIN_REAL_TEXT_LENGTH dans config.py).

    Utile quand les nombres d'axes/étiquettes d'une figure sont en réalité des
    tracés vectoriels (texte "aplati" en dessin, courant pour les figures
    collées depuis Visio/PowerPoint/CAD) : dans ce cas, PyMuPDF ne peut PAS les
    lire comme texte, car ils n'existent tout simplement pas comme texte dans
    le PDF — l'OCR est alors la seule option pour les récupérer.

    Retourne une chaîne vide si l'OCR n'est pas disponible ou échoue, sans
    jamais faire planter le pipeline (dégradation silencieuse).
    """
    if not _OCR_AVAILABLE:
        return ""
    try:
        # cv2 travaille en BGR, pytesseract/PIL attendent du RGB
        rgb = cv2.cvtColor(crop_image, cv2.COLOR_BGR2RGB)
        text = pytesseract.image_to_string(rgb, lang="eng+fra")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return "\n".join(lines)
    except Exception as e:
        print(f"   ⚠️ OCR de secours échoué sur cette figure : {e}")
        return ""


# ------------------------------------------------------------------
# Fonction principale
# ------------------------------------------------------------------

def extract_all_figures(pdf_path: str, source_name: str, dpi: int = 200) -> list[dict]:
    """
    Détecte chaque figure (image + axes + légende) et la découpe directement
    depuis le RENDU DE LA PAGE, afin de conserver l'échelle des axes et la
    légende d'origine dans l'image sauvegardée.

    Retourne une liste de dictionnaires :
        {
            "figure_path": "...",
            "page_number": 3,
            "source": "doc.pdf",
            "type": "figure",
            "caption": "Figure 5 – Champ électrique en fonction de la distance",
            "text_in_figure": "170 cm\\n150 cm\\n110 cm\\nHeight above walkway...",
        }

    Le champ "text_in_figure" contient le texte RÉEL extrait du PDF dans la zone
    de la figure (nombres d'axes, unités, étiquettes) — fiable à 100%, à ne pas
    confondre avec une lecture devinée par un modèle de vision.
    """
    doc = fitz.open(pdf_path)
    figures = []
    zoom = dpi / 72
    matrix = fitz.Matrix(zoom, zoom)

    for page_index in range(len(doc)):
        page = doc[page_index]
        page_width, page_height = page.rect.width, page.rect.height

        text_blocks = _get_text_blocks(page)
        table_boxes = _get_table_boxes(pdf_path, page_index)
        candidate_regions = _get_candidate_figure_regions(page)

        if not candidate_regions:
            continue

        # Rendu complet de la page (image + texte + traits), une seule fois par page
        pix = page.get_pixmap(matrix=matrix)
        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
        elif pix.n == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        fig_index = 0
        for region in candidate_regions:
            width_pt, height_pt = region[2] - region[0], region[3] - region[1]
            if width_pt * zoom < MIN_FIGURE_WIDTH or height_pt * zoom < MIN_FIGURE_HEIGHT:
                continue
            if width_pt > 0.95 * page_width and height_pt > 0.95 * page_height:
                continue  # zone quasi pleine page : probablement pas une figure isolée
            if _is_mostly_paragraph_text(region, text_blocks, table_boxes):
                continue

            # Élargir pour capturer les nombres d'axes juste à côté du tracé
            padded_region = _pad_rect(region, FIGURE_PADDING_PT, page_width, page_height)

            # Chercher la légende d'origine ("Figure X – ...") et l'inclure dans le recadrage
            caption_text = _find_caption(page_height, region, text_blocks)
            final_region = padded_region
            if caption_text:
                for b in text_blocks:
                    if b["text"] == caption_text:
                        final_region = _merge_rect(padded_region, b["bbox"])
                        break

            # Convertir en pixels et découper depuis le RENDU DE PAGE (pas le bitmap isolé)
            x0, y0, x1, y1 = [int(c * zoom) for c in final_region]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(img_array.shape[1], x1), min(img_array.shape[0], y1)
            crop = img_array[y0:y1, x0:x1]

            if crop.size == 0:
                continue

            # Extraire le texte RÉEL du PDF dans cette zone (axes, unités, chiffres) :
            # garanti exact, sert de contexte fiable pour éviter les hallucinations
            # du modèle de vision (voir vision_qa.py / figure_search.py).
            native_text = _extract_real_text_in_region(page, final_region)

            # On tente TOUJOURS l'OCR en complément (peu coûteux), plutôt que
            # seulement quand le texte natif total est court : une légende
            # ("Figure 10-1 – ...") peut à elle seule dépasser un seuil de
            # longueur tout en laissant passer à côté les nombres d'axes
            # dessinés en vectoriel (donc invisibles pour l'extraction native).
            ocr_text = _ocr_fallback(crop)

            if ocr_text:
                text_in_figure = (
                    f"{native_text}\n[Texte détecté par OCR (moins fiable que le texte "
                    f"natif du PDF, à vérifier) : {ocr_text}]"
                ).strip()
            else:
                text_in_figure = native_text

            filename = f"{Path(source_name).stem}_p{page_index+1}_fig{fig_index}.png"
            filepath = FIGURES_DIR / filename
            cv2.imwrite(str(filepath), crop)

            figures.append({
                "figure_path": str(filepath),
                "page_number": page_index + 1,
                "source": source_name,
                "type": "figure",
                "caption": caption_text,
                "text_in_figure": text_in_figure,
            })
            fig_index += 1

    doc.close()
    return figures


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage : python -m src.figure_extraction <chemin_du_pdf>")
        sys.exit(1)

    figs = extract_all_figures(sys.argv[1], Path(sys.argv[1]).name)
    for f in figs:
        print(f"- p{f['page_number']} : {f['figure_path']} | légende : {f['caption'] or '(aucune trouvée)'}")
        preview = f['text_in_figure'][:150].replace('\n', ' | ')
        print(f"    texte réel extrait : {preview}{'...' if len(f['text_in_figure']) > 150 else ''}")
    print(f"\n{len(figs)} figures extraites -> voir dossier {FIGURES_DIR}")
