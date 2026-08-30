"""
src/figure_extraction.py
=========================
ÉTAPE 2 du pipeline : détection et extraction des figures, schémas et courbes,
AVEC leur échelle d'axes et leur légende d'origine.

CORRECTIF (recadrage imprécis) : la marge ajoutée autour d'une figure
(FIGURE_PADDING_PT) s'étendait auparavant de façon fixe dans les 4 directions,
sans vérifier ce qu'il y avait autour. Résultat observé : le haut du
recadrage mordait sur la fin d'un paragraphe précédent (texte tronqué en
plein milieu de ligne, ex: "riables" au lieu de "variables"), et le bas
coupait parfois la légende elle-même en plein milieu d'une ligne.

Cette version rend le padding "conscient" du texte environnant : il s'étend
librement dans l'espace vide, mais s'arrête juste avant tout bloc de texte
qui n'appartient pas à la figure elle-même (paragraphe normal), au lieu de
le traverser à moitié.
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
    OCR_LANGUAGES,
)

_OCR_AVAILABLE = False
if OCR_FALLBACK_ENABLED:
    try:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD_PATH
        _OCR_AVAILABLE = True
    except ImportError:
        print("⚠️ pytesseract non installé : l'OCR de secours sur les figures est désactivé.")

CAPTION_PATTERN = re.compile(
    # Numérotation simple ("Figure 3") ET numérotation d'annexe ("Figure A.3",
    # "Fig. B-1") — les normes IEC/UIT numérotent souvent les figures d'annexe
    # avec une lettre (ex: Annexe A -> "Figure A.3"), que l'ancien motif
    # (\d+ juste après "figure") ne reconnaissait pas du tout : la légende
    # était alors silencieusement ignorée pour toutes ces figures.
    r"^\s*(figure|fig\.?|abbildung|abb\.?)\s*[A-Za-z]{0,3}[\.\-]?\s*\d+",
    re.IGNORECASE,
)

TEXT_OVERLAP_THRESHOLD = 0.35
PARAGRAPH_MIN_LENGTH = 80  # au-delà, un bloc de texte est considéré "paragraphe normal"
CLIP_GAP_PT = 4  # petite marge de sécurité laissée entre la figure et le texte voisin

# Une légende centrée sur plusieurs lignes est souvent coupée par PyMuPDF en
# PLUSIEURS blocs de texte distincts (seule la 1re ligne, "Figure X – ...",
# correspond à CAPTION_PATTERN ; les lignes suivantes n'y correspondent pas et
# étaient auparavant ignorées, coupées à moitié dans le recadrage final).
CAPTION_CONTINUATION_GAP_PT = 8  # écart vertical max entre 2 lignes pour les fusionner
CAPTION_MAX_CONTINUATION_LINES = 3

# CORRECTIF (légende lointaine) : certaines figures (ex: schémas suivis d'une
# longue liste de définitions de variables/formules AVANT la ligne "Figure X –
# ...") ont leur légende bien au-delà de CAPTION_SEARCH_MARGIN_PT (70pt) — la
# légende était alors silencieusement jamais trouvée. On retente avec une marge
# beaucoup plus large SEULEMENT si la recherche normale échoue, et seulement si
# aucune AUTRE zone de figure ne s'intercale entre la figure et cette légende
# lointaine (sinon cette légende appartient probablement à cette autre figure,
# pas à la nôtre).
CAPTION_SEARCH_MARGIN_FALLBACK_PT = 260


# ------------------------------------------------------------------
# Utilitaires géométriques
# ------------------------------------------------------------------

def _rects_close_or_overlap(a: tuple, b: tuple, gap: float = 8.0) -> bool:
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
    x0, y0, x1, y1 = rect
    return (
        max(0, x0 - padding),
        max(0, y0 - padding),
        min(page_width, x1 + padding),
        min(page_height, y1 + padding),
    )


def _clip_padding_against_paragraphs(padded_region: tuple, original_region: tuple,
                                       text_blocks: list[dict]) -> tuple:
    """
    CORRECTIF : empêche le padding d'empiéter à moitié sur un paragraphe de
    texte qui n'appartient pas à la figure. Pour chaque bloc de texte "normal"
    (paragraphe, >PARAGRAPH_MIN_LENGTH caractères) qui touche la zone élargie
    mais PAS la zone d'origine (donc ajouté seulement à cause du padding), on
    ramène le bord correspondant juste avant ce bloc, avec une petite marge.
    """
    px0, py0, px1, py1 = padded_region
    ox0, oy0, ox1, oy1 = original_region

    for b in text_blocks:
        if len(b["text"]) < PARAGRAPH_MIN_LENGTH:
            continue  # court -> probablement une étiquette/légende utile, pas un paragraphe à exclure

        bx0, by0, bx1, by1 = b["bbox"]

        if _overlap_ratio((px0, py0, px1, py1), (bx0, by0, bx1, by1)) <= 0:
            continue
        if _overlap_ratio((ox0, oy0, ox1, oy1), (bx0, by0, bx1, by1)) > 0:
            continue  # ce bloc touchait déjà la figure elle-même -> on ne le retire pas

        if by1 <= oy0 and by1 > py0:
            py0 = max(py0, by1 + CLIP_GAP_PT)
        if by0 >= oy1 and by0 < py1:
            py1 = min(py1, by0 - CLIP_GAP_PT)
        if bx1 <= ox0 and bx1 > px0:
            px0 = max(px0, bx1 + CLIP_GAP_PT)
        if bx0 >= ox1 and bx0 < px1:
            px1 = min(px1, bx0 - CLIP_GAP_PT)

    px0, py0 = min(px0, ox0), min(py0, oy0)
    px1, py1 = max(px1, ox1), max(py1, oy1)

    return (px0, py0, px1, py1)


# ------------------------------------------------------------------
# Récupération des zones de texte / tableaux / candidats figure
# ------------------------------------------------------------------

def _get_text_blocks(page: fitz.Page) -> list[dict]:
    blocks = []
    for b in page.get_text("blocks"):
        x0, y0, x1, y1, text, block_no, block_type = b
        if block_type == 0:
            blocks.append({"bbox": (x0, y0, x1, y1), "text": text.strip()})
    return blocks


def _get_table_boxes(pdf_path: str, page_index: int) -> list[tuple]:
    boxes = []
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_index]
        for table in page.find_tables():
            boxes.append(table.bbox)
    return boxes


def _get_candidate_figure_regions(page: fitz.Page) -> list[tuple]:
    candidates = []

    for img in page.get_images(full=True):
        xref = img[0]
        rects = page.get_image_rects(xref)
        for r in rects:
            candidates.append((r.x0, r.y0, r.x1, r.y1))

    drawing_rects = []
    for d in page.get_drawings():
        r = d["rect"]
        if r.width > 2 and r.height > 2:
            drawing_rects.append((r.x0, r.y0, r.x1, r.y1))

    clustered = _cluster_rects(drawing_rects, gap=10.0)
    clustered = [c for c in clustered if (c[2] - c[0]) > 40 and (c[3] - c[1]) > 40]
    candidates.extend(clustered)

    return _cluster_rects(candidates, gap=15.0)


def _merge_forward_continuations(blocks: list[dict], start_index: int) -> dict:
    """
    Fusionne le bloc de légende trouvé (blocks[start_index]) avec les lignes qui le
    suivent IMMÉDIATEMENT (petit écart vertical, liste triée en ordre de lecture
    haut->bas) : ce sont les lignes de suite d'une légende centrée sur plusieurs
    lignes, qui ne matchent pas CAPTION_PATTERN elles-mêmes (pas de "Figure X" en
    tête). On s'arrête dès qu'un écart trop grand apparaît (nouveau paragraphe) ou
    qu'on retombe sur une AUTRE légende.
    """
    start = blocks[start_index]
    text_parts = [start["text"]]
    bbox = start["bbox"]
    prev_bbox = start["bbox"]

    for cont in blocks[start_index + 1: start_index + 1 + CAPTION_MAX_CONTINUATION_LINES]:
        gap = cont["bbox"][1] - prev_bbox[3]
        if gap > CAPTION_CONTINUATION_GAP_PT or CAPTION_PATTERN.match(cont["text"]):
            break
        text_parts.append(cont["text"])
        bbox = _merge_rect(bbox, cont["bbox"])
        prev_bbox = cont["bbox"]

    return {"text": " ".join(" ".join(text_parts).split()), "bbox": bbox, "visually_attach": True}


def _blocks_below_in_range(text_blocks: list[dict], y_lo: float, y_hi: float, x0: float, x1: float) -> list[dict]:
    """Blocs dont le HAUT (bbox[1]) tombe dans [y_lo, y_hi] — pour chercher une légende SOUS la figure."""
    return sorted(
        (b for b in text_blocks
         if y_lo <= b["bbox"][1] <= y_hi and b["bbox"][0] < x1 and b["bbox"][2] > x0),
        key=lambda b: b["bbox"][1],
    )


def _blocks_above_in_range(text_blocks: list[dict], y_lo: float, y_hi: float, x0: float, x1: float) -> list[dict]:
    """Blocs dont le BAS (bbox[3]) tombe dans [y_lo, y_hi] — pour chercher une légende AU-DESSUS de la figure."""
    return sorted(
        (b for b in text_blocks
         if y_lo <= b["bbox"][3] <= y_hi and b["bbox"][0] < x1 and b["bbox"][2] > x0),
        key=lambda b: b["bbox"][1],
    )


def _other_figure_between(y_start: float, y_end: float, other_regions: list[tuple]) -> bool:
    """Vrai si une AUTRE zone de figure candidate de la page tombe entre y_start et y_end —
    dans ce cas, une légende lointaine trouvée dans cet intervalle appartient probablement
    à cette autre figure, pas à la nôtre : on ne doit pas la lui voler."""
    return any(y_start < (r[1] + r[3]) / 2 < y_end for r in other_regions)


def _find_caption(page_height: float, region: tuple, text_blocks: list[dict],
                   other_regions: list[tuple] = ()) -> dict | None:
    """
    Cherche la légende d'origine ("Figure X – ...") sous, puis au-dessus de la
    figure, et fusionne ses éventuelles lignes de suite (voir
    _merge_forward_continuations). Retourne {"text": ..., "bbox": (x0,y0,x1,y1),
    "visually_attach": bool} ou None si aucune légende n'a été trouvée.

    `visually_attach` vaut False quand la légende n'a été trouvée qu'au prix de
    la marge élargie (CAPTION_SEARCH_MARGIN_FALLBACK_PT) : le TEXTE de la légende
    est alors utilisé (recherche/métadonnées), mais on n'étend PAS le recadrage
    visuel jusqu'à elle — sinon l'image engloberait tout le bloc de texte
    intercalé (ex: définitions de variables) entre la figure et sa légende.
    """
    x0, y0, x1, y1 = region
    others = [r for r in other_regions if r != region]

    for margin in (CAPTION_SEARCH_MARGIN_PT, CAPTION_SEARCH_MARGIN_FALLBACK_PT):
        below = _blocks_below_in_range(text_blocks, y1, y1 + margin, x0, x1)
        for i, b in enumerate(below):
            if CAPTION_PATTERN.match(b["text"]):
                if margin > CAPTION_SEARCH_MARGIN_PT and _other_figure_between(y1, b["bbox"][1], others):
                    continue  # légende lointaine probablement volée à une autre figure -> ignorer
                result = _merge_forward_continuations(below, i)
                result["visually_attach"] = margin <= CAPTION_SEARCH_MARGIN_PT
                return result

    # Triés en ordre de lecture (haut->bas) pour que la fusion des lignes de
    # suite (forward) reste dans la bonne direction (vers la figure) ; on
    # parcourt ensuite depuis LA FIN pour privilégier la légende la plus
    # proche de la figure en cas de candidates multiples.
    for margin in (CAPTION_SEARCH_MARGIN_PT, CAPTION_SEARCH_MARGIN_FALLBACK_PT):
        above = _blocks_above_in_range(text_blocks, y0 - margin, y0, x0, x1)
        for i in range(len(above) - 1, -1, -1):
            if CAPTION_PATTERN.match(above[i]["text"]):
                if margin > CAPTION_SEARCH_MARGIN_PT and _other_figure_between(above[i]["bbox"][3], y0, others):
                    continue
                result = _merge_forward_continuations(above, i)
                result["visually_attach"] = margin <= CAPTION_SEARCH_MARGIN_PT
                return result

    return None


def _is_mostly_paragraph_text(region: tuple, text_blocks: list[dict], table_boxes: list[tuple]) -> bool:
    for b in text_blocks:
        if _overlap_ratio(region, b["bbox"]) > TEXT_OVERLAP_THRESHOLD and len(b["text"]) > PARAGRAPH_MIN_LENGTH:
            return True
    for t in table_boxes:
        if _overlap_ratio(region, t) > TEXT_OVERLAP_THRESHOLD:
            return True
    return False


def _extract_real_text_in_region(page: fitz.Page, region: tuple) -> str:
    rect = fitz.Rect(*region)
    text = page.get_text("text", clip=rect)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def _ocr_fallback(crop_image: np.ndarray) -> str:
    if not _OCR_AVAILABLE:
        return ""
    try:
        rgb = cv2.cvtColor(crop_image, cv2.COLOR_BGR2RGB)
        text = pytesseract.image_to_string(rgb, lang=OCR_LANGUAGES)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return "\n".join(lines)
    except Exception as e:
        print(f"   ⚠️ OCR de secours échoué sur cette figure : {e}")
        return ""


# ------------------------------------------------------------------
# Fonction principale
# ------------------------------------------------------------------

def extract_all_figures(pdf_path: str, source_name: str, dpi: int = 200) -> list[dict]:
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
                continue
            if _is_mostly_paragraph_text(region, text_blocks, table_boxes):
                continue

            padded_region = _pad_rect(region, FIGURE_PADDING_PT, page_width, page_height)

            caption_info = _find_caption(page_height, region, text_blocks, other_regions=candidate_regions)
            caption_text = caption_info["text"] if caption_info else ""
            attach_visually = bool(caption_info) and caption_info.get("visually_attach", True)
            merged_region = padded_region
            if attach_visually:
                merged_region = _merge_rect(padded_region, caption_info["bbox"])

            # CORRECTIF : empêcher le padding de couper à moitié un paragraphe
            # voisin non lié à la figure (au-dessus, en-dessous, à côté).
            final_region = _clip_padding_against_paragraphs(merged_region, region, text_blocks)

            # Après ce clip, la légende (si trouvée ET visuellement proche)
            # doit rester ENTIÈREMENT incluse — on ré-étend légèrement si le
            # clip l'a rognée par erreur, avec une petite marge respirante du
            # côté où elle se trouve réellement (en dessous OU au-dessus de la
            # figure). Une légende trouvée seulement via la marge élargie
            # (visually_attach=False) reste dans les métadonnées texte mais
            # n'est PAS ajoutée à l'image (voir _find_caption).
            if attach_visually:
                final_region = _merge_rect(final_region, caption_info["bbox"])
                if caption_info["bbox"][1] >= region[3]:  # légende SOUS la figure
                    final_region = (
                        final_region[0], final_region[1],
                        final_region[2], min(page_height, final_region[3] + 6),
                    )
                else:  # légende AU-DESSUS de la figure
                    final_region = (
                        final_region[0], max(0, final_region[1] - 6),
                        final_region[2], final_region[3],
                    )

            x0, y0, x1, y1 = [int(c * zoom) for c in final_region]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(img_array.shape[1], x1), min(img_array.shape[0], y1)
            crop = img_array[y0:y1, x0:x1]

            if crop.size == 0:
                continue

            native_text = _extract_real_text_in_region(page, final_region)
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
    print(f"\n{len(figs)} figures extraites -> voir dossier {FIGURES_DIR}")
