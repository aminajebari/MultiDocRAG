"""
src/figure_extraction.py
=========================
ÉTAPE 2 du pipeline : détection et extraction des figures, schémas et courbes.

Principe (sans OCR) :
----------------------
1. On transforme chaque page du PDF en image avec PyMuPDF (rendu haute résolution).
2. On applique OpenCV pour détecter les zones rectangulaires "non textuelles"
   (contours de blocs) qui correspondent généralement aux figures/schémas/courbes.
3. On découpe (crop) ces zones et on les sauvegarde comme fichiers .png séparés.
4. On associe chaque figure à son numéro de page (pour la retrouver plus tard
   lors du retrieval, cf. src/figure_matching.py).

Remarque : PyMuPDF sait aussi extraire directement les images "natives" intégrées
au PDF (doc.get_page_images). On combine les deux approches :
   - get_page_images -> capture les images intégrées (photos, logos, schémas vectorisés en image)
   - détection de contours OpenCV -> capture les schémas dessinés en vectoriel (traits, formes)
"""

import fitz
import cv2
import numpy as np
from pathlib import Path

from config import FIGURES_DIR, MIN_FIGURE_WIDTH, MIN_FIGURE_HEIGHT


def extract_embedded_images(pdf_path: str, source_name: str) -> list[dict]:
    """
    Extrait les images "natives" (bitmaps) intégrées dans le PDF.
    Ce sont typiquement des photos, captures d'écran, ou schémas exportés en image.
    """
    doc = fitz.open(pdf_path)
    figures = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        image_list = page.get_images(full=True)

        for img_index, img in enumerate(image_list):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            ext = base_image["ext"]

            # Filtrer les toutes petites images (souvent des puces, icônes, logos)
            if base_image["width"] < MIN_FIGURE_WIDTH or base_image["height"] < MIN_FIGURE_HEIGHT:
                continue

            filename = f"{Path(source_name).stem}_p{page_index+1}_img{img_index}.{ext}"
            filepath = FIGURES_DIR / filename
            with open(filepath, "wb") as f:
                f.write(image_bytes)

            figures.append({
                "figure_path": str(filepath),
                "page_number": page_index + 1,
                "source": source_name,
                "type": "embedded_image",
            })

    doc.close()
    return figures


def detect_vector_figures(pdf_path: str, source_name: str, dpi: int = 200) -> list[dict]:
    """
    Détecte les schémas VECTORIELS (dessinés avec des traits/formes plutôt que
    des images bitmap) en rendant chaque page en image, puis en cherchant les
    zones à forte densité de contours avec OpenCV.
    """
    doc = fitz.open(pdf_path)
    figures = []
    zoom = dpi / 72  # PyMuPDF travaille en points (72 dpi par défaut)
    matrix = fitz.Matrix(zoom, zoom)

    for page_index in range(len(doc)):
        page = doc[page_index]
        pix = page.get_pixmap(matrix=matrix)

        # Convertir le rendu PyMuPDF en tableau numpy exploitable par OpenCV
        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:  # RGBA -> BGR pour OpenCV
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
        elif pix.n == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
        # Détection de bords : un schéma a beaucoup plus de "traits" qu'un paragraphe de texte
        edges = cv2.Canny(gray, 50, 150)
        # Dilatation pour regrouper les traits proches en un seul bloc
        dilated = cv2.dilate(edges, np.ones((15, 15), np.uint8), iterations=2)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        img_index = 0
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < MIN_FIGURE_WIDTH or h < MIN_FIGURE_HEIGHT:
                continue
            # Ignorer les zones qui couvrent presque toute la page (probablement pas une figure isolée)
            if w > 0.95 * pix.width and h > 0.95 * pix.height:
                continue

            crop = img_array[y:y + h, x:x + w]
            filename = f"{Path(source_name).stem}_p{page_index+1}_vec{img_index}.png"
            filepath = FIGURES_DIR / filename
            cv2.imwrite(str(filepath), crop)

            figures.append({
                "figure_path": str(filepath),
                "page_number": page_index + 1,
                "source": source_name,
                "type": "vector_figure",
            })
            img_index += 1

    doc.close()
    return figures


def extract_all_figures(pdf_path: str, source_name: str) -> list[dict]:
    """Fonction principale : combine images intégrées + figures vectorielles détectées."""
    figures = []
    figures.extend(extract_embedded_images(pdf_path, source_name))
    figures.extend(detect_vector_figures(pdf_path, source_name))
    return figures


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage : python src/figure_extraction.py <chemin_du_pdf>")
        sys.exit(1)

    figs = extract_all_figures(sys.argv[1], Path(sys.argv[1]).name)
    print(f"{len(figs)} figures extraites -> voir dossier {FIGURES_DIR}")
