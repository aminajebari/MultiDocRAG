"""
pdf_processor.py

PDF processing module for MultiDocRAG.

Features:
- Extract text
- Detect headings
- Extract fonts
- Extract metadata
- Extract tables
- Extract images / diagrams / figures

Libraries:
    pip install pymupdf pdfplumber pillow
"""

from pathlib import Path
import fitz  # PyMuPDF
import pdfplumber


class PDFProcessor:
    def __init__(self, pdf_path: str, output_dir: str = "images"):
        self.pdf_path = Path(pdf_path)

        if not self.pdf_path.exists():
            raise FileNotFoundError(f"{pdf_path} not found.")

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.doc = fitz.open(self.pdf_path)

    # ---------------------------------------------------
    # Metadata
    # ---------------------------------------------------

    def extract_metadata(self):
        """
        Returns PDF metadata.
        """

        metadata = self.doc.metadata

        return {
            "title": metadata.get("title"),
            "author": metadata.get("author"),
            "subject": metadata.get("subject"),
            "keywords": metadata.get("keywords"),
            "creator": metadata.get("creator"),
            "producer": metadata.get("producer"),
            "creation_date": metadata.get("creationDate"),
            "modification_date": metadata.get("modDate"),
            "pages": self.doc.page_count,
        }

    # ---------------------------------------------------
    # Text + fonts + headings
    # ---------------------------------------------------

    def extract_text(self):
        """
        Extract text page by page together with:
        - page number
        - fonts
        - detected headings
        """

        results = []

        for page_number, page in enumerate(self.doc, start=1):

            blocks = page.get_text("dict")["blocks"]

            page_text = []
            fonts = set()
            headings = []

            max_font = 0

            # Find largest font on page
            for block in blocks:
                if "lines" not in block:
                    continue

                for line in block["lines"]:
                    for span in line["spans"]:
                        max_font = max(max_font, span["size"])

            # Extract content
            for block in blocks:

                if "lines" not in block:
                    continue

                for line in block["lines"]:

                    line_text = ""

                    line_font_size = 0

                    for span in line["spans"]:

                        text = span["text"].strip()

                        if not text:
                            continue

                        line_text += text + " "

                        fonts.add(
                            (
                                span["font"],
                                round(span["size"], 1)
                            )
                        )

                        line_font_size = max(
                            line_font_size,
                            span["size"]
                        )

                    line_text = line_text.strip()

                    if line_text:
                        page_text.append(line_text)

                        # Simple heading detection
                        if line_font_size >= max_font * 0.9:
                            headings.append(line_text)

            results.append(
                {
                    "page": page_number,
                    "text": "\n".join(page_text),
                    "fonts": sorted(fonts),
                    "headings": headings,
                }
            )

        return results

    # ---------------------------------------------------
    # Tables
    # ---------------------------------------------------

    def extract_tables(self):
        """
        Extract tables using pdfplumber.

        Returns:
            List of tables with page numbers.
        """

        tables = []

        with pdfplumber.open(self.pdf_path) as pdf:

            for page_number, page in enumerate(pdf.pages, start=1):

                extracted = page.extract_tables()

                for index, table in enumerate(extracted, start=1):

                    tables.append(
                        {
                            "page": page_number,
                            "table_index": index,
                            "data": table,
                        }
                    )

        return tables

    # ---------------------------------------------------
    # Images
    # ---------------------------------------------------

    def extract_images(self):
        """
        Extract images from PDF using PyMuPDF.

        Returns:
            List of images with page numbers and file paths.
        """

        images = []

        for page_index in range(len(self.doc)):
            page = self.doc.load_page(page_index)

            for img_index, img in enumerate(page.get_images(full=True), start=1):
                xref = img[0]
                base = self.doc.extract_image(xref)

                path = self.output_dir / f"page_{page_index + 1}_img{img_index}.png"

                with open(path, "wb") as f:
                    f.write(base["image"])

                images.append({
                    "page": page_index + 1,
                    "file": str(path)
                })

        return images

    # ---------------------------------------------------
    # Everything
    # ---------------------------------------------------

    def process(self):
        """
        Convenience method.
        """

        return {
            "metadata": self.extract_metadata(),
            "text": self.extract_text(),
            "tables": self.extract_tables(),
            "images": self.extract_images(),
        }

    # ---------------------------------------------------

    def close(self):
        self.doc.close()


# -------------------------------------------------------
# Example usage
# -------------------------------------------------------

if __name__ == "__main__":

    processor = PDFProcessor(r"C:\Users\LENOVO\Desktop\Etude\stage ingenieure\data rag multimodal docs normatifs\data rag multimodal docs normatifs\K_70__12_2020_.pdf")

    metadata = processor.extract_metadata()
    text = processor.extract_text()
    tables = processor.extract_tables()
    images = processor.extract_images()

    print(metadata)
    print(f"Pages: {len(text)}")
    print(f"Tables: {len(tables)}")
    print(f"Images: {len(images)}")

    processor.close()