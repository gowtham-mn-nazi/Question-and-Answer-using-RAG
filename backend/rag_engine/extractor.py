import pdfplumber
from docx import Document
from pptx import Presentation
from PIL import Image
import pytesseract
import io
import re
import os
import subprocess

# Folder to store extracted images (absolute path recommended)
TEMP_IMG_DIR = os.path.abspath("temp_images")
os.makedirs(TEMP_IMG_DIR, exist_ok=True)


def clean_text(t: str) -> str:
    """Remove unwanted whitespace & control characters."""
    if not t:
        return ""
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def safe_save_image(img: Image.Image, base: str, page: int, idx: int):
    """Helper to save extracted images with guaranteed unique name."""
    try:
        fname = f"{os.path.basename(base)}_p{page}_{idx}.png"
        fpath = os.path.join(TEMP_IMG_DIR, fname)
        img.save(fpath)
        return fpath
    except:
        return None


def extract_doc_using_libreoffice(file_path: str) -> str:
    """
    Convert .doc → .docx using LibreOffice if installed.
    """
    try:
        output_path = file_path + ".converted.docx"
        subprocess.run(
            ["soffice", "--headless", "--convert-to", "docx", "--outdir", os.path.dirname(file_path), file_path],
            check=True
        )
        return output_path
    except Exception as e:
        return None


def extract_text_and_images(file_path):
    """Universal extractor for TXT, PDF, DOCX, PPTX, Images."""
    ext = os.path.splitext(file_path)[1].lower()
    all_text = ""
    images = []  # each: { path, page }

    # ---------------------------- DOC (convert → DOCX) ----------------------------
    if ext == ".doc":
        converted = extract_doc_using_libreoffice(file_path)
        if converted:
            return extract_text_and_images(converted)
        return "[DOC ERROR] Could not convert .doc to .docx", images

    # ---------------------------- TXT ----------------------------
    if ext == ".txt":
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = clean_text(f.read())
            return text, images
        except Exception as e:
            return f"[TXT ERROR] {str(e)}", images

    # ---------------------------- PDF ----------------------------
    if ext == ".pdf":
        try:
            with pdfplumber.open(file_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    pnum = i + 1

                    # Extract text
                    text = clean_text(page.extract_text() or "")
                    if text:
                        all_text += f"\n\n[PAGE {pnum}]\n{text}"

                    # Extract tables
                    try:
                        tables = page.extract_tables() or []
                        for t_idx, tbl in enumerate(tables):
                            rows = [" | ".join([clean_text(cell or "") for cell in row]) for row in tbl]
                            table_text = "\n".join(rows)
                            all_text += f"\n[TABLE PAGE {pnum} #{t_idx}]\n{table_text}"
                    except:
                        pass

                    # Extract embedded images
                    for idx, img in enumerate(page.images):
                        try:
                            crop = page.crop((img["x0"], img["top"], img["x1"], img["bottom"]))
                            pil_img = crop.to_image(resolution=300).original

                            save_path = safe_save_image(pil_img, file_path, pnum, idx)
                            if save_path:
                                images.append({"path": save_path, "page": pnum})
                        except:
                            pass

        except Exception as e:
            all_text += f"\n[PDF ERROR] {str(e)}"

        return all_text, images

    # ---------------------------- DOCX ----------------------------
    if ext == ".docx":
        try:
            doc = Document(file_path)
            text_lines = []

            # Paragraphs
            for p in doc.paragraphs:
                if p.text.strip():
                    text_lines.append(clean_text(p.text))

            # Tables
            for t_idx, tbl in enumerate(doc.tables):
                for row in tbl.rows:
                    cells = [clean_text(c.text) for c in row.cells]
                    text_lines.append(" | ".join(cells))

            return "\n".join(text_lines), images

        except Exception as e:
            return f"[DOCX ERROR] {str(e)}", images

    # ---------------------------- PPTX ----------------------------
    if ext == ".pptx":
        try:
            prs = Presentation(file_path)

            for i, slide in enumerate(prs.slides):
                snum = i + 1
                slide_text = f"\n\n[SLIDE {snum}]\n"

                for shape in slide.shapes:

                  # Extract text
                  if hasattr(shape, "text") and shape.text.strip():
                      slide_text += clean_text(shape.text) + "\n"

                  # Extract images
                  if shape.shape_type == 13:
                      try:
                          blob = shape.image.blob
                          img = Image.open(io.BytesIO(blob))
                          save_path = safe_save_image(img, file_path, snum, 0)

                          if save_path:
                              images.append({"path": save_path, "page": snum})

                              # OCR from slide image
                              ocr = pytesseract.image_to_string(img)
                              if ocr.strip():
                                  slide_text += f"[OCR]\n{clean_text(ocr)}\n"
                      except:
                          pass

                all_text += slide_text

        except Exception as e:
            all_text += f"[PPTX ERROR] {str(e)}"

        return all_text, images

    # ---------------------------- IMAGE OCR ----------------------------
    if ext in (".jpg", ".jpeg", ".png", ".webp"):
        try:
            img = Image.open(file_path)
            text = clean_text(pytesseract.image_to_string(img))
            images.append({"path": file_path, "page": 1})
            return "[IMAGE OCR]\n" + text, images
        except Exception as e:
            return f"[IMAGE ERROR] {str(e)}", images

    # ---------------------------- Unsupported ----------------------------
    return "[ERROR] Unsupported file format.", images


# 🔥 Add alias so rag.py imports work
extract_text = extract_text_and_images