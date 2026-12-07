"""Simple web UI for text extraction from images and PDFs.

Run:  python app.py   then open http://127.0.0.1:5000
Pages:  /     -> image extractor
        /pdf  -> PDF extractor
Reuses the OCR functions from main.py.
"""

from pathlib import Path

import cv2
import fitz  # PyMuPDF: renders PDF pages to images (no extra system tools needed)
import numpy as np
from flask import Flask, jsonify, render_template, request

from main import SUPPORTED_FORMATS, extract_text, get_ocr, preprocess_image

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # reject uploads over 10 MB

MAX_PDF_PAGES = 20  
PDF_ZOOM = 2.0  # render scale (2.0 is about 144 DPI, good enough for OCR)


# ---------------------------------------------------------------- Image ----
@app.route("/")
def index():
    return render_template("index.html")    


@app.route("/extract", methods=["POST"])
def extract():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="No image was uploaded."), 400

    # Check the file extension
    suffix = Path(file.filename).suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        return jsonify(
            error=f"Unsupported format '{suffix}'. Use JPG, JPEG or PNG."
        ), 400

    # Decode the uploaded bytes straight from memory (nothing is saved to disk)
    data = np.frombuffer(file.read(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify(error="Invalid or unreadable image."), 400
    
    try:
        lines = extract_text(preprocess_image(image))
    except Exception as error:
        return jsonify(error=f"OCR failed: {error}"), 500

    return jsonify(text="\n".join(lines), line_count=len(lines))


# ------------------------------------------------------------------ PDF ----
def open_pdf(data):
    """Open a PDF from bytes and check it. Raises ValueError on problems."""
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception:
        raise ValueError("Invalid or unreadable PDF.")

    if doc.needs_pass:
        doc.close()
        raise ValueError("This PDF is password protected.")
    if doc.page_count == 0:
        doc.close()
        raise ValueError("This PDF has no pages.")
    if doc.page_count > MAX_PDF_PAGES:
        count = doc.page_count
        doc.close()
        raise ValueError(f"PDF has {count} pages. The maximum is {MAX_PDF_PAGES}.")
    return doc


def render_page(page):
    """Turn one PDF page into an OpenCV (BGR) image."""
    pix = page.get_pixmap(
        matrix=fitz.Matrix(PDF_ZOOM, PDF_ZOOM), colorspace=fitz.csRGB, alpha=False
    )
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


@app.route("/pdf")
def pdf_page():
    return render_template("pdf.html")


@app.route("/extract-pdf", methods=["POST"])
def extract_pdf():
    file = request.files.get("pdf")
    if file is None or file.filename == "":
        return jsonify(error="No PDF was uploaded."), 400

    suffix = Path(file.filename).suffix.lower()
    if suffix != ".pdf":
        return jsonify(error=f"Unsupported format '{suffix}'. Use a PDF file."), 400

    try:
        doc = open_pdf(file.read())
    except ValueError as error:
        return jsonify(error=str(error)), 400

    try:
        pages = []
        # Render and OCR one page at a time to keep memory use low
        for number, page in enumerate(doc, start=1):
            lines = extract_text(preprocess_image(render_page(page)))
            pages.append({"page": number, "text": "\n".join(lines)})
    except Exception as error:
        return jsonify(error=f"OCR failed: {error}"), 500
    finally:
        doc.close()

    # One combined text with a separator before each page
    text = "\n\n".join(
        f"--- Page {p['page']} ---\n{p['text'] or '(No text found)'}" for p in pages
    )
    return jsonify(text=text, pages=pages, page_count=len(pages))


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="File too large (max 10 MB)."), 413


if __name__ == "__main__":
    get_ocr()  # load the model once at startup so the first upload is fast
    app.run(host="0.0.0.0", port="5000", debug=False)
