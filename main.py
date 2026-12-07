"""Image Text Extraction using PaddleOCR and OpenCV.

Usage:
    python main.py                      # uses images/sample.jpg
    python main.py images/other.png     # uses a different image
"""

import sys
from functools import lru_cache
from pathlib import Path

import cv2
from paddleocr import PaddleOCR

# Folders and defaults
BASE_DIR = Path(__file__).parent
DEFAULT_IMAGE = BASE_DIR / "images" / "sample.jpg"
OUTPUT_FILE = BASE_DIR / "output" / "extracted_text.txt"
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png"}


def load_image(image_path):
    """Check the file and load it with OpenCV. Raises ValueError on problems."""
    path = Path(image_path)

    if not path.is_file():
        raise ValueError(f"Image file not found: {path}")

    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported image format '{path.suffix}'. "
            f"Use one of: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )

    # cv2.imread returns None (instead of raising) if the file is corrupt
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Invalid or unreadable image: {path}")

    return image


def preprocess_image(image):
    """Make the image easier for OCR to read."""
    # 1. Grayscale: colour is not needed to read text
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2. Remove noise while keeping edges of the letters
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10)

    # 3. Improve local contrast so faint text stands out
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # PaddleOCR expects a 3-channel image, so convert back (still looks gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


@lru_cache(maxsize=1)
def get_ocr():
    """Create the PaddleOCR engine once and reuse it (loading models is slow)."""
    # Downloads the pretrained English models on first run
    return PaddleOCR(
        lang="en",
        use_doc_orientation_classify=False,  # skip extra models we don't need
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


def extract_text(image):
    """Run PaddleOCR on the image and return a list of recognized text lines."""
    results = get_ocr().predict(image)

    lines = []
    for page in results:
        lines.extend(page["rec_texts"])  # recognized text strings
    return lines


def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE

    try:
        image = load_image(image_path)
    except ValueError as error:
        print(f"Error: {error}")
        sys.exit(1)

    processed = preprocess_image(image)

    try:
        lines = extract_text(processed)
    except Exception as error:  # OCR/model problems (e.g. no internet on first run)
        print(f"OCR failed: {error}")
        sys.exit(1)

    print("\n===== Extracted Text =====")
    if lines:
        print("\n".join(lines))
    else:
        print("(No text found)")
    print("==========================\n")

    # Save a copy of the result
    OUTPUT_FILE.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
