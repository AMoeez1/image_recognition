# Image Text Extraction (OCR)

A minimal Python program that reads an image (JPG, JPEG, PNG), extracts the
visible English text with PaddleOCR, and prints it in the terminal.

## Project structure

```
receipt_ocr/
├── main.py            # OCR program (terminal)
├── app.py             # web UI server (Flask)
├── templates/
│   └── index.html     # upload page
├── requirements.txt   # dependencies
├── README.md
├── images/
│   └── sample.jpg     # sample input image
└── output/            # extracted text is saved here
```

## Install

Requires Python 3.9 – 3.12.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python main.py                    # processes images/sample.jpg
python main.py images/photo.png   # processes another image
```

The first run downloads the pretrained PaddleOCR English models
(internet needed once), so it may take a minute.

## Web UI

```bash
python app.py
```

Open http://127.0.0.1:5000, choose or drag in a JPG/PNG, and click **Extract text**.
The model loads once at startup, so uploads after that are fast.

## How it works

1. `load_image()` – checks the file exists, has a supported extension, and can be read by OpenCV.
2. `preprocess_image()` – grayscale → denoise → contrast enhancement (CLAHE).
3. `extract_text()` – runs PaddleOCR (`PaddleOCR(lang="en")`, `.predict()`) and collects the recognized lines.

The text is printed in the terminal and also saved to `output/extracted_text.txt`.

## Errors handled

- Image file not found
- Unsupported format (anything other than .jpg, .jpeg, .png)
- Corrupt or unreadable image
