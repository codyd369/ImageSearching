# PDF Image Search

Search through images in your PDF files using natural language, powered by CLIP and FAISS.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Index your PDFs

```bash
python main.py index /path/to/your/pdfs -o ./my_index
```

### 2. Search from the terminal

```bash
python main.py search "a bar chart showing sales data" -i ./my_index
```

### 3. Launch the web UI

```bash
python main.py ui
```

Then open http://localhost:7860 in your browser. From there you can:
- Point to a PDF directory and click **Index PDFs**
- Save/load your index for reuse
- Type natural language queries and browse matching images

## How it works

1. **Extract** — PyMuPDF pulls all images from your PDFs
2. **Embed** — OpenCLIP (ViT-B-32) encodes each image into a vector
3. **Index** — FAISS stores the vectors for fast similarity search
4. **Search** — Your text query is encoded with the same CLIP model and matched against the image vectors
