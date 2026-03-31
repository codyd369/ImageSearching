"""Extract images from PDF files using PyMuPDF."""

import io
import os
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image
from tqdm import tqdm


@dataclass
class ExtractedImage:
    """An image extracted from a PDF."""
    image: Image.Image
    pdf_path: str
    page_number: int
    image_index: int  # index within the page
    width: int
    height: int

    @property
    def label(self) -> str:
        pdf_name = Path(self.pdf_path).stem
        return f"{pdf_name} — page {self.page_number + 1}, image {self.image_index + 1}"


MIN_IMAGE_SIZE = 50  # pixels — skip tiny icons/artifacts


def extract_images_from_pdf(pdf_path: str) -> list[ExtractedImage]:
    """Extract all meaningful images from a single PDF file."""
    results = []
    doc = fitz.open(pdf_path)

    for page_num in range(len(doc)):
        page = doc[page_num]
        image_list = page.get_images(full=True)

        for img_idx, img_info in enumerate(image_list):
            xref = img_info[0]
            try:
                base_image = doc.extract_image(xref)
            except Exception:
                continue

            image_bytes = base_image["image"]
            try:
                image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            except Exception:
                continue

            # Skip tiny images (icons, bullets, decorations)
            if image.width < MIN_IMAGE_SIZE or image.height < MIN_IMAGE_SIZE:
                continue

            results.append(ExtractedImage(
                image=image,
                pdf_path=str(pdf_path),
                page_number=page_num,
                image_index=img_idx,
                width=image.width,
                height=image.height,
            ))

    doc.close()
    return results


def extract_images_from_directory(
    directory: str,
    recursive: bool = True,
) -> list[ExtractedImage]:
    """Extract images from all PDFs in a directory."""
    pdf_paths = []
    pattern = "**/*.pdf" if recursive else "*.pdf"
    for path in Path(directory).glob(pattern):
        pdf_paths.append(str(path))

    pdf_paths.sort()
    all_images = []

    for pdf_path in tqdm(pdf_paths, desc="Extracting images from PDFs"):
        try:
            images = extract_images_from_pdf(pdf_path)
            all_images.extend(images)
        except Exception as e:
            print(f"Warning: Failed to process {pdf_path}: {e}")

    return all_images
