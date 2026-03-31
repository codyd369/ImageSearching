"""Build and manage a CLIP-based vector index of extracted images."""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np
import open_clip
import torch
from PIL import Image
from tqdm import tqdm

from .extractor import ExtractedImage


@dataclass
class ImageMetadata:
    """Stored metadata for an indexed image (no pixel data)."""
    pdf_path: str
    page_number: int
    image_index: int
    width: int
    height: int

    @property
    def label(self) -> str:
        pdf_name = Path(self.pdf_path).stem
        return f"{pdf_name} — page {self.page_number + 1}, image {self.image_index + 1}"


class ImageIndex:
    """CLIP-powered vector index for image search."""

    MODEL_NAME = "ViT-B-32"
    PRETRAINED = "laion2b_s34b_b79k"

    def __init__(self, device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            self.MODEL_NAME, pretrained=self.PRETRAINED
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        self.tokenizer = open_clip.get_tokenizer(self.MODEL_NAME)

        self.index: faiss.IndexFlatIP | None = None  # cosine similarity index
        self.metadata: list[ImageMetadata] = []
        self.thumbnails: list[Image.Image] = []

    def _embed_images(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        """Compute CLIP embeddings for a batch of PIL images."""
        all_features = []

        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            tensors = torch.stack([self.preprocess(img) for img in batch]).to(self.device)

            with torch.no_grad():
                features = self.model.encode_image(tensors)
                features = features / features.norm(dim=-1, keepdim=True)

            all_features.append(features.cpu().numpy())

        return np.vstack(all_features).astype("float32")

    def _embed_text(self, text: str) -> np.ndarray:
        """Compute CLIP embedding for a text query."""
        tokens = self.tokenizer([text]).to(self.device)

        with torch.no_grad():
            features = self.model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)

        return features.cpu().numpy().astype("float32")

    def build(self, extracted_images: list[ExtractedImage], batch_size: int = 32) -> None:
        """Build the search index from extracted images."""
        if not extracted_images:
            print("No images to index.")
            return

        print(f"Embedding {len(extracted_images)} images with CLIP...")
        pil_images = [img.image for img in extracted_images]
        embeddings = self._embed_images(pil_images, batch_size)

        # Build FAISS index (inner product = cosine similarity on normalized vectors)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        # Store metadata and thumbnails
        self.metadata = []
        self.thumbnails = []
        for img in extracted_images:
            self.metadata.append(ImageMetadata(
                pdf_path=img.pdf_path,
                page_number=img.page_number,
                image_index=img.image_index,
                width=img.width,
                height=img.height,
            ))
            # Create thumbnail for display
            thumb = img.image.copy()
            thumb.thumbnail((300, 300))
            self.thumbnails.append(thumb)

        print(f"Index built with {self.index.ntotal} images.")

    def search(self, query: str, top_k: int = 12) -> list[tuple[ImageMetadata, Image.Image, float]]:
        """Search the index with a natural language query.

        Returns list of (metadata, thumbnail, score) tuples.
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        query_embedding = self._embed_text(query)
        scores, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append((self.metadata[idx], self.thumbnails[idx], float(score)))

        return results

    def save(self, directory: str) -> None:
        """Save the index and metadata to disk."""
        os.makedirs(directory, exist_ok=True)

        # Save FAISS index
        faiss.write_index(self.index, os.path.join(directory, "index.faiss"))

        # Save metadata
        meta_dicts = [asdict(m) for m in self.metadata]
        with open(os.path.join(directory, "metadata.json"), "w") as f:
            json.dump(meta_dicts, f, indent=2)

        # Save thumbnails
        thumb_dir = os.path.join(directory, "thumbnails")
        os.makedirs(thumb_dir, exist_ok=True)
        for i, thumb in enumerate(self.thumbnails):
            thumb.save(os.path.join(thumb_dir, f"{i}.png"))

        print(f"Index saved to {directory}")

    def load(self, directory: str) -> None:
        """Load a previously saved index from disk."""
        self.index = faiss.read_index(os.path.join(directory, "index.faiss"))

        with open(os.path.join(directory, "metadata.json")) as f:
            meta_dicts = json.load(f)
        self.metadata = [ImageMetadata(**d) for d in meta_dicts]

        thumb_dir = os.path.join(directory, "thumbnails")
        self.thumbnails = []
        for i in range(len(self.metadata)):
            thumb = Image.open(os.path.join(thumb_dir, f"{i}.png")).convert("RGB")
            self.thumbnails.append(thumb)

        print(f"Index loaded: {self.index.ntotal} images from {directory}")
