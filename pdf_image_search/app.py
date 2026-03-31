"""Gradio web UI for natural language image search."""

import gradio as gr

from .extractor import extract_images_from_directory
from .indexer import ImageIndex

index: ImageIndex | None = None


def index_pdfs(pdf_directory: str, progress=gr.Progress()) -> str:
    """Extract and index images from all PDFs in a directory."""
    global index

    if not pdf_directory or not pdf_directory.strip():
        return "Please enter a directory path."

    pdf_directory = pdf_directory.strip()

    progress(0, desc="Extracting images from PDFs...")
    images = extract_images_from_directory(pdf_directory)

    if not images:
        return "No images found in the specified directory."

    progress(0.5, desc=f"Building CLIP index for {len(images)} images...")
    index = ImageIndex()
    index.build(images)

    return f"Indexed {len(images)} images from PDFs in: {pdf_directory}"


def search_images(query: str, num_results: int) -> list[tuple]:
    """Search indexed images with a natural language query."""
    if index is None or index.index is None:
        return []

    if not query or not query.strip():
        return []

    results = index.search(query.strip(), top_k=int(num_results))

    gallery_items = []
    for metadata, thumbnail, score in results:
        caption = f"{metadata.label} (score: {score:.3f})"
        gallery_items.append((thumbnail, caption))

    return gallery_items


def save_index(save_path: str) -> str:
    """Save the current index to disk."""
    if index is None or index.index is None:
        return "No index to save. Please index PDFs first."
    if not save_path or not save_path.strip():
        return "Please enter a save path."
    index.save(save_path.strip())
    return f"Index saved to: {save_path.strip()}"


def load_index(load_path: str) -> str:
    """Load a previously saved index."""
    global index
    if not load_path or not load_path.strip():
        return "Please enter an index path."
    index = ImageIndex()
    index.load(load_path.strip())
    return f"Loaded index with {index.index.ntotal} images."


def create_ui() -> gr.Blocks:
    """Create the Gradio interface."""
    with gr.Blocks(
        title="PDF Image Search",
        theme=gr.themes.Soft(),
    ) as app:
        gr.Markdown("# PDF Image Search")
        gr.Markdown("Search through images in your PDFs using natural language.")

        with gr.Tab("Index"):
            with gr.Row():
                pdf_dir_input = gr.Textbox(
                    label="PDF Directory",
                    placeholder="/path/to/your/pdfs",
                    scale=3,
                )
                index_btn = gr.Button("Index PDFs", variant="primary", scale=1)
            index_status = gr.Textbox(label="Status", interactive=False)
            index_btn.click(index_pdfs, inputs=[pdf_dir_input], outputs=[index_status])

            gr.Markdown("---")
            with gr.Row():
                save_path = gr.Textbox(
                    label="Save/Load Index Path",
                    placeholder="/path/to/save/index",
                    scale=3,
                )
                save_btn = gr.Button("Save Index", scale=1)
                load_btn = gr.Button("Load Index", scale=1)
            save_load_status = gr.Textbox(label="Status", interactive=False)
            save_btn.click(save_index, inputs=[save_path], outputs=[save_load_status])
            load_btn.click(load_index, inputs=[save_path], outputs=[save_load_status])

        with gr.Tab("Search"):
            with gr.Row():
                query_input = gr.Textbox(
                    label="Search Query",
                    placeholder="e.g., 'a graph showing revenue growth' or 'photo of a dog'",
                    scale=3,
                )
                num_results = gr.Slider(
                    minimum=1, maximum=50, value=12, step=1,
                    label="Results",
                    scale=1,
                )
                search_btn = gr.Button("Search", variant="primary", scale=1)

            gallery = gr.Gallery(
                label="Search Results",
                columns=4,
                height="auto",
                object_fit="contain",
            )

            search_btn.click(
                search_images,
                inputs=[query_input, num_results],
                outputs=[gallery],
            )
            query_input.submit(
                search_images,
                inputs=[query_input, num_results],
                outputs=[gallery],
            )

    return app
