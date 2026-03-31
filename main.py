"""CLI entry point for PDF Image Search."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Search images in PDFs using natural language"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- index command ---
    index_parser = subparsers.add_parser("index", help="Extract and index images from PDFs")
    index_parser.add_argument("pdf_dir", help="Directory containing PDF files")
    index_parser.add_argument(
        "-o", "--output", default="./image_index",
        help="Directory to save the index (default: ./image_index)",
    )
    index_parser.add_argument(
        "--no-recursive", action="store_true",
        help="Don't search subdirectories for PDFs",
    )

    # --- search command (CLI) ---
    search_parser = subparsers.add_parser("search", help="Search indexed images from the terminal")
    search_parser.add_argument("query", help="Natural language search query")
    search_parser.add_argument(
        "-i", "--index-dir", default="./image_index",
        help="Path to saved index (default: ./image_index)",
    )
    search_parser.add_argument(
        "-n", "--num-results", type=int, default=5,
        help="Number of results to show (default: 5)",
    )

    # --- ui command ---
    ui_parser = subparsers.add_parser("ui", help="Launch the Gradio web UI")
    ui_parser.add_argument(
        "--port", type=int, default=7860,
        help="Port to run the UI on (default: 7860)",
    )
    ui_parser.add_argument(
        "--share", action="store_true",
        help="Create a public Gradio share link",
    )

    args = parser.parse_args()

    if args.command == "index":
        from pdf_image_search.extractor import extract_images_from_directory
        from pdf_image_search.indexer import ImageIndex

        images = extract_images_from_directory(
            args.pdf_dir, recursive=not args.no_recursive
        )
        if not images:
            print("No images found.")
            sys.exit(1)

        idx = ImageIndex()
        idx.build(images)
        idx.save(args.output)

    elif args.command == "search":
        from pdf_image_search.indexer import ImageIndex

        idx = ImageIndex()
        idx.load(args.index_dir)

        results = idx.search(args.query, top_k=args.num_results)
        if not results:
            print("No results found.")
            sys.exit(0)

        print(f"\nTop {len(results)} results for: \"{args.query}\"\n")
        for i, (meta, _thumb, score) in enumerate(results, 1):
            print(f"  {i}. {meta.label}")
            print(f"     File: {meta.pdf_path}")
            print(f"     Size: {meta.width}x{meta.height}  Score: {score:.3f}")
            print()

    elif args.command == "ui":
        from pdf_image_search.app import create_ui

        app = create_ui()
        app.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
