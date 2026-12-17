
import json
from pathlib import Path
from datetime import datetime, timezone

from src.ingestion.save_documents import create_converter


PAPERS_DIR = Path("data/papers")
CLEANED_DIR = Path("data/cleaned")
METADATA_DIR = Path("data/metadata")


def extract_metadata(pdf_path, converter):

    print(f"\nExtraction : {pdf_path.name}")

    result = converter.convert(str(pdf_path))
    doc = result.document

    export_data = doc.export_to_dict()

    # Informations sur les pages
    pages = {}

    for page_id, page_data in export_data.get("pages", {}).items():

        page_size = page_data.get("size", {})

        pages[page_id] = {
            "page_no": page_data.get("page_no"),
            "width": page_size.get("width"),
            "height": page_size.get("height")
        }

    # Identifiant du document
    document_id = export_data.get("name", pdf_path.stem)

    # Informations de provenance
    origin = export_data.get("origin") or {}

    metadata = {
        "document_id": document_id,

        "source": {
            "filename": origin.get("filename", pdf_path.name),
            "path": str(pdf_path),
            "format": origin.get("mimetype", "application/pdf"),
            "binary_hash": origin.get("binary_hash")
        },

        "processing": {
            "tool": "Docling",
            "processed_at": datetime.now(timezone.utc).isoformat(),
            "page_count": len(doc.pages),
            "markdown_path": str(CLEANED_DIR / f"{pdf_path.stem}.md")
        },

        "pages": pages
    }

    return metadata


def save_metadata(pdf_path, metadata):

    output_path = METADATA_DIR / f"{pdf_path.stem}.json"

    with output_path.open("w", encoding="utf-8") as file:

        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"JSON sauvegardé : {output_path}")


def main():

    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(PAPERS_DIR.glob("*.pdf"))

    if not pdf_files:
        print("Aucun PDF trouvé.")
        return

    converter = create_converter()

    success_count = 0

    for pdf_path in pdf_files:

        try:
            metadata = extract_metadata(pdf_path, converter)

            save_metadata(pdf_path, metadata)

            print(f"Pages : {metadata['processing']['page_count']}")

            success_count += 1

        except Exception as error:
            print(f"Erreur pour {pdf_path.name} : {error}")

    print("\n========== BILAN ==========")
    print(f"Documents trouvés : {len(pdf_files)}")
    print(f"Documents traités : {success_count}")
    print(f"Documents échoués : {len(pdf_files) - success_count}")


if __name__ == "__main__":
    main()
