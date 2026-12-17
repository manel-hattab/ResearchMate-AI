
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType


PAPERS_DIR = Path("data/papers")
OUTPUT_DIR = Path("data/processed")


def create_converter():

    pipeline_options = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=True,
        do_code_enrichment=False,
        do_formula_enrichment=False,
    )

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options
            )
        }
    )

    return converter


def process_pdf(pdf_path, converter):

    print(f"\nTraitement : {pdf_path.name}")

    loader = DoclingLoader(
        file_path=str(pdf_path),
        converter=converter,
        export_type=ExportType.MARKDOWN,
    )

    documents = loader.load()

    if not documents:
        print("Aucun contenu extrait.")
        return False

    document = documents[0]

    # Préparation du nom du fichier Markdown
    output_name = pdf_path.stem + ".md"
    output_path = OUTPUT_DIR / output_name

    # Sauvegarde du texte extrait
    output_path.write_text(
        document.page_content,
        encoding="utf-8"
    )

    print(f"Document sauvegardé : {output_path}")
    print(f"Longueur : {len(document.page_content)} caractères")

    return True


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(PAPERS_DIR.glob("*.pdf"))

    if not pdf_files:
        print("Aucun fichier PDF trouvé.")
        return

    converter = create_converter()

    success_count = 0

    for pdf_path in pdf_files:
        if process_pdf(pdf_path, converter):
            success_count += 1

    print("\n========== BILAN ==========")
    print(f"PDF trouvés : {len(pdf_files)}")
    print(f"PDF traités : {success_count}")
    print(f"PDF non traités : {len(pdf_files) - success_count}")


if __name__ == "__main__":
    main()
