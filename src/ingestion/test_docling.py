
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType


PAPERS_DIR = Path("data/papers")

def test_docling_loading(pdf_path):

    print("Chargement du PDF avec Docling sans OCR...")

    # Configuration du pipeline PDF
    pipeline_options = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=True,
        do_code_enrichment=False,
        do_formula_enrichment=False,
    )

    # Création du convertisseur
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options
            )
        }
    )

    # Chargement du PDF avec LangChain
    loader = DoclingLoader(
        file_path=str(pdf_path),
        converter=converter,
        export_type=ExportType.MARKDOWN,
    )

    documents = loader.load()

    print("\n========== RESULTAT DOCLING ==========")
    print(f"Nombre de documents : {len(documents)}")

    if documents:
        docling_document = documents[0]

        print("\nMétadonnées :")
        print(docling_document.metadata)

        print("\nTexte extrait (2000 premiers caractères) :")
        print(docling_document.page_content[:2000])

        print("\nLongueur totale du texte :")
        print(len(docling_document.page_content))

        return docling_document.page_content

    return ""


def compare_with_pypdf(docling_text):

    from langchain_community.document_loaders import PyPDFLoader

    print("\n========== COMPARAISON AVEC PYPDF ==========")

    # Chargement avec PyPDFLoader
    loader = PyPDFLoader(str(PDF_PATH))
    pypdf_documents = loader.load()

    # Regroupement du texte de toutes les pages
    pypdf_text = "\n".join(
        page.page_content for page in pypdf_documents
    )

    print(f"\nNombre de pages PyPDFLoader : {len(pypdf_documents)}")
    print(f"Longueur PyPDFLoader       : {len(pypdf_text)} caractères")
    print(f"Longueur Docling           : {len(docling_text)} caractères")

    print("\n--- Début du texte PyPDFLoader (1000 caractères) ---")
    print(pypdf_text[:1000])

    print("\n--- Début du texte Docling (1000 caractères) ---")
    print(docling_text[:1000])

    # Comparaison des longueurs
    difference = abs(len(pypdf_text) - len(docling_text))

    print("\n========== RÉSUMÉ ==========")
    print(f"Différence de longueur : {difference} caractères")


if __name__ == "__main__":

    pdf_files = sorted(PAPERS_DIR.glob("*.pdf"))

    for pdf_path in pdf_files:

        print("\n" + "=" * 60)
        print(f"ARTICLE : {pdf_path.name}")
        print("=" * 60)

        docling_text = test_docling_loading(pdf_path)

        if docling_text:
            print(
                f"\nExtraction réussie : "
                f"{len(docling_text)} caractères"
            )
        else:
            print("\nAucun texte extrait.")