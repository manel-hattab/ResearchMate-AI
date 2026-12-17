
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


# Chemin vers le dossier contenant les PDF
PAPERS_DIR = Path("data/papers")


def load_single_pdf(pdf_path: Path):
    """
    Charge un fichier PDF et retourne ses pages
    sous forme de documents LangChain.
    """
    loader = PyPDFLoader(str(pdf_path))
    documents = loader.load()

    return documents


def load_all_pdfs():
    """
    Charge tous les fichiers PDF présents
    dans le dossier data/papers.
    """
    all_documents = []

    pdf_files = sorted(PAPERS_DIR.glob("*.pdf"))

    for pdf_file in pdf_files:
        print(f"Chargement : {pdf_file.name}")

        documents = load_single_pdf(pdf_file)

        all_documents.extend(documents)

        print(f"  Nombre de pages extraites : {len(documents)}")

    return all_documents


if __name__ == "__main__":
    documents = load_all_pdfs()

    print("\n========== RÉSULTAT DU CHARGEMENT ==========")
    print(f"Nombre total de pages : {len(documents)}")

    if documents:
        print("\nExemple de contenu extrait :")
        print(documents[0].page_content[:1000])

        print("\nMétadonnées de la première page :")
        print(documents[0].metadata)
