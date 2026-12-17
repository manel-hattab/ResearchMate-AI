
import re
from pathlib import Path


INPUT_DIR = Path("data/processed")
OUTPUT_DIR = Path("data/cleaned")


def clean_text(text):

    # Normaliser les fins de ligne
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Supprimer les espaces en début et fin de chaque ligne
    lines = [line.strip() for line in text.split("\n")]

    text = "\n".join(lines)

    # Réduire les séquences de plus de deux lignes vides
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Supprimer les espaces en fin de document
    text = text.strip()

    return text


def clean_document(file_path):

    print(f"\nNettoyage : {file_path.name}")

    original_text = file_path.read_text(encoding="utf-8")

    cleaned_text = clean_text(original_text)

    output_path = OUTPUT_DIR / file_path.name

    output_path.write_text(
        cleaned_text,
        encoding="utf-8"
    )

    print(f"Fichier sauvegardé : {output_path}")
    print(f"Caractères avant : {len(original_text)}")
    print(f"Caractères après : {len(cleaned_text)}")
    print(f"Différence : {len(original_text) - len(cleaned_text)}")

    return True

def compare_documents():

    print("\n========== VÉRIFICATION D'INTÉGRITÉ ==========")

    files = sorted(INPUT_DIR.glob("*.md"))

    for file_path in files:

        cleaned_path = OUTPUT_DIR / file_path.name

        original = file_path.read_bytes()
        cleaned = cleaned_path.read_bytes()

        if original == cleaned:
            print(f"[OK] {file_path.name} : identique")
        else:
            print(f"[DIFFÉRENT] {file_path.name}")


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(INPUT_DIR.glob("*.md"))

    if not files:
        print("Aucun fichier Markdown trouvé.")
        return

    success_count = 0

    for file_path in files:
        if clean_document(file_path):
            success_count += 1

    compare_documents()
    print("\n========== BILAN DU NETTOYAGE ==========")
    print(f"Documents trouvés : {len(files)}")
    print(f"Documents nettoyés : {success_count}")


if __name__ == "__main__":
    main()
