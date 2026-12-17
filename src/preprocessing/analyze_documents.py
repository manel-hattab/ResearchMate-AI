
from pathlib import Path
import re


PROCESSED_DIR = Path("data/processed")


def analyze_document(file_path):

    print("\n" + "=" * 65)
    print(f"ANALYSE : {file_path.name}")
    print("=" * 65)

    # Lecture en UTF-8
    text = file_path.read_text(encoding="utf-8")

    # 1. Informations générales
    print("\n1. INFORMATIONS GENERALES")
    print(f"Nombre de caractères : {len(text)}")
    print(f"Nombre de lignes     : {len(text.splitlines())}")
    print(f"Nombre de mots       : {len(text.split())}")

    # 2. Vérification des lignes vides
    empty_lines = sum(
        1 for line in text.splitlines()
        if not line.strip()
    )

    print("\n2. LIGNES VIDES")
    print(f"Nombre de lignes vides : {empty_lines}")

    # 3. Vérification des titres Markdown
    headings = re.findall(
        r"^#{1,6}\s+.+$",
        text,
        flags=re.MULTILINE
    )

    print("\n3. STRUCTURE DES TITRES")
    print(f"Nombre de titres : {len(headings)}")

    for heading in headings[:10]:
        print(f"  {heading}")

    # 4. Détection des tableaux Markdown
    tables = [
        line for line in text.splitlines()
        if line.strip().startswith("|")
    ]

    print("\n4. TABLEAUX MARKDOWN")
    print(f"Nombre de lignes de tableau : {len(tables)}")

    # 5. Détection des caractères de remplacement
    replacement_chars = text.count("\uFFFD")

    print("\n5. CARACTERES SUSPECTS")
    print(f"Caractères de remplacement : {replacement_chars}")

    # 6. Détection de mots ou symboles répétés
    repeated_spaces = len(re.findall(r" {2,}", text))
    excessive_newlines = len(re.findall(r"\n{4,}", text))

    print("\n6. ESPACES ET SAUTS DE LIGNE")
    print(f"Espaces consécutifs : {repeated_spaces}")
    print(f"Groupes de 4 lignes vides ou plus : {excessive_newlines}")

    # 7. Détection des éventuelles lignes dupliquées
    lines = [
        line.strip()
        for line in text.splitlines()
        if len(line.strip()) > 50
    ]

    duplicates = len(lines) - len(set(lines))

    print("\n7. LIGNES POTENTIELLEMENT DUPLIQUEES")
    print(f"Nombre de lignes dupliquées : {duplicates}")

    print("\nAnalyse terminée pour ce document.")


def show_duplicate_lines(file_path):

    text = file_path.read_text(encoding="utf-8")

    lines = [
        (number, line.strip())
        for number, line in enumerate(text.splitlines(), start=1)
        if len(line.strip()) > 50
    ]

    seen = {}

    print(f"\nDoublons dans : {file_path.name}")

    for number, line in lines:

        if line in seen:
            print(f"\nPremière occurrence : ligne {seen[line]}")
            print(f"Deuxième occurrence : ligne {number}")
            print(f"Contenu : {line[:300]}")

        else:
            seen[line] = number
            

def show_line_context(file_path, target_lines, context=5):

    lines = file_path.read_text(encoding="utf-8").splitlines()

    for target in target_lines:

        print(f"\n========== AUTOUR DE LA LIGNE {target} ==========")

        start = max(0, target - context - 1)
        end = min(len(lines), target + context)

        for index in range(start, end):
            print(f"{index + 1}: {lines[index]}")

def main():

    files = sorted(PROCESSED_DIR.glob("*.md"))

    if not files:
        print("Aucun fichier Markdown trouvé.")
        return

    print(f"Nombre de documents à analyser : {len(files)}")

    for file_path in files:
        analyze_document(file_path)

    print("\n" + "=" * 65)
    print("ANALYSE COMPLETE DU CORPUS")
    print("=" * 65)


if __name__ == "__main__":

    file_path = PROCESSED_DIR / "self_rag.md"

    show_line_context(
        file_path,
        target_lines=[562, 564, 617, 619],
        context=5
    )