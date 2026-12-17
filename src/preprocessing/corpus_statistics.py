from pathlib import Path
import re
from collections import Counter


CLEANED_DIR = Path("data/cleaned")


def analyze_document_stats(file_path):
    """Analyse statistique detaillee d un document pour dimensionner le chunking"""
    
    text = file_path.read_text(encoding="utf-8")
    
    # Sections (titres Markdown)
    sections = re.findall(r'^(#{1,6})\s+(.+)$', text, re.MULTILINE)
    section_levels = Counter(len(level) for level, _ in sections)
    
    # Paragraphes (separes par lignes vides)
    paragraphs = [p for p in text.split('\n\n') if p.strip()]
    para_lengths = [len(p) for p in paragraphs]
    
    # Tableaux Markdown
    table_lines = [line for line in text.split('\n') if line.strip().startswith('|')]
    
    # Estimation tokens (approximative : 1 token = 4 caracteres en anglais)
    estimated_tokens = len(text) // 4
    
    # Estimation nombre de chunks avec chunk_size=1000
    # Formule : chunks = tokens / (chunk_size - overlap)
    chunks_1000_200 = estimated_tokens // (250 - 50)  # 1000 chars = 250 tokens, overlap 200 chars = 50 tokens
    
    return {
        'name': file_path.stem,
        'chars': len(text),
        'words': len(text.split()),
        'lines': len(text.split('\n')),
        'estimated_tokens': estimated_tokens,
        'sections': {
            'total': len(sections),
            'by_level': dict(section_levels)
        },
        'paragraphs': {
            'count': len(paragraphs),
            'avg_length': sum(para_lengths) // len(paragraphs) if paragraphs else 0,
            'min_length': min(para_lengths) if paragraphs else 0,
            'max_length': max(para_lengths) if paragraphs else 0,
        },
        'tables': {
            'lines': len(table_lines)
        },
        'estimated_chunks': chunks_1000_200
    }


def print_document_stats(stats):
    """Affiche les statistiques d un document de maniere formatee"""
    
    print("\n" + "=" * 70)
    print(f"STATISTIQUES : {stats['name']}")
    print("=" * 70)
    
    print("\n1. VOLUMETRIE GENERALE")
    print(f"   Caracteres      : {stats['chars']:>10,}")
    print(f"   Mots            : {stats['words']:>10,}")
    print(f"   Lignes          : {stats['lines']:>10,}")
    print(f"   Tokens estimes  : {stats['estimated_tokens']:>10,}")
    
    print("\n2. STRUCTURE DU DOCUMENT")
    print(f"   Sections totales : {stats['sections']['total']}")
    if stats['sections']['by_level']:
        for level in sorted(stats['sections']['by_level'].keys()):
            count = stats['sections']['by_level'][level]
            print(f"     H{level} : {count}")
    
    print("\n3. PARAGRAPHES")
    print(f"   Nombre          : {stats['paragraphs']['count']}")
    print(f"   Longueur moy.   : {stats['paragraphs']['avg_length']:>10,} caracteres")
    print(f"   Longueur min    : {stats['paragraphs']['min_length']:>10,} caracteres")
    print(f"   Longueur max    : {stats['paragraphs']['max_length']:>10,} caracteres")
    
    print("\n4. TABLEAUX")
    print(f"   Lignes de tableau : {stats['tables']['lines']}")
    
    print("\n5. ESTIMATION CHUNKING")
    print(f"   Chunks attendus (chunk_size=1000, overlap=200) : ~{stats['estimated_chunks']}")


def analyze_corpus():
    """Analyse statistique complete du corpus"""
    
    files = sorted(CLEANED_DIR.glob("*.md"))
    
    if not files:
        print("Aucun fichier Markdown trouve dans data/cleaned/")
        return
    
    print("\n" + "=" * 70)
    print("ANALYSE STATISTIQUE DU CORPUS - ResearchMate AI")
    print("=" * 70)
    print(f"\nNombre de documents : {len(files)}")
    
    all_stats = []
    
    for file_path in files:
        stats = analyze_document_stats(file_path)
        all_stats.append(stats)
        print_document_stats(stats)
    
    # Statistiques globales du corpus
    print("\n\n" + "=" * 70)
    print("STATISTIQUES GLOBALES DU CORPUS")
    print("=" * 70)
    
    total_chars = sum(s['chars'] for s in all_stats)
    total_tokens = sum(s['estimated_tokens'] for s in all_stats)
    total_sections = sum(s['sections']['total'] for s in all_stats)
    total_paragraphs = sum(s['paragraphs']['count'] for s in all_stats)
    total_chunks = sum(s['estimated_chunks'] for s in all_stats)
    
    print(f"\nCaracteres totaux      : {total_chars:>12,}")
    print(f"Tokens estimes totaux  : {total_tokens:>12,}")
    print(f"Sections totales       : {total_sections:>12,}")
    print(f"Paragraphes totaux     : {total_paragraphs:>12,}")
    print(f"\nChunks attendus (1000/200) : ~{total_chunks}")
    print(f"Taille moyenne chunk   : ~{total_tokens // total_chunks} tokens" if total_chunks > 0 else "")
    
    print("\n" + "=" * 70)
    print("Analyse terminee. Pret pour le chunking !")
    print("=" * 70)


def main():
    """Point d entree principal"""
    analyze_corpus()


if __name__ == "__main__":
    main()
