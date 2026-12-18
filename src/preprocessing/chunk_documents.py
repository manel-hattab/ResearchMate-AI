
"""
ResearchMate-AI
Hybrid document chunking for scientific papers.

Input:
    data/cleaned/*.md
    data/metadata/*.json

Output:
    data/chunks/*_chunks.json
"""

import json
import re
from pathlib import Path
from typing import Any


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Minimum proportion of a chunk before searching backward
# for a whitespace boundary.
MIN_SPLIT_RATIO = 0.75


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file using UTF-8 encoding."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_whitespace(text: str) -> str:
    """Normalize excessive spaces without destroying Markdown."""
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def get_document_id(filename: str) -> str:
    """Create a stable document identifier from a filename."""
    return Path(filename).stem


def get_section_slug(document_id: str) -> str:
    """Create a short prefix for chunk identifiers."""
    return re.sub(r"[^a-zA-Z0-9]+", "_", document_id).strip("_").lower()


# ============================================================
# 3. MARKDOWN STRUCTURE DETECTION
# ============================================================

def is_heading(line: str) -> bool:
    """Return True if a line is a Markdown heading."""
    return bool(re.match(r"^\s{0,3}#{1,6}\s+", line))


def extract_heading(line: str) -> tuple[int, str]:
    """Return heading level and heading text."""
    match = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line)

    if not match:
        return 0, ""

    return len(match.group(1)), match.group(2).strip()


def is_table_line(line: str) -> bool:
    """Detect a Markdown table row."""
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|")


def is_table_separator(line: str) -> bool:
    """Detect a Markdown table separator row."""
    if not is_table_line(line):
        return False

    cells = line.strip().strip("|").split("|")

    return bool(cells) and all(
        re.fullmatch(r"\s*:?-{3,}:?\s*", cell)
        for cell in cells
    )


def is_table_start(lines: list[str], index: int) -> bool:
    """Check whether a Markdown table starts at a given line."""
    if index + 1 >= len(lines):
        return False

    return (
        is_table_line(lines[index])
        and is_table_separator(lines[index + 1])
    )


# ============================================================
# 4. DOCUMENT PARSING
# ============================================================

def parse_markdown(markdown: str) -> list[dict[str, Any]]:
    """
    Parse Markdown into structural blocks:
    - paragraphs
    - tables
    - headings

    Each block retains its section information.
    """

    lines = markdown.splitlines()

    blocks = []
    paragraph_lines = []
    table_lines = []

    section_stack: list[dict[str, Any]] = []
    current_section = ""

    def section_path() -> list[str]:
        return [item["title"] for item in section_stack]

    def flush_paragraph():
        nonlocal paragraph_lines

        if paragraph_lines:
            content = normalize_whitespace(
                "\n".join(paragraph_lines)
            )

            if content:
                blocks.append({
                    "type": "paragraph",
                    "content": content,
                    "section": current_section,
                    "section_path": section_path()
                })

            paragraph_lines = []

    def flush_table():
        nonlocal table_lines

        if table_lines:
            content = "\n".join(
                line.rstrip() for line in table_lines
            ).strip()

            if content:
                blocks.append({
                    "type": "table",
                    "content": content,
                    "section": current_section,
                    "section_path": section_path()
                })

            table_lines = []

    index = 0

    while index < len(lines):
        line = lines[index]

        # Heading
        if is_heading(line):
            flush_paragraph()
            flush_table()

            level, title = extract_heading(line)

            section_stack[:] = [
                item for item in section_stack
                if item["level"] < level
            ]

            section_stack.append({
                "level": level,
                "title": title
            })

            current_section = title
            index += 1
            continue

        # Table
        if is_table_start(lines, index):
            flush_paragraph()
            flush_table()

            while index < len(lines) and is_table_line(lines[index]):
                table_lines.append(lines[index])
                index += 1

            flush_table()
            continue

        # Continuation of a table
        if table_lines and is_table_line(line):
            table_lines.append(line)
            index += 1
            continue

        # Empty line separates paragraphs
        if not line.strip():
            flush_paragraph()
            flush_table()
            index += 1
            continue

        # Normal paragraph, list, caption, formula marker, etc.
        paragraph_lines.append(line)
        index += 1

    flush_paragraph()
    flush_table()

    return blocks


# ============================================================
# 5. BIBLIOGRAPHIC TABLE FILTER
# ============================================================

def is_author_affiliation_table(block: dict[str, Any]) -> bool:
    """
    Identify the initial author/affiliation table.

    The filter is deliberately conservative:
    - It must be before the Abstract section.
    - It must contain email addresses.
    - It must contain affiliation indicators.

    Other tables are preserved.
    """

    if block["type"] != "table":
        return False

    section = block.get("section", "").strip().lower()

    # Only consider a table before the Abstract section.
    if section not in ("", "title"):
        return False

    content = block["content"].lower()

    has_email = bool(
        re.search(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", content)
    )

    affiliation_terms = [
        "google",
        "university",
        "research",
        "institute",
        "laboratory"
    ]

    has_affiliation = any(
        term in content for term in affiliation_terms
    )

    return has_email and has_affiliation


# ============================================================
# 6. LONG PARAGRAPH SPLITTING
# ============================================================

def split_long_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """
    Split long text into overlapping pieces.

    Splits preferably at whitespace boundaries.
    """

    text = text.strip()

    if len(text) <= chunk_size:
        return [text] if text else []

    if overlap >= chunk_size:
        raise ValueError(
            "CHUNK_OVERLAP must be smaller than CHUNK_SIZE."
        )

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        if end < text_length:
            minimum_end = start + int(
                chunk_size * MIN_SPLIT_RATIO
            )

            whitespace_position = text.rfind(
                " ", minimum_end, end
            )

            newline_position = text.rfind(
                "\n", minimum_end, end
            )

            best_position = max(
                whitespace_position,
                newline_position
            )

            if best_position > start:
                end = best_position

        piece = text[start:end].strip()

        if piece:
            chunks.append(piece)

        if end >= text_length:
            break

        next_start = max(0, end - overlap)

        # Avoid getting stuck if a boundary cannot advance.
        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


# ============================================================
# 7. PARAGRAPH CHUNKING
# ============================================================

def chunk_paragraph_blocks(
    blocks: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    Combine paragraphs from the same section until the target
    size is reached. Oversized paragraphs are split separately.
    """

    result = []
    current_parts = []
    current_length = 0
    current_section = ""
    current_section_path = []

    def flush_current():
        nonlocal current_parts
        nonlocal current_length

        if not current_parts:
            return

        result.append({
            "type": "paragraph",
            "content": "\n\n".join(current_parts),
            "section": current_section,
            "section_path": current_section_path
        })

        current_parts = []
        current_length = 0

    for block in blocks:
        content = block["content"]
        section = block["section"]

        # Do not combine content from different sections.
        if current_parts and section != current_section:
            flush_current()

        current_section = section
        current_section_path = block["section_path"]

        # Split an oversized paragraph.
        if len(content) > CHUNK_SIZE:
            flush_current()

            for part in split_long_text(content):
                result.append({
                    "type": "paragraph",
                    "content": part,
                    "section": section,
                    "section_path": block["section_path"]
                })

            continue

        separator_length = 2 if current_parts else 0
        proposed_length = (
            current_length + separator_length + len(content)
        )

        if current_parts and proposed_length > CHUNK_SIZE:
            flush_current()

        current_parts.append(content)
        current_length += (
            (2 if len(current_parts) > 1 else 0) + len(content)
        )

    flush_current()

    return result


# ============================================================
# 8. TABLE CHUNKING
# ============================================================

def split_table(
    table_content: str,
    chunk_size: int = CHUNK_SIZE
) -> list[str]:
    """
    Split Markdown tables while preserving all cell content.

    Short tables remain intact.
    Long tables are split by rows.
    Oversized rows are split into smaller text fragments.
    Headers and questions are repeated for context.
    """

    import textwrap

    lines = [
        line.strip()
        for line in table_content.splitlines()
        if is_table_line(line)
    ]

    if len(lines) < 2 or not is_table_separator(lines[1]):
        return [table_content]

    def parse_row(line: str) -> list[str]:
        return [
            cell.strip()
            for cell in line.strip().strip("|").split("|")
        ]

    header_cells = parse_row(lines[0])
    data_rows = [parse_row(line) for line in lines[2:]]

    # Compact Markdown formatting to remove unnecessary spaces.
    header = "| " + " | ".join(header_cells) + " |"
    separator = "| " + " | ".join(
        ["---"] * len(header_cells)
    ) + " |"

    def build_table(row: list[str]) -> str:
        formatted_row = "| " + " | ".join(row) + " |"
        return "\n".join([header, separator, formatted_row])

    # Keep short tables intact.
    compact_table = "\n".join(
        [header, separator] +
        [
            "| " + " | ".join(row) + " |"
            for row in data_rows
        ]
    )

    if len(compact_table) <= chunk_size:
        return [compact_table]

    chunks = []
    current_rows = []

    def flush_rows():
        nonlocal current_rows

        if current_rows:
            chunks.append(
                "\n".join(
                    [header, separator] + [
                        "| " + " | ".join(row) + " |"
                        for row in current_rows
                    ]
                )
            )
            current_rows = []

    for row in data_rows:

        candidate = build_table(row)

        # Normal row: add it if it fits.
        if len(candidate) <= chunk_size:
            current_content = "\n".join(
                [header, separator] + [
                    "| " + " | ".join(r) + " |"
                    for r in current_rows
                ]
            ) if current_rows else ""

            if current_rows and (
                len(current_content) + len(candidate) + 1
                > chunk_size
            ):
                flush_rows()

            current_rows.append(row)
            continue

        # Oversized row: flush previous rows first.
        flush_rows()

        # Keep the first cell (usually the question) as context.
        context = row[0] if row else ""

        other_cells = row[1:]

        # Split long cells into readable fragments.
        fragments = [
            textwrap.wrap(
                cell,
                width=300,
                break_long_words=True,
                break_on_hyphens=False
            ) or [""]
            for cell in other_cells
        ]

        part_count = max(
            (len(parts) for parts in fragments),
            default=1
        )

        for part_index in range(part_count):
            fragment_row = [context]

            for parts in fragments:
                fragment = (
                    parts[part_index]
                    if part_index < len(parts)
                    else ""
                )
                fragment_row.append(fragment)

            chunks.append(build_table(fragment_row))

    flush_rows()

    return chunks or [header + "\n" + separator]


# ============================================================
# 9. COMPLETE DOCUMENT CHUNKING
# ============================================================

def create_chunks(
    blocks: list[dict[str, Any]],
    document_id: str,
    source: str
) -> list[dict[str, Any]]:
    """Create final chunks with metadata and unique IDs."""

# Keep all blocks, including author and affiliation tables.
    filtered_blocks = blocks


    # Group consecutive paragraphs without mixing tables.
    processed_blocks = []
    paragraph_group = []

    def flush_paragraph_group():
        nonlocal paragraph_group

        if paragraph_group:
            processed_blocks.extend(
                chunk_paragraph_blocks(paragraph_group)
            )
            paragraph_group = []

    for block in filtered_blocks:
        if block["type"] == "paragraph":
            paragraph_group.append(block)
        else:
            flush_paragraph_group()

            if block["type"] == "table":
                table_parts = split_table(block["content"])

                for part in table_parts:
                    processed_blocks.append({
                        "type": "table",
                        "content": part,
                        "section": block["section"],
                        "section_path": block["section_path"]
                    })

    flush_paragraph_group()

    prefix = get_section_slug(document_id)
    final_chunks = []

    for index, block in enumerate(processed_blocks, start=1):
        content = block["content"].strip()

        if not content:
            continue

        final_chunks.append({
            "chunk_id": f"{prefix}_{index:04d}",
            "source": source,
            "section": block["section"],
            "section_path": block["section_path"],
            "chunk_index": index,
            "chunk_type": block["type"],
            "content": content
        })

    return final_chunks


# ============================================================
# 10. PROCESS ONE DOCUMENT
# ============================================================

def process_document(markdown_path: Path) -> dict[str, Any]:
    """Process one Markdown document and save its chunks."""

    document_id = get_document_id(markdown_path.name)
    metadata_path = METADATA_DIR / f"{document_id}.json"

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}"
        )

    metadata = load_json(metadata_path)

    markdown = markdown_path.read_text(encoding="utf-8")

    source = metadata.get("source", {}).get(
        "filename",
        f"{document_id}.pdf"
    )

    page_count = metadata.get("processing", {}).get(
        "page_count"
    )

    print(f"\nProcessing: {markdown_path.name}")
    print(f"  Source PDF: {source}")
    print(f"  PDF pages: {page_count}")

    blocks = parse_markdown(markdown)

    print(f"  Markdown blocks detected: {len(blocks)}")

    chunks = create_chunks(
        blocks=blocks,
        document_id=document_id,
        source=source
    )

    output_data = {
        "document_id": document_id,
        "source": source,
        "page_count": page_count,
        "chunking_config": {
            "strategy": "hybrid",
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP
        },
        "chunk_count": len(chunks),
        "chunks": chunks
    }

    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        CHUNKS_DIR / f"{document_id}_chunks.json"
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            output_data,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"  Chunks created: {len(chunks)}")
    print(f"  Output: {output_path.relative_to(PROJECT_ROOT)}")

    return output_data


# ============================================================
# 11. PROCESS ALL DOCUMENTS
# ============================================================

def main():
    """Process all cleaned Markdown documents."""

    print("=" * 60)
    print("ResearchMate-AI | Hybrid Chunking")
    print("=" * 60)

    if not CLEANED_DIR.exists():
        raise FileNotFoundError(
            f"Cleaned directory not found: {CLEANED_DIR}"
        )

    markdown_files = sorted(CLEANED_DIR.glob("*.md"))

    if not markdown_files:
        print("No Markdown documents found.")
        return

    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    total_chunks = 0

    for markdown_path in markdown_files:
        result = process_document(markdown_path)
        total_chunks += result["chunk_count"]

    print("\n" + "=" * 60)
    print("CHUNKING SUMMARY")
    print("=" * 60)
    print(f"Documents processed: {len(markdown_files)}")
    print(f"Total chunks created: {total_chunks}")
    print(f"Output directory: {CHUNKS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
