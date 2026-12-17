#!/usr/bin/env python3
"""Turn each chapter folder's card files into one flashcard deck.

Expected layout — one folder per chapter:

    textbook/
      hands_on_ml/
        ch01-machine-learning-landscape/
          notes.ipynb                <- your notes (ignored here)
          exercises.md               <- the book's end-of-chapter questions
          additional_exercises.md    <- our own cards on the chapter, not the author's

Either card file is optional; a folder with at least one becomes a deck, with
the book's exercise cards first, then the additional ones. Only chapter folders
count (one level below a book folder): a card file anywhere else, like a
book-level list of every exercise, is skipped. Both files use the same format:

    # Chapter 1 - The Machine Learning Landscape   <- deck title (first H1)

    ## 1. How would you define machine learning?   <- card front
    Machine Learning is about building systems...  <- card back (until next ##)

An answer can end with a line saying where the book covers it, which the page
shows as "find it in the book" (page numbers link into the book's PDF when one
sits in the book folder). Pages are the PDF's page numbers:

    Pages: 211-213, 220 (Precision and Recall; The Precision/Recall Trade-Off)

A card can also carry, all optional:

    ## 104. Your validation error rises every epoch. What do you check first?
    Type: scenario                  <- or "foundation": shown as a label on the card

    Answer text...

    Figure: kfold.svg | How 5 folds rotate    <- an image from the chapter's figures/
                                                 folder, shown at that spot in the answer
    ```math
    F1 = 2 × precision × recall / (precision + recall)    <- a formula, shown as a
    ```                                                      display block

    Pages: 201-202 (Confusion Matrices)

    ### Choices                     <- multiple-choice mode: exactly 4 options,
    + The one correct answer           "+" marks the correct one
    - A plausible wrong answer
    - Another, ideally a neighbouring concept's definition
    - Another

Figures are made by each chapter's figures/make_figures.py (matplotlib, styled by
figstyle.py here), so they can be regenerated.

The leading "1." is optional; cards are numbered by position when it's absent.
Every "##" heading becomes a card, so keep stray sections out of these files (or
demote them to "###", which is treated as part of the answer body). Text before
the first "##" is ignored, so it's a good place for notes about the file.

Answers are plain text: hard-wrapped lines are joined, but "- " and "1. " list
items stay on their own lines, and ``` fenced code blocks are kept line for line
(the page shows them in a monospace font).

A chapter folder can also hold coding_problems.md: problems you solve by
writing code, shown on the page's "Coding problems" tab. One "##" per problem:

    ## 3. Stratified k-fold by hand         <- problem title
    Source: book exercise 4 (part 1 of 2)   <- or "flashcard a3", or "ours"
    Solution: author                        <- or "ours"

    What to build, in plain text (``` blocks allowed).

    ### Starter                             <- optional: code the editor starts with
    ```python
    ...
    ```

    ### Hints                               <- one numbered item per step, in
    1. Import StratifiedKFold and clone.       English / pseudocode, revealed
    2. Loop over skfolds.split(X, y)...        one at a time

    ### Solution                            <- reference solution: prose + code
    ```python
    ...
    ```

Usage:
    python3 textbook/flashcards/build_cards.py

Writes textbook/flashcards/cards.js, which index.html loads directly (a plain
script tag, so opening the page as a file:// URL works without a web server).
"""

import json
import re
import sys
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TEXTBOOK_DIR = REPO_ROOT / "textbook"
OUTPUT = Path(__file__).resolve().parent / "cards.js"

# (filename, card kind, key prefix) — decks list the book's exercises first.
CARD_FILES = [
    ("exercises.md", "exercise", "e"),
    ("additional_exercises.md", "additional", "a"),
]

TITLE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+")
# A card front: an H2 heading, with an optional "12." prefix we strip for display.
CARD_HEADING = re.compile(r"^##\s+(?:(\d{1,3})\.\s*)?(.+?)\s*$", re.MULTILINE)
FENCE = re.compile(r"^[ \t]*```.*?^[ \t]*```[ \t]*$", re.MULTILINE | re.DOTALL)

# "Pages: 211-213, 220 (Section; Other Section)" as an answer's last line.
PAGES = re.compile(r"^Pages?:[ \t]*(\d[\d\s,\-–]*?)[ \t]*(?:\((.+)\))?[ \t]*$", re.MULTILINE)

CHOICES = re.compile(r"^###\s+Choices\s*$", re.MULTILINE | re.IGNORECASE)
CHOICE = re.compile(r"^([+-])\s+(.+)$")
TYPE = re.compile(r"^Type:[ \t]*(\w+)[ \t]*$", re.MULTILINE | re.IGNORECASE)
CARD_TYPES = ("foundation", "scenario")
FIGURE = re.compile(r"^Figure:[ \t]*(\S+?)[ \t]*(?:\|[ \t]*(.*?))?[ \t]*$", re.MULTILINE)

PROBLEMS_FILE = "coding_problems.md"
SECTION = re.compile(r"^###\s+(Starter|Hints|Solution)\s*$", re.MULTILINE | re.IGNORECASE)
FIELD = re.compile(r"^(Source|Solution):\s*(.+?)\s*$", re.IGNORECASE)
HINT_ITEM = re.compile(r"^\d{1,2}[.)]\s+")
BOOK_SOURCE = re.compile(r"^book exercise\s+(\d+)(.*)$", re.IGNORECASE)
CARD_SOURCE = re.compile(r"^flashcard\s+([ae]\d+)$", re.IGNORECASE)


def normalize(text):
    """unwrap() the prose, but keep ``` code blocks exactly as written."""
    parts, start = [], 0
    for fence in FENCE.finditer(text):
        parts.append(unwrap(text[start:fence.start()]))
        code = textwrap.dedent(fence.group()).splitlines()
        parts.append("\n".join(line.rstrip() for line in code))
        start = fence.end()
    parts.append(unwrap(text[start:]))
    return "\n\n".join(part for part in parts if part)


def unwrap(text):
    """Unwrap hard-wrapped prose, keeping paragraph breaks and list items.

    A wrapped line is joined onto the one above it, unless it starts a list
    item ("- ", "* ", "1. "), which stays on its own line.
    """
    paragraphs = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = []
        for raw in block.splitlines():
            line = " ".join(raw.split())
            if not line:
                continue
            if lines and not LIST_ITEM.match(raw):
                lines[-1] += " " + line
            else:
                lines.append(line)
        if lines:
            paragraphs.append("\n".join(lines))
    return "\n\n".join(paragraphs)


def parse_cards(path, kind, prefix):
    text = path.read_text()
    code = [fence.span() for fence in FENCE.finditer(text)]
    # A "## " line inside a code block is code, not the next card.
    headings = [h for h in CARD_HEADING.finditer(text)
                if not any(start <= h.start() < end for start, end in code)]

    cards, empty, uncited, errors = [], [], [], []
    for i, heading in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        number = int(heading.group(1)) if heading.group(1) else i + 1
        body = text[heading.end():end]
        # "### Choices" ends the answer: the multiple-choice options follow it.
        choices, answer_index = [], None
        marks = outside_code(body, CHOICES)
        if marks:
            for raw in body[marks[0].end():].strip().splitlines():
                option = CHOICE.match(raw.strip())
                if option:
                    if option.group(1) == "+":
                        answer_index = len(choices)
                    choices.append(" ".join(option.group(2).split()))
                elif raw.strip() and choices:
                    choices[-1] += " " + " ".join(raw.split())  # a wrapped option
            body = body[:marks[0].start()]
            if len(choices) != 4 or body_choice_marks(text[heading.end():end]).count("+") != 1:
                errors.append(f"card {number}: '### Choices' needs exactly 4 options, one marked '+'")
        # A leading "Type:" line labels the card (foundation / scenario).
        card_type = ""
        typed = TYPE.match(body.lstrip())
        if typed:
            card_type = typed.group(1).lower()
            if card_type not in CARD_TYPES:
                errors.append(f"card {number}: Type must be one of {CARD_TYPES}")
            body = body.lstrip()[typed.end():]
        # "Figure: file | caption" lines become their own block, pointing at the image.
        def figure(match):
            image = path.parent / "figures" / match.group(1)
            if not image.is_file():
                errors.append(f"card {number}: figure {match.group(1)} not found in {path.parent.name}/figures/")
            url = "../" + image.relative_to(TEXTBOOK_DIR).as_posix()
            return f"\n\nFigure: {url} | {match.group(2) or ''}\n\n"
        code_spans = [fence.span() for fence in FENCE.finditer(body)]
        body = FIGURE.sub(lambda m: m.group(0) if any(a <= m.start() < b for a, b in code_spans) else figure(m), body)
        # The last "Pages:" line (outside code) is the citation, not answer text.
        cited = outside_code(body, PAGES)
        pages = sections = ""
        if cited:
            pages = re.sub(r"\s*[-–]\s*", "-", re.sub(r"\s*,\s*", ", ", cited[-1].group(1).strip()))
            sections = " ".join((cited[-1].group(2) or "").split())
            body = body[:cited[-1].start()] + body[cited[-1].end():]
        answer = normalize(body)
        if not answer:
            empty.append(number)
            continue
        card = {
            "key": f"{prefix}{number}",
            "n": number,
            "kind": kind,
            "q": normalize(heading.group(2)),
            "a": answer,
        }
        if card_type:
            card["type"] = card_type
        if choices:
            card["choices"], card["correct"] = choices, answer_index
        if pages:
            card["pages"], card["sections"] = pages, sections
        else:
            uncited.append(number)
        cards.append(card)

    if empty:
        print(f"  {path.name}: {len(empty)} question(s) with no answer yet, skipped: {empty}")

    if uncited and len(uncited) < len(cards):
        print(f"  {path.name}: no 'Pages:' line on card(s) {uncited}")

    no_choices = [c["n"] for c in cards if "choices" not in c]
    if no_choices and len(no_choices) < len(cards):
        print(f"  {path.name}: no '### Choices' on card(s) {no_choices}")
    if errors:
        sys.exit(f"  {path}:\n    " + "\n    ".join(errors))

    keys = [c["key"] for c in cards]
    duplicates = sorted({k for k in keys if keys.count(k) > 1})
    if duplicates:
        sys.exit(f"  {path}: duplicate card numbers {duplicates} — progress tracking needs them unique")

    title = TITLE.search(text)
    return cards, (title.group(1) if title else None)


def body_choice_marks(body):
    """The +/- markers of a card's '### Choices' options, in order."""
    marks = outside_code(body, CHOICES)
    lines = body[marks[0].end():].strip().splitlines() if marks else []
    return [m.group(1) for m in (CHOICE.match(line.strip()) for line in lines) if m]


def outside_code(text, pattern):
    """Matches of pattern that aren't inside a ``` code block."""
    code = [fence.span() for fence in FENCE.finditer(text)]
    return [m for m in pattern.finditer(text)
            if not any(start <= m.start() < end for start, end in code)]


def first_code_block(text):
    fence = FENCE.search(text)
    if not fence:
        return ""
    lines = textwrap.dedent(fence.group()).splitlines()[1:-1]
    return "\n".join(line.rstrip() for line in lines)


def parse_hints(text):
    """One hint per numbered item; indented or wrapped lines continue the item."""
    hints = []
    for raw in text.strip().splitlines():
        if HINT_ITEM.match(raw):
            hints.append(HINT_ITEM.sub("", raw).strip())
        elif raw.strip() and hints:
            hints[-1] += " " + raw.strip()
    return hints


def parse_problems(path):
    text = path.read_text()
    headings = outside_code(text, CARD_HEADING)
    problems, errors = [], []
    for i, heading in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        number = int(heading.group(1)) if heading.group(1) else i + 1
        body = text[heading.end():end]

        # Split the body at its "### Starter / Hints / Solution" headings.
        marks = outside_code(body, SECTION)
        parts = {"statement": body[:marks[0].start()] if marks else body}
        for j, mark in enumerate(marks):
            stop = marks[j + 1].start() if j + 1 < len(marks) else len(body)
            parts[mark.group(1).lower()] = body[mark.end():stop]

        # Leading "Source:" / "Solution:" lines are metadata, not the statement.
        fields, lines = {}, parts["statement"].strip().splitlines()
        while lines and (FIELD.match(lines[0]) or not lines[0].strip()):
            field = FIELD.match(lines.pop(0))
            if field:
                fields[field.group(1).lower()] = field.group(2)

        source = fields.get("source", "ours")
        book, card = BOOK_SOURCE.match(source), CARD_SOURCE.match(source)
        problem = {
            "key": f"p{number}",
            "n": number,
            "title": normalize(heading.group(2)),
            "source": "book" if book else "flashcard" if card else "ours",
            "sourceLabel": (f"Book exercise {book.group(1)}{book.group(2)}" if book
                            else f"From flashcard {card.group(1)}" if card
                            else "Additional problem"),
            "solutionBy": fields.get("solution", "ours").lower(),
            "statement": normalize("\n".join(lines)),
            "starter": first_code_block(parts.get("starter", "")),
            "hints": parse_hints(parts.get("hints", "")),
            "solution": normalize(parts.get("solution", "")),
        }
        for need in ("statement", "hints", "solution"):
            if not problem[need]:
                errors.append(f"problem {number} has no {need}")
        if problem["solutionBy"] not in ("author", "ours"):
            errors.append(f"problem {number}: 'Solution:' must be author or ours")
        problems.append(problem)

    keys = [p["key"] for p in problems]
    duplicates = sorted({k for k in keys if keys.count(k) > 1})
    if duplicates:
        errors.append(f"duplicate problem numbers {duplicates}")
    if errors:
        sys.exit(f"  {path}:\n    " + "\n    ".join(errors))

    title = TITLE.search(text)
    return problems, (title.group(1) if title else None)


def build_deck(folder):
    cards, title, sources = [], None, []
    for filename, kind, prefix in CARD_FILES:
        path = folder / filename
        if not path.exists():
            continue
        file_cards, file_title = parse_cards(path, kind, prefix)
        print(f"  {filename}: {len(file_cards)} cards")
        cards += file_cards
        title = title or file_title
        sources.append(path.relative_to(REPO_ROOT).as_posix())

    problems = []
    if (folder / PROBLEMS_FILE).exists():
        problems, problems_title = parse_problems(folder / PROBLEMS_FILE)
        print(f"  {PROBLEMS_FILE}: {len(problems)} problems")
        title = title or problems_title
        sources.append((folder / PROBLEMS_FILE).relative_to(REPO_ROOT).as_posix())

    if not cards and not problems:
        return None

    relative = folder.relative_to(REPO_ROOT).as_posix()
    return {
        "id": re.sub(r"[^a-z0-9]+", "-", relative.lower()).strip("-"),
        "title": title or folder.name,
        "sources": sources,
        "folder": relative,
        "book": folder.parent.name,
        "bookTitle": book_title(folder.parent),
        "pdf": book_pdf(folder.parent),
        "cards": cards,
        "problems": problems,
    }


def book_title(book_folder):
    """The book's name, from title.txt in the book folder if there is one."""
    title_file = book_folder / "title.txt"
    if title_file.is_file() and title_file.read_text().strip():
        return title_file.read_text().strip().splitlines()[0]
    return book_folder.name.replace("_", " ").replace("-", " ").title()


def book_pdf(book_folder):
    """The book's PDF, as a path the page can link to, or None if there isn't one."""
    pdfs = sorted(book_folder.glob("*.pdf"))
    if not pdfs:
        return None
    return "../" + pdfs[0].relative_to(TEXTBOOK_DIR).as_posix()


def chapter_order(folder):
    # Appendix folders ("appA-...") would otherwise sort ahead of "ch01-...".
    return (folder.parent.as_posix(), folder.name.startswith("app"), folder.name)


def chapter_folders():
    """Folders at textbook/<book>/<chapter>/ that hold at least one card file."""
    folders = set()
    for name in [name for name, _, _ in CARD_FILES] + [PROBLEMS_FILE]:
        for path in TEXTBOOK_DIR.rglob(name):
            if len(path.relative_to(TEXTBOOK_DIR).parts) == 3:
                folders.add(path.parent)
            else:
                print(f"skipped {path.relative_to(REPO_ROOT)}: not in a chapter folder")
    return sorted(folders, key=chapter_order)


def main():
    folders = chapter_folders()
    if not folders:
        sys.exit(
            f"no card files found under {TEXTBOOK_DIR}\n"
            f"expected e.g. textbook/<book>/ch01-<slug>/exercises.md or additional_exercises.md"
        )

    decks = []
    for folder in folders:
        print(folder.relative_to(REPO_ROOT))
        deck = build_deck(folder)
        if deck:
            decks.append(deck)

    if not decks:
        sys.exit("no decks built")

    payload = json.dumps(decks, indent=2, ensure_ascii=True)
    OUTPUT.write_text(
        "// Generated by build_cards.py - edit the chapter .md files, then re-run it.\n"
        f"window.DECKS = {payload};\n"
    )
    total = sum(len(d["cards"]) for d in decks)
    coding = sum(len(d["problems"]) for d in decks)
    print(f"\nwrote {OUTPUT.relative_to(REPO_ROOT)}: {len(decks)} deck(s), "
          f"{total} cards, {coding} coding problems")


if __name__ == "__main__":
    main()
