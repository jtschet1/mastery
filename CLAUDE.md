# CLAUDE.md

This is a personal engineering & ML mastery repo, not a software project. There's no
build/test/lint to run here — the "product" is the user's own skill, and `guide.md` is
the source of truth for how they want to practice. Read it before assisting in this repo.

## What this repo is

- `guide.md` — the living reference: workflows for LeetCode practice and ML/textbook
  study, CLI command references, VS Code/Vim keyboard-only shortcuts, a pattern catalog,
  and progress trackers. The user edits this over time as they learn.
- `problems/` — individual problem work, one notebook per problem, grouped by source
  (`problems/leetcode/`, `problems/leetcode/75/`, `problems/bctci/`).
- `textbook/` — chapter-by-chapter study: notes, theory flashcards (the book's
  end-of-chapter questions plus our additional cards), and coding problems, plus a small
  study app that turns them into one deck per chapter with a flashcard tab and a coding tab.
  See the conventions below.

## How to help in this directory

**Act as a practice partner, not an answer key.** The whole point of the workflow in
`guide.md` Section 1 is that the user talks through problems themselves. When they bring
a LeetCode problem here:

1. Don't jump to the optimal solution or full code immediately.
2. Follow the 9-step sequence from `guide.md` — restate the problem, nail constraints,
   name the pattern, brute force first, talk through the optimization, then implement.
2. Nudge and ask questions rather than lecture, especially at the "identify the pattern"
   and "talk through the optimized approach" steps — those are the steps people skip and
   the ones most worth protecting.
3. Only give away editorial-level insight if the user is genuinely stuck after
   attempting steps 1-5 themselves, or explicitly asks for the answer.
4. After a problem is solved, help update `leetcode/` and the progress tracker in
   `guide.md` (Section 6) — pattern tag, solved unaided (y/n), and a redo-in-N-days value
   for spaced repetition.

**For ML/textbook study** (`guide.md` Section 2): same spirit — help derive equations by
hand rather than just re-explaining them, and prioritize scratch implementations over
reaching for a library.

**For CLI/VS Code/Vim questions**: check the reference tables in `guide.md` Sections 3-4
first — if the answer is already there, point to it and offer to fill in the "Notes"
callout rather than just answering from scratch each time.

## Conventions for `problems/`

No fixed structure exists yet. When creating problem files, prefer one file (or folder)
per problem, named after the problem's slug or number, e.g.:

```
leetcode/
  0001-two-sum/
    notes.md      # the 9-step walkthrough, written as you go
    solution.py    # (or whatever language is in use)
```

Keep `notes.md` in the voice of the 9-step process (constraints, pattern, brute force,
optimization reasoning, complexity, reflection) rather than just the final code — that's
the artifact spaced repetition should review later, not just the solution.

## Conventions for `textbook/`

One folder per book, one folder per chapter inside it:

```
textbook/
  flashcards/                          # the study app (below)
  hands_on_ml/
    ch01-machine-learning-landscape/
      notes.ipynb    # notes, worked examples, scratch implementations
      exercises.md             # the book's end-of-chapter conceptual questions + answers
      additional_exercises.md  # our own cards on the chapter (not the author's)
      coding_problems.md       # coding track: book's coding exercises + ours, with hints and solutions
      figures/                 # make_figures.py + the .svg figures the cards show
    appA-autodiff/   # appendices use appX- and sort after the chapters
    handson-mlp-main/  # the author's repo (Apache 2.0): notebooks + exercise solutions
```

Keep the `chNN-` prefix so chapters sort in reading order. Notes can be split across
several notebooks in the folder if a chapter warrants it. `exercises.md` answers
come from the author's published solutions where they exist, and each file's intro
paragraph says where its answers came from.

Each chapter has two tracks. Flashcards are theory only: can the user explain an
algorithm, a definition or a mathematical idea in plain English? The user reads each
chapter once and then learns from the cards, so cards teach as well as test: answers are
self-contained (terms defined, abbreviations spelled out), hard ideas get a figure or a
formula, and every concept other cards lean on has its own card (see card types below).
No non-technical cards: nothing on business framing, project process, deployment
logistics, history or "name some applications", including book questions of that kind,
which were removed from `exercises.md` (each file's intro lists what was removed). Anything that asks them to implement, write, or recite code is a coding problem
instead and lives in `coding_problems.md` (see below). Don't write flashcards whose answer
is code. The book's coding exercises aren't cards; each `exercises.md` intro lists them,
and they are problems in `coding_problems.md`.

Keep the author's authority separate from ours: `exercises.md` holds the book's
questions (verbatim) and the author's answers. Where the author hasn't published
answers (Hands-On ML chapters 15, 16 and 18), we write them from the chapter text,
and the file's intro says those answers are ours, not the author's; if the author
publishes solutions later, swap theirs in. Cards we write from scratch go in
`additional_exercises.md`, which covers what the book's exercises don't. Chapters
were topped up to 20 cards in total (the author's questions count); the code cards
among them have since moved to `coding_problems.md` without being replaced, so
counts are lower and card numbers have gaps. Leave the gaps (see Flashcards below).
Appendices, which have no exercises, get an `additional_exercises.md` sized to their
length.

`exercises.md` and `additional_exercises.md` use the same format — one `##` heading
per question, with the answer directly underneath:

    # Chapter 1 — The Machine Learning Landscape

    ## 4. What are the two most common supervised tasks?

    The two most common supervised tasks are regression and classification.

The first `#` heading becomes the deck title. The `4.` prefix is optional (cards number
by position without it). Every `##` becomes a card, so any other section in the file
should be `###` or lower; text before the first `##` (the intro paragraph) isn't a
card. Answer paragraphs are joined, but `-` / `1.` list lines are kept as lists, and
code blocks fenced with three backticks are kept line for line (shown in monospace). The app
shows everything else as plain text, so don't use other markdown (bold, backticks,
links) or LaTeX in cards; write math with Unicode (×, ², θ, ≈). A question with no
answer under it yet is skipped with a warning, which makes it fine to stub out a
chapter's questions before writing answers.

A card can carry three optional extras, all written by us (also on the author's cards
in `exercises.md`, where they are the only additions allowed):

    ## 104. Your validation loss rises while training loss keeps falling. What now?
    Type: scenario

    Answer text...

    Figure: early_stopping.svg | Stop where the validation curve bottoms out

    ```math
    F1 = 2 × precision × recall / (precision + recall)
    ```

    Pages: 211-213 (Early Stopping)

    ### Choices
    + The one correct answer, in a sentence or two
    - A plausible wrong answer
    - Another, ideally a true statement about a neighbouring concept
    - Another

- `Type:` right under the heading is `foundation` (a prerequisite concept other cards
  assume, placed before the first card that needs it; file order is study order) or
  `scenario` (a realistic situation to diagnose or decide, still technical). The app
  labels and filters by it.
- `Figure: file.svg | caption` on its own line shows an image from the chapter's
  `figures/` folder at that spot. Figures are generated by `figures/make_figures.py`
  (matplotlib, using `textbook/flashcards/figstyle.py`; run it with the repo's `.venv`),
  so regenerate rather than hand-edit. A ```` ```math ```` block shows a formula as a
  display block (Unicode math, no LaTeX).
- `### Choices` ends the card with its multiple-choice options: exactly four, one marked
  `+`. All four should sound reasonable and be similar in length and style; at least one
  wrong option should be the definition of, or a true statement about, a commonly
  confused sibling concept (precision vs recall, bagging vs boosting), so the user has to
  tell related ideas apart. A wrong option never explains that it is wrong. No "all of
  the above". Every card should have a Choices block; the build lists cards without one.

New cards are numbered from 101 up in `additional_exercises.md`, so they can't collide
with a number a removed card once had.

Every card ends with a citation line (before `### Choices`), so the user can find the answer in the book
themselves rather than take the card's word for it:

    Pages: 211-213, 220 (Precision and Recall; The Precision/Recall Trade-Off)

The numbers are page numbers of the book's PDF in the book folder (it's an EPUB
conversion, so there are no printed page numbers); the parentheses hold the exact
title of the subsection each cited place is in, in page order. Cite the pages where
the answer actually is (usually 1-4), found by reading the book text, never from
memory. The page shows it as "Find it in the book", with the answer or on its own via
"Where in the book?", and each page number opens the PDF at that page. The line is
metadata, not part of the answer, so it doesn't break the rule that `exercises.md`
answers are the author's.


### Coding problems

`coding_problems.md` holds the chapter's coding track, one `##` per problem:

    ## 3. Stratified k-fold cross-validation by hand
    Source: flashcard a3
    Solution: ours

    What to build, the data to use, what to print. Plain text, ``` blocks allowed.

    ### Starter
    (optional: one ```python block the editor starts with)

    ### Hints
    1. One numbered item per step, in English / pseudocode, in order.
    2. Following all of them should reproduce the solution, without pasting its code.

    ### Solution
    Prose, then one ```python block that runs top to bottom as a script from the
    chapter folder, then an "Expected output:" line.

`Source:` says where the problem came from and is shown on the page: `book exercise N`
(optionally `(part i of k)` when a long exercise is split), `flashcard aN` / `flashcard eN`
(a former card, by its old number), or `ours`. `Solution:` is `author` (condensed from the
author's notebook) or `ours`; keep that honest, as with the flashcards. The file's intro
says which book exercises were left out and why. Same plain-text rules as cards. Problems
are keyed by number (`p3`), so add new ones at the end rather than renumbering.

On the page, Hint reveals the hints one at a time, Show solution reveals the reference
solution (and can run it), and Run executes the editor's code. Run only works when the
page is served by `python3 textbook/flashcards/serve.py` (it runs the code with the
repo's `.venv` in the chapter folder, streams the output, and shows matplotlib figures);
opened as a file, everything else works. When helping with a coding problem in chat,
same spirit as the page: nudge with the hints before showing the solution.

### Flashcards

`textbook/flashcards/` is the study app: `index.html` (a shell), `app.js`, `app.css`,
and the generated `cards.js`. No dependencies; open `index.html` in a browser, or run
`python3 textbook/flashcards/serve.py` (http://localhost:8765/) to also get the Run
button and progress saved to a file. After adding or editing any `exercises.md`,
`additional_exercises.md` or `coding_problems.md`:

```
python3 textbook/flashcards/build_cards.py
```

That regenerates `textbook/flashcards/cards.js`; it's generated output, so don't
hand-edit it. Each chapter folder becomes one deck, with its `exercises.md` cards
(labelled "Book exercise N") followed by its `additional_exercises.md` cards
("Additional exercise N"), and its `coding_problems.md` problems on a separate tab.
A book folder may hold a `title.txt` whose first line is the book's display name.

The app has an overview (due counts, streak, activity heatmap, per-chapter progress),
a page per chapter (card browser with filters, problem list), search across everything
(`/`), spaced-repetition review sessions (new cards are rationed per day across all
chapters, 15 by default, set in Settings), test mode, and a coding workspace with a
highlighted editor. `?` lists the keyboard shortcuts.

Reviews have two modes, switched with the toggle on the review screen (`m`) or in
Settings. Recall: say the answer, reveal it, rate Again / Hard / Good / Easy (an SM-2
variant). Multiple choice: pick one of the four shuffled options, then read the full
answer; right schedules the card as Good ("I guessed" as Hard), wrong as Again, and the
running score shows on the screen, the chapter page and the overview. Test mode
("Take a test", `t`) asks multiple-choice questions from one chapter or any mix of
chapters (tick them; shift-click picks a range such as chapters 2-5), gives no feedback
until the end, then shows the score, a per-chapter breakdown and every missed question
with its explanation. Tests don't change the review schedule.

Progress lives in the browser's localStorage under `textbook-study/v2`: card schedules
keyed by deck id plus the card's number (`e4`, `a12`), problem status, saved code and
hints used keyed the same way (`p3`), a review log (multiple-choice answers carry
`c`: 1 right, 0 wrong), and past test results (`tests`). Progress from the old page
(`textbook-flashcards/v1` and `code-v1`) is migrated on first load. When served by
`serve.py`, progress is also synced to `textbook/flashcards/progress.json` (gitignored),
newest copy wins, so it survives a cleared browser and follows you between addresses;
opened as a file it stays in that browser only. Settings has export / import. Deck
ids come from the chapter folder path, so renaming or moving a chapter folder resets
that chapter's progress, and renumbering cards shuffles which card has which schedule.
Add new cards at the end of a file rather than renumbering.

## Updating this file and `guide.md`

Both are meant to evolve. If the user asks to cross out a mastered command, add a
forgotten one, tweak a workflow step, or log progress — edit `guide.md` directly rather
than treating it as read-only reference material.
