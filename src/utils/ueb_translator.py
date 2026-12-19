#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Deterministic UEB-2024 Grade 1 Braille Translator & 65-Class Cell Vocabulary.

Classes:
- Index 0: CTC blank ("")
- Index 1: Space (" ") — Unicode blank cell U+2800 is normalized to " "
- Indices 2..64: All 63 non-empty 6-dot Unicode Braille cells (U+2801..U+283F)
"""

from typing import Dict

CAPITAL_SIGN = "\u2820"  # ⠠ (dot 6)
GRADE1_SIGN = "\u2830"   # ⠰ (dots 5-6)
NUMBER_SIGN = "\u283c"   # ⠼ (dots 3-4-5-6)

LETTER_TO_BRAILLE: Dict[str, str] = {
    "a": "⠁", "b": "⠃", "c": "⠉", "d": "⠙", "e": "⠑",
    "f": "⠋", "g": "⠛", "h": "⠓", "i": "⠊", "j": "⠚",
    "k": "⠅", "l": "⠇", "m": "⠍", "n": "⠝", "o": "⠕",
    "p": "⠏", "q": "⠟", "r": "⠗", "s": "⠎", "t": "⠞",
    "u": "⠥", "v": "⠧", "w": "⠺", "x": "⠭", "y": "⠽", "z": "⠵",
}
BRAILLE_TO_LETTER: Dict[str, str] = {v: k for k, v in LETTER_TO_BRAILLE.items()}

DIGIT_TO_LETTER: Dict[str, str] = {
    "1": "a", "2": "b", "3": "c", "4": "d", "5": "e",
    "6": "f", "7": "g", "8": "h", "9": "i", "0": "j",
}
LETTER_TO_DIGIT: Dict[str, str] = {v: k for k, v in DIGIT_TO_LETTER.items()}

PUNCT_TO_BRAILLE: Dict[str, str] = {
    ",": "⠂",
    ";": "⠆",
    ":": "⠒",
    ".": "⠲",
    "?": "⠦",
    "!": "⠖",
    "'": "⠄",
    "-": "⠤",
}
BRAILLE_TO_PUNCT: Dict[str, str] = {v: k for k, v in PUNCT_TO_BRAILLE.items()}

# Build canonical 65-class Braille cell vocabulary (0 reserved for CTC blank)
CELL2IDX: Dict[str, int] = {" ": 1}
for idx_offset, cp in enumerate(range(0x2801, 0x2840), start=2):
    CELL2IDX[chr(cp)] = idx_offset

IDX2CELL: Dict[int, str] = {v: k for k, v in CELL2IDX.items()}
NUM_CELL_CLASSES: int = len(CELL2IDX) + 1  # 65 (0=blank, 1=space, 2..64=U+2801..U+283F)


def clean_braille_cells(raw: str) -> str:
    """
    Normalize Unicode Braille cell string:
    - Convert U+2800 (⠀) to ASCII space ' '
    - Keep only ' ' and 6-dot Braille cells U+2801..U+283F (stripping stray typos like '`')
    - Collapse repeated spaces and strip leading/trailing whitespace
    """
    if not raw:
        return ""
    chars = []
    for ch in raw:
        if ch == "\u2800" or ch == " ":
            chars.append(" ")
        elif 0x2801 <= ord(ch) <= 0x283F:
            chars.append(ch)
    return " ".join("".join(chars).split())


def braille_cells_to_english(cells: str) -> str:
    """
    Deterministic UEB-2024 Grade 1 (Uncontracted) Braille-to-English translator.
    Handles numeric mode (⠼ + a-j -> 1-0), single capital (⠠), double-capital
    word indicator (⠠⠠), and standard punctuation.
    """
    cleaned = clean_braille_cells(cells)
    if not cleaned:
        return ""

    out = []
    num_mode = False
    cap_next = False
    cap_word = False

    for cell in cleaned:
        if cell == " ":
            num_mode = False
            cap_next = False
            cap_word = False
            out.append(" ")
            continue

        if cell == NUMBER_SIGN:
            num_mode = True
            cap_next = False
            cap_word = False
            continue

        if cell == CAPITAL_SIGN:
            num_mode = False
            if cap_next:
                cap_word = True
                cap_next = False
            else:
                cap_next = True
            continue

        if cell == GRADE1_SIGN:
            num_mode = False
            cap_next = False
            continue

        if num_mode:
            letter = BRAILLE_TO_LETTER.get(cell)
            if letter in LETTER_TO_DIGIT:
                out.append(LETTER_TO_DIGIT[letter])
                continue
            num_mode = False

        if cell in BRAILLE_TO_LETTER:
            letter = BRAILLE_TO_LETTER[cell]
            if cap_word or cap_next:
                letter = letter.upper()
                cap_next = False
            out.append(letter)
        elif cell in BRAILLE_TO_PUNCT:
            cap_next = False
            cap_word = False
            out.append(BRAILLE_TO_PUNCT[cell])
        else:
            cap_next = False
            cap_word = False

    return "".join(out)


def normalize_english_text(text: str) -> str:
    """Normalize English text to ASCII letters, digits, spaces, and supported UEB punctuation."""
    if not text:
        return ""
    replacements = {
        "\uff0c": ",", "\u3002": ".", "\uff1b": ";", "\uff1a": ":", "\uff1f": "?",
        "\uff01": "!", "\u2019": "'", "\u2018": "'", "\u2014": "-", "\u2013": "-",
    }
    chars = []
    for ch in text:
        ch = replacements.get(ch, ch)
        if ch.isalnum() or ch == " " or ch in PUNCT_TO_BRAILLE:
            chars.append(ch)
    return " ".join("".join(chars).split())


def english_to_braille(text: str) -> str:
    """Deterministic English-to-UEB-2024 Grade 1 Unicode Braille encoder (inverse of braille_cells_to_english)."""
    norm = normalize_english_text(text)
    if not norm:
        return ""
    out = []
    for word_idx, word in enumerate(norm.split(" ")):
        if word_idx > 0:
            out.append(" ")
        if len(word) >= 2 and word.isalpha() and word.isupper():
            out.append(CAPITAL_SIGN + CAPITAL_SIGN)
            for ch in word.lower():
                if ch in LETTER_TO_BRAILLE:
                    out.append(LETTER_TO_BRAILLE[ch])
            continue
        num_mode = False
        for ch in word:
            if ch.isdigit():
                if not num_mode:
                    out.append(NUMBER_SIGN)
                    num_mode = True
                out.append(LETTER_TO_BRAILLE[DIGIT_TO_LETTER[ch]])
            elif ch.isalpha():
                low = ch.lower()
                if low not in LETTER_TO_BRAILLE:
                    num_mode = False
                    continue
                if ch.isupper():
                    num_mode = False
                    out.append(CAPITAL_SIGN)
                    out.append(LETTER_TO_BRAILLE[low])
                else:
                    if num_mode and low in LETTER_TO_DIGIT:
                        out.append(GRADE1_SIGN)
                    num_mode = False
                    out.append(LETTER_TO_BRAILLE[low])
            elif ch in PUNCT_TO_BRAILLE:
                num_mode = False
                out.append(PUNCT_TO_BRAILLE[ch])
    return "".join(out)


if __name__ == "__main__":
    assert len(CELL2IDX) == 64, f"Expected 64 non-blank entries, got {len(CELL2IDX)}"
    assert len(IDX2CELL) == 64, f"Expected 64 IDX2CELL entries, got {len(IDX2CELL)}"
    assert NUM_CELL_CLASSES == 65, f"Expected NUM_CELL_CLASSES=65, got {NUM_CELL_CLASSES}"
    for tok, idx in CELL2IDX.items():
        assert IDX2CELL[idx] == tok
        assert 1 <= idx <= 64

    cases = [
        ("⠧⠊⠙⠑⠕ ⠙⠗⠕⠏", "video drop"),
        ("⠼⠁⠉", "13"),
        ("⠼⠁⠙", "14"),
        ("⠼⠉⠠⠉", "3C"),
        ("⠼⠉ ⠠⠉", "3 C"),
        ("⠠⠍⠑⠗⠗⠽ ⠠⠉⠓⠗⠊⠎⠞⠍⠁⠎", "Merry Christmas"),
        ("⠟⠥⠊⠑⠞ ⠵⠕⠝⠑", "quiet zone"),
        ("⠼⠉⠗⠙ ⠋⠇⠕⠕⠗", "3rd floor"),
        ("⠠⠠⠑⠭⠊⠞", "EXIT"),
        ("⠼⠛`⠑⠚", "750"),
        ("⠇⠕⠧⠑⠙⠖", "loved!"),
        ("⠼⠁⠰⠋", "1f"),
        ("⠼⠁⠰⠠⠉", "1C"),
        ("⠰⠠⠁⠤⠼⠃⠚⠊", "A-209"),
    ]
    for src, expected in cases:
        got = braille_cells_to_english(src)
        assert got == expected, f"Mismatch for {src!r}: expected {expected!r}, got {got!r}"

    round_trip_cases = [
        "video drop", "13", "14", "3C", "3 C", "Merry Christmas",
        "quiet zone", "3rd floor", "EXIT", "750", "loved!", "1f", "1C", "A-209",
        "Men's Restroom", "Room 204", "Floor 10",
    ]
    for txt in round_trip_cases:
        encoded = english_to_braille(txt)
        decoded = braille_cells_to_english(encoded)
        assert decoded == txt, f"Round-trip mismatch for {txt!r}: encoded={encoded!r}, decoded={decoded!r}"

    print(
        f"[OK] ueb_translator.py unit tests passed "
        f"({len(cases)} decode + {len(round_trip_cases)} round-trip cases, {NUM_CELL_CLASSES} classes)."
    )
