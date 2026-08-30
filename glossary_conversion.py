#!/usr/bin/env python3
"""
English NLP Glossary -> Telugu
Model: Helsinki-NLP/opus-mt-en-mul
Target: >>tel<<
"""

import argparse
import csv
import re
import time
from pathlib import Path

import pdfplumber
import torch
from transformers import MarianMTModel, MarianTokenizer

MODEL_NAME = "Helsinki-NLP/opus-mt-en-mul"
TARGET_PREFIX = ">>tel<<"
BATCH_SIZE = 8
DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else ("mps" if torch.backends.mps.is_available() else "cpu")
)

ENTRY_RE = re.compile(
    r"^(?P<term>[A-Z][A-Za-z0-9 ()\-/]{1,80}?):\s+(?P<definition>.+)$"
)


def extract_entries(pdf_path: Path):
    lines = []
    print(f"Reading PDF: {pdf_path}")

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            for raw in text.splitlines():
                raw = raw.strip()
                if not raw:
                    continue

                if lines and not ENTRY_RE.match(raw) and not raw.endswith(":"):
                    lines[-1] += " " + raw
                else:
                    lines.append(raw)

    entries = []
    for line in lines:
        match = ENTRY_RE.match(line)
        if match:
            term = match.group("term").strip()
            definition = match.group("definition").strip()
            entries.append((term, definition))

    return entries


def load_model():
    print("-" * 40)
    print(f"Loading Model: {MODEL_NAME} on {DEVICE}")
    print("-" * 40)

    # Directly load MarianTokenizer and MarianMTModel
    tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
    model = MarianMTModel.from_pretrained(MODEL_NAME).to(DEVICE)
    model.eval()

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count / 1e6:.1f}M")
    return tokenizer, model


def translate(texts, tokenizer, model):
    outputs = []
    total = len(texts)

    for start_idx in range(0, total, BATCH_SIZE):
        end_idx = min(start_idx + BATCH_SIZE, total)
        current_texts = texts[start_idx:end_idx]

        batch = [f"{TARGET_PREFIX} {text}" for text in current_texts]

        encoded = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(DEVICE)

        with torch.no_grad():
            generated = model.generate(
                **encoded,
                num_beams=4,
                max_length=256,
                early_stopping=True,
            )

        translated = tokenizer.batch_decode(
            generated, skip_special_tokens=True
        )
        outputs.extend(translated)
        print(f"Translated {end_idx}/{total}")

    return outputs


def save_outputs(rows, output_directory: Path):
    output_directory.mkdir(parents=True, exist_ok=True)
    csv_path = output_directory / "glossary_te.csv"
    txt_path = output_directory / "glossary_te.txt"

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["English Term", "Telugu Term", "English Definition", "Telugu Definition"]
        )
        writer.writerows(rows)

    with txt_path.open("w", encoding="utf-8") as f:
        f.write("NLP Glossary - Telugu\n====================\n\n")
        for en_term, te_term, _, te_def in rows:
            f.write(f"{te_term} ({en_term}): {te_def}\n\n")

    return csv_path, txt_path


def main():
    parser = argparse.ArgumentParser(
        description="Translate an English NLP glossary PDF into Telugu."
    )
    parser.add_argument(
        "pdf",
        nargs="?",
        default="glossary_en.pdf",
        help="Input English glossary PDF",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Translate only first N entries",
    )
    parser.add_argument(
        "--output",
        default="output",
        help="Output directory",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise SystemExit(f"\nERROR: PDF not found: {pdf_path.resolve()}")

    entries = extract_entries(pdf_path)
    if not entries:
        raise SystemExit(
            "\nERROR: No glossary entries found matching '<Term>: <Definition>' format."
        )

    print(f"Extracted {len(entries)} glossary entries.")
    if args.limit > 0:
        entries = entries[: args.limit]
        print(f"Limiting to first {len(entries)} entries.")

    tokenizer, model = load_model()
    start_time = time.time()

    print("\nTranslating terms...")
    english_terms = [t for t, _ in entries]
    telugu_terms = translate(english_terms, tokenizer, model)

    print("\nTranslating definitions...")
    english_defs = [d for _, d in entries]
    telugu_defs = translate(english_defs, tokenizer, model)

    elapsed_time = time.time() - start_time

    rows = [
        [en_t, te_t, en_d, te_d]
        for (en_t, en_d), te_t, te_d in zip(entries, telugu_terms, telugu_defs)
    ]

    csv_path, txt_path = save_outputs(rows, Path(args.output))

    print("\n" + "=" * 40)
    print(f"Completed: {len(rows)} entries in {elapsed_time:.1f}s")
    print(f"CSV saved to: {csv_path}")
    print(f"TXT saved to: {txt_path}")
    print("=" * 40)


if __name__ == "__main__":
    main()
