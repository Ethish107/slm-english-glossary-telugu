# English NLP Glossary to Telugu Using a Small Language Model

## Project Overview

This project translates an English Natural Language Processing (NLP) glossary into Telugu using the Helsinki-NLP OPUS-MT multilingual translation model.

The project demonstrates a complete NLP translation pipeline:

English Glossary PDF → Text Extraction → Glossary Entries → Neural Machine Translation → Telugu Output

## Objective

The objectives of this project are:

- Extract an English NLP glossary from a PDF.
- Identify terms and their definitions.
- Translate English glossary terms into Telugu.
- Translate English definitions into Telugu.
- Save the translated glossary in CSV and TXT formats.
- Demonstrate the use of a compact language model for a focused translation task.

## Model Used

**Model:** Helsinki-NLP/opus-mt-en-mul

**Architecture:** MarianMT Encoder-Decoder

**Task:** Neural Machine Translation

**Source Language:** English

**Target Language:** Telugu

**Target Language Code:** `tel`

The target language is selected using:

```text
>>tel<<
