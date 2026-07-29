from __future__ import annotations

import datasets

from lm_eval.tasks.wikitext.preprocess_wikitext import (
    process_results,
    wikitext_detokenizer,
)


def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    """Reconstruct document-level WikiText pages from the line-level dataset."""
    pages = []
    current_page = []

    for record in dataset:
        line = record["text"].rstrip("\n")
        normalized_line = (
            line.replace("= = =", "===")
            .replace("= =", "==")
            .strip()
        )
        is_page_heading = (
            normalized_line.startswith("= ")
            and normalized_line.endswith(" =")
        )
        if is_page_heading and current_page:
            page = "\n".join(current_page)
            if page.strip():
                pages.append(page)
            current_page = []
        current_page.append(line)

    page = "\n".join(current_page)
    if page.strip():
        pages.append(page)
    return datasets.Dataset.from_dict({"page": pages})
