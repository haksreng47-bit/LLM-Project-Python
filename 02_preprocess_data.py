
import json
import re
import hashlib
from tqdm import tqdm

import config

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)          
    text = re.sub(r"\[\d+\]", "", text)       
    return text.strip()

def hash_text(text: str) -> str:
    return hashlib.md5(text.lower().encode("utf-8")).hexdigest()

def make_instruction_examples(title: str, text: str):
    first_para = text.split(". ")[0]
    summary = ". ".join(text.split(". ")[:4])
    if not summary.endswith("."):
        summary += "."

    examples = [
        {
            "instruction": f"What is {title}?",
            "output": summary,
        },
        {
            "instruction": f"Give me a short summary about {title}.",
            "output": first_para.strip() + ("." if not first_para.endswith(".") else ""),
        },
    ]
    return examples

def main():
    seen_hashes = set()
    clean_count = 0
    train_count = 0

    with open(config.RAW_DATA_PATH, "r", encoding="utf-8") as in_f, \
         open(config.CLEAN_DATA_PATH, "w", encoding="utf-8") as clean_f, \
         open(config.TRAIN_DATA_PATH, "w", encoding="utf-8") as train_f:

        for line in tqdm(in_f, desc="Cleaning"):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            title = record.get("title", "").strip()
            text = clean_text(record.get("text", ""))
            if len(text) < config.MIN_ARTICLE_CHARS or not title:
                continue

            h = hash_text(text)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            clean_record = {
                "source": record.get("source"),
                "title": title,
                "text": text,
                "url": record.get("url", ""),
            }
            clean_f.write(json.dumps(clean_record, ensure_ascii=False) + "\n")
            clean_count += 1

            for ex in make_instruction_examples(title, text):
                train_f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                train_count += 1

    print(f"\nClean documents written: {clean_count:,} -> {config.CLEAN_DATA_PATH}")
    print(f"Training examples written: {train_count:,} -> {config.TRAIN_DATA_PATH}")
    if clean_count == 0:
        raise RuntimeError(
            f"No documents passed MIN_ARTICLE_CHARS={config.MIN_ARTICLE_CHARS}. "
            "Check raw_dataset.jsonl or lower MIN_ARTICLE_CHARS in config.py."
        )


if __name__ == "__main__":
    main()
