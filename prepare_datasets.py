"""Download real labelled datasets and save them as CSV (text,label) for backend.evaluate.

Run once from the FinDocAI folder:
    python prepare_datasets.py                       (downloads PhraseBank + FiQA)
    python prepare_datasets.py --fiqa-csv my.csv     (convert a FiQA CSV you saved by hand)

Output goes to data/real/. Check each dataset's licence before using it:
PhraseBank is CC BY-NC-SA 3.0 (non-commercial, give credit, share alike).
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data" / "real"
# FiQA scores run from -1 to +1. These cut-offs are OUR choice: state them in your report.
POSITIVE_FROM = 0.1
NEGATIVE_UPTO = -0.1


def score_to_label(score):
    if score >= POSITIVE_FROM:
        return "positive"
    if score <= NEGATIVE_UPTO:
        return "negative"
    return "neutral"


def drop_conflicts(rows):
    """FiQA repeats a sentence once per company mentioned. Keep a sentence only if its labels agree."""
    seen = defaultdict(set)
    order = []
    for text, label in rows:
        if text not in seen:
            order.append(text)
        seen[text].add(label)
    return [(t, next(iter(seen[t]))) for t in order if len(seen[t]) == 1]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "label"])
        writer.writerows(rows)
    counts = {l: sum(1 for _, x in rows if x == l) for l in ("negative", "neutral", "positive")}
    print("wrote %s  %d rows  %s" % (path.relative_to(OUT.parent.parent), len(rows), counts))


def convert_fiqa(records):
    """records: dicts with sentence, score and optionally type. Returns (all_rows, headline_rows)."""
    everything, headlines = [], []
    for r in records:
        text = (r.get("sentence") or "").strip()
        if not text:
            continue
        row = (text, score_to_label(float(r["score"])))
        everything.append(row)
        if (r.get("type") or "").lower() == "headline":
            headlines.append(row)
    return drop_conflicts(everything), drop_conflicts(headlines)


def phrasebank():
    from datasets import load_dataset
    for config, name in (("sentences_50agree", "phrasebank_50agree"), ("sentences_allagree", "phrasebank_allagree")):
        data = load_dataset("takala/financial_phrasebank", config, split="train", trust_remote_code=True)
        names = data.features["label"].names
        write_csv(OUT / (name + ".csv"), [(r["sentence"].strip(), names[r["label"]]) for r in data])


def fiqa_download():
    from datasets import load_dataset
    parts = load_dataset("TheFinAI/fiqa-sentiment-classification")
    return [dict(r) for split in parts for r in parts[split]]


def fiqa_from_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def save_fiqa(records):
    everything, headlines = convert_fiqa(records)
    write_csv(OUT / "fiqa_all.csv", everything)
    write_csv(OUT / "fiqa_headlines.csv", headlines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fiqa-csv", help="convert a FiQA CSV (columns sentence, score, type) instead of downloading")
    args = parser.parse_args()
    if args.fiqa_csv:
        save_fiqa(fiqa_from_csv(args.fiqa_csv))
        return
    for step, run in (("PhraseBank", phrasebank), ("FiQA", lambda: save_fiqa(fiqa_download()))):
        try:
            run()
        except Exception as exc:
            print("\n%s failed: %s\nSee the manual steps in the guide, then run this script again.\n" % (step, exc))


if __name__ == "__main__":
    main()
