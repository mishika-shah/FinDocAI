"""Compare the engines on one labelled test set, and measure retrieval on known questions.

Run:  python -m backend.evaluate   (see --help for the real-data modes)
      python -m backend.evaluate --data path/to/Sentences_AllAgree.txt
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from . import config, extract, llm, sentiment
from .retrieval import Index, passages

LABELS = sentiment.LABELS


def _metrics(name, truth, predicted, texts):
    report = classification_report(truth, predicted, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "model": name,
        "accuracy": round(accuracy_score(truth, predicted), 4),
        "precision": round(report["macro avg"]["precision"], 4),
        "recall": round(report["macro avg"]["recall"], 4),
        "f1": round(report["macro avg"]["f1-score"], 4),
        "per_class": {l: {k: round(report[l][k], 4) for k in ("precision", "recall", "f1-score", "support")}
                      for l in LABELS},
        "confusion": confusion_matrix(truth, predicted, labels=LABELS).tolist(),
        "errors": [{"text": t, "expected": a, "predicted": b}
                   for t, a, b in zip(texts, truth, predicted) if a != b][:12],
    }


FAMILY = {"Finance lexicon": "Rule-based", "TF-IDF + Logistic Regression": "Classical ML",
          "Hybrid": "Hybrid", "FinBERT": "Transformer (FinBERT)", "LLM": "LLM (zero-shot)"}


def _family(name):
    return next((v for k, v in FAMILY.items() if name.startswith(k)), "Other")


def _sample(texts, labels, limit, seed=42):
    """A reproducible, class-balanced-by-chance subset (used to keep LLM runs affordable)."""
    if not limit or limit >= len(texts):
        return texts, labels
    keep = sorted(np.random.RandomState(seed).permutation(len(texts))[:limit])
    return [texts[i] for i in keep], [labels[i] for i in keep]


def run_experiment(train_x, train_y, test_x, test_y, source, use_llm=False, finbert=True):
    """Train what needs training on (train_x, train_y); score every model on the same (test_x, test_y)."""
    engines = [sentiment.LexiconEngine()]
    base = sentiment.BaselineEngine.__new__(sentiment.BaselineEngine)
    base.model = sentiment.train_baseline(train_x, train_y)
    base.order = [list(base.model.classes_).index(l) for l in LABELS]
    engines.append(base)
    engines.append(sentiment.HybridEngine(train_x, train_y))
    notes = []
    if finbert:
        if sentiment.finbert_installed():
            try:
                engines.append(sentiment.FinBertEngine())
            except Exception as exc:
                notes.append("FinBERT skipped: %s" % exc)
        else:
            notes.append("FinBERT skipped: transformers/torch not installed (pip install -r requirements-finbert.txt).")
    if use_llm:
        try:
            engines.append(sentiment.LLMEngine())
        except Exception as exc:
            notes.append("LLM skipped: %s" % exc)
    results = []
    for engine in engines:
        started = time.perf_counter()
        probs = engine.predict_proba(test_x)
        seconds = time.perf_counter() - started
        predicted = [LABELS[i] for i in np.argmax(probs, axis=1)]
        r = _metrics(engine.name, test_y, predicted, test_x)
        r.update(family=_family(engine.name), seconds=round(seconds, 2),
                 ms_per_sentence=round(1000 * seconds / max(1, len(test_x)), 2))
        if hasattr(engine, "invalid"):
            r["invalid_outputs"] = engine.invalid
            r["invalid_examples"] = engine.invalid_examples
        results.append(r)
    if use_llm:
        llm.flush()
    return {"dataset": source, "train_size": len(train_x), "test_size": len(test_x), "labels": LABELS,
            "results": results, "notes": notes}


def evaluate_sentiment(data_path=None, train_path=None, test_path=None, use_llm=False, max_test=None, finbert=True):
    """Three modes: bundled demo set; one file split 80/20; or train on one file and test on another."""
    if train_path and test_path:
        train_x, train_y = sentiment.load_labelled(train_path)
        test_x, test_y = sentiment.load_labelled(test_path)
        source = "Cross-dataset: trained on %s, tested on %s" % (Path(train_path).name, Path(test_path).name)
    elif data_path:
        texts, labels = sentiment.load_labelled(data_path)
        train_x, test_x, train_y, test_y = train_test_split(texts, labels, test_size=0.2, random_state=42,
                                                            stratify=labels)
        source = "In-domain: %s (80/20 split, seed 42)" % Path(data_path).name
    else:
        train_x, train_y = sentiment.load_labelled(config.DATA_DIR / "train_sentences.csv")
        test_x, test_y = sentiment.load_labelled(config.DATA_DIR / "test_sentences.csv")
        source = "Bundled demonstration set written for this project (not a public benchmark)"
    test_x, test_y = _sample(test_x, test_y, max_test)
    return run_experiment(train_x, train_y, test_x, test_y, source, use_llm, finbert)


def run_suite(use_llm=False, max_test=None, real_dir=None):
    """The experiments the paper's RQ1 needs: in-domain and (fairer) cross-dataset, on real data."""
    real = Path(real_dir) if real_dir else config.DATA_DIR / "real"
    train = real / "phrasebank_50agree.csv"
    needed = [train, real / "fiqa_headlines.csv", real / "fiqa_all.csv"]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise SystemExit("Real datasets not found (%s). Run: python prepare_datasets.py" % ", ".join(missing))
    experiments = []
    for title, kwargs in (
        ("A. Cross-dataset (fair): train PhraseBank, test FiQA headlines",
         dict(train_path=train, test_path=real / "fiqa_headlines.csv")),
        ("B. Cross-dataset: train PhraseBank, test all FiQA",
         dict(train_path=train, test_path=real / "fiqa_all.csv")),
        ("C. In-domain: PhraseBank 80/20 (optimistic for FinBERT, which saw PhraseBank)",
         dict(data_path=train)),
    ):
        print("\n== %s" % title)
        exp = evaluate_sentiment(use_llm=use_llm, max_test=max_test, **kwargs)
        exp["title"] = title
        print_table(exp)
        experiments.append(exp)
    return experiments


def print_table(report):
    print("Dataset:", report["dataset"])
    print("Train %d / test %d" % (report["train_size"], report["test_size"]))
    print("%-58s %8s %9s %7s %6s %9s" % ("Model", "Accuracy", "Precision", "Recall", "F1", "ms/sent"))
    for r in report["results"]:
        print("%-58s %8.3f %9.3f %7.3f %6.3f %9.1f" % (r["model"], r["accuracy"], r["precision"], r["recall"],
                                                    r["f1"], r["ms_per_sentence"]))
        if r.get("invalid_outputs"):
            print("    (%d replies were not a clean label; scored as neutral)" % r["invalid_outputs"])
    for note in report["notes"]:
        print("  note:", note)


def write_results_markdown(experiments, path):
    lines = ["# FinDocAI evaluation results", "",
             "Generated by `python -m backend.evaluate --suite`. Macro-averaged precision, recall and F1.", ""]
    for exp in experiments:
        lines += ["## " + exp.get("title", exp["dataset"]), "", exp["dataset"] + ". Train %d, test %d." %
                  (exp["train_size"], exp["test_size"]), "",
                  "| Model | Family | Accuracy | Precision | Recall | F1 | ms / sentence |", "|---|---|---|---|---|---|---|"]
        for r in exp["results"]:
            lines.append("| %s | %s | %.3f | %.3f | %.3f | %.3f | %.1f |" % (
                r["model"], r["family"], r["accuracy"], r["precision"], r["recall"], r["f1"], r["ms_per_sentence"]))
        lines += [""] + ["*%s*  " % n for n in exp["notes"]] + [""]
    path.write_text("\n".join(lines), encoding="utf-8")


def evaluate_retrieval(k=3, qa_path=None, docs_dir=None):
    """Does the right passage appear in the top k? Default: the sample reports. For real company reports pass
    qa_path (a JSON list of {document, question, evidence}) and docs_dir (the folder holding the documents)."""
    cases = json.loads(Path(qa_path or config.DATA_DIR / "qa_eval.json").read_text(encoding="utf-8"))
    docs_dir = Path(docs_dir) if docs_dir else config.SAMPLES_DIR
    cache, rows = {}, []
    for case in cases:
        name = case["document"]
        if name not in cache:
            sentences = extract.sentences_from_pages(extract.read_pages(docs_dir / name))
            chunks = extract.make_chunks(sentences)
            cache[name] = (chunks, Index(passages(chunks)))
        chunks, index = cache[name]
        hits = index.search(case["question"], k)
        ranks = [r for r, h in enumerate(hits, 1) if case["evidence"].lower() in chunks[h["index"]]["text"].lower()]
        rows.append({"question": case["question"], "found": bool(ranks), "rank": ranks[0] if ranks else None})
    return {"k": k, "questions": len(rows), "hit_rate": round(sum(r["found"] for r in rows) / len(rows), 4),
            "mrr": round(float(np.mean([1 / r["rank"] if r["rank"] else 0 for r in rows])), 4), "rows": rows,
            "source": str(qa_path or "data/qa_eval.json")}


def save_charts(report, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    results = report["results"]
    fig = Figure(figsize=(4 * len(results), 3.8))
    axes = np.atleast_1d(fig.subplots(1, len(results)))
    for ax, r in zip(axes, results):
        matrix = np.array(r["confusion"])
        ax.imshow(matrix, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, matrix[i, j], ha="center", va="center",
                        color="white" if matrix[i, j] > matrix.max() / 2 else "black")
        ax.set_title(r["model"].split(" (")[0], fontsize=9)
        ax.set_xticks(range(3), LABELS, fontsize=8)
        ax.set_yticks(range(3), LABELS, fontsize=8)
        ax.set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrices.png", dpi=160)

    fig = Figure(figsize=(8, 4))
    ax = fig.subplots()
    x = np.arange(4)
    width = 0.8 / len(results)
    for i, r in enumerate(results):
        ax.bar(x + i * width, [r[m] for m in ("accuracy", "precision", "recall", "f1")], width,
               label=r["model"].split(" (")[0])
    ax.set_xticks(x + width * (len(results) - 1) / 2, ["Accuracy", "Precision", "Recall", "F1"])
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate FinDocAI",
        epilog="Examples:\n  python -m backend.evaluate --suite            (real datasets; run prepare_datasets.py first)\n"
               "  python -m backend.evaluate --suite --llm      (adds the LLM; needs FINDOCAI_LLM_URL and _MODEL)\n"
               "  python -m backend.evaluate --qa data/real_reports/qa_eval_real.json --docs data/real_reports",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", help="one CSV (text,label) or PhraseBank sentence@label file, split 80/20")
    parser.add_argument("--train", help="train on this CSV ...")
    parser.add_argument("--test", help="... and test on this CSV (cross-dataset)")
    parser.add_argument("--suite", action="store_true", help="run the full real-data experiments for the report")
    parser.add_argument("--llm", action="store_true", help="also evaluate the zero-shot LLM (costs API calls)")
    parser.add_argument("--max-test", type=int, help="score only a random N test sentences (keeps LLM runs cheap)")
    parser.add_argument("--no-finbert", action="store_true", help="skip FinBERT even if installed")
    parser.add_argument("--qa", help="retrieval questions JSON for your own reports")
    parser.add_argument("--docs", help="folder containing the documents named in --qa")
    args = parser.parse_args()
    out = config.ROOT / "evaluation_results"

    if args.qa:  # retrieval on real reports only
        retrieval = evaluate_retrieval(qa_path=args.qa, docs_dir=args.docs)
        for row in retrieval["rows"]:
            print("%-8s %s" % ("rank %d" % row["rank"] if row["found"] else "MISSED", row["question"]))
        print("\nRetrieval: evidence found in top %d for %.0f%% of %d questions (MRR %.2f)"
              % (retrieval["k"], 100 * retrieval["hit_rate"], retrieval["questions"], retrieval["mrr"]))
        out.mkdir(exist_ok=True)
        (out / "retrieval_real.json").write_text(json.dumps(retrieval, indent=2), encoding="utf-8")
        return

    if args.suite:
        experiments = run_suite(args.llm, args.max_test)
        retrieval = evaluate_retrieval()
        out.mkdir(exist_ok=True)
        (out / "suite.json").write_text(json.dumps(experiments, indent=2), encoding="utf-8")
        write_results_markdown(experiments, out / "RESULTS.md")
        save_charts(experiments[0], out)
        print("\nSaved suite.json, RESULTS.md and charts in", out)
        return

    report = evaluate_sentiment(args.data, args.train, args.test, args.llm, args.max_test, not args.no_finbert)
    retrieval = evaluate_retrieval()
    print()
    print_table(report)
    print("\nRetrieval: evidence found in top %d for %.0f%% of %d questions (MRR %.2f)"
          % (retrieval["k"], 100 * retrieval["hit_rate"], retrieval["questions"], retrieval["mrr"]))
    save_charts(report, out)
    (out / "metrics.json").write_text(json.dumps({"sentiment": report, "retrieval": retrieval}, indent=2),
                                      encoding="utf-8")
    print("Charts and metrics saved in", out)


if __name__ == "__main__":
    main()
