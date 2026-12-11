"""The pipeline: file -> sentences -> sentiment, aspects, risks, themes, summary."""
import time

import numpy as np

from . import aspects, extract, qa, sentiment


def analyse_file(path, display_name):
    started = time.perf_counter()
    pages = extract.read_pages(path)
    sentences = extract.sentences_from_pages(pages)
    if len(sentences) > 6000:
        raise extract.ExtractionError("This document is too long (over 6,000 sentences). Split it and try again.")
    for sentence, result in zip(sentences, sentiment.classify([s["text"] for s in sentences])):
        sentence.update(result)
        sentence["aspects"] = aspects.tag_aspects(sentence["text"])

    counts = {l: sum(s["label"] == l for s in sentences) for l in sentiment.LABELS}
    polarity = np.array([s["polarity"] for s in sentences])
    opinion = counts["positive"] + counts["negative"]
    flags = aspects.risk_flags(sentences)
    chunks = extract.make_chunks(sentences)
    return {
        "name": display_name,
        "engine": sentiment.get_engine().name,
        "stats": {
            "pages": len(pages), "sentences": len(sentences), "chunks": len(chunks),
            "words": sum(len(s["text"].split()) for s in sentences),
            "counts": counts,
            # Net tone: (positive - negative) / sentences with an opinion, from -100 to +100.
            "net_tone": round(100 * (counts["positive"] - counts["negative"]) / opinion) if opinion else 0,
            "mean_polarity": round(float(polarity.mean()), 3),
            "flags": len(flags),
            "high_flags": sum(f["level"] == "high" for f in flags),
            "seconds": round(time.perf_counter() - started, 2),
        },
        "aspects": aspects.aspect_summary(sentences),
        "risks": flags,
        "themes": aspects.themes(sentences),
        "summary": qa.summarise(sentences),
        "sentences": sentences,
        "chunks": chunks,
    }
