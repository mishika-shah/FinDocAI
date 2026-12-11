"""Hybrid retrieval: BM25 (exact terms) fused with TF-IDF cosine similarity (character n-grams)."""
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

_STOP = set(ENGLISH_STOP_WORDS) | {"say", "says", "said", "management", "company", "document", "report",
                                   "tell", "did", "does", "much", "happened", "give", "explain",
                                   "issue", "issues", "matter", "matters", "change", "changed", "any"}
EXPANSIONS = {
    "next": ["outlook", "guidance", "expect"], "future": ["outlook", "guidance", "expect"],
    "outlook": ["guidance", "expect"], "guidance": ["outlook", "expect"],
    "revenue": ["sales", "turnover"], "sales": ["revenue"], "profit": ["ebitda", "margin", "earnings"],
    "margin": ["ebitda", "profit"], "debt": ["borrowings", "leverage", "loan"],
    "cash": ["liquidity"], "liquidity": ["cash", "facility"], "cost": ["expense"], "expense": ["cost"],
    "risk": ["pressure", "uncertainty", "headwinds"], "legal": ["litigation", "lawsuit", "penalty", "tax"], "tax": ["demand"],
    "dividend": ["shareholders"], "employee": ["attrition", "headcount", "wage"],
}


def tokenize(text):
    tokens = re.findall(r"[a-z0-9]+(?:\.\d+)?", text.lower())
    # Light plural stemming keeps "margins" and "margin" together.
    return [t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t
            for t in tokens if t not in _STOP]


def query_terms(question):
    base = tokenize(question)
    extra = [t for b in base for w in EXPANSIONS.get(b, []) for t in tokenize(w) if t not in base]
    return base, extra


def passages(chunks):
    """Index the section heading along with the text, so "legal" finds the Legal section."""
    return [c["section"] + ". " + c["text"] for c in chunks]


class Index:
    def __init__(self, texts, k1=1.4, b=0.75):
        self.texts = list(texts)
        self.counter = CountVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False)
        tf = self.counter.fit_transform(self.texts).toarray().astype(float)
        lengths = tf.sum(axis=1, keepdims=True)
        df = (tf > 0).sum(axis=0)
        self.idf = np.log(1 + (len(self.texts) - df + 0.5) / (df + 0.5))
        self.bm = self.idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths / max(lengths.mean(), 1)))
        self.chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.char_matrix = self.chars.fit_transform(self.texts)

    def search(self, question, k=4):
        base, extra = query_terms(question)
        if not base:
            return []
        vocab = self.counter.vocabulary_
        weights = np.zeros(self.bm.shape[1])
        for term, w in [(t, 1.0) for t in base] + [(t, 0.4) for t in extra]:
            if term in vocab:
                weights[vocab[term]] = max(weights[vocab[term]], w)
        bm = self.bm @ weights
        cos = (self.char_matrix @ self.chars.transform([" ".join(base + extra)]).T).toarray().ravel()
        fused = 0.7 * (bm / bm.max() if bm.max() > 0 else bm) + 0.3 * (cos / cos.max() if cos.max() > 0 else cos)
        present = set(vocab) & set(base + extra)
        hits = []
        for i in np.argsort(fused)[::-1][:k]:
            # Refuse passages that share no real word with the question.
            if bm[i] <= 0 or not present:
                continue
            hits.append({"index": int(i), "score": round(float(fused[i]), 4), "bm25": round(float(bm[i]), 3)})
        return hits

    def coverage(self, question, indices):
        """Share of the question's key words (or their synonyms) found in the retrieved passages."""
        base, _ = query_terms(question)
        if not base:
            return 0.0
        seen = set(t for i in indices for t in tokenize(self.texts[i]))
        hit = sum(1 for t in base if t in seen or any(x in seen for w in EXPANSIONS.get(t, []) for x in tokenize(w)))
        return hit / len(base)
