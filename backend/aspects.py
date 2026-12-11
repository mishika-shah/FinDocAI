"""Aspect tagging, risk-language flags and recurring themes."""
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

ASPECTS = {
    "Revenue": r"revenues?|sales|turnover|top[- ]line|bookings|orders?|order book|demand|volumes?|subscribers|market share",
    "Profitability": r"profits?|profitability|margins?|ebitda|ebit|earnings|net income|operating income|loss(?:es)?|eps|return on",
    "Expenses": r"expenses?|costs?|expenditure|spending|wage|salar\w+|overheads?|raw material|input prices|capex",
    "Debt & liquidity": r"debt|borrowings?|loans?|liquidity|cash|leverage|credit facilit\w+|covenants?|interest cover\w*|working capital|refinanc\w+|receivables?|repay\w*|solvency",
    "Future guidance": r"guidance|outlook|expects?|expected|forecast\w*|anticipat\w+|going forward|next (?:quarter|year|fiscal)|we will|plans? to|aims? to|target(?:s|ing|ed)?|projected",
}
_ASPECT_RX = {k: re.compile(r"\b(?:%s)\b" % v, re.I) for k, v in ASPECTS.items()}

# name: (severity, pattern, why a reviewer should look)
RISKS = {
    "Debt and leverage": (3, r"(?:debt|borrowings?|leverage)\b.{0,50}\b(?:rose|increas\w+|higher|up|mounting)|(?:increas\w+|higher|rising)\s+(?:net )?(?:debt|borrowings?|leverage)",
                          "Borrowing appears to be rising."),
    "Covenant or default": (5, r"covenants?\b.{0,60}\b(?:breach|waiver|headroom|tight\w*|reset)|(?:breach\w*|waiver).{0,40}covenants?|\bdefault(?:ed|s)?\b(?! settings)|going concern|insolvency|bankruptcy",
                            "Language linked to lender terms or ability to keep operating."),
    "Liquidity pressure": (4, r"liquidity\b.{0,50}\b(?:pressure|constrain\w+|tight\w*|stress|declin\w+)|(?:pressure|strain)\w*\s+on\s+(?:our )?(?:liquidity|cash|working capital)|cash\b.{0,40}\b(?:declin\w+|fell|decreas\w+)|negative (?:operating |free )?cash flow",
                           "Cash or short-term funding may be under pressure."),
    "Cautious outlook": (3, r"\bcautious\b|\bheadwinds?\b|visibility (?:remains )?(?:is )?(?:limited|low)|(?:lower\w*|reduc\w+|withdr[ae]w\w*|cut)\s+(?:\w+\s){0,3}?(?:guidance|outlook|forecast)|uncertain(?:ty)?|(?:guidance|outlook)\b.{0,30}\b(?:lowered|reduced|withdrawn)",
                         "Management is signalling uncertainty about what comes next."),
    "Margin and cost pressure": (2, r"(?:margins?)\b.{0,40}\b(?:declin\w+|fell|contract\w+|compress\w+|narrow\w+|pressure)|(?:cost|margin|pricing|wage) pressures?|(?:higher|rising|increased)\s+(?:\w+\s)?(?:costs?|expenses|prices)",
                                 "Profit margins may be squeezed."),
    "Legal or regulatory": (4, r"litigation|lawsuits?|regulatory (?:action|inquiry|investigation|notice)|investigation|penalt(?:y|ies)|show[- ]cause|class action|tax demand",
                            "A legal or regulatory matter is mentioned."),
    "Asset write-down": (3, r"impairments?|write[- ]?downs?|write[- ]?offs?|expected credit loss|provision(?:ed|s)? for doubtful",
                         "Assets or receivables may be worth less than recorded."),
    "Operational disruption": (2, r"disrupt\w+|shortages?|outage|cyber(?: |-)?(?:attack|incident|security incident)|data breach|strike|recall|plant shutdown",
                               "Operations were or could be interrupted."),
    "Concentration or governance": (3, r"(?:single|largest|top (?:two|three|five)) (?:customers?|clients?|suppliers?)|customer concentration|resign(?:ed|ation)|material weakness|qualified opinion|restatement|restated",
                                    "Dependence on few parties, or a control or governance signal."),
}
_RISK_RX = {k: (s, re.compile(p, re.I), why) for k, (s, p, why) in RISKS.items()}
_REASSURING = re.compile(r"\b(?:no|not|without|nil|none)\b[^.,;]{0,30}$", re.I)

_BOILERPLATE = {"company", "quarter", "year", "financial", "management", "period", "also", "compared",
                "declined", "decline", "fell", "rose", "increased", "increase", "lower", "higher", "net", "limited", "grew",
                "january", "february", "march", "april", "june", "july", "august", "september", "october", "november",
                "december", "ended", "remain", "remains", "expect", "million", "crore", "billion", "said", "fiscal", "fy", "q1", "q2", "q3", "q4", "rs", "usd", "inr"}


def tag_aspects(text):
    return [name for name, rx in _ASPECT_RX.items() if rx.search(text)]


def risk_flags(sentences):
    flags = []
    for s in sentences:
        for name, (severity, rx, why) in _RISK_RX.items():
            match = rx.search(s["text"])
            if not match or _REASSURING.search(s["text"][:match.start()]):
                continue
            weight = severity + (1 if s["label"] == "negative" else -1 if s["label"] == "positive" else 0)
            level = "high" if weight >= 5 else "medium" if weight >= 3 else "low"
            flags.append({"category": name, "level": level, "weight": weight, "why": why,
                          "match": match.group(0), "sentence_id": s["id"], "page": s["page"],
                          "section": s["section"], "text": s["text"]})
    return sorted(flags, key=lambda f: (-f["weight"], f["sentence_id"]))


def aspect_summary(sentences):
    out = []
    for name in ASPECTS:
        rows = [s for s in sentences if name in s["aspects"]]
        counts = {l: sum(r["label"] == l for r in rows) for l in ("positive", "neutral", "negative")}
        mean = float(np.mean([r["polarity"] for r in rows])) if rows else 0.0
        if not rows:
            verdict = "Not discussed"
        elif min(counts["positive"], counts["negative"]) >= max(1, 0.25 * len(rows)):
            verdict = "Mixed"
        else:
            verdict = "Positive" if mean > 0.15 else "Negative" if mean < -0.15 else "Neutral"
        ranked = sorted(rows, key=lambda r: r["polarity"])
        out.append({"aspect": name, "mentions": len(rows), "score": round(mean, 3), "verdict": verdict, **counts,
                    "best": ranked[-1]["id"] if rows and ranked[-1]["polarity"] > 0.15 else None,
                    "worst": ranked[0]["id"] if rows and ranked[0]["polarity"] < -0.15 else None})
    return out


def themes(sentences, top=14):
    stop = list(ENGLISH_STOP_WORDS | _BOILERPLATE)
    try:
        vec = TfidfVectorizer(stop_words=stop, ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                              token_pattern=r"(?u)\b[A-Za-z][A-Za-z\-]{2,}\b")
        matrix = vec.fit_transform([s["text"] for s in sentences])
    except ValueError:
        return []
    terms = vec.get_feature_names_out()
    weights = np.asarray(matrix.sum(axis=0)).ravel() * np.array([1.4 if " " in t else 1.0 for t in terms])
    chosen = []
    for i in np.argsort(weights)[::-1]:
        term = terms[i]
        if any(term in c["term"] or c["term"] in term for c in chosen):
            continue
        rows = np.flatnonzero(matrix[:, i].toarray().ravel())
        chosen.append({"term": term, "count": int(len(rows)),
                       "polarity": round(float(np.mean([sentences[r]["polarity"] for r in rows])), 3)})
        if len(chosen) == top:
            break
    return chosen
