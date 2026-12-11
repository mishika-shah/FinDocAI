"""A transparent finance sentiment scorer.

General sentiment word lists misread finance: "costs fell" is good news and
"debt rose" is bad news. This scorer pairs a financial quantity with the direction
it moved, handles negation, and gives more weight to the main clause of
"despite ..." and "... but ..." sentences. Every decision can be explained.
"""
import re

import numpy as np

UP = r"(?:increas\w*|rose|ris(?:e|es|ing|en)|grew|grow(?:s|ing|th|n)?|up|higher|improv\w*|expan\w*|surg\w*|jump\w*|climb\w*|soar\w*|accelerat\w*|gain(?:ed|s|ing)?|widen\w*|doubled|tripled|rais(?:e|ed|es|ing)|strengthen\w*|mounting|elevated)"
DOWN = r"(?:decreas\w*|fell|fall(?:s|ing|en)?|declin\w*|down|lower(?:ed|s|ing)?|reduc\w*|drop\w*|shr[iau]nk\w*|contract(?:ed|s|ing|ion)|compress\w*|slow(?:ed|s|ing|er|down)?|moderat\w*|weaken\w*|narrow\w*|plung\w*|slump\w*|eas(?:ed|es|ing)|soften\w*|erod\w*|cut|halved|repaid|prepaid)"

# Quantities where "up" is good, and where "up" is bad.
GOOD_WHEN_UP = r"(?:revenues?|sales|turnover|profits?|profitability|income|earnings|ebitda|margins?|cash flows?|demand|orders?|order book|bookings|volumes?|market share|dividends?|liquidity|cash|reserves|productivity|retention|guidance|outlook|forecast|returns?|subscribers|customers|deposits|exports|pipeline|utili[sz]ation|collections)"
BAD_WHEN_UP = r"(?:costs?|expenses?|expenditure|debt|borrowings?|leverage|loss(?:es)?|liabilities|attrition|churn|defaults?|delinquen\w*|provisions?|impairments?|write-?offs?|inflation|interest burden|receivable days|inventory days|complaints|npas?|non-performing assets|net debt|finance charges)"

POSITIVE = {
    "strong": 1.0, "stronger": 1.0, "strongest": 1.0, "robust": 1.2, "record": 1.3, "excellent": 1.3,
    "outperform": 1.2, "outperformed": 1.2, "beat": 1.0, "exceeded": 1.2, "healthy": 0.9, "resilient": 0.9,
    "confident": 0.9, "optimistic": 1.0, "successful": 0.9, "successfully": 0.8, "profitable": 0.9,
    "favourable": 1.0, "favorable": 1.0, "benefit": 0.6, "benefited": 0.8, "momentum": 0.7, "pleased": 0.9,
    "upgrade": 1.0, "upgraded": 1.1, "win": 0.8, "wins": 0.8, "won": 0.8, "awarded": 0.8, "milestone": 0.6,
    "solid": 0.8, "encouraging": 0.9, "recovery": 0.7, "recovered": 0.8, "efficiencies": 0.6, "accretive": 1.0,
    "surplus": 0.8, "outpaced": 0.9, "rebound": 0.9, "rebounded": 0.9, "oversubscribed": 1.0,
}
NEGATIVE = {
    "weak": 1.0, "weaker": 1.0, "weakness": 1.1, "loss": 0.8, "losses": 0.8, "adverse": 1.1, "adversely": 1.1,
    "challenging": 0.9, "challenges": 0.7, "headwinds": 1.0, "headwind": 1.0, "uncertainty": 0.8,
    "uncertain": 0.8, "pressure": 0.9, "pressures": 0.9, "concern": 0.9, "concerns": 0.9, "risk": 0.45,
    "risks": 0.45, "default": 1.4, "breach": 1.4, "impairment": 1.2, "litigation": 1.0, "lawsuit": 1.0,
    "penalty": 1.2, "fraud": 1.6, "downgrade": 1.3, "downgraded": 1.3, "restructuring": 0.7, "layoffs": 1.1,
    "delay": 0.8, "delayed": 0.9, "delays": 0.8, "disruption": 1.0, "disruptions": 1.0, "shortfall": 1.2,
    "missed": 1.1, "disappointing": 1.2, "deteriorated": 1.3, "deterioration": 1.3, "volatile": 0.7,
    "volatility": 0.7, "cautious": 0.8, "caution": 0.7, "insolvency": 1.6, "bankruptcy": 1.7,
    "writedown": 1.2, "recall": 0.9, "shortage": 1.0, "shortages": 1.0, "cancellation": 0.9,
    "cancellations": 1.0, "overdue": 1.0, "stress": 0.8, "difficult": 0.9, "unfavourable": 1.0,
    "unfavorable": 1.0, "terminated": 0.9, "probe": 0.9, "strain": 1.0, "strained": 1.0,
}
NEGATORS = {"no", "not", "never", "without", "neither", "nor", "none", "didn't", "doesn't", "isn't",
            "wasn't", "won't", "cannot", "can't"}
_TOKEN = re.compile(r"[A-Za-z][A-Za-z'\-]*")

# Fixed expressions whose meaning the pairing rules would get wrong (0 = factual, not a signal).
_G = r"(?:[\w%\-]+\W+){0,6}?(?:guidance|outlook|forecast)"
PHRASES = [(re.compile(rx, re.I), value) for rx, value in (
    (r"\b(?:lower(?:ed|ing|s)?|cut(?:ting|s)?|reduc(?:e|ed|ing)|withdr[ae]w\w*|suspend\w*)\W+" + _G, -2.0),
    (r"\b(?:rais(?:e|ed|es|ing)|lift(?:ed|ing|s)?|upgrad\w+)\W+" + _G, 2.0),
    (r"covenant headroom (?:has )?tighten\w*|\bwaiver\b", -1.3),
    (r"\btax demand\b|\bdisappoint(?:ed|ment)\b", -1.0),
    (r"capital expenditure (?:will be |is |was )?(?:\w+ )?(?:reduced|increased|lowered|raised)", 0.0),
)]

_PAIRS = []
for noun, sign in ((GOOD_WHEN_UP, 1), (BAD_WHEN_UP, -1)):
    for verb, direction in ((UP, 1), (DOWN, -1)):
        polarity = sign * direction
        _PAIRS.append((re.compile(r"\b%s\b(?:\W+[\w%%.,₹$]+){0,6}?\W+\b%s\b" % (noun, verb), re.I), polarity))
        _PAIRS.append((re.compile(r"\b%s\b(?:\W+[\w%%.,₹$]+){0,3}?\W+\b%s\b" % (verb, noun), re.I), polarity))


def _clauses(text):
    """Split into (clause, weight): the clause that carries the writer's point weighs more."""
    lowered = text.lower()
    match = re.match(r"\s*(?:despite|although|though|while|even though)\b([^,]{4,}),(.+)", text, re.I)
    if match:
        return [(match.group(1), 0.45), (match.group(2), 1.25)]
    for word, before, after in ((" but ", 0.7, 1.2), (" however", 0.7, 1.2), (" despite ", 1.25, 0.45),
                                (" although ", 1.15, 0.6), (" even as ", 1.1, 0.7), (" offset by ", 0.9, 1.0),
                                (" while ", 1.0, 1.0), ("; ", 1.0, 1.0)):
        i = lowered.find(word)
        if i > 8:
            return [(text[:i], before), (text[i + len(word):], after)]
    return [(text, 1.0)]


def score(text):
    """Return (net_score, list of {phrase, polarity, weight}) for one sentence."""
    total, cues = 0.0, []
    for clause, weight in _clauses(text):
        used = []

        def free(a, b):
            return all(b <= x or a >= y for x, y in used)

        for rx, value in PHRASES:
            for match in rx.finditer(clause):
                if free(*match.span()):
                    used.append(match.span())
                    if value:
                        total += value * weight
                        cues.append({"phrase": match.group(0), "polarity": 1 if value > 0 else -1,
                                     "weight": round(abs(value) * weight, 2)})
        # Shortest matches first so each verb binds to its nearest quantity.
        found = sorted(((m, p) for rx, p in _PAIRS for m in rx.finditer(clause)),
                       key=lambda mp: mp[0].end() - mp[0].start())
        for match, polarity in found:
            if not free(*match.span()):
                continue
            used.append(match.span())
            before = _TOKEN.findall(clause[:match.start()].lower())[-3:]
            inside = _TOKEN.findall(match.group(0).lower())
            if NEGATORS.intersection(before + inside):
                polarity = -polarity
            value = 1.6 * polarity * weight
            total += value
            cues.append({"phrase": match.group(0), "polarity": 1 if value > 0 else -1, "weight": round(abs(value), 2)})
        tokens = list(_TOKEN.finditer(clause))
        for i, tok in enumerate(tokens):
            word = tok.group(0).lower()
            base = POSITIVE.get(word, 0.0) - NEGATIVE.get(word, 0.0)
            if not base or not free(*tok.span()):
                continue
            if NEGATORS.intersection(t.group(0).lower() for t in tokens[max(0, i - 3):i]):
                base = -base * 0.7
            value = base * weight
            total += value
            cues.append({"phrase": tok.group(0), "polarity": 1 if value > 0 else -1, "weight": round(abs(value), 2)})
    return total, cues


def probabilities(text):
    """[negative, neutral, positive] derived from the net score."""
    net, cues = score(text)
    logits = np.array([-1.7 * net, 1.1, 1.7 * net])
    exp = np.exp(logits - logits.max())
    return exp / exp.sum(), cues
