# How FinDocAI implements the research paper

Paper: *Large Language Models for Sentiment Analysis in Financial Documents: A Critical Review*.
The paper is a literature review with three research questions. FinDocAI is the practical
counterpart: it implements the methods the paper compares, measures them on real data, and
demonstrates the capabilities and mitigations the paper recommends.

## Research Question 1: LLM-based vs traditional methods (Sections 3, 4-iii)

| Paper's method family | Implemented as | Where |
|---|---|---|
| Lexicon / rule-based (General Inquirer, Loughran-McDonald [7][9]) | Finance lexicon with direction-aware rules ("costs fell" = good) and negation | `backend/lexicon.py`, `LexiconEngine` |
| Classical ML (Naive Bayes / SVM / LR [10]) | TF-IDF word + character n-grams with Logistic Regression | `BaselineEngine` |
| Domain-adapted transformer (FinBERT [2]) | `ProsusAI/finbert` | `FinBertEngine` |
| General LLM, prompted (GPT-4 / ChatGPT [13][14]) | Zero-shot chat LLM, one fixed prompt, temperature 0, cached | `LLMEngine`, `backend/llm.py` |
| Hybrid recommended in the Conclusion | Trained stacker over lexicon + TF-IDF signals | `HybridEngine` |

Datasets are the ones the paper names: Financial PhraseBank [6] and FiQA. Experiments
(`python -m backend.evaluate --suite`):

- **A / B, cross-dataset:** train on PhraseBank, test on FiQA. This is the fair comparison, because
  FinBERT was fine-tuned on PhraseBank.
- **C, in-domain:** PhraseBank 80/20. Reported, but flagged as optimistic for FinBERT.
- Metrics: accuracy and macro precision / recall / F1, plus milliseconds per sentence (the paper's
  "high computational cost" point) and the count of malformed LLM replies (the "hallucination /
  reliability" point).

The paper (Section 4-iii) states that LLMs outperform traditional methods. The experiments
test that claim on real data; report whatever comes out, including a result where the lexicon or
the trained hybrid is competitive.

## Research Question 2: Capabilities beyond polarity (Section 4-i)

| Paper capability | In the app | File |
|---|---|---|
| Sentence-level sentiment classification | Evidence tab, signal tape | `sentiment.py`, `analyzer.py` |
| Aspect-based sentiment (revenue, profitability, debt, guidance) | "Tone by topic" | `aspects.py` |
| Automated risk assessment | Risk flags (covenant, litigation, cash decline ...) each linked to the source sentence | `aspects.py` |
| Document summarisation | TextRank key sentences; optional LLM summary with citations | `qa.py` |
| Financial question answering / retrieval | "Ask the document": BM25 + TF-IDF retrieval, cited answers | `retrieval.py`, `qa.py` |
| Comparing periods / reports | Compare tab, net-tone change | `frontend/app.js` |

Earnings-call transcripts can be uploaded as TXT/DOCX/PDF and analysed the same way, but no
dedicated evaluation was run on them.

## Research Question 3: Limitations and the mitigations built in (Sections 5, 7)

| Paper limitation | What the project does | Honest status |
|---|---|---|
| Hallucination | Answers must cite retrieved passages; invalid citations are rejected and the extractive answer is used; "NOT FOUND" and low-coverage questions are refused | Implemented, tested |
| Explainability (black box) | Lexicon cues shown for every sentence; every answer and risk flag links to its source | Implemented |
| Context window vs long documents | Document is split into passages; only the top passages go to the LLM (RAG) | Implemented |
| Computational cost | ms/sentence reported for every model; the offline engines need no GPU | Measured |
| Privacy / regulation | Default engines run locally; the README warns that a hosted LLM receives passages | Implemented |
| Proprietary data scarcity | Only public datasets used (PhraseBank, FiQA); licences noted | Followed |
| Temporal drift, multilingual, real-time, domain-trained LLMs | Not built | **Future work** (do not claim) |

## The paper's recommendation: hybrid + retrieval + human oversight (Conclusion, 6-c)

"Domain-adapted models combined with retrieval-augmented pipelines and human oversight" maps to:
a trained hybrid or FinBERT sentiment engine, the retrieval layer feeding an optional LLM, and the
evidence links that let a person verify every claim.

## Suggested structure for your project report

1. Introduction and the three research questions (from the paper)
2. Literature review (the paper, condensed)
3. System design (the README architecture + this mapping)
4. Experiments: Model lab / `RESULTS.md` tables, cross-dataset vs in-domain, discussion
5. Case study on 2 or 3 real company reports (`data/real_reports/`)
6. Limitations and future work (table above)
