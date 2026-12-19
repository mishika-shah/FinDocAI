# FinDocAI

Financial document analysis with evidence you can check. Python backend (Flask, NumPy,
scikit-learn, Matplotlib, pdfplumber, ReportLab), HTML/CSS/JavaScript frontend.

## Run it

You need Python 3.10 or newer (on Windows, tick "Add Python to PATH" while installing).
The first start needs internet to download the libraries. After that the app runs offline.

| System | Steps |
|---|---|
| Windows | Unzip, open the `FinDocAI` folder, double-click `start.bat` |
| macOS / Linux | `cd FinDocAI` then `sh start.sh` |

Or by hand, inside the `FinDocAI` folder:

    python -m venv .venv
    .venv\Scripts\activate          (macOS/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    python run.py

The browser opens at http://127.0.0.1:8000. Stop with Ctrl+C.

## What you should see

Click **Try the sample reports**. Two fictional quarterly reports load. With the default
offline engine:

| Measure | Q1 FY26 | Q2 FY26 |
|---|---|---|
| Net tone (-100 to +100) | +85 | -71 |
| Sentences | 22 | 27 |
| Risk flags (high) | 1 (0) | 12 (3) |

Q2 is selected. Then:

- **Overview**: signal tape (one bar per sentence), tone by topic, key sentences, themes,
  PDF report and CSV export, and a box to test any sentence.
- **Evidence**: every sentence with label, score, page, topics and the words that drove it.
- **Risk flags**: for example "covenant headroom tightened", "Cash declined to 61 crore",
  "tax demand of 38 crore", each linked to its source.
- **Ask the document**: "How did net debt change?" answers "Net debt increased to 455 crore
  from 310 crore in June..." with a numbered source. "Who won the football match?" is refused.
- **Compare reports**: net tone change of -156 from Q1 to Q2.
- **Model lab**: accuracy, precision, recall, F1, confusion matrices and retrieval hit rate.

Figures change if you switch to FinBERT.

## Screenshots

| Overview & Signal Tape | Risk Flags |
|---|---|
| ![Overview](docs/screenshots/1_overview.png) | ![Risk Flags](docs/screenshots/2_risk_flags.png) |

| Evidence-Backed Q&A | Cross-Report Comparison |
|---|---|
| ![Ask the Document](docs/screenshots/3_ask.png) | ![Compare Reports](docs/screenshots/4_compare.png) |


## How it works

    upload -> extract and clean -> sentences and passages -> sentiment, topics, risk patterns
           -> TextRank key sentences and BM25 + TF-IDF retrieval -> dashboard

| File | Job |
|---|---|
| `backend/extract.py` | PDF, DOCX, TXT reading; headers removed; passages |
| `backend/lexicon.py` | Finance rules: "costs fell" is good, "debt rose" is bad, negation |
| `backend/sentiment.py` | Lexicon, TF-IDF + Logistic Regression, trained hybrid, FinBERT, LLM |
| `backend/llm.py` | Shared OpenAI-compatible client with disk cache |
| `prepare_datasets.py` | Downloads PhraseBank and FiQA as CSV |
| `backend/aspects.py` | Topics, risk flags, themes |
| `backend/retrieval.py`, `qa.py` | Search, summaries, answers |
| `backend/report.py` | Matplotlib charts in a PDF report |
| `backend/evaluate.py` | Model comparison: demo, cross-dataset, full suite, retrieval on real reports |
| `backend/app.py`, `db.py` | API and SQLite history |
| `frontend/` | The interface |

## Optional: FinBERT

    pip install -r requirements-finbert.txt     (inside the activated .venv; Python 3.10 to 3.12 is safest)
    python run.py

The model (about 440 MB) downloads on first use. The sidebar shows which engine is active; if
FinBERT cannot load, the app falls back to the offline hybrid. Delete and re-upload documents to
re-analyse them with the new engine.

## Optional: LLM answers, summaries and the LLM benchmark

Any OpenAI-compatible chat endpoint works. A local Ollama keeps documents on your computer:

    set FINDOCAI_LLM_URL=http://localhost:11434/v1/chat/completions
    set FINDOCAI_LLM_MODEL=<your model name>
    python run.py

(macOS/Linux: `export` instead of `set`.) For a hosted service also set `FINDOCAI_LLM_KEY`
(OpenAI: URL `https://api.openai.com/v1/chat/completions`). **A hosted service receives document
passages**, so use only documents you may share. Without an LLM, answers are direct quotes.

The same settings let the evaluation add the LLM as a fourth model (see below).

## Evaluation: the project's experimental part

The engines compared (the paper's RQ1):

| Engine | Family |
|---|---|
| Finance lexicon | Rule-based |
| TF-IDF + Logistic Regression | Classical ML |
| Hybrid (lexicon + TF-IDF, trained stacker) | Hybrid |
| FinBERT | Domain transformer |
| LLM zero-shot (one fixed prompt, temperature 0) | LLM |

### Real results in three commands

    python -m venv .venv  and activate it (see "Run it"; start.bat / start.sh create it once)
    pip install -r requirements.txt -r requirements-finbert.txt -r requirements-data.txt
    python prepare_datasets.py                 (downloads Financial PhraseBank and FiQA into data/real/)
    python -m backend.evaluate --suite         (add --llm once the LLM settings above are set)

Or just run `run_full_evaluation.bat` (Windows) / `sh run_full_evaluation.sh` (macOS/Linux).
Output: `evaluation_results/RESULTS.md`, `suite.json` and charts, and the **Model lab** tab shows them.

Three experiments are run:

- **A. Train PhraseBank, test FiQA headlines** and **B. test all FiQA**: the fair, cross-dataset comparison.
- **C. PhraseBank 80/20**: in-domain. FinBERT was fine-tuned on PhraseBank, so its score here is optimistic.

Each table has accuracy, macro precision / recall / F1 and milliseconds per sentence. For the LLM it
also counts replies that were not a clean label. To keep an LLM run cheap use `--max-test 300`
(a fixed random subset, applied to every model so the comparison stays fair). LLM answers are cached
in `storage/llm_cache.json`, so a re-run costs nothing.

FiQA's sentiment scores (-1 to +1) are converted with cut-offs at +/-0.1 (our choice, state it in your
report). PhraseBank is CC BY-NC-SA 3.0: credit Malo et al. (2014).

### Quick demo set (not research)

`python -m backend.evaluate` with no options uses 114 training and 48 test sentences written for this
project. On it: TF-IDF + LR 0.604 accuracy, finance lexicon 0.854, hybrid 0.854. **Do not report
these.** The sentences and the lexicon rules were written by the same AI assistant, which favours the
rules, and the set is tiny.

### Your own results table (fill from RESULTS.md)

| Model | A: FiQA headlines F1 | B: all FiQA F1 | C: PhraseBank F1 | ms/sentence |
|---|---|---|---|---|
| Finance lexicon | | | | |
| TF-IDF + LR | | | | |
| Hybrid (trained) | | | | |
| FinBERT | | | | |
| LLM zero-shot | | | | |

Only the numbers you produce with these commands should go in your report.

### Real company reports

See `data/real_reports/README.md`. In short: put 2 or 3 real PDFs there, write about 20 questions in
`qa_eval_real.json`, then run
`python -m backend.evaluate --qa data/real_reports/qa_eval_real.json --docs data/real_reports`.

## How the project maps to the research paper

See `docs/PAPER_MAPPING.md`: each research question, capability and limitation in the paper is tied to
the code that implements it, with an honest note on what is not built (real-time, multilingual,
domain-trained LLMs, temporal drift are listed as future work).

## Limitations

- Scanned (image only) PDFs are not read.
- Tables are mostly skipped; the analysis is of prose.
- English only. Multi-column layouts may extract out of order.
- Risk flags come from language patterns and can miss or over-flag.
- Zero-shot LLM results depend on the model and prompt; the fixed prompt is in `LLMEngine.SYSTEM`.
- Real-time feeds, multilingual text and temporal drift are not handled (paper's future work).
- Educational prototype. Not financial advice and no buy, sell or hold view.

## Tests

    python -m unittest -v

## Settings

`python run.py --port 9000 --no-browser`. Environment variables: `FINDOCAI_ENGINE`
(auto, hybrid, lexicon, baseline, finbert), `FINDOCAI_TRAIN_DATA` (CSV the offline engines train on;
defaults to PhraseBank if prepared), `FINDOCAI_MAX_UPLOAD_MB`, `FINDOCAI_STORAGE`.
Uploaded files are not kept; their analysed text is stored in `storage/findocai.db`.
