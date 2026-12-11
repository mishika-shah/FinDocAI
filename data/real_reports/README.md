# Real company reports (paper Stage 6)

The bundled samples are fictional. To test on genuine documents:

1. Download 2 or 3 real annual / quarterly reports (PDF) from the companies' investor pages or
   from SEC EDGAR / BSE / NSE. Put the files in this folder. Do not commit reports you may not
   redistribute (this folder is in `.gitignore` apart from this README and the template).
2. Copy `qa_eval_real.template.json` to `qa_eval_real.json`. Write about 20 real questions in
   total, each with:
   - `document`: the file name in this folder
   - `question`: what an analyst would ask ("How did net debt change?")
   - `evidence`: a short exact phrase (copied from the report) that must appear in a correct passage
3. Run:

       python -m backend.evaluate --qa data/real_reports/qa_eval_real.json --docs data/real_reports

   It prints, per question, whether the right passage was found in the top 3 (hit rate and MRR).
4. Open each report in the app (`python run.py` > Upload) and note in your report: did the tone,
   topics and risk flags match what a human reader would say? Quote 3 to 5 examples, good and bad.
