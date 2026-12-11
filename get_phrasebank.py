import zipfile
from huggingface_hub import hf_hub_download
from prepare_datasets import OUT, write_csv

path = hf_hub_download(
    "takala/financial_phrasebank",
    "data/FinancialPhraseBank-v1.0.zip",
    repo_type="dataset",
)

with zipfile.ZipFile(path) as z:
    for suffix, name in (("Sentences_50Agree.txt", "phrasebank_50agree"),
                         ("Sentences_AllAgree.txt", "phrasebank_allagree")):
        member = next(m for m in z.namelist()
                      if m.endswith(suffix) and "__MACOSX" not in m)
        lines = z.read(member).decode("latin-1").splitlines()
        rows = []
        for line in lines:
            if "@" in line:
                text, label = line.rsplit("@", 1)
                rows.append((text.strip(), label.strip()))
        write_csv(OUT / (name + ".csv"), rows)