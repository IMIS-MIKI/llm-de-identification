import statistics

from transformers import AutoTokenizer
# Load Gemma 3‑27B‑IT’s tokenizer
MODEL_GEMMA = "google/gemma-3-27b-it"
gemma_tokenizer = AutoTokenizer.from_pretrained(MODEL_GEMMA, trust_remote_code=True)

from pathlib import Path
import json

folder = Path("data")

dataset = []

for file in folder.glob("*"):
    print(file.name)
    if file.name.startswith("ris"):
        continue
    with open(file, "r", encoding="utf-8") as f:
        data = f.read()

    dataset.append(data)

lengths = [len(gemma_tokenizer.encode(x)) for x in dataset]

print("Average:", sum(lengths)/len(lengths))
print("Median:", statistics.median(lengths))
print("Min:", min(lengths))
print("Max:", max(lengths))
