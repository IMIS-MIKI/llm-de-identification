import sys
from pathlib import Path
from rapidfuzz.distance import Levenshtein
import json

root_path = Path("data")

dist_list = []
mean_dist_list = []
for file in [root_path, *root_path.rglob("*")]:
    #print(file)
    if not file.is_file():
        continue
    with open(file, "r") as f:
        data = json.load(f)
    dist = Levenshtein.normalized_distance(data["text"], data["result"])
    dist_list.append([dist, len(data["text"])])
    if dist / len(data["text"]) < 1:
        mean_dist_list.append(min(dist / len(data["text"]), 1))
