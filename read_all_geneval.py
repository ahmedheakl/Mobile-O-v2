from glob import glob
import pandas as pd
import numpy as np
import os

files = glob("eval/geneval/*/results.jsonl")

def read(filename):
    with open("eval/geneval/evaluation/object_names.txt") as cls_file:
        classnames = [line.strip() for line in cls_file]
        cls_to_idx = {"_".join(cls.split()):idx for idx, cls in enumerate(classnames)}

    df = pd.read_json(filename, orient="records", lines=True)
    task_scores = []

    print("Task breakdown")
    print("==============")
    for tag, task_df in df.groupby('tag', sort=False):
        task_scores.append(task_df['correct'].mean())
        print(f"{tag:<16} = {task_df['correct'].mean():.2%} ({task_df['correct'].sum()} / {len(task_df)})")
    print()

    print(f"Overall score (avg. over tasks): {np.mean(task_scores)*100:.2f}")

for file in files:
    if "px" not in file: continue
    print("="*20, file.split("/")[-2], "="*20)
    read(file)
    print("\n\n")