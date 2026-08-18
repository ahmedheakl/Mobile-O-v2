#!/usr/bin/env python3
"""
Convert GPT-Image-Edit-1.5M metadata JSONs to NanoBanana JSONL format.

GPT-Image-Edit metadata format (inside each task's metadata/ dir):
{
  "id": "00070858",
  "dataset_source": "hqedit",
  "task": "edit",
  "input": "input/00070858.png",       # relative to task dir
  "output": "output/00070858.png",      # relative to task dir
  "instruction": "Change the blue sky to a sunset sky...",
  "instruction_type": "original",
  "input_description": "A photo of a cityscape..."
}

NanoBanana JSONL format (paths relative to data/editing/):
{"instruction": "...", "input_images": ["GPT-Image-Edit/gpt-edit/.../input/X.png"], "output_image": "GPT-Image-Edit/gpt-edit/.../output/X.png"}
"""

import json
import os
import random
import glob

GPT_DIR = "data/editing/GPT-Image-Edit/gpt-edit"
OUTPUT_DIR = "data/editing/Nano-150k/json"
NB_PREFIX = "GPT-Image-Edit/gpt-edit"  # relative to data/editing/
SEED = 42

# ── Dataset configs ──────────────────────────────────────────
# Each metadata JSON gets its own target. target=0 means take all.
DATASETS = [
    # hqedit: real input images → GPT-Image-1 edited outputs (best quality)
    {
        "name": "gpt_hqedit_edit",
        "metadata_glob": "hqedit/edit/metadata/*.json",
        "target": 40000,
    },
    # hqedit: GPT-generated input images → GPT-edited outputs
    {
        "name": "gpt_hqedit_generate",
        "metadata_glob": "hqedit/generate/metadata/*.json",
        "target": 30000,
    },
    # ultraedit: 9 task categories, all re-edited by GPT-Image-1
    {
        "name": "gpt_ultraedit_add",
        "metadata_glob": "ultraedit/add/metadata/*.json",
        "target": 4000,
    },
    {
        "name": "gpt_ultraedit_change_color",
        "metadata_glob": "ultraedit/change_color/metadata/*.json",
        "target": 3500,
    },
    {
        "name": "gpt_ultraedit_change_global",
        "metadata_glob": "ultraedit/change_global/metadata/*.json",
        "target": 3500,
    },
    {
        "name": "gpt_ultraedit_change_local",
        "metadata_glob": "ultraedit/change_local/metadata/*.json",
        "target": 3500,
    },
    {
        "name": "gpt_ultraedit_others",
        "metadata_glob": "ultraedit/others/metadata/*.json",
        "target": 3000,
    },
    {
        "name": "gpt_ultraedit_replace",
        "metadata_glob": "ultraedit/replace/metadata/*.json",
        "target": 3500,
    },
    {
        "name": "gpt_ultraedit_transform_global",
        "metadata_glob": "ultraedit/transform_global/metadata/*.json",
        "target": 3000,
    },
    {
        "name": "gpt_ultraedit_transform_local",
        "metadata_glob": "ultraedit/transform_local/metadata/*.json",
        "target": 3000,
    },
    {
        "name": "gpt_ultraedit_turn",
        "metadata_glob": "ultraedit/turn/metadata/*.json",
        "target": 3000,
    },
]
# Total: 40K + 30K + 30K = 100K


def convert_entry(entry, task_dir_rel):
    """Convert one GPT-Image-Edit metadata entry to NanoBanana dict."""
    instruction = entry.get("instruction", "").strip()
    input_rel = entry.get("input", "")
    output_rel = entry.get("output", "")

    if not instruction or not input_rel or not output_rel:
        return None

    # Construct full NanoBanana paths (relative to data/editing/)
    nb_input = os.path.join(NB_PREFIX, task_dir_rel, input_rel)
    nb_output = os.path.join(NB_PREFIX, task_dir_rel, output_rel)

    return {
        "instruction": instruction,
        "input_images": [nb_input],
        "output_image": nb_output,
    }


def process_dataset(config, gpt_dir, output_dir):
    name = config["name"]
    target = config["target"]

    # Find metadata files
    pattern = os.path.join(gpt_dir, config["metadata_glob"])
    meta_files = sorted(glob.glob(pattern))

    print(f"\n{'─'*60}")
    print(f"Dataset: {name}")
    print(f"  Pattern: {config['metadata_glob']}")

    if not meta_files:
        print(f"  SKIP — no metadata files found matching {pattern}")
        return 0

    # Load all entries from all matching metadata files
    all_entries = []
    for mf in meta_files:
        # Determine task_dir relative path (2 levels up from metadata file)
        # e.g., hqedit/edit/metadata/x.json → task_dir = hqedit/edit
        task_dir_abs = os.path.dirname(os.path.dirname(mf))
        task_dir_rel = os.path.relpath(task_dir_abs, gpt_dir)

        with open(mf) as f:
            data = json.load(f)

        for entry in data:
            entry["_task_dir_rel"] = task_dir_rel
        all_entries.extend(data)

        print(f"  Loaded {len(data)} entries from {os.path.basename(mf)}")

    print(f"  Total entries: {len(all_entries)}")

    # Subsample
    if target > 0 and len(all_entries) > target:
        random.seed(SEED)
        all_entries = random.sample(all_entries, target)
        print(f"  Subsampled to {target}")

    # Convert and verify
    converted = []
    skipped = 0
    for entry in all_entries:
        task_dir_rel = entry.pop("_task_dir_rel")
        result = convert_entry(entry, task_dir_rel)
        if result is None:
            skipped += 1
            continue

        # Verify images exist on disk
        input_disk = os.path.join("data/editing", result["input_images"][0])
        output_disk = os.path.join("data/editing", result["output_image"])
        if not os.path.exists(input_disk) or not os.path.exists(output_disk):
            skipped += 1
            continue

        converted.append(result)

    print(f"  Converted: {len(converted)}, Skipped: {skipped}")

    if not converted:
        print(f"  SKIP — no valid entries")
        return 0

    # Write JSONL
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{name}.jsonl")
    with open(out_path, "w") as f:
        for item in converted:
            f.write(json.dumps(item) + "\n")

    print(f"  ✓ Wrote {len(converted)} entries → {out_path}")
    return len(converted)


def main():
    random.seed(SEED)
    total = 0

    print("=" * 60)
    print("GPT-Image-Edit-1.5M → NanoBanana Converter")
    print(f"  Source:  {GPT_DIR}")
    print(f"  Output:  {OUTPUT_DIR}")
    print("=" * 60)

    for config in DATASETS:
        total += process_dataset(config, GPT_DIR, OUTPUT_DIR)

    print(f"\n{'='*60}")
    print(f"TOTAL: {total} entries written to {OUTPUT_DIR}")
    print()
    print("Dataset breakdown:")
    print(f"  hqedit_edit:     40K  (real inputs → GPT-Image-1 outputs)")
    print(f"  hqedit_generate: 30K  (GPT inputs → GPT-Image-1 outputs)")
    print(f"  ultraedit:       30K  (9 tasks, all re-edited by GPT-Image-1)")
    print(f"  ─────────────────────")
    print(f"  GPT-Image-Edit:  ~100K total")
    print(f"  + NanoBanana:    150K")
    print(f"  + sharegpt4o:    46K")
    print(f"  = ~296K × 20 epochs ≈ 15h training")


if __name__ == "__main__":
    main()