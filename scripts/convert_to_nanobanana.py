#!/usr/bin/env python3
"""
Convert UniWorld-V1 JSONs to NanoBanana JSONL format.

UniWorld format:
{
    "image": ["input.jpg", "output.jpg"],
    "conversations": [
        {"from": "human", "value": "<image>\ninstruction text"},
        {"from": "gpt", "value": "<gen_image>"}
    ]
}

NanoBanana format (JSONL):
{"instruction": "...", "input_images": ["UniWorld/data/.../input.jpg"], "output_image": "UniWorld/data/.../output.jpg"}

Paths are relative to data/editing/ (parent of --image_folder).
JSONLs are saved to data/editing/Nano-150k/json/ so no train.py changes needed.
"""

import json
import os
import random
import sys
from pathlib import Path

UW_DIR = "data/editing/UniWorld"
OUTPUT_DIR = "data/editing/Nano-150k/json"
SEED = 42

# ── Dataset configs ──────────────────────────────────────────────────────────
# target=0 means take all available samples
DATASETS = [
    {
        "name": "omniedit",
        "json_file": "json/omiedit_edit_1202797_989264_368317.json",
        "image_root": "data/OmniEdit-368k",
        "target": 50000,
    },
    {
        "name": "compose_part0",
        "json_file": "json/imgedit/results_compose_part0_edit.json",
        "image_root": "data/imgedit/compose/compose_part0",
        "target": 5000,
    },
    {
        "name": "compose_part2",
        "json_file": "json/imgedit/results_compose_part2_edit.json",
        "image_root": "data/imgedit/compose/compose_part2",
        "target": 5000,
    },
    {
        "name": "compose_part6",
        "json_file": "json/imgedit/results_compose_part6_fix_edit.json",
        "image_root": "data/imgedit/compose/compose_part6",
        "target": 5000,
    },
    {
        "name": "seed_edit",
        "json_file": "json/seededit_part1_openimages_GPT4V_edit_66034_65010_65010.json",
        "image_root": "data/SEED-Data-Edit-Part1-Openimages-65k",
        "target": 25000,
    },
    {
        "name": "shop_product",
        "json_file": "json/ip_img23792.json",
        "image_root": "data/shop_product-23k",
        "target": 10000,
    },
    {
        "name": "deepfashion",
        "json_file": "json/deepfashion_ipimg_27340.json",
        "image_root": "data/deepfashion-41k",
        "target": 5000,
    },
    {
        "name": "viton_hd",
        "json_file": "json/viton_hd_ip_23294.json",
        "image_root": "data/viton_hd-34k",
        "target": 5000,
    },
    {
        "name": "promptfix",
        "json_file": "json/promptfixdata_edit_1013320_834822_18373.json",
        "image_root": "data/PromptfixData-18k",
        "target": 10000,
    },
    {
        "name": "imgedit_remove",
        "json_file": "json/imgedit/laion_remove_part0_edit.json",
        "image_root": "data/imgedit/remove/remove_part0",
        "target": 10000,
    },
    {
        "name": "imgedit_adjust",
        "json_file": "json/imgedit/results_adjust_canny_laion_part0_edit.json",
        "image_root": "data/imgedit/adjust/adjust_part0",
        "target": 10000,
    },
    {
        "name": "imgedit_add",
        "json_file": "json/imgedit/laion_add_part0_edit.json",
        "image_root": "data/imgedit/add/add_part0",
        "target": 10000,
    },
    {
        "name": "imgedit_replace",
        "json_file": "json/imgedit/laion_replace_part0_edit.json",
        "image_root": "data/imgedit/replace/replace_part0",
        "target": 5000,
    },
    {
        "name": "imgedit_action",
        "json_file": "json/imgedit/pandam_action_edit.json",
        "image_root": "data/imgedit/action/action",
        "target": 5000,
    },
    {
        "name": "imgedit_extract",
        "json_file": "json/imgedit/results_extract_ref_part1_refimg_edit.json",
        "image_root": "data/imgedit/refine_replace/refine_replace_part1",
        "target": 10000,
    },
]


def find_image_root(uw_dir, expected_root, sample_filenames):
    """Auto-detect the actual image directory by probing sample filenames.

    Tar extraction can produce different layouts:
      - Images directly in expected_root/
      - Images in a subdirectory (e.g., auto_editing/, images/)
      - Double-nested if tar contained a top-level dir and we also mkdir'd
    This function checks all candidates and returns the first that matches.
    """
    base = os.path.join(uw_dir, expected_root)
    candidates = [base]

    # Check one level of subdirectories
    if os.path.isdir(base):
        for entry in sorted(os.listdir(base)):
            subpath = os.path.join(base, entry)
            if os.path.isdir(subpath):
                candidates.append(subpath)
                # Also check two levels deep
                for entry2 in sorted(os.listdir(subpath))[:5]:
                    subpath2 = os.path.join(subpath, entry2)
                    if os.path.isdir(subpath2):
                        candidates.append(subpath2)

    for candidate in candidates:
        found = 0
        checked = 0
        for fn in sample_filenames[:10]:
            if os.path.exists(os.path.join(candidate, fn)):
                found += 1
            checked += 1
        if found >= max(1, checked // 3):
            return candidate

    print(f"  WARNING: Could not auto-detect image root for {expected_root}")
    print(f"    Checked {len(candidates)} candidates, none matched")
    print(f"    Sample filenames: {sample_filenames[:3]}")
    return base


def convert_entry(entry, image_root_disk, nb_prefix):
    """Convert one UniWorld entry → NanoBanana dict, or None if invalid."""
    images = entry.get("image", [])
    convs = entry.get("conversations", [])

    if len(images) < 2 or len(convs) < 1:
        return None

    # Extract instruction
    human_msg = convs[0].get("value", "")
    instruction = human_msg.replace("<image>\n", "").replace("<image>", "").strip()
    if not instruction:
        return None

    input_fn, output_fn = images[0], images[1]

    # Verify both images exist
    if not os.path.exists(os.path.join(image_root_disk, input_fn)):
        return None
    if not os.path.exists(os.path.join(image_root_disk, output_fn)):
        return None

    return {
        "instruction": instruction,
        "input_images": [os.path.join(nb_prefix, input_fn)],
        "output_image": os.path.join(nb_prefix, output_fn),
    }


def process_dataset(config, uw_dir, output_dir):
    name = config["name"]
    json_path = os.path.join(uw_dir, config["json_file"])
    target = config["target"]

    print(f"\n{'─'*60}")
    print(f"Dataset: {name}")
    print(f"  JSON: {config['json_file']}")

    if not os.path.exists(json_path):
        print(f"  SKIP — JSON not found at {json_path}")
        return 0

    with open(json_path) as f:
        data = json.load(f)
    print(f"  Loaded {len(data)} entries")

    # Collect sample filenames for image root auto-detection
    sample_fns = []
    for entry in data[:30]:
        sample_fns.extend(entry.get("image", []))

    actual_root = find_image_root(uw_dir, config["image_root"], sample_fns)

    # NanoBanana prefix: relative to data/editing/
    nb_prefix = os.path.relpath(actual_root, "data/editing")
    print(f"  Image root (disk): {actual_root}")
    print(f"  NanoBanana prefix: {nb_prefix}")

    # Subsample before expensive file checks
    if target > 0 and len(data) > target:
        random.seed(SEED)
        data = random.sample(data, target)
        print(f"  Subsampled to {len(data)}")

    # Convert
    converted = []
    skipped = 0
    for entry in data:
        result = convert_entry(entry, actual_root, nb_prefix)
        if result:
            converted.append(result)
        else:
            skipped += 1

    print(f"  Converted: {len(converted)}, Skipped (missing/invalid): {skipped}")

    if not converted:
        print(f"  SKIP — no valid entries after conversion")
        return 0

    # Write JSONL
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"uniworld_{name}.jsonl")
    with open(out_path, "w") as f:
        for item in converted:
            f.write(json.dumps(item) + "\n")

    print(f"  ✓ Wrote {len(converted)} entries → {out_path}")
    return len(converted)


def main():
    random.seed(SEED)
    total = 0

    print("=" * 60)
    print("UniWorld-V1 → NanoBanana Converter")
    print(f"  Source:  {UW_DIR}")
    print(f"  Output:  {OUTPUT_DIR}")
    print("=" * 60)

    for config in DATASETS:
        total += process_dataset(config, UW_DIR, OUTPUT_DIR)

    print(f"\n{'='*60}")
    print(f"TOTAL: {total} entries across {len(DATASETS)} datasets")
    print(f"JSONLs saved to: {OUTPUT_DIR}")
    print()
    print("No train.py changes needed.")
    print("The new JSONLs sit alongside NanoBanana's JSONLs in the same json/ dir.")
    print("The dataloader picks up all *.jsonl files automatically.")


if __name__ == "__main__":
    main()