#!/bin/bash
set -e

SHOULD_SKIP_EXTRACTION=true
UW_DIR="data/editing/UniWorld"
mkdir -p "$UW_DIR"

# ── Helper: extract any tar (single, split .part_*, or split .split.*) ──
extract_here() {
    # Usage: extract_here <dir> <tar_basename_without_extension>
    # Examples:
    #   extract_here /path/to/OmniEdit-368k images       # handles images.tar or images.tar.part_*
    #   extract_here /path/to/compose compose_part0       # handles compose_part0.tar or splits
    local dir="$1"
    local base="$2"
    local target="${3:-}"  # optional: extract INTO this subdirectory

    local extract_dir="$dir"
    if [ -n "$target" ]; then
        mkdir -p "$dir/$target"
        extract_dir="$dir/$target"
    fi

    if ls "$dir/${base}.tar.part_"* 2>/dev/null 1>&2; then
        echo "  [split .part_*] cat ${base}.tar.part_* | tar xf - -C $extract_dir"
        cat "$dir/${base}.tar.part_"* | tar xf - -C "$extract_dir"
        rm -f "$dir/${base}.tar.part_"*
    elif ls "$dir/${base}.tar.split."* 2>/dev/null 1>&2; then
        echo "  [split .split.*] cat ${base}.tar.split.* | tar xf - -C $extract_dir"
        cat "$dir/${base}.tar.split."* | tar xf - -C "$extract_dir"
        rm -f "$dir/${base}.tar.split."*
    elif [ -f "$dir/${base}.tar" ]; then
        echo "  [single] tar xf ${base}.tar -C $extract_dir"
        tar xf "$dir/${base}.tar" -C "$extract_dir"
        rm -f "$dir/${base}.tar"
    else
        echo "  WARNING: No tar found for $base in $dir"
        return 1
    fi
    return 0
}

# ══════════════════════════════════════════════════════════════════════════════
echo "Step 1: Download all JSONs (~500MB)"
echo "══════════════════════════════════════════════════════════════════════════════"
if [ "$SHOULD_SKIP_EXTRACTION" = true ]; then
    echo "  [SKIP] JSON download skipped by user."
else
    hf download LanguageBind/UniWorld-V1 \
        --include "json/*.json" "json/imgedit/*.json" \
        --local-dir "$UW_DIR" \
        --repo-type dataset \
        --max-workers 16
fi

# ══════════════════════════════════════════════════════════════════════════════
echo ""
echo "Step 2: Download image tars"
echo "══════════════════════════════════════════════════════════════════════════════"

datasets=(
    "data/OmniEdit-368k/*"
    "data/imgedit/compose/*"
    "data/SEED-Data-Edit-Part1-Openimages-65k/*"
    "data/shop_product-23k/*"
    "data/deepfashion-41k/*"
    "data/viton_hd-34k/*"
    "data/PromptfixData-18k/*"
    "data/imgedit/remove/remove_part0.tar*"
    "data/imgedit/adjust/adjust_part0.tar*"
    "data/imgedit/add/add_part0.tar*"
    "data/imgedit/replace/replace_part0.tar*"
    "data/imgedit/action/action.tar*"
    "data/imgedit/refine_replace/refine_replace_part1.tar*"
)

if [ "$SHOULD_SKIP_EXTRACTION" = true ]; then
    echo "  [SKIP] Image tar download skipped by user."
else
    for pattern in "${datasets[@]}"; do
        name=$(echo "$pattern" | cut -d/ -f2)
        echo ""
        echo "--- Downloading: $name ---"
        hf download LanguageBind/UniWorld-V1 \
            --include "$pattern" \
            --local-dir "$UW_DIR" \
            --repo-type dataset \
            --max-workers 4 \
            || echo "WARNING: Failed $pattern, continuing..."
    done
fi

# ══════════════════════════════════════════════════════════════════════════════
echo ""
echo "Step 3: Extract image tars"
echo "══════════════════════════════════════════════════════════════════════════════"

 
if [ "$SHOULD_SKIP_EXTRACTION" = true ]; then
    echo "  [SKIP] Extraction skipped by user."
else
    echo "--- OmniEdit-368k ---"
    extract_here "$UW_DIR/data/OmniEdit-368k" "images"

    echo "--- imgedit/compose ---"
    for part in compose_part0 compose_part2 compose_part6; do
        echo "  $part:"
        extract_here "$UW_DIR/data/imgedit/compose" "$part" "$part"
    done

    echo "--- SEED-Data-Edit-Part1 ---"
    extract_here "$UW_DIR/data/SEED-Data-Edit-Part1-Openimages-65k" "auto_editing"

    echo "--- shop_product-23k ---"
    extract_here "$UW_DIR/data/shop_product-23k" "images"

    echo "--- deepfashion-41k ---"
    extract_here "$UW_DIR/data/deepfashion-41k" "images"

    echo "--- viton_hd-34k ---"
    extract_here "$UW_DIR/data/viton_hd-34k" "images"

    echo "--- PromptfixData-18k ---"
    extract_here "$UW_DIR/data/PromptfixData-18k" "images"

    echo "--- imgedit subsets ---"
    for part in remove/remove_part0 adjust/adjust_part0 add/add_part0 replace/replace_part0 refine_replace/refine_replace_part1; do
        dir=$(dirname "$part")
        base=$(basename "$part")
        echo "  $part:"
        extract_here "$UW_DIR/data/imgedit/$dir" "$base" "$base"
    done

    echo "--- imgedit action ---"
    extract_here "$UW_DIR/data/imgedit/action" "action" "action"

fi

# ══════════════════════════════════════════════════════════════════════════════
echo ""
echo "Step 4: Quick verification"
echo "══════════════════════════════════════════════════════════════════════════════"

for dir in \
    "$UW_DIR/data/OmniEdit-368k" \
    "$UW_DIR/data/imgedit/compose" \
    "$UW_DIR/data/SEED-Data-Edit-Part1-Openimages-65k" \
    "$UW_DIR/data/shop_product-23k" \
    "$UW_DIR/data/deepfashion-41k" \
    "$UW_DIR/data/viton_hd-34k" \
    "$UW_DIR/data/PromptfixData-18k" \
    "$UW_DIR/data/imgedit/remove" \
    "$UW_DIR/data/imgedit/adjust" \
    "$UW_DIR/data/imgedit/add" \
    "$UW_DIR/data/imgedit/replace" \
    "$UW_DIR/data/imgedit/action" \
    "$UW_DIR/data/imgedit/refine_replace"; do
    if [ -d "$dir" ]; then
        count=$(find "$dir" -type f \( -name "*.jpg" -o -name "*.png" -o -name "*.jpeg" -o -name "*.webp" \) 2>/dev/null | head -100000 | wc -l)
        echo "  $dir: ${count}+ images"
    else
        echo "  $dir: NOT FOUND"
    fi
done

# ══════════════════════════════════════════════════════════════════════════════
echo ""
echo "Step 5: Convert to NanoBanana format"
echo "══════════════════════════════════════════════════════════════════════════════"
python scripts/convert_to_nanobanana.py

echo ""
echo "════════════════════════════════════════"
echo "  ALL DONE"
echo "════════════════════════════════════════"
echo ""
echo "New JSONLs are in: data/editing/Nano-150k/json/"
echo "Images are in:     data/editing/UniWorld/data/"
echo ""
echo "No changes to train.py or --image_folder needed."
echo "The dataloader loads all *.jsonl from the json/ directory."