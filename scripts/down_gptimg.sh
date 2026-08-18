#!/bin/bash
set -e

# ═══════════════════════════════════════════════════════════════
# GPT-Image-Edit-1.5M: Download hqedit + ultraedit
# Skip omniedit (3.76TB, won't fit)
#
# Disk usage estimate:
#   hqedit parts:     ~710GB (deleted after extraction)
#   hqedit extracted:  ~700GB
#   ultraedit parts:    ~78GB (deleted after extraction)
#   ultraedit extracted: ~80GB
#   Peak: ~1.6TB, Final: ~800GB
# ═══════════════════════════════════════════════════════════════

GPT_DIR="data/editing/GPT-Image-Edit"
EDIT_DIR="$GPT_DIR/gpt-edit"
mkdir -p "$EDIT_DIR"

# echo "=============================================="
# echo "Step 1: Download ultraedit (78GB, 4 parts)"
# echo "=============================================="
# hf download UCSC-VLAA/GPT-Image-Edit-1.5M \
#     --include "gpt-edit/ultraedit.tar.gz.part*" \
#     --local-dir "$GPT_DIR" \
#     --repo-type dataset \
#     --max-workers 4

# echo "=============================================="
# echo "Step 2: Extract ultraedit (stream, no temp file)"
# echo "=============================================="
# cd "$EDIT_DIR"
# echo "Extracting ultraedit..."
# cat ultraedit.tar.gz.part* | tar xzf -
# echo "Cleaning up ultraedit parts..."
# rm -f ultraedit.tar.gz.part*
# cd - > /dev/null

echo "=============================================="
echo "Step 3: Download hqedit (710GB, 33 parts)"
echo "=============================================="
hf download UCSC-VLAA/GPT-Image-Edit-1.5M \
    --include "gpt-edit/hqedit.tar.gz.part*" \
    --local-dir "$GPT_DIR" \
    --repo-type dataset \
    --max-workers 4

echo "=============================================="
echo "Step 4: Extract hqedit (stream, no temp file)"
echo "=============================================="
cd "$EDIT_DIR"
echo "Extracting hqedit..."
cat hqedit.tar.gz.part* | tar xzf -
echo "Cleaning up hqedit parts..."
rm -f hqedit.tar.gz.part*
cd - > /dev/null

echo "=============================================="
echo "Step 5: Verify extraction"
echo "=============================================="
echo "--- hqedit ---"
for task in edit generate; do
    dir="$EDIT_DIR/hqedit/$task"
    if [ -d "$dir/input" ]; then
        count=$(ls "$dir/input/" 2>/dev/null | head -50000 | wc -l)
        meta="$dir/metadata/"*.json
        echo "  $task: ${count}+ images, metadata: $(ls $meta 2>/dev/null | head -1)"
    else
        echo "  $task: NOT FOUND"
    fi
done

echo "--- ultraedit ---"
for task in add change_color change_global change_local others replace transform_global transform_local turn; do
    dir="$EDIT_DIR/ultraedit/$task"
    if [ -d "$dir/input" ]; then
        count=$(ls "$dir/input/" 2>/dev/null | head -50000 | wc -l)
        echo "  $task: ${count}+ images"
    else
        echo "  $task: NOT FOUND"
    fi
done

echo "=============================================="
echo "Step 6: Convert to NanoBanana format"
echo "=============================================="
python scripts/convert_gptimg.py

echo ""
echo "════════════════════════════════════════"
echo "  DONE"
echo "════════════════════════════════════════"