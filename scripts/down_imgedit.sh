#!/bin/bash
set -e

BASE_DIR="data/editing/imgedit"
EXTRACT_DIR="$BASE_DIR/extracted"
SING_DIR="$BASE_DIR/Singleturn"

# Define subsets: name -> extract folder
declare -A SUBSETS=(
    # ["results_remove_part0"]="remove"
    # ["results_remove_laion_part1"]="remove"
    # ["results_adjust_canny_laion_part0"]="adjust"
    # ["results_extract_and_visualedit_part1"]="extract"
    ["results_hybrid_part0"]="hybrid"
    ["results_hybrid_part2"]="hybrid"
    # ["results_add_laion_part0"]="add"
    # ["results_replace_part0"]="replace"
)

# Define download patterns (one per logical group)
DOWNLOADS=(
    # "Singleturn/results_remove_part0*"
    # "Singleturn/results_remove_laion_part1*"
    # "Singleturn/results_adjust_canny_laion_part0*"
    # "Singleturn/results_extract_and_visualedit_part1*"
    "Singleturn/results_hybrid_part0*"
    "Singleturn/results_hybrid_part2*"
    # "Singleturn/results_add_laion_part0*"
    # "Singleturn/results_replace_part0*"
)

# Step 1: Download all subsets
echo "=========================================="
echo "Step 1: Downloading subsets"
echo "=========================================="
for pattern in "${DOWNLOADS[@]}"; do
    echo "Downloading: $pattern"
    # if the file already exists, skip downloading
    if ls "$BASE_DIR/$pattern" 1>/dev/null 2>&1;    then
        echo "Already exists: $BASE_DIR/$pattern, skipping download"
        continue
    fi
    huggingface-cli download sysuyy/ImgEdit \
        --include "$pattern" \
        --local-dir "$BASE_DIR" \
        --max-workers 4 \
        --repo-type dataset || echo "WARNING: Failed to download $pattern, continuing..."
done

# Step 2: Create extract directories
echo "=========================================="
echo "Step 2: Creating directories"
echo "=========================================="
for folder in remove adjust extract hybrid add replace; do
    mkdir -p "$EXTRACT_DIR/$folder"
done

# Step 3: Extract each subset
echo "=========================================="
echo "Step 3: Extracting"
echo "=========================================="
for subset in "${!SUBSETS[@]}"; do
    folder="${SUBSETS[$subset]}"
    splits="$SING_DIR/${subset}.tar.split.*"
    
    # Check if splits exist
    if ls $splits 1>/dev/null 2>&1; then
        echo "Extracting $subset -> $EXTRACT_DIR/$folder/"
        cat $splits | tar xf - -C "$EXTRACT_DIR/$folder/" &
    else
        echo "WARNING: No splits found for $subset, skipping"
    fi
done
wait
echo "All extractions complete"

# Step 4: Clean up split files
echo "=========================================="
echo "Step 4: Cleaning up split files"
echo "=========================================="
for subset in "${!SUBSETS[@]}"; do
    splits="$SING_DIR/${subset}.tar.split.*"
    if ls $splits 1>/dev/null 2>&1; then
        echo "Removing $splits"
        rm -f $splits
    fi
done

# Step 5: Show what we got
echo "=========================================="
echo "Step 5: Summary"
echo "=========================================="
for folder in remove adjust extract hybrid add replace; do
    count=$(find "$EXTRACT_DIR/$folder" -type f 2>/dev/null | head -10000 | wc -l)
    echo "$folder: $count files (showing up to 10000)"
done

echo "Done!"