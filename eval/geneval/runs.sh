MODEL_PATHS=(
    checkpoints/Mobile-O-0.5B-SFT-Edit-Mixed
    # checkpoints/Mobile-O-0.5B-SFT-Editing
    # checkpoints/Mobile-O-0.5B-SFT-Editing-Mask
    # checkpoints/Mobile-O-0.5B-SFT-Editing-Mask-v2
    # checkpoints/Mobile-O-0.5B-SFT-Editing-Mask-sharegpt4o
    # checkpoints/Mobile-O-0.5B-SFT-Editing-Mask-sharegpt4o-uniworld
)

for MODEL_PATH in "${MODEL_PATHS[@]}"; do
    MODEL_NAME=$(basename $MODEL_PATH)
    echo "Evaluating $MODEL_NAME on geneval..."
    conda activate mobileo
    bash eval/geneval/generation.sh $MODEL_PATH
    conda deactivate && conda activate geneval
    bash eval/geneval/evaluate.sh $MODEL_NAME
    conda deactivate
done

conda activate geneval
for MODEL_PATH in "${MODEL_PATHS[@]}"; do
    MODEL_NAME=$(basename $MODEL_PATH)
    echo "---------------- $MODEL_NAME -----------------"
    bash eval/geneval/get_results.sh $MODEL_NAME
    echo "------------------------------------------------"
done
conda deactivate