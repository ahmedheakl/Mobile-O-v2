# >>> conda initialize >>>
# !! Contents within this block are managed by 'conda init' !!
__conda_setup="$('/opt/conda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
if [ $? -eq 0 ]; then
    eval "$__conda_setup"
else
    if [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
        . "/opt/conda/etc/profile.d/conda.sh"
    else
        export PATH="/opt/conda/bin:$PATH"
    fi
fi
unset __conda_setup
# <<< conda initialize <<<
checkpoint_default="checkpoints/Mobile-O-0.5B-SFT-512px"
checkpoint=${1:-$checkpoint_default}
ckpt_name="$(basename $checkpoint)-infer512px"

conda activate mobileo
bash eval/geneval/generation.sh $checkpoint
conda deactivate 
conda activate geneval
bash eval/geneval/evaluate.sh $ckpt_name
bash eval/geneval/get_results.sh $ckpt_name
ckpt_suffix=${ckpt_name#Mobile-O-0.5B-}
mv eval/geneval/gen_images eval/geneval/gen_images_${ckpt_suffix}
conda deactivate 

# bash run_eval.sh checkpoints/Mobile-O-0.5B-PretrainSFT-1024px-step2 && bash run_eval.sh checkpoints/Mobile-O-0.5B-SFT-1024px-step2