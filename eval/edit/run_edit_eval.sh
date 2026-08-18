ROOT=/data/fast0/users/ahmed_heakl/Mobile-O
export OPENAI_API_KEY=$OPENAI_API_KEY

REL_PATH=$1
MODEL_PATH=$ROOT/${REL_PATH:-checkpoints/Mobile-O-0.5B-SFT-Edit-Mixed}
MODEL_NAME=$(basename $MODEL_PATH)
PRED_IMAGES=$ROOT/data/ImgEdit/Benchmark/predictions/${MODEL_NAME}
TRIPTYCHS=$ROOT/data/ImgEdit/Benchmark/triptychs/${MODEL_NAME}
BASIC_EDIT=$ROOT/data/ImgEdit/Benchmark/singleturn/singleturn.json

CUDA_VISIBLE_DEVICES=0 python eval/edit/edit_eval.py \
    --model_path $MODEL_PATH \
    --basic_edit $BASIC_EDIT \
    --prediction_path $PRED_IMAGES \
    --batch_size 64 \
    --sys_prompt

python eval/edit/make_triptychs.py \
    --basic_edit $BASIC_EDIT \
    --prediction_path $PRED_IMAGES \
    --origin_img_root $ROOT/data/ImgEdit/Benchmark/singleturn \
    --output_path $TRIPTYCHS

python eval/edit/basic_bench.py \
    --result_img_folder $PRED_IMAGES \
    --edit_json $BASIC_EDIT \
    --origin_img_root $ROOT/data/ImgEdit/Benchmark/singleturn \
    --prompts_json $ROOT/data/ImgEdit/Benchmark/singleturn/judge_prompt.json \
    --num_processes 32
    
python eval/edit/step1_get_avgscore.py \
    --result_json $PRED_IMAGES/result.json \
    --average_score_json $PRED_IMAGES/average_score.json

python eval/edit/step2_typescore.py \
    --average_score_json $PRED_IMAGES/average_score.json \
    --typescore_json $PRED_IMAGES/typescore.json \
    --basic_edit $BASIC_EDIT



##### deepgen
ROOT=/data/fast0/users/ahmed_heakl/Mobile-O
MODEL_NAME=deepgen
PRED_IMAGES=$ROOT/data/ImgEdit/Benchmark/predictions/${MODEL_NAME}
BASIC_EDIT=$ROOT/data/ImgEdit/Benchmark/singleturn/singleturn.json

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
#python eval/edit/infer_deepgen.py \
#    --num_gpus 8 \
#    --data $ROOT/data/ImgEdit/Benchmark/singleturn \
#    --output $PRED_IMAGES

#python eval/edit/basic_bench.py \
#    --result_img_folder $PRED_IMAGES \
#    --edit_json $BASIC_EDIT \
#    --origin_img_root $ROOT/data/ImgEdit/Benchmark/singleturn \
#    --prompts_json $ROOT/data/ImgEdit/Benchmark/singleturn/judge_prompt.json \
#    --num_processes 32
    
#python eval/edit/step1_get_avgscore.py \
#    --result_json $PRED_IMAGES/result.json \
#    --average_score_json $PRED_IMAGES/average_score.json

#python eval/edit/step2_typescore.py \
#    --average_score_json $PRED_IMAGES/average_score.json \
#    --typescore_json $PRED_IMAGES/typescore.json \
#    --basic_edit $BASIC_EDIT


#cat results_remove_laion_part5.tar.split.* > results_remove_laion_part5.tar
