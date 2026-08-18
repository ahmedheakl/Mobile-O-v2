#!/bin/bash

export CUDA_VISIBLE_DEVICES=2,4,5,6,7
export OPENAI_API_KEY=$OPENAI_API_KEY
python -m accelerate.commands.launch \
    --num_processes=5 \
    -m lmms_eval \
    --model llava \
    --model_args pretrained="Amshaker/Mobile-O-1.5B" \
    --tasks realworldqa,mmmu_pro_vision,infovqa_val,mme,mmstar,ai2d,ocrbench,docvqa_val \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix mobileo \
    --output_path ./logs/


# --tasks mmmu_val,pope,gqa,textvqa_val,chartqa,seedbench,mmvet\
# mmmu_val,pope,textvqa_val,chartqa,seedbench,mmvet
# --tasks realworldqa,hallusion_bench_image,mmmu_pro_vision,infovqa_val,mme,mmstar,ai2d,ocrbench,docvqa_val


# >>>> 0.5B
# mmmu_val      0.3356 +/- 0.0000 (0.3456 +/- 0.0000)
# pope          0.8134 +/- 0.0000 (0.8644 +/- 0.0000)
# textvqa_val   0.6803 +/- 0.0063 (0.6782 +/- 0.0063)
# chartqa       0.7160 +/- 0.0090 (0.7512 +/- 0.0086)
# seedbench     0.6929 +/- 0.0000 (0.6936 +/- 0.0000)
# mmvet         37.5 +/- 0.000 (38.1 +/- 0.000)
# gqa           0.6271 +/- 0.0043 (0.6288 +/- 0.0043)

# >>>> 1.5B
# mmmu_val      0.3833 +/- 0.0000 (0.3811 +/- 0.0000)
# pope          0.8833 +/- 0.0000 (0.8889 +/- 0.0000)
# textvqa_val   0.7163 +/- 0.0060 (0.7130 +/- 0.0061)
# chartqa       0.6972 +/- 0.0092 (0.7760 +/- 0.0083)
# seedbench     0.7267 +/- 0.0000 (0.7291 +/- 0.0000)
# mmvet         48.2569 +/- 0.000 (49.4037 +/- 0.000)
# gqa           0.6433 +/- 0.0043 (0.6445 +/- 0.0043)

# fastvlm-0.5b
# |     Tasks     |Version|     Filter     |n-shot|        Metric         |   |  Value  |   |Stderr|
# |---------------|-------|----------------|-----:|-----------------------|---|--------:|---|------|
# |ai2d           |Yaml   |flexible-extract|     0|exact_match            |↑  |   0.6600|±  |0.0085|
# |docvqa_val     |Yaml   |none            |     0|anls                   |↑  |   0.7493|±  |0.0055|
# |infovqa_val    |Yaml   |none            |     0|anls                   |↑  |   0.3670|±  |0.0083|
# |mme            |Yaml   |none            |     0|mme_cognition_score    |↑  | 265.3571|±  |   N/A|
# |mme            |Yaml   |none            |     0|mme_perception_score   |↑  |1324.9176|±  |   N/A|
# |mmmu_pro_vision|      0|none            |     0|mmmu_acc               |↑  |   0.1179|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|average                |↑  |   0.4622|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|coarse perception      |↑  |   0.6810|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|fine-grained perception|↑  |   0.3578|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|instance reasoning     |↑  |   0.5097|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|logical reasoning      |↑  |   0.4175|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|math                   |↑  |   0.4477|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|science & technology   |↑  |   0.3592|±  |   N/A|
# |ocrbench       |Yaml   |none            |     0|ocrbench_accuracy      |↑  |   0.5570|±  |   N/A|
# |realworldqa    |Yaml   |flexible-extract|     0|exact_match            |↑  |   0.4301|±  |0.0179|

# mobile-o-0.5b
# |     Tasks     |Version|     Filter     |n-shot|        Metric         |   |  Value  |   |Stderr|
# |---------------|-------|----------------|-----:|-----------------------|---|--------:|---|------|
# |ai2d           |Yaml   |flexible-extract|     0|exact_match            |↑  |   0.6558|±  |0.0086|
# |docvqa_val     |Yaml   |none            |     0|anls                   |↑  |   0.7417|±  |0.0056|
# |infovqa_val    |Yaml   |none            |     0|anls                   |↑  |   0.3636|±  |0.0083|
# |mme            |Yaml   |none            |     0|mme_cognition_score    |↑  | 273.2143|±  |   N/A|
# |mme            |Yaml   |none            |     0|mme_perception_score   |↑  |1296.1883|±  |   N/A|
# |mmmu_pro_vision|      0|none            |     0|mmmu_acc               |↑  |   0.1272|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|average                |↑  |   0.4599|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|coarse perception      |↑  |   0.6641|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|fine-grained perception|↑  |   0.3484|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|instance reasoning     |↑  |   0.5164|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|logical reasoning      |↑  |   0.4087|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|math                   |↑  |   0.4622|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|science & technology   |↑  |   0.3596|±  |   N/A|
# |ocrbench       |Yaml   |none            |     0|ocrbench_accuracy      |↑  |   0.5480|±  |   N/A|
# |realworldqa    |Yaml   |flexible-extract|     0|exact_match            |↑  |   0.4549|±  |0.0180|

# |     Tasks     |Version|     Filter     |n-shot|        Metric         |   |  Value  |   |Stderr|
# |---------------|-------|----------------|-----:|-----------------------|---|--------:|---|------|
# |ai2d           |Yaml   |flexible-extract|     0|exact_match            |↑  |   0.7626|±  |0.0077|
# |docvqa_val     |Yaml   |none            |     0|anls                   |↑  |   0.8033|±  |0.0050|
# |infovqa_val    |Yaml   |none            |     0|anls                   |↑  |   0.4364|±  |0.0086|
# |mme            |Yaml   |none            |     0|mme_cognition_score    |↑  | 330.0000|±  |   N/A|
# |mme            |Yaml   |none            |     0|mme_perception_score   |↑  |1392.6298|±  |   N/A|
# |mmmu_pro_vision|      0|none            |     0|mmmu_acc               |↑  |   0.1405|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|average                |↑  |   0.4957|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|coarse perception      |↑  |   0.7003|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|fine-grained perception|↑  |   0.3926|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|instance reasoning     |↑  |   0.5883|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|logical reasoning      |↑  |   0.4365|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|math                   |↑  |   0.4976|±  |   N/A|
# |mmstar         |Yaml   |none            |     0|science & technology   |↑  |   0.3592|±  |   N/A|
# |ocrbench       |Yaml   |none            |     0|ocrbench_accuracy      |↑  |   0.5980|±  |   N/A|
# |realworldqa    |Yaml   |flexible-extract|     0|exact_match            |↑  |   0.6170|±  |0.0176|