"""OCRBench prompted the way VLMEvalKit prompts it, for MiniCPM-V-4.6.

The stock `ocrbench` task scored 812 for MiniCPM-V-4.6; VLMEvalKit scored 848 on identical
weights. The difference is protocol, not model. VLMEvalKit (MiniCPM_V_4.build_prompt with
use_cot("OCRBench") == True):

  * prompt  = ocrbench_cot_prompt + question, and NO system prompt on the CoT branch
  * images  = upsized toward 1344x1344, max_slice_nums=9 (model-side flags on the wrapper)
  * decode  = num_beams=3, max_new_tokens=8192 (model-side flags)
  * extract = OCRBench is explicitly EXCLUDED from their "Answer:" regex, so the raw
              response is scored by substring match

Only the prompt is task-side, so that is all this module changes; scoring is imported
unchanged from the stock task so the metric stays identical.
"""

from lmms_eval.tasks.ocrbench.utils import (  # noqa: F401
    ocrbench_aggregate_accuracy,
    ocrbench_doc_to_visual,
    ocrbench_process_results,
)

OCRBENCH_COT_PROMPT = "Carefully observe the image and answer the OCR-related questions below. \n\n"


def ocrbench_vlmeval_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    return OCRBENCH_COT_PROMPT + doc["question"].strip()
