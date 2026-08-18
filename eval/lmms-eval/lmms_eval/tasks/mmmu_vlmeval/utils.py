"""MMMU scored the way VLMEvalKit scores it, for MiniCPM-V-4.6.

Why this exists: the stock `mmmu_val` task gave 38.22 for MiniCPM-V-4.6 while VLMEvalKit
gave 53.78 on identical weights. The whole gap is protocol, not model. VLMEvalKit:

  1. builds a CoT multiple-choice prompt ("solve it step by step ... Answer: selected option")
     with options rendered one per line as "A. text";
  2. lets the model emit a full reasoning chain (max_new_tokens=8192, num_beams=3);
  3. extracts the answer letter *in the model adapter* by taking the LAST "Answer: X" match.

Step 3 is the decisive one -- lmms-eval otherwise hands the entire chain to a parser that
expects a bare option letter. Prompt building and extraction live here; the generation and
image settings (num_beams / use_upsize / max_slice_nums) are model-side flags on the
`minicpm_v46` wrapper.

Scoring reuses the stock MMMU implementation so the metric itself is unchanged.
"""

import ast
import re

from lmms_eval.tasks.mmmu.utils import (
    extract_subset_name,
    get_multi_choice_info,
    mmmu_aggregate_results,
    parse_multi_choice_response,
    parse_open_response,
)

MULTI_CHOICE_COT_PROMPT = (
    "Carefully read the following multichoice question, solve it step "
    "by step and finally pick the option associated with the correct "
    'answer in the format of "Answer: selected option\n\n'
)
SHORT_ANS_COT_PROMPT = (
    "Read the following question carefully, solve it step by step, and "
    'then output the final answer in the format of "Answer: single number '
    'or single word or phrase".\n\n'
)


def _options(doc):
    try:
        opts = ast.literal_eval(doc["options"])
    except Exception:
        return []
    return opts if isinstance(opts, (list, tuple)) else []


def mmmu_vlmeval_process_docs(dataset):
    """Optional env-var sharding: MMMU_SHARD=i, MMMU_NSHARDS=n.

    accelerate/NCCL refuse two ranks per GPU ("Duplicate GPU detected"), so instead of
    distributed launch we run n independent single-process jobs, each taking a strided
    slice. Same per-sample computation; results are merged afterwards.
    """
    import os as _os

    n = int(_os.environ.get("MMMU_NSHARDS", 1))
    i = int(_os.environ.get("MMMU_SHARD", 0))
    if n <= 1:
        return dataset
    idx = list(range(i, len(dataset), n))
    return dataset.select(idx)


def mmmu_vlmeval_doc_to_visual(doc):
    from lmms_eval.tasks.mmmu.utils import mmmu_doc_to_visual

    return mmmu_doc_to_visual(doc)


def mmmu_vlmeval_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """Mirror MiniCPM_V_4.build_prompt() on the CoT branch."""
    question = doc["question"]
    opts = _options(doc)
    if doc["question_type"] == "multiple-choice" and opts:
        rendered = "".join(
            f"{chr(ord('A') + i)}. {o}\n" for i, o in enumerate(opts)
        )
        return MULTI_CHOICE_COT_PROMPT + f"{question}\n" + rendered
    return SHORT_ANS_COT_PROMPT + f"{question}\n"


def _extract_answer(res):
    """Port of MiniCPM_V_4_6.extract_answer -- take the LAST 'Answer: X'."""
    if "</think>" in res:
        res = res.rsplit("</think>", 1)[-1].strip()
    m = re.search(r"<answer>(.*?)</answer>", res, re.DOTALL)
    if m:
        return m.group(1).strip()
    matches = re.findall(
        r"(?:Answer(?:\s+is|:)|答案(?:是|为)?[:：]?)\s*([A-Ja-j])(?![A-Za-z])", res, re.DOTALL
    )
    if matches:
        return matches[-1].strip()
    m = re.search(r"Answer:\s*(.*)\s*$", res, re.DOTALL)
    if m:
        return m.group(1).strip()
    return res


def mmmu_vlmeval_process_results(doc, results):
    parsed_preds = []
    for pred in results:
        pred = _extract_answer(pred)
        if doc["question_type"] == "multiple-choice":
            index2ans, all_choices = get_multi_choice_info(ast.literal_eval(doc["options"]))
            parsed_pred = parse_multi_choice_response(pred, all_choices, index2ans)
        else:
            parsed_pred = parse_open_response(pred)
        parsed_preds.append(parsed_pred)

    rec = {
        "id": doc["id"],
        "subdomain": extract_subset_name(doc["id"]),
        "question_type": doc["question_type"],
        "answer": doc["answer"],
        "parsed_pred": parsed_preds,
    }
    return {"mmmu_acc": rec}


def mmmu_vlmeval_aggregate_results(results):
    return mmmu_aggregate_results(results)
