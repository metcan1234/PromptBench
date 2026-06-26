import logging
from rouge_score import rouge_scorer
from src.config import JUDGE_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

_scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def rouge_l(reference: str, prediction: str) -> float:
    scores = _scorer.score(reference, prediction)
    return scores["rougeL"].fmeasure


def llm_judge(output: str, expected: str, client) -> int:
    judge_prompt = (
        f"Output:\n{output}\n\n"
        f"Expected:\n{expected}\n\n"
        "Rate the quality of the Output compared to the Expected result on a scale of 1 to 10. "
        "Consider faithfulness (accuracy, no hallucination) and conciseness (brevity without losing meaning).\n"
        "Respond with a single integer only, no explanation, no punctuation."
    )
    try:
        result = client.complete(judge_prompt, system=JUDGE_SYSTEM_PROMPT)
        text = result.get("text", "").strip()
        return int(text)
    except (ValueError, TypeError, Exception) as e:
        logger.error(f"LLM judge failed: {e}")
        return 0