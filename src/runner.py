import time
import logging
from src.llm_client import AnthropicClient
from src.metrics import rouge_l, llm_judge

logger = logging.getLogger(__name__)


def run_evaluation(prompt_template: str, task: dict, client: AnthropicClient) -> dict:
    task_name = task["name"]
    test_cases = task["test_cases"]
    results = []

    for tc in test_cases:
        prompt = prompt_template.replace("{input}", tc["input"])
        llm_result = client.complete(prompt)
        output = llm_result.get("text", "")
        latency_ms = llm_result.get("latency_ms", 0)
        input_tokens = llm_result.get("input_tokens", 0)
        output_tokens = llm_result.get("output_tokens", 0)

        rl = rouge_l(tc["expected"], output)
        js = llm_judge(output, tc["expected"], client)

        results.append(
            {
                "input": tc["input"],
                "expected": tc["expected"],
                "output": output,
                "rouge_l": rl,
                "judge_score": js,
                "latency_ms": latency_ms,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            }
        )

        time.sleep(0.5)

    import statistics

    avg_rouge = statistics.mean(r["rouge_l"] for r in results)
    avg_judge = statistics.mean(r["judge_score"] for r in results)
    avg_latency = statistics.mean(r["latency_ms"] for r in results)
    avg_tokens = statistics.mean(
        r["input_tokens"] + r["output_tokens"] for r in results
    )

    return {
        "task_name": task_name,
        "prompt_template": prompt_template,
        "results": results,
        "avg_rouge": avg_rouge,
        "avg_judge": avg_judge,
        "avg_latency_ms": avg_latency,
        "avg_tokens": avg_tokens,
    }