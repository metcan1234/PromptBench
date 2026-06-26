import os
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = "claude-sonnet-4-6"
MAX_TOKENS = 1024
DB_PATH = "results.db"
TASKS_PATH = "tasks/examples.json"

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

JUDGE_SYSTEM_PROMPT = """You are an expert judge evaluating LLM output quality. Score the output on a scale of 1 to 10 based on these two criteria:

1. Faithfulness (how accurately the output reflects the expected/ground truth information without hallucination)
2. Conciseness (how succinctly the output presents the information without unnecessary verbosity)

A score of 10 means perfectly faithful and concise. A score of 1 means completely unfaithful and verbose.

Respond with a single integer only, no explanation, no punctuation."""