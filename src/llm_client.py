import os
import time
import logging
import anthropic
from src.config import MODEL_NAME, MAX_TOKENS, ANTHROPIC_API_KEY

logger = logging.getLogger(__name__)


class AnthropicClient:
    def __init__(self, model: str = None, max_tokens: int = None):
        api_key = ANTHROPIC_API_KEY or os.environ.get("ANTHROPIC_API_KEY")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model or MODEL_NAME
        self.max_tokens = max_tokens or MAX_TOKENS

    def complete(self, prompt: str, system: str = "") -> dict:
        try:
            start = time.perf_counter()
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            latency_ms = (time.perf_counter() - start) * 1000
            return {
                "text": response.content[0].text,
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "latency_ms": latency_ms,
            }
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            return {}