import inspect
import requests
from openai import RateLimitError
from aiolimiter import AsyncLimiter
from tenacity import AsyncRetrying, stop_never, retry_if_exception_type, wait_random_exponential

llm_limiter = AsyncLimiter(max_rate=50, time_period=1)

LLM_USAGE = {
    "total_input_tokens": 0,
    "total_output_tokens": 0,
    "total_cost": 0.0
}

INPUT_COST_PER_1K = 0.00015
OUTPUT_COST_PER_1K = 0.00060

async def call_llm(llm_service, prompt: str, mode: str = "default"):
    fn = llm_service.ask

    async for attempt in AsyncRetrying(
        retry=retry_if_exception_type((requests.exceptions.RequestException, TimeoutError, RateLimitError)),
        stop=stop_never,
        wait=wait_random_exponential(min=1, max=20),
    ):
        with attempt:
            async with llm_limiter:
                if inspect.iscoroutinefunction(fn):
                    response = await fn(prompt, mode=mode)
                else:
                    response = fn(prompt, mode=mode)

                # Try to extract token usage from response
                try:
                    usage = getattr(response, "usage", None)
                    if usage:
                        input_tokens = getattr(usage, "input_tokens", 0)
                        output_tokens = getattr(usage, "output_tokens", 0)

                    cost = (input_tokens / 1000) * INPUT_COST_PER_1K + (output_tokens / 1000) * OUTPUT_COST_PER_1K

                    LLM_USAGE["total_input_tokens"] += input_tokens
                    LLM_USAGE["total_output_tokens"] += output_tokens
                    LLM_USAGE["total_cost"] += cost

                    print(f"[LLM-MINI] in: {input_tokens} | out: {output_tokens} | cost: ${cost:.6f}")
                    print(f"[LLM-MINI] total cost so far: ${LLM_USAGE['total_cost']:.4f}")

                except Exception as e:
                    print(f"[Warning] Could not extract usage/cost: {e}")

                return response.output_text if hasattr(response, "output_text") else response
