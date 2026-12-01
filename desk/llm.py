"""Challenge 1: one LLM call with retry/backoff. Raw provider SDKs only, no frameworks."""
import os
import random
import sys
import time
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

# Deliberately short and WITHOUT an "if you don't know, say so" rule.
# Challenge 2 adds that rule; for now we want to see what the model invents.
SYSTEM_PROMPT = (
    "You are Desk, the customer-operations assistant for Meridian Supply Co., a B2B distributor of "
    "industrial supplies (valves, fittings, fasteners, bearings, safety gear, hand tools, electrical "
    "items and chemicals). You help the operations team with questions about orders, products, "
    "policies and customer emails. Be concise and professional."
)

MAX_ATTEMPTS = 3
TIMEOUT_S = float(os.environ.get("DESK_TIMEOUT_S", "60"))
MAX_OUTPUT_TOKENS = int(os.environ.get("DESK_MAX_OUTPUT_TOKENS", "8000"))


class DeskError(Exception):
    """A failure with a message that is safe and clear to show the user."""


class SimulatedRateLimit(Exception):
    """Raised on purpose by --simulate-failures to exercise the retry path."""


@dataclass
class Result:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    attempts: int
    model: str
    truncated: bool


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise DeskError(f"Missing environment variable {name}. Check your .env file.")
    return value


def _azure_call(model, question, temperature):
    import openai

    client = openai.OpenAI(
        base_url=_require("AZURE_OPENAI_BASE_URL"),
        api_key=_require("AZURE_OPENAI_API_KEY"),
        timeout=TIMEOUT_S,
        max_retries=0,  # we do our own retries so they are visible and counted
    )
    kwargs = {}
    if temperature is not None:
        kwargs["temperature"] = temperature
    r = client.responses.create(
        model=model, instructions=SYSTEM_PROMPT, input=question,
        max_output_tokens=MAX_OUTPUT_TOKENS, **kwargs)
    return r.output_text, r.usage.input_tokens, r.usage.output_tokens, r.status == "incomplete"


def _anthropic_call(model, question, temperature, bedrock=False):
    import anthropic

    if bedrock:
        client = anthropic.AnthropicBedrock(aws_region=_require("AWS_REGION"), timeout=TIMEOUT_S, max_retries=0)
    else:
        client = anthropic.Anthropic(timeout=TIMEOUT_S, max_retries=0)
    kwargs = {}
    if temperature is not None:
        kwargs["temperature"] = temperature
    r = client.messages.create(
        model=model, system=SYSTEM_PROMPT, max_tokens=min(MAX_OUTPUT_TOKENS, 4096),
        messages=[{"role": "user", "content": question}], **kwargs)
    text = "".join(b.text for b in r.content if b.type == "text")
    return text, r.usage.input_tokens, r.usage.output_tokens, r.stop_reason == "max_tokens"


def _provider():
    name = os.environ.get("DESK_PROVIDER", "azure").lower()
    if name == "azure":
        import openai
        return openai, _azure_call
    if name == "bedrock":
        import anthropic
        return anthropic, lambda m, q, t: _anthropic_call(m, q, t, bedrock=True)
    if name == "anthropic":
        import anthropic
        return anthropic, _anthropic_call
    raise DeskError(f"Unknown DESK_PROVIDER '{name}'. Use azure, bedrock or anthropic.")


def _describe(e: Exception) -> str:
    if isinstance(e, SimulatedRateLimit):
        return "simulated 429 rate limit"
    status = getattr(e, "status_code", None)
    kind = type(e).__name__
    return f"{kind}" + (f" (HTTP {status})" if status else "")


def ask(question: str, model: str | None = None, temperature: float | None = None,
        simulate_failures: int = 0) -> Result:
    model = model or _require("DESK_MODEL")
    mod, call = _provider()
    retryable = (mod.RateLimitError, mod.APIConnectionError, mod.InternalServerError, SimulatedRateLimit)
    start = time.perf_counter()
    last: Exception | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            if attempt <= simulate_failures:
                raise SimulatedRateLimit("simulated 429 Too Many Requests")
            text, tin, tout, truncated = call(model, question, temperature)
            return Result(text, tin, tout, time.perf_counter() - start, attempt, model, truncated)
        except retryable as e:  # 429, timeouts, connection errors, 5xx
            last = e
            if attempt == MAX_ATTEMPTS:
                break
            wait = 2 ** (attempt - 1) + random.uniform(0, 0.5)  # ~1s, ~2s
            print(f"[retry {attempt}/{MAX_ATTEMPTS - 1}] {_describe(e)}; waiting {wait:.1f}s",
                  file=sys.stderr)
            time.sleep(wait)
        except mod.AuthenticationError:
            raise DeskError("Authentication failed (401). Check the API key in your .env file.")
        except mod.NotFoundError:
            raise DeskError(f"Model or deployment '{model}' not found (404). "
                            "Check DESK_MODEL and the base URL.")
        except mod.BadRequestError as e:
            raise DeskError(f"The API rejected the request (400): {getattr(e, 'message', e)}")
        except mod.APIStatusError as e:
            raise DeskError(f"The API returned an error ({e.status_code}): {getattr(e, 'message', e)}")

    raise DeskError(f"Giving up after {MAX_ATTEMPTS} attempts. Last error: {_describe(last)}. "
                    "Try again in a minute, or check your network and quota.")


def cost_usd(input_tokens: int, output_tokens: int) -> float | None:
    """Needs DESK_PRICE_IN_PER_M / DESK_PRICE_OUT_PER_M (USD per 1M tokens) in .env."""
    pin = os.environ.get("DESK_PRICE_IN_PER_M")
    pout = os.environ.get("DESK_PRICE_OUT_PER_M")
    if not (pin and pout):
        return None
    return input_tokens * float(pin) / 1e6 + output_tokens * float(pout) / 1e6
