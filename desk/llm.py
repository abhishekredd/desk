"""Raw provider SDK calls with retry/backoff. No frameworks.

Challenge 1: ask()          one request, one answer
Challenge 2: stream_chat()  multi-turn, streamed
"""
import os
import random
import sys
import time
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

# Challenge 1 prompt: deliberately has no "say you don't know" rule.
SYSTEM_PROMPT = (
    "You are Desk, the customer-operations assistant for Meridian Supply Co., a B2B distributor of "
    "industrial supplies (valves, fittings, fasteners, bearings, safety gear, hand tools, electrical "
    "items and chemicals). You help the operations team with questions about orders, products, "
    "policies and customer emails. Be concise and professional."
)

# Challenge 2 prompt: role, tone, and the honesty rule.
CHAT_SYSTEM_PROMPT = (
    "You are Desk, the customer-operations assistant for Meridian Supply Co., a B2B distributor of "
    "industrial supplies (valves, fittings, fasteners, bearings, safety gear, hand tools, electrical "
    "items and chemicals). You help the operations team with questions about orders, products, "
    "policies and customer emails.\n\n"
    "Tone: professional, concise and friendly. Plain language, no jargon.\n"
    "Honesty rules: right now you have NO access to Meridian's order database, catalog or policy "
    "documents. If you do not know something, say so plainly. Never invent order statuses, SKUs, prices, "
    "dates or policy terms. Use the conversation so far to resolve follow-up questions."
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


def provider_name() -> str:
    return os.environ.get("DESK_PROVIDER", "azure").lower()


def default_model() -> str:
    """DESK_MODEL_<PROVIDER> (e.g. DESK_MODEL_BEDROCK) wins over DESK_MODEL, so switching provider
    only needs DESK_PROVIDER to change."""
    m = os.environ.get(f"DESK_MODEL_{provider_name().upper()}") or os.environ.get("DESK_MODEL")
    if not m:
        raise DeskError(f"No chat model set. Set DESK_MODEL_{provider_name().upper()} (or DESK_MODEL) in .env.")
    return m


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise DeskError(f"Missing environment variable {name}. Check your .env file.")
    return value


# ------------------------------------------------------------------ Azure OpenAI
def _azure_client():
    import openai

    return openai.OpenAI(
        base_url=_require("AZURE_OPENAI_BASE_URL"),
        api_key=_require("AZURE_OPENAI_API_KEY"),
        timeout=TIMEOUT_S,
        max_retries=0,  # we do our own retries so they are visible and counted
    )


def _azure_call(model, question, temperature):
    kwargs = {} if temperature is None else {"temperature": temperature}
    r = _azure_client().responses.create(
        model=model, instructions=SYSTEM_PROMPT, input=question,
        max_output_tokens=MAX_OUTPUT_TOKENS, **kwargs)
    return r.output_text, r.usage.input_tokens, r.usage.output_tokens, r.status == "incomplete"


def _azure_stream(model, messages, temperature, system=None):
    """Yield ('delta', text) chunks, then ('usage', (input, output, truncated))."""
    kwargs = {} if temperature is None else {"temperature": temperature}
    stream = _azure_client().responses.create(
        model=model, instructions=system or CHAT_SYSTEM_PROMPT, input=messages,
        max_output_tokens=MAX_OUTPUT_TOKENS, stream=True, **kwargs)
    for ev in stream:
        if ev.type == "response.output_text.delta":
            yield ("delta", ev.delta)
        elif ev.type in ("response.completed", "response.incomplete"):
            u = ev.response.usage
            yield ("usage", (u.input_tokens, u.output_tokens, ev.type == "response.incomplete"))
        elif ev.type == "response.failed":
            err = getattr(ev.response, "error", None)
            raise DeskError(f"The model reported a failure: {getattr(err, 'message', err) or 'unknown error'}")


# --------------------------------------------------------- Anthropic / Bedrock
def _anthropic_client(bedrock):
    import anthropic

    if bedrock:
        return anthropic.AnthropicBedrock(aws_region=_require("AWS_REGION"), timeout=TIMEOUT_S, max_retries=0)
    return anthropic.Anthropic(timeout=TIMEOUT_S, max_retries=0)


def _anthropic_call(model, question, temperature, bedrock=False):
    kwargs = {} if temperature is None else {"temperature": temperature}
    r = _anthropic_client(bedrock).messages.create(
        model=model, system=SYSTEM_PROMPT, max_tokens=min(MAX_OUTPUT_TOKENS, 4096),
        messages=[{"role": "user", "content": question}], **kwargs)
    text = "".join(b.text for b in r.content if b.type == "text")
    return text, r.usage.input_tokens, r.usage.output_tokens, r.stop_reason == "max_tokens"


def _anthropic_stream(model, messages, temperature, system=None, bedrock=False):
    kwargs = {} if temperature is None else {"temperature": temperature}
    with _anthropic_client(bedrock).messages.stream(
            model=model, system=system or CHAT_SYSTEM_PROMPT, max_tokens=min(MAX_OUTPUT_TOKENS, 4096),
            messages=messages, **kwargs) as s:
        for t in s.text_stream:
            yield ("delta", t)
        final = s.get_final_message()
    yield ("usage", (final.usage.input_tokens, final.usage.output_tokens, final.stop_reason == "max_tokens"))


def _provider():
    """Return (sdk_module, one_shot_fn, stream_fn) for DESK_PROVIDER."""
    name = os.environ.get("DESK_PROVIDER", "azure").lower()
    if name == "azure":
        import openai
        return openai, _azure_call, _azure_stream
    if name == "bedrock":
        import anthropic
        return (anthropic,
                lambda m, q, t: _anthropic_call(m, q, t, bedrock=True),
                lambda m, msgs, t, system=None: _anthropic_stream(m, msgs, t, system=system, bedrock=True))
    if name == "anthropic":
        import anthropic
        return anthropic, _anthropic_call, _anthropic_stream
    raise DeskError(f"Unknown DESK_PROVIDER '{name}'. Use azure, bedrock or anthropic.")


# ------------------------------------------------------------------ error handling
def _describe(e: Exception) -> str:
    if isinstance(e, SimulatedRateLimit):
        return "simulated 429 rate limit"
    status = getattr(e, "status_code", None)
    return type(e).__name__ + (f" (HTTP {status})" if status else "")


def _fatal(mod, e: Exception, model: str, env: str = "DESK_MODEL"):
    """Translate a non-retryable SDK error into a DeskError; None if it is not an API error."""
    if isinstance(e, mod.AuthenticationError):
        return DeskError("Authentication failed (401). Check the API key in your .env file.")
    if isinstance(e, mod.NotFoundError):
        return DeskError(f"Model or deployment '{model}' not found (404). Check {env} (it must be the "
                         "deployment name) and the base URL.")
    if isinstance(e, mod.BadRequestError):
        return DeskError(f"The API rejected the request (400): {getattr(e, 'message', e)}")
    if isinstance(e, mod.APIStatusError):
        return DeskError(f"The API returned an error ({e.status_code}): {getattr(e, 'message', e)}")
    return None


def _backoff(attempt: int, e: Exception) -> None:
    wait = 2 ** (attempt - 1) + random.uniform(0, 0.5)  # ~1s, ~2s
    print(f"[retry {attempt}/{MAX_ATTEMPTS - 1}] {_describe(e)}; waiting {wait:.1f}s", file=sys.stderr)
    time.sleep(wait)


def _giving_up(e: Exception) -> DeskError:
    return DeskError(f"Giving up after {MAX_ATTEMPTS} attempts. Last error: {_describe(e)}. "
                     "Try again in a minute, or check your network and quota.")


def with_retries(fn, mod, model: str, env: str = "DESK_MODEL"):
    """Run fn() with the standard retry/backoff (429, timeouts, connection errors, 5xx)."""
    retryable = (mod.RateLimitError, mod.APIConnectionError, mod.InternalServerError)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return fn()
        except retryable as e:
            if attempt == MAX_ATTEMPTS:
                raise _giving_up(e) from e
            _backoff(attempt, e)
        except Exception as e:
            fatal = _fatal(mod, e, model, env)
            if fatal:
                raise fatal from e
            raise


# ------------------------------------------------------------------ public API
def ask(question: str, model: str | None = None, temperature: float | None = None,
        simulate_failures: int = 0) -> Result:
    """Challenge 1: one request, one answer."""
    model = model or default_model()
    mod, call, _ = _provider()
    retryable = (mod.RateLimitError, mod.APIConnectionError, mod.InternalServerError, SimulatedRateLimit)
    start = time.perf_counter()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            if attempt <= simulate_failures:
                raise SimulatedRateLimit("simulated 429 Too Many Requests")
            text, tin, tout, truncated = call(model, question, temperature)
            return Result(text, tin, tout, time.perf_counter() - start, attempt, model, truncated)
        except retryable as e:
            if attempt == MAX_ATTEMPTS:
                raise _giving_up(e) from e
            _backoff(attempt, e)
        except Exception as e:
            fatal = _fatal(mod, e, model)
            if fatal:
                raise fatal from e
            raise


def stream_chat(messages: list[dict], model: str | None = None, temperature: float | None = None,
                simulate_failures: int = 0, system: str | None = None):
    """Challenge 2: send the whole message list, yield streamed chunks.

    Yields ('delta', text) repeatedly, then one ('usage', (input, output, truncated)).
    Retries happen only BEFORE the first token arrives; a drop mid-answer raises DeskError,
    because silently re-sending would print a duplicated, half-different answer.
    """
    model = model or default_model()
    mod, _, stream = _provider()
    retryable = (mod.RateLimitError, mod.APIConnectionError, mod.InternalServerError, SimulatedRateLimit)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = False
        try:
            if attempt <= simulate_failures:
                raise SimulatedRateLimit("simulated 429 Too Many Requests")
            for item in stream(model, messages, temperature, system):
                if item[0] == "delta":
                    started = True
                yield item
            return
        except retryable as e:
            if started:
                raise DeskError(f"The connection dropped while the answer was streaming "
                                f"({_describe(e)}). Please send your message again.") from e
            if attempt == MAX_ATTEMPTS:
                raise _giving_up(e) from e
            _backoff(attempt, e)
        except Exception as e:
            fatal = _fatal(mod, e, model)
            if fatal:
                raise fatal from e
            raise


# ------------------------------------------------------------------ structured output
STRICT = os.environ.get("DESK_STRICT", "1") != "0"   # set DESK_STRICT=0 if the API rejects the schema


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    attempts: int
    truncated: bool


def _azure_json(model, system, messages, name, schema, temperature):
    kwargs = {} if temperature is None else {"temperature": temperature}
    r = _azure_client().responses.create(
        model=model, instructions=system, input=messages, max_output_tokens=MAX_OUTPUT_TOKENS,
        text={"format": {"type": "json_schema", "name": name, "schema": schema, "strict": STRICT}},
        **kwargs)
    return r.output_text, r.usage.input_tokens, r.usage.output_tokens, r.status == "incomplete"


def _anthropic_json(model, system, messages, name, schema, temperature, bedrock=False):
    """Claude path: force a single tool whose input_schema is our schema; the tool input is the JSON."""
    import json

    kwargs = {} if temperature is None else {"temperature": temperature}
    tool = {"name": name, "description": "Record the extracted data.", "input_schema": schema}
    r = _anthropic_client(bedrock).messages.create(
        model=model, system=system, max_tokens=min(MAX_OUTPUT_TOKENS, 4096), messages=messages,
        tools=[tool], tool_choice={"type": "tool", "name": name}, **kwargs)
    block = next((b for b in r.content if b.type == "tool_use"), None)
    text = json.dumps(block.input) if block else ""
    return text, r.usage.input_tokens, r.usage.output_tokens, r.stop_reason == "max_tokens"


def _json_provider():
    name = os.environ.get("DESK_PROVIDER", "azure").lower()
    if name == "azure":
        import openai
        return openai, _azure_json
    if name == "bedrock":
        import anthropic
        return anthropic, lambda *a: _anthropic_json(*a, bedrock=True)
    if name == "anthropic":
        import anthropic
        return anthropic, _anthropic_json
    raise DeskError(f"Unknown DESK_PROVIDER '{name}'. Use azure, bedrock or anthropic.")


def generate_json(system: str, messages: list[dict], schema: dict, schema_name: str,
                  model: str | None = None, temperature: float | None = None,
                  simulate_failures: int = 0) -> Completion:
    """Challenge 3: one structured-output call (with the same retry/backoff as every other call).

    Returns the raw JSON TEXT. The caller validates it; the API's schema mode is not trusted blindly.
    """
    model = model or default_model()
    mod, call = _json_provider()
    retryable = (mod.RateLimitError, mod.APIConnectionError, mod.InternalServerError, SimulatedRateLimit)
    start = time.perf_counter()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            if attempt <= simulate_failures:
                raise SimulatedRateLimit("simulated 429 Too Many Requests")
            text, tin, tout, truncated = call(model, system, messages, schema_name, schema, temperature)
            return Completion(text, tin, tout, time.perf_counter() - start, attempt, truncated)
        except retryable as e:
            if attempt == MAX_ATTEMPTS:
                raise _giving_up(e) from e
            _backoff(attempt, e)
        except Exception as e:
            fatal = _fatal(mod, e, model)
            if fatal:
                raise fatal from e
            raise


def _price(kind: str):
    base = f"DESK_PRICE_{kind}_PER_M"
    return os.environ.get(f"{base}_{provider_name().upper()}") or os.environ.get(base)


def cost_usd(input_tokens: int, output_tokens: int) -> float | None:
    """USD per 1M tokens from DESK_PRICE_IN_PER_M_<PROVIDER> / DESK_PRICE_OUT_PER_M_<PROVIDER>
    (or the unsuffixed DESK_PRICE_IN_PER_M / _OUT_PER_M). None (shown as n/a) if missing or not a number."""
    try:
        pin, pout = float(_price("IN")), float(_price("OUT"))
    except (TypeError, ValueError):
        return None
    return input_tokens * pin / 1e6 + output_tokens * pout / 1e6
