"""Embeddings for Challenge 4.

DESK_EMBED_PROVIDER:
  bedrock          Amazon Titan Text Embeddings V2 on Bedrock, using your AWS credentials (AWS_REGION).
                   Model id: DESK_BEDROCK_EMBED_MODEL (default amazon.titan-embed-text-v2:0). Titan only.
  azure              OpenAI-compatible embeddings endpoint. DESK_EMBED_MODEL must be the DEPLOYMENT name.
                   Uses AZURE_EMBED_BASE_URL / AZURE_EMBED_API_KEY if set, else the chat endpoint and key.
  local            fastembed (ONNX, runs on your machine; downloads the model once). pip install fastembed
  hash             offline hashing bag-of-words. NOT semantic. For tests and last-resort demos only.
"""
import hashlib
import json
import math
import os
import random
import re
import sys
import time

from . import llm

BATCH = 16
HASH_DIM = 256


def provider() -> str:
    return os.environ.get("DESK_EMBED_PROVIDER", "azure").lower()


def model_name() -> str:
    p = provider()
    if p == "azure":
        return llm._require("DESK_EMBED_MODEL")
    if p == "bedrock":
        return os.environ.get("DESK_BEDROCK_EMBED_MODEL") or "amazon.titan-embed-text-v2:0"
    if p == "local":
        return os.environ.get("DESK_LOCAL_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    if p == "hash":
        return f"hash-{HASH_DIM}"
    raise llm.DeskError(f"Unknown DESK_EMBED_PROVIDER '{p}'. Use bedrock, azure, local or hash.")


def embed_id() -> str:
    """Identifies the vector space. An index built with one id must never be queried with another."""
    return f"{provider()}:{model_name()}"


# ---------------------------------------------------------------- azure
def _azure_embed(texts: list[str]):
    import openai

    base = os.environ.get("AZURE_EMBED_BASE_URL") or llm._require("AZURE_OPENAI_BASE_URL")
    key = os.environ.get("AZURE_EMBED_API_KEY") or llm._require("AZURE_OPENAI_API_KEY")
    model = model_name()
    client = openai.OpenAI(base_url=base, api_key=key, timeout=llm.TIMEOUT_S, max_retries=0)

    def call(batch):
        r = client.embeddings.create(model=model, input=batch)
        return [d.embedding for d in sorted(r.data, key=lambda d: d.index)], r.usage.total_tokens

    vectors, tokens = [], 0
    for i in range(0, len(texts), BATCH):
        v, t = llm.with_retries(lambda b=texts[i:i + BATCH]: call(b), openai, model, env="DESK_EMBED_MODEL")
        vectors += v
        tokens += t
    return vectors, tokens


# ---------------------------------------------------------------- bedrock (Titan)
_BEDROCK_RETRY = {"ThrottlingException", "TooManyRequestsException", "ServiceUnavailableException",
                  "InternalServerException", "ModelTimeoutException", "ModelNotReadyException"}


def _bedrock_wait(attempt: int, why: str) -> None:
    wait = 2 ** (attempt - 1) + random.uniform(0, 0.5)
    print(f"[retry {attempt}/{llm.MAX_ATTEMPTS - 1}] {why}; waiting {wait:.1f}s", file=sys.stderr)
    time.sleep(wait)


def _bedrock_embed(texts: list[str]):
    try:
        import boto3
        from botocore.config import Config
        from botocore.exceptions import BotoCoreError, ClientError
    except ImportError:
        raise llm.DeskError("DESK_EMBED_PROVIDER=bedrock needs boto3: pip install boto3") from None
    model = model_name()
    client = boto3.client("bedrock-runtime", region_name=llm._require("AWS_REGION"),
                          config=Config(read_timeout=llm.TIMEOUT_S, retries={"max_attempts": 1}))
    vectors, tokens = [], 0
    for text in texts:
        for attempt in range(1, llm.MAX_ATTEMPTS + 1):
            try:
                resp = client.invoke_model(modelId=model, contentType="application/json",
                                           accept="application/json",
                                           body=json.dumps({"inputText": text, "normalize": True}))
                body = json.loads(resp["body"].read())
                vectors.append(body["embedding"])
                tokens += body.get("inputTextTokenCount", 0)
                break
            except ClientError as e:
                code = e.response.get("Error", {}).get("Code", "")
                msg = e.response.get("Error", {}).get("Message", str(e))
                if code in _BEDROCK_RETRY:
                    if attempt == llm.MAX_ATTEMPTS:
                        raise llm.DeskError(f"Giving up after {attempt} attempts. Last error: {code}.") from e
                    _bedrock_wait(attempt, code)
                    continue
                if code == "AccessDeniedException":
                    raise llm.DeskError(f"Not allowed to invoke '{model}' on Bedrock (403). Ask the platform "
                                        "team to allow bedrock:InvokeModel on it and enable model access.") from e
                raise llm.DeskError(f"Bedrock rejected the embedding request ({code}): {msg}") from e
            except BotoCoreError as e:   # connection problems, timeouts
                if attempt == llm.MAX_ATTEMPTS:
                    raise llm.DeskError(f"Giving up after {attempt} attempts. Last error: {type(e).__name__}.") from e
                _bedrock_wait(attempt, type(e).__name__)
    return vectors, tokens


# ---------------------------------------------------------------- local
_local = None


def _local_model():
    global _local
    if _local is None:
        try:
            from fastembed import TextEmbedding
        except ImportError:
            raise llm.DeskError("DESK_EMBED_PROVIDER=local needs fastembed: pip install fastembed") from None
        try:
            _local = TextEmbedding(model_name=model_name())
        except Exception as e:  # download blocked, disk, etc.
            raise llm.DeskError(f"Could not load the local embedding model '{model_name()}' ({e}). If your "
                                "network blocks the one-time download, use another provider.") from e
    return _local


def _local_embed(texts: list[str], query: bool = False):
    m = _local_model()
    vecs = list(m.query_embed(texts) if query and hasattr(m, "query_embed") else m.embed(texts))
    return [list(map(float, v)) for v in vecs], 0


# ---------------------------------------------------------------- hash (offline)
def _hash_vec(text: str) -> list[float]:
    v = [0.0] * HASH_DIM
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % HASH_DIM] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


# ---------------------------------------------------------------- public
def embed_documents(texts: list[str]):
    """Return (vectors, tokens_used)."""
    p = provider()
    if p == "azure":
        return _azure_embed(texts)
    if p == "bedrock":
        return _bedrock_embed(texts)
    if p == "local":
        return _local_embed(texts)
    if p == "hash":
        return [_hash_vec(t) for t in texts], 0
    raise llm.DeskError(f"Unknown DESK_EMBED_PROVIDER '{p}'. Use bedrock, azure, local or hash.")


def embed_query(text: str):
    """Return (vector, tokens_used)."""
    p = provider()
    if p == "local":
        v, t = _local_embed([text], query=True)
        return v[0], t
    v, t = embed_documents([text])
    return v[0], t
