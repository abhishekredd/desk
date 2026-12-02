"""Vector stores for Challenge 4. Pick one with DESK_VECTOR_STORE in .env:

  chroma (default)  Chroma, persisted in chroma/. Needs native files (gRPC) that some locked-down
                    Windows machines block.
  faiss             FAISS flat inner-product index over vectors persisted as JSON. Needs faiss-cpu.
  flat              Pure Python brute-force cosine search over vectors persisted as JSON. No native
                    dependencies at all. Fine for hundreds of chunks; use Chroma/FAISS beyond that.

All three expose the same small interface, so rag.py does not care which one is in use.
"""
import json
import math
import os
from pathlib import Path

from . import llm


class ChromaStore:
    def __init__(self, chroma_dir: Path, name: str, eid: str, create: bool, rebuild: bool):
        try:
            import chromadb
            from chromadb.config import Settings
        except Exception as e:  # ImportError, but also OSError/DLL blocks surface here
            raise llm.DeskError(f"Chroma could not be loaded: {e}. If your company's application control "
                                "blocks its native files, set DESK_VECTOR_STORE=faiss (or flat) in .env.") from e
        client = chromadb.PersistentClient(path=str(chroma_dir), settings=Settings(anonymized_telemetry=False))
        if rebuild:
            try:
                client.delete_collection(name)
            except Exception:  # noqa: BLE001  (did not exist)
                pass
        if create:
            self.col = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine", "embed_id": eid})
        else:
            try:
                self.col = client.get_collection(name)
            except Exception:  # noqa: BLE001
                raise llm.DeskError(f"No index found for embedding model '{eid}'. Run: python -m desk ingest") from None

    def metadatas(self) -> list[dict]:
        return self.col.get(include=["metadatas"])["metadatas"]

    def delete_doc(self, doc: str) -> None:
        self.col.delete(where={"doc": doc})

    def add(self, ids, vectors, texts, metas) -> None:
        self.col.upsert(ids=ids, embeddings=vectors, documents=texts, metadatas=metas)

    def query(self, vector, k):
        res = self.col.query(query_embeddings=[vector], n_results=min(k, self.col.count()),
                             include=["documents", "metadatas", "distances"])
        return [(d, m, 1.0 - dist) for d, m, dist in
                zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]

    def count(self) -> int:
        return self.col.count()

    def save(self) -> None:
        pass


def _normalize(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class FileStore:
    """JSON-persisted vectors. Search is FAISS (use_faiss=True) or pure Python."""

    def __init__(self, path: Path, name: str, eid: str, create: bool, rebuild: bool, use_faiss: bool):
        self.path, self.use_faiss, self._index = path, use_faiss, None
        if use_faiss:
            self._load_faiss()
        if rebuild and path.exists():
            path.unlink()
        self.records: list[dict] = []
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data["embed_id"] != eid:
                    raise ValueError("built with a different embedding model")
                self.records = data["records"]
            except (ValueError, KeyError, TypeError, OSError) as e:
                raise llm.DeskError(f"The index file {path.name} is damaged or stale ({e}). "
                                    "Run: python -m desk ingest --rebuild") from e
        elif not create:
            raise llm.DeskError(f"No index found for embedding model '{eid}'. Run: python -m desk ingest")
        self.eid = eid

    @staticmethod
    def _load_faiss():
        try:
            import faiss  # noqa: F401
            import numpy  # noqa: F401
        except Exception as e:  # noqa: BLE001
            raise llm.DeskError(f"FAISS could not be loaded: {e}. Install it (pip install faiss-cpu) or use "
                                "DESK_VECTOR_STORE=flat, which needs no extra packages.") from e

    def metadatas(self) -> list[dict]:
        return [r["meta"] for r in self.records]

    def delete_doc(self, doc: str) -> None:
        self.records = [r for r in self.records if r["meta"]["doc"] != doc]
        self._index = None

    def add(self, ids, vectors, texts, metas) -> None:
        replace = set(ids)
        self.records = [r for r in self.records if r["id"] not in replace]
        for i, v, t, m in zip(ids, vectors, texts, metas):
            self.records.append({"id": i, "text": t, "meta": m, "vec": _normalize(v)})
        self._index = None

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"embed_id": self.eid, "records": self.records}), encoding="utf-8")
        os.replace(tmp, self.path)

    def count(self) -> int:
        return len(self.records)

    def query(self, vector, k):
        if not self.records:
            return []
        q = _normalize(vector)
        k = min(k, len(self.records))
        if self.use_faiss:
            import faiss
            import numpy as np
            if self._index is None:
                mat = np.array([r["vec"] for r in self.records], dtype="float32")
                self._index = faiss.IndexFlatIP(mat.shape[1])
                self._index.add(mat)
            scores, idxs = self._index.search(np.array([q], dtype="float32"), k)
            ranked = [(int(i), float(s)) for i, s in zip(idxs[0], scores[0]) if i >= 0]
        else:
            ranked = sorted(((i, sum(a * b for a, b in zip(q, r["vec"]))) for i, r in enumerate(self.records)),
                            key=lambda t: -t[1])[:k]
        return [(self.records[i]["text"], self.records[i]["meta"], s) for i, s in ranked]


def open_store(chroma_dir: Path, name: str, eid: str, create: bool, rebuild: bool = False):
    kind = os.environ.get("DESK_VECTOR_STORE", "chroma").lower()
    if kind == "chroma":
        return ChromaStore(chroma_dir, name, eid, create, rebuild)
    if kind in ("faiss", "flat"):
        return FileStore(chroma_dir / "filestore" / f"{kind}-{name}.json", name, eid, create, rebuild,
                         use_faiss=(kind == "faiss"))
    raise llm.DeskError(f"Unknown DESK_VECTOR_STORE '{kind}'. Use chroma, faiss or flat.")
