import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

# Bump when the on-disk layout changes; older files are then ignored on load.
INDEX_FORMAT_VERSION = 1
_MANIFEST = "manifest.json"
_VECTORS = "vectors.npy"
_RECORDS = "records.json"


class IndexLoadError(ValueError):
    """Saved index files exist but are corrupted or don't match this config."""


@dataclass(slots=True)
class ChunkRecord:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict


class FaissStore:
    def __init__(self, vector_dim: int):
        self.vector_dim = vector_dim
        self.index = self._new_index()
        self.records: list[ChunkRecord] = []
        self._vectors = np.zeros((0, vector_dim), dtype=np.float32)

    def add(self, vectors: np.ndarray, records: list[ChunkRecord]) -> None:
        if len(records) == 0:
            return
        v = np.asarray(vectors, dtype=np.float32)
        if v.shape[0] != len(records):
            raise ValueError("vectors and records length mismatch")
        if v.shape[1] != self.vector_dim:
            raise ValueError("vector dimension mismatch")
        self.records.extend(records)
        self._vectors = np.vstack([self._vectors, v]) if self._vectors.shape[0] else v.copy()
        self.index.add(v)

    def remove_by_doc_ids(self, doc_ids: set[str]) -> int:
        """Drop all chunks for these doc_ids and rebuild the dense index."""
        if not doc_ids or not self.records:
            return 0
        n_before = len(self.records)
        keep = [r for r in self.records if r.doc_id not in doc_ids]
        removed = n_before - len(keep)
        if removed == 0:
            return 0
        mask = np.array([r.doc_id not in doc_ids for r in self.records], dtype=bool)
        self.records = keep
        self._vectors = self._vectors[mask]
        self.index = self._new_index()
        if self._vectors.shape[0] > 0:
            self.index.add(self._vectors)
        return removed

    def clear(self) -> None:
        self.records = []
        self._vectors = np.zeros((0, self.vector_dim), dtype=np.float32)
        self.index = self._new_index()

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[ChunkRecord, float]]:
        if self.index.ntotal == 0:
            return []

        q = np.expand_dims(query_vector.astype(np.float32), axis=0)
        scores, indices = self.index.search(q, top_k)
        pairs: list[tuple[ChunkRecord, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.records):
                continue
            pairs.append((self.records[idx], float(score)))
        return pairs

    def similarity(self, query_vector: np.ndarray, indices: list[int]) -> np.ndarray:
        """Inner-product scores for specific records, on the same scale as search()."""
        if not indices:
            return np.zeros(0, dtype=np.float32)
        q = np.asarray(query_vector, dtype=np.float32)
        return self._vectors[indices] @ q

    def save(self, directory: str | Path, *, embedding_model: str) -> None:
        """Write vectors, chunk records and a manifest under ``directory``.

        Each file is written to a temp name and then swapped in, and the
        manifest goes last, so a crash mid-save leaves files that load()
        rejects instead of a silently half-written index.
        """
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        with open(path / f"{_VECTORS}.tmp", "wb") as f:
            np.save(f, self._vectors)
        os.replace(path / f"{_VECTORS}.tmp", path / _VECTORS)

        records = [asdict(r) for r in self.records]
        _write_json(path / _RECORDS, records)
        _write_json(
            path / _MANIFEST,
            {
                "format_version": INDEX_FORMAT_VERSION,
                "embedding_model": embedding_model,
                "vector_dim": self.vector_dim,
                "count": len(self.records),
            },
        )

    def load(self, directory: str | Path, *, embedding_model: str) -> bool:
        """Replace this store's contents with the index saved under ``directory``.

        Returns False when nothing has been saved there yet. Raises
        IndexLoadError (leaving the store untouched) when the files are
        corrupted or were built with a different embedding model or dim.
        """
        path = Path(directory)
        if not (path / _MANIFEST).exists():
            return False
        try:
            manifest = json.loads((path / _MANIFEST).read_text(encoding="utf-8"))
            vectors = np.load(path / _VECTORS, allow_pickle=False)
            raw_records = json.loads((path / _RECORDS).read_text(encoding="utf-8"))
            records = [ChunkRecord(**r) for r in raw_records]
        except (OSError, ValueError, TypeError) as exc:
            raise IndexLoadError(f"unreadable index files: {exc}") from exc
        if not isinstance(manifest, dict):
            raise IndexLoadError("manifest is not a JSON object")

        expected = {
            "format_version": INDEX_FORMAT_VERSION,
            "embedding_model": embedding_model,
            "vector_dim": self.vector_dim,
        }
        for key, want in expected.items():
            if manifest.get(key) != want:
                raise IndexLoadError(f"{key} is {manifest.get(key)!r}, expected {want!r}")
        count = manifest.get("count")
        if vectors.shape != (count, self.vector_dim) or len(records) != count:
            raise IndexLoadError(
                f"manifest says {count} chunks but found vectors {vectors.shape} "
                f"and {len(records)} records"
            )

        self.clear()
        if count:
            self.add(vectors.astype(np.float32, copy=False), records)
        return True

    @property
    def total(self) -> int:
        return self.index.ntotal

    def _new_index(self):
        # Imported lazily so app startup doesn't pay for loading faiss.
        import faiss

        return faiss.IndexFlatIP(self.vector_dim)


def _write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)
