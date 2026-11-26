"""Pure-Python BM25 retrieval. No model downloads, so it runs identically on a laptop,
a free hosting tier and the reviewer's machine."""
from __future__ import annotations

import math
from collections import Counter

from .docs import Chunk, Document, chunk_documents
from .textutil import tokens

DEFAULT_CONFIG = {"chunk_size": 700, "chunk_overlap": 120, "top_k": 4, "per_doc_min": 0,
                  "neighbors": 0}


class Index:
    def __init__(self, docs: list[Document], config: dict):
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.chunks = chunk_documents(docs, self.config["chunk_size"], self.config["chunk_overlap"])
        self.pos = {c.id: i for i, c in enumerate(self.chunks)}
        # the file name is indexed with each chunk so "leave policy" can find leave_policy.md
        self.tf = [Counter(tokens(c.text) + tokens(c.doc.rsplit(".", 1)[0].replace("_", " ")))
                   for c in self.chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 1
        df = Counter(t for tf in self.tf for t in tf)
        n = len(self.chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = set(tokens(query))
        out = []
        for tf, length in zip(self.tf, self.len):
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * length / self.avg))
            out.append(s)
        return out

    def search(self, query: str, top_k: int | None = None) -> list[Chunk]:
        k = top_k or self.config["top_k"]
        sc = self.scores(query)
        ranked = [i for i in sorted(range(len(sc)), key=lambda i: -sc[i]) if sc[i] > 0]
        picked = ranked[:k]
        if self.config["per_doc_min"]:
            # guarantee the best chunk of other relevant documents, for answers spanning two files
            best: dict[str, int] = {}
            for i in ranked:
                best.setdefault(self.chunks[i].doc, i)
            floor = sc[ranked[0]] * 0.3 if ranked else 0
            picked += [i for i in list(best.values())[:3] if i not in picked and sc[i] >= floor]
        if self.config["neighbors"]:
            for i in picked[:2]:
                for j in (i + 1, i - 1):
                    if 0 <= j < len(self.chunks) and j not in picked and self.chunks[j].doc == self.chunks[i].doc:
                        picked.append(j)
                        break
        return [self.chunks[i] for i in picked]
