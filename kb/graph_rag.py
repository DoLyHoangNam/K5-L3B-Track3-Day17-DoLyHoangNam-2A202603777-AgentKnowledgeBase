"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    g = g or graph()
    q = canon(question)
    out: list[str] = []

    candidates = [
        (canon(d.get("label", "")), n)
        for n, d in g.nodes(data=True)
        if d.get("type") not in ("Page", "Section", "Object")
    ]
    candidates.sort(key=lambda x: (-len(x[0]), x[0]))

    for lbl, n in candidates:
        if not lbl or (" " not in lbl and len(lbl) < 4):
            continue
        if re.search(rf"\b{re.escape(lbl)}\b", q) and n not in out:
            out.append(n)

    added_pages = 0
    for c in get_retriever().search(question, k_pages * 3):
        pid = f"page:{c['slug']}"
        if pid in g and pid not in out:
            out.append(pid)
            added_pages += 1
            if added_pages >= k_pages:
                break

    return out


# --------------------------------------------------------------------------- expand
def expand(g, start, hops: int = 2) -> tuple[set, list[tuple]]:
    start_set = {n for n in start if n in g}
    visited = set(start_set)
    queue = deque((n, 0) for n in dict.fromkeys(start) if n in g)
    edges: list[tuple] = []
    seen_edges: set[tuple] = set()

    while queue:
        n, depth = queue.popleft()
        if depth >= hops:
            continue
        if n not in start_set and g.degree(n) > HUB_DEGREE:
            continue

        for u, v, key, d in list(g.out_edges(n, keys=True, data=True)) + list(g.in_edges(n, keys=True, data=True)):
            if d.get("relation") in SKIP_RELATIONS:
                continue
            if (u, v, key) not in seen_edges:
                seen_edges.add((u, v, key))
                edges.append((u, v, d))
            nxt = v if u == n else u
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, depth + 1))

    return visited, edges

# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes, edges: list[tuple]) -> tuple[str, list[str]]:
    qtok = set(tokenize(question))

    kept_edges = [
        (u, v, d)
        for u, v, d in edges
        if d.get("layer") == "llm" or d.get("relation") in ("RELATED", "LINKS_TO", "MENTIONS")
    ]
    kept_edges.sort(key=lambda e: _edge_score(e[2], qtok, g, e[0], e[1]), reverse=True)
    kept_edges = kept_edges[:MAX_FACTS]

    fact_lines: list[str] = []
    for u, v, d in kept_edges:
        ev = d.get("evidence")
        src = d.get("source", "")
        if ev:
            fact_lines.append(f'{_label(g, u)} -[{d["relation"]}]-> {_label(g, v)}   [{src}] "{ev}"')
        else:
            fact_lines.append(f'{_label(g, u)} -[{d["relation"]}]-> {_label(g, v)}   [{src}]')

    reached = {n[5:] for n in nodes if isinstance(n, str) and n.startswith("page:")}
    mention_counts: Counter = Counter()
    for u, v, d in kept_edges:
        mentioned = set()
        src = d.get("source", "")
        if src in reached:
            mentioned.add(src)
        for node in (u, v):
            if isinstance(node, str) and node.startswith("page:"):
                slug = node[5:]
                if slug in reached:
                    mentioned.add(slug)
        for slug in mentioned:
            mention_counts[slug] += 1

    top_pages = sorted(reached, key=lambda s: (-mention_counts[s], s))[:MAX_PAGES]

    ret = get_retriever()
    scores = ret.bm25.scores(tokenize(question))
    passages: list[str] = []
    used_pages: list[str] = []

    for slug in top_pages:
        best_idx = None
        best_score = -1.0
        for i, c in enumerate(ret.chunks):
            if c.get("slug") == slug and scores[i] > best_score:
                best_score = scores[i]
                best_idx = i
        if best_idx is not None:
            passages.append(f"[{slug}] {ret.chunks[best_idx]['text']}")
            used_pages.append(slug)

    parts: list[str] = []
    if fact_lines:
        parts.append("## Graph Facts\n" + "\n".join(fact_lines))
    if passages:
        parts.append("## Source Passages\n" + "\n\n".join(passages))

    return "\n\n".join(parts), used_pages
# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
