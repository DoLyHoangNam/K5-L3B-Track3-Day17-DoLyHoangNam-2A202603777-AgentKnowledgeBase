"""Bonus — GraphRAG Global Search via Louvain community summaries (Edge et al., 2024).

    python -m kb.global_rag --build          # detect Louvain communities + summarize them
    python -m kb.global_rag --eval           # evaluate on `aggregation` questions in questions.json
    python -m kb.global_rag "Which centrality measures take link direction into account?"

Implements the Local -> Global step of Microsoft GraphRAG (arXiv:2404.16130):
  1. Partition the knowledge graph into communities with `networkx.community.louvain_communities`
     (ignoring structural edges in SKIP_RELATIONS).
  2. Summarize each community's semantic triples and member pages into a self-contained community
     report with [slug] citations (saved to out/community_summaries.json).
  3. Answer global/aggregation questions with Map-Reduce over the community summaries:
       - Map: ask the fast model to extract relevant facts (with a 0-10 relevance score) from
         batches of community summaries.
       - Reduce: synthesize the highest-scoring partial answers using the shared `generate()`.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict

import networkx as nx

from . import benchmark, config, llm
from .crawl import load_pages
from .flat_rag import generate
from .graph_build import load as load_graph
from .graph_rag import SKIP_RELATIONS, _label

COMMUNITIES_FILE = config.OUT / "community_summaries.json"

COMMUNITY_SYSTEM = """You summarize one topic community from a knowledge graph of the Graph Nexus JavaScript SDK.
Write a concise, information-dense summary (at most 220 words) covering ALL key features, methods,
options, behaviors, constraints, and comparisons present in the community.
Rules:
- Keep exact API names, option names, defaults, version numbers, and behavioral distinctions
  (e.g. which algorithms use link direction, which browsers/devices support WebGL, caveats).
- Cite the source page slug in square brackets after each fact, e.g. [graph-nexus-features-graph-centrality].
- Use ONLY the provided triples and page excerpts."""

MAP_SYSTEM = """You perform the Map step of GraphRAG Global Search over community summaries.
Given a question and several community summaries, extract ONLY the facts that help answer the question.
Reply with one JSON object and nothing else:
{"score": <integer 0 to 10; 0 if irrelevant>, "points": "<concise bullet points preserving all [slug] citations; empty if score is 0>"}"""


def detect_communities(g: nx.MultiDiGraph | None = None, min_nodes: int = 4,
                       seed: int = 42) -> list[set[str]]:
    """Build an undirected weighted projection (excluding SKIP_RELATIONS) and run Louvain."""
    g = g or load_graph()
    ug = nx.Graph()
    for u, v, d in g.edges(data=True):
        if d.get("relation") in SKIP_RELATIONS:
            continue
        w = 3.0 if d.get("layer") == "llm" else float(d.get("weight", 1.0))
        if ug.has_edge(u, v):
            ug[u][v]["weight"] += w
        else:
            ug.add_edge(u, v, weight=w)
    comms = nx.community.louvain_communities(ug, weight="weight", seed=seed)
    return sorted([set(c) for c in comms if len(c) >= min_nodes], key=len, reverse=True)


def _community_input(cid: int, nodes: set[str], g: nx.MultiDiGraph,
                     pages_by_slug: dict[str, dict], max_chars: int = 9000) -> tuple[str, list[str]]:
    """Build the summarization prompt input from internal triples and member page excerpts."""
    triples = []
    for u, v, d in g.edges(data=True):
        if u in nodes and v in nodes and d.get("layer") == "llm":
            ev = d.get("evidence", "")
            src = d.get("source", "")
            triples.append(f"- {_label(g, u)} -[{d['relation']}]-> {_label(g, v)} [{src}] \"{ev}\"")

    member_slugs = sorted(n[5:] for n in nodes if isinstance(n, str) and n.startswith("page:") and n[5:] in pages_by_slug)
    # Allocate character budget evenly across member pages so large communities don't drop later pages
    per_page = max(350, min(1400, 6000 // max(1, len(member_slugs))))
    excerpts = []
    for slug in member_slugs:
        p = pages_by_slug[slug]
        body = re.sub(r"\n{3,}", "\n\n", p["markdown"]).strip()[:per_page]
        excerpts.append(f"[{slug}] {p['title']}\n{body}")

    parts = [f"Community C{cid:02d} ({len(nodes)} nodes, {len(member_slugs)} pages)"]
    if triples:
        parts.append("Key triples:\n" + "\n".join(triples[:40]))
    if excerpts:
        parts.append("Member page excerpts:\n" + "\n\n".join(excerpts))
    text = "\n\n".join(parts)
    return text[:max_chars], member_slugs


def build_summaries(force: bool = False) -> dict:
    """Detect Louvain communities and summarize each one; cache to out/community_summaries.json."""
    if COMMUNITIES_FILE.exists() and not force:
        return json.loads(COMMUNITIES_FILE.read_text(encoding="utf-8"))

    g = load_graph()
    pages_by_slug = {p["slug"]: p for p in load_pages()}
    comms = detect_communities(g)

    llm.reset_usage()
    jobs = []
    for cid, nodes in enumerate(comms):
        prompt, slugs = _community_input(cid, nodes, g, pages_by_slug)
        jobs.append((cid, len(nodes), slugs, prompt))

    def _run(job):
        cid, n_nodes, slugs, prompt = job
        summary = llm.chat(prompt, system=COMMUNITY_SYSTEM, tier="strong", max_tokens=600).strip()
        return {"id": f"C{cid:02d}", "nodes": n_nodes, "pages": slugs, "summary": summary}

    print(f"  summarizing {len(jobs)} Louvain communities with {config.WORKERS} workers ...")
    summaries = llm.pmap(_run, jobs)
    u = llm.reset_usage()

    payload = {
        "communities": summaries,
        "index_stats": {
            "num_communities": len(summaries),
            "calls": u.calls,
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "llm_seconds": round(u.seconds, 1),
            "cost_usd": round(u.cost_usd(), 4),
        },
    }
    COMMUNITIES_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def answer(question: str, batch_size: int = 4, drill_down: bool = False) -> dict:
    """GraphRAG Global Search (Map-Reduce over community summaries).

    When `drill_down=True` (DRIFT-style), also attaches the top BM25 chunks restricted to
    the member pages of the highest-scoring communities so fine-grained lists are not lost
    to summary compression.
    """
    payload = build_summaries(force=False)
    comms = payload["communities"]
    by_id = {c["id"]: c for c in comms}
    batches = [comms[i:i + batch_size] for i in range(0, len(comms), batch_size)]

    def _map(batch):
        ctx = "\n\n".join(f"### {c['id']} (pages: {', '.join(c['pages'][:6])})\n{c['summary']}" for c in batch)
        prompt = f"Question: {question}\n\nCommunity summaries:\n{ctx}"
        raw = llm.parse_json(llm.chat(prompt, system=MAP_SYSTEM, tier="fast", max_tokens=500), default={})
        if not isinstance(raw, dict):
            raw = {}
        try:
            score = int(raw.get("score", 0))
        except (TypeError, ValueError):
            score = 0
        points = str(raw.get("points") or "").strip()
        return {"score": score, "points": points, "ids": [c["id"] for c in batch]}

    mapped = [m for m in llm.pmap(_map, batches) if m["score"] > 0 and m["points"]]
    mapped.sort(key=lambda m: -m["score"])

    if mapped:
        context = "\n\n".join(f"[Communities {', '.join(m['ids'])} | relevance {m['score']}/10]\n{m['points']}"
                              for m in mapped)
    else:
        context = "\n\n".join(f"### {c['id']}\n{c['summary']}" for c in comms)

    if drill_down:
        from .retriever import BM25, get_retriever, tokenize
        # Identify relevant communities: from Map hits if any, else BM25 over community summaries
        if mapped:
            top_cids = [cid for m in mapped[:2] for cid in m["ids"]]
        else:
            cbm = BM25([tokenize(c["summary"] + " " + " ".join(c["pages"])) for c in comms])
            top_cids = [comms[i]["id"] for i, _ in cbm.top(tokenize(question), 2)]
        allowed_pages = {slug for cid in top_cids for slug in by_id[cid]["pages"]}
        ret = get_retriever("heading")
        scores = ret.bm25.scores(tokenize(question))
        ranked = sorted([i for i, c in enumerate(ret.chunks) if c["slug"] in allowed_pages],
                        key=lambda i: -scores[i])[:6]
        passages = [f"[{ret.chunks[i]['slug']}] {ret.chunks[i]['text']}" for i in ranked if scores[i] > 0]
        if passages:
            summary_ctx = "\n\n".join(f"### {cid}\n{by_id[cid]['summary']}" for cid in top_cids[:2])
            context = "## Community summaries\n" + summary_ctx + "\n\n## Community source passages\n" + "\n\n".join(passages)

    known = {p["slug"] for p in load_pages()}
    cited = [s for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)", context) if s in known]
    return {
        "answer": generate(question, context),
        "pages": list(dict.fromkeys(cited)),
        "communities_used": [cid for m in mapped for cid in m["ids"]],
        "context_tokens": llm.approx_tokens(context),
    }


def evaluate_aggregation() -> dict:
    """Build summaries if needed, evaluate pure Global Search and Global+DRIFT on `aggregation`."""
    payload = build_summaries(force=False)
    print("Community summary index stats:", json.dumps(payload["index_stats"]))

    agg_qs = [q for q in benchmark.load_questions() if q["type"] == "aggregation"]
    out = {}
    for name, drill in (("global", False), ("global_drift", True)):
        print(f"\n=== {name} ===")
        rows = []
        for q in agg_qs:
            row = benchmark.run_one(name, lambda qs, d=drill: answer(qs, drill_down=d), q)
            rows.append(row)
            print(f"  {row['id']} score={row['score']} recall={row['recall']} calls={row['calls']} "
                  f"tokens={row['input_tokens']}/{row['output_tokens']} cost=${row['cost_usd']:.4f}")
            print(f"    answer: {row['answer'].replace(chr(10), ' ')[:240]}")
            print(f"    judge : {row['reason']}")
        avg = sum(r["score"] for r in rows) / max(1, len(rows))
        print(f"  -> {name} accuracy on aggregation (n={len(rows)}): {avg * 100:.0f}%")
        out[name] = rows
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="*")
    ap.add_argument("--build", action="store_true", help="rebuild Louvain community summaries")
    ap.add_argument("--eval", action="store_true", help="evaluate on `aggregation` questions")
    args = ap.parse_args()
    if args.build:
        print(json.dumps(build_summaries(force=True)["index_stats"], indent=2))
    elif args.eval:
        evaluate_aggregation()
    else:
        q = " ".join(args.question) or "Which centrality measures documented by Nexus take link direction into account?"
        out = answer(q)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]), "| communities:", out["communities_used"])
