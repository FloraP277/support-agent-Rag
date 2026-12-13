"""Crawl -> clean Markdown -> heading-based chunks -> embeddings -> Postgres + pgvector.

The "crawl" reads the help center's own source repo at a pinned commit instead of hitting
plausible.io: same content, no load on their site, and reproducible.

    python -m support_agent.ingest
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .config import DOCS_BASE_URL, DOCS_COMMIT, DOCS_DIR, DOCS_REPO, MAX_CHUNK_WORDS


@dataclass
class Chunk:
    chunk_id: str
    url: str
    title: str
    section: str          # "Billing FAQ > What happens if I exceed my pageview limit?"
    content: str
    meta: dict = field(default_factory=dict)


def fetch_docs() -> Path:
    if not (DOCS_DIR / ".git").exists():
        DOCS_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", DOCS_REPO, str(DOCS_DIR)], check=True)
    subprocess.run(["git", "-C", str(DOCS_DIR), "fetch", "-q", "--depth", "1", "origin", DOCS_COMMIT], check=False)
    subprocess.run(["git", "-C", str(DOCS_DIR), "checkout", "-q", DOCS_COMMIT], check=True)
    return DOCS_DIR / "docs"


FRONT = re.compile(r"^---\n(.*?)\n---\n", re.S)


def parse_front(text: str) -> tuple[dict, str]:
    m = FRONT.match(text)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, text[m.end():]


def clean(md: str) -> str:
    md = re.sub(r"<head>.*?</head>", "", md, flags=re.S)            # JSON-LD FAQ blocks
    md = re.sub(r"^import .*?;?\s*$", "", md, flags=re.M)            # MDX imports
    md = re.sub(r"<img[^>]*>", "", md)
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md)                     # images
    md = re.sub(r"<(/?)(details|summary|div|span|br|p|iframe)[^>]*>", "", md)
    md = re.sub(r"<[A-Z][A-Za-z]*[^>]*/>", "", md)                   # self-closing JSX
    md = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", md)               # keep link text only
    md = re.sub(r"^:::\w*\s*", "", md, flags=re.M)                   # admonition fences
    md = re.sub(r"^:::$", "", md, flags=re.M)
    md = re.sub(r"\*\*|__", "", md)                                # bold markers
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()


def url_for(path: Path, root: Path, meta: dict) -> str:
    if meta.get("slug") == "/":
        return DOCS_BASE_URL.rstrip("/")
    rel = path.relative_to(root).with_suffix("").as_posix()
    return DOCS_BASE_URL + (meta.get("slug", "").lstrip("/") or rel)


def split_long(text: str, limit: int) -> list[str]:
    """Split on paragraph boundaries so a chunk never stops mid-sentence."""
    paras, out, cur = text.split("\n\n"), [], []
    for p in paras:
        if cur and len(" ".join(cur + [p]).split()) > limit:
            out.append("\n\n".join(cur))
            cur = []
        cur.append(p)
    if cur:
        out.append("\n\n".join(cur))
    return out


def chunk_page(path: Path, root: Path) -> list[Chunk]:
    meta, body = parse_front(path.read_text(encoding="utf-8"))
    body = clean(body)
    title = meta.get("title") or path.stem.replace("-", " ").title()
    url = url_for(path, root, meta)
    slug = url.removeprefix(DOCS_BASE_URL) or "introduction"

    # Walk headings, keeping the full path (H2 > H3) on every chunk.
    stack: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = [(title, [])]
    for line in body.splitlines():
        m = re.match(r"^(#{2,4})\s+(.*)", line)
        if m:
            level, head = len(m.group(1)), m.group(2).strip()
            stack = [s for s in stack if s[0] < level] + [(level, head)]
            sections.append((" > ".join([title] + [h for _, h in stack]), []))
        else:
            sections[-1][1].append(line)

    chunks = []
    for section, lines in sections:
        text = "\n".join(lines).strip()
        if len(text.split()) < 8:
            continue
        for i, part in enumerate(split_long(text, MAX_CHUNK_WORDS)):
            cid = f"{slug}#{len(chunks)}"
            # Section path is prepended so headings take part in both keyword and vector search.
            chunks.append(Chunk(cid, url, title, section, part, {"part": i}))
    if not chunks and body:
        chunks.append(Chunk(f"{slug}#0", url, title, title, body))
    return chunks


def load_chunks(root: Path | None = None) -> list[Chunk]:
    root = root or fetch_docs()
    files = sorted(p for p in root.rglob("*") if p.suffix in (".md", ".mdx"))
    out: list[Chunk] = []
    for f in files:
        out.extend(chunk_page(f, root))
    return out


def main():
    from .embed import get_embedder
    from .store import Store

    chunks = load_chunks()
    texts = [f"{c.section}\n{c.content}" for c in chunks]
    emb = get_embedder(fit_corpus=texts)
    vecs = emb.embed(texts)
    store = Store()
    store.reset(dim=vecs.shape[1])
    store.insert(chunks, vecs)
    words = [len(c.content.split()) for c in chunks]
    pages = len({c.url for c in chunks})
    print(f"indexed {len(chunks)} chunks from {pages} pages @ {DOCS_COMMIT[:7]} "
          f"(words/chunk median {sorted(words)[len(words) // 2]}, max {max(words)}), embedder={emb.name}")


if __name__ == "__main__":
    main()
