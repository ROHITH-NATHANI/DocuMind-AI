from collections import defaultdict
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory, gettempdir
from src.core import Chunk

ALLOWED_EXTENSIONS = {'.pdf', '.docx', '.txt', '.md', '.png', '.jpg', '.jpeg'}


def _ensure_nltk_data() -> None:
    """Point NLTK at a writable directory and download punkt_tab/stopwords if missing."""
    import nltk

    nltk_dir = str(Path(gettempdir()) / 'documind_nltk_data')
    os.makedirs(nltk_dir, exist_ok=True)
    os.environ.setdefault('NLTK_DATA', nltk_dir)
    if nltk_dir not in nltk.data.path:
        nltk.data.path.insert(0, nltk_dir)
    for resource, pkg in [('corpora/stopwords', 'stopwords'), ('tokenizers/punkt_tab', 'punkt_tab')]:
        try:
            nltk.data.find(resource)
        except LookupError:
            try:
                nltk.download(pkg, download_dir=nltk_dir, quiet=True)
            except Exception:
                pass


def _regex_sentence_split(text: str) -> list[str]:
    parts = [s for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    return parts or [text]


def _split_segments(segments: list[tuple[int | None, str]], size: int, overlap: int) -> list[tuple[int | None, str]]:
    from llama_index.core.node_parser import SentenceSplitter

    _ensure_nltk_data()
    splitter = SentenceSplitter(chunk_size=size, chunk_overlap=overlap)
    fallback_splitter = None
    out: list[tuple[int | None, str]] = []
    for page, text in segments:
        try:
            parts = splitter.split_text(text)
        except LookupError:
            if fallback_splitter is None:
                fallback_splitter = SentenceSplitter(
                    chunk_size=size,
                    chunk_overlap=overlap,
                    chunking_tokenizer_fn=_regex_sentence_split,
                )
            parts = fallback_splitter.split_text(text)
        for part in parts:
            if part.strip():
                out.append((page, part))
    return out


def parse_file(name: str, data: bytes) -> list[tuple[int | None, str]]:
    """Extract (page, text) segments from plain text, documents, or images."""
    suffix = Path(name).suffix.lower()
    if suffix in {'.txt', '.md'}:
        return [(None, data.decode('utf-8-sig', errors='replace'))]
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(f'Unsupported file format: {suffix or "unknown"}')
    from docling.document_converter import DocumentConverter

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / ('document' + suffix)
        path.write_bytes(data)
        doc = DocumentConverter().convert(path).document
        pages: dict[int | None, list[str]] = defaultdict(list)
        for item, _ in doc.iterate_items():
            prov = getattr(item, 'prov', []) or []
            page = prov[0].page_no if prov else None
            if hasattr(item, 'export_to_markdown') and getattr(item, 'data', None) is not None:
                text = item.export_to_markdown(doc=doc)
            else:
                text = getattr(item, 'text', '')
            if text and text.strip():
                pages[page].append(text)
        return [(p, '\n\n'.join(parts)) for p, parts in pages.items()]


def make_chunks(files: list[tuple[str, bytes]], size: int = 384, overlap: int = 48) -> list[Chunk]:
    """Parse uploaded files and split them into sentence-aware Chunk records."""
    chunks: list[Chunk] = []
    for name, data in files:
        segments = [(p, t) for p, t in parse_file(name, data) if t and t.strip()]
        for page, part in _split_segments(segments, size, overlap):
            chunks.append(Chunk(len(chunks), part, Path(name).name, page))
    if not chunks:
        raise ValueError('No readable text could be extracted from the uploaded documents.')
    return chunks
