"""Sole owner of the JSONL file handle and (later, step 7) the Chroma
client. Nothing else in the pipeline should hold a reference to either --
enforced two ways: structurally, crawl_worker/extract_worker's signatures
in pipeline.py never receive a Writer instance or its internals, only the
writer() loop does; and at runtime, this class refuses concurrent calls
outright (see _guard below) rather than silently serializing them, so a
violation of "one caller only" surfaces immediately instead of masquerading
as correct behavior.

This replaces the old asyncio.Lock-per-write pattern from output_manager.py
entirely -- that lock existed because multiple workers wrote directly. With
exactly one caller, no internal locking is needed for correctness, only
this guard to catch it if that assumption is ever violated.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Awaitable, Callable

ChromaUpsertFn = Callable[[str, list[dict]], Awaitable[None]]  # (url, chunks) -- each chunk needs its source url


def _write_all_at(fd: int, offset: int, data: bytes) -> None:
    os.lseek(fd, offset, os.SEEK_SET)  # not os.pwrite: Windows has none
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def append_page_atomically(path: str, data: bytes) -> None:
    """Append one page's rows so a kill at any point leaves either no page or,
    after recover_pending(), the whole page. One write() is not enough: on
    Linux a SIGKILL can stop the kernel partway through it (measured, 3 of 250
    kills cut a 22 KB page). So, write-ahead:
      1. the file's current length + the page go to <path>.pending
         (written to .pending.tmp, fsynced, renamed: it exists whole or not at all);
      2. the page is written at that length and fsynced;
      3. .pending is deleted.
    The finished file is byte-identical to a plain append, and .pending only
    exists mid-write. Blocking: callers run it in asyncio.to_thread
    (event-loop invariant, CLAUDE.md)."""
    pending = path + ".pending"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        start = os.fstat(fd).st_size
        tmp = pending + ".tmp"
        with open(tmp, "wb") as f:
            f.write(start.to_bytes(8, "little") + data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, pending)  # ponytail: no directory fsync -- covers kills, not power loss
        try:
            _write_all_at(fd, start, data)
            os.fsync(fd)
        except BaseException:  # e.g. disk full: undo, so the caller's retry can't duplicate the page
            os.ftruncate(fd, start)
            os.unlink(pending)
            raise
        os.unlink(pending)
    finally:
        os.close(fd)


def recover_pending(path: str) -> dict | None:
    """Finish an append that a kill interrupted (see append_page_atomically):
    cut the file back to the recorded length and write the whole page again.
    Safe to run any number of times. Must run before anything reads or appends
    to the file -- resume does it first. Returns what was done, or None."""
    pending = path + ".pending"
    if os.path.exists(pending + ".tmp"):  # killed before the rename: the file was never touched
        os.unlink(pending + ".tmp")
    if not os.path.exists(pending):
        return None
    raw = Path(pending).read_bytes()
    start, data = int.from_bytes(raw[:8], "little"), raw[8:]
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    try:
        os.ftruncate(fd, start)
        _write_all_at(fd, start, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.unlink(pending)
    return {"page_bytes_rewritten": len(data)}


class Writer:
    def __init__(self, jsonl_path: str, chroma_upsert_fn: ChromaUpsertFn | None = None):
        self._jsonl_path = jsonl_path
        self._chroma_upsert_fn = chroma_upsert_fn
        self._written_urls: set[str] = set()
        self._guard = asyncio.Lock()
        recover_pending(jsonl_path)  # legacy runs skip headless resume's repair; idempotent if it already ran
        self._preload_written_urls()

    def _preload_written_urls(self) -> None:
        """Same pattern as output_manager.py's existing instruction-text
        preload, keyed by source_url instead -- this is what makes a
        crash-resumed run's redundant extraction not produce a duplicate
        JSONL row (see LESSONS_LEARNED.md #13 for why this lives here
        rather than a same-transaction SQLite marker)."""
        path = Path(self._jsonl_path)
        if not path.exists():
            return
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                source_url = data.get("source_url")
                if source_url:
                    self._written_urls.add(source_url)

    def already_written(self, url: str) -> bool:
        return url in self._written_urls

    async def write(self, url: str, qa_pairs: list[dict], chunks: list[dict] | None = None) -> None:
        if self._guard.locked():
            raise RuntimeError(
                "Writer.write() called while another call is still in flight -- "
                "Writer must have exactly one caller (the writer worker loop in "
                "pipeline.py). This means something outside that loop obtained a "
                "reference to this Writer instance, which should be structurally "
                "impossible; fix the caller, don't relax this guard."
            )
        async with self._guard:
            if not self.already_written(url) and qa_pairs:
                data = "".join(
                    json.dumps({**pair, "source_url": url}) + "\n" for pair in qa_pairs
                ).encode("utf-8")
                await asyncio.to_thread(append_page_atomically, self._jsonl_path, data)
                self._written_urls.add(url)
            if chunks and self._chroma_upsert_fn is not None:
                await self._chroma_upsert_fn(url, chunks)
