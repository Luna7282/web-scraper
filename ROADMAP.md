# Roadmap

Findings from the 2026-08-18 repo audit, ranked by severity. Nothing here has
been implemented — one-line proposed fix + rough size estimate per item.
Sizes: XS (<30 min), S (<2h), M (half day), L (multi-day).

## (a) Broken / blocking

1. **[RESOLVED, step 6] Branch-scoped crawling was almost certainly broken
   past the seed page.** This described the *old* `orchestrator.py` path
   (`main.py:57-58`'s `allowed_branch_prefixes` set to literal leaf URLs,
   `orchestrator.py:41-48`'s naive `startswith` check). Step 3 fixed the
   scope predicate itself (`scope.py`'s `derive_prefix`/`is_in_scope`,
   tested against 5 real sites) but only wired it into `--dry-run` at the
   time — the *live* crawl path (`orchestrator.py`) still had the original
   bug. Step 6's `main.py` rewrite finally applies the corrected predicate
   to the real crawl (`_make_scope_check` in `main.py`, feeding
   `crawl_worker`), so this is now fixed in the path that actually runs,
   not just in the diagnostic tool. `orchestrator.py` itself still has the
   original bug — left as-is, unreferenced, pending step 9 deletion.

2. **Dependency pins are not reproducible from any tracked file.**
   `pyproject.toml` has no `[project]`/dependency section (only `[tool.ruff]`),
   `requirements.txt` has no version pins at all, and `uv.lock` is 3 lines —
   no packages resolved. The `numpy<2` / working `langchain`/`chromadb`/
   `crawl4ai` combination that's actually installed in `.venv` only exists
   because someone `pip install`'d it by hand into that venv. Delete `.venv`
   today and rebuild from what's tracked, and you get NumPy 2.x again — the
   "already solved" NumPy problem returns.
   *Fix*: `uv add` the real dependency set (crawl4ai, langchain,
   langchain-chroma, langchain-openai, langchain-text-splitters,
   python-dotenv, rich, aiofiles, pydantic, requests, plus explicit
   `numpy<2` and `urllib3<2.0.0` pins) into `pyproject.toml`, then `uv lock`.
   Ask before running — installs/upgrades need sign-off per session rules.
   **Size: S.**

3. **[RESOLVED, step 7] Chroma is write-only — no retrieval/query code
   exists anywhere in the repo.** `query.py::query_chunks()`/
   `format_query_results()` embed a question, search child chunks, and
   return parent text + sources + the matched child + distance;
   `main.py --query "<question>"` wires it up. Proven against a real
   index (3 fixtures, real local-Ollama embeddings) with 3 real queries,
   not just code review — see `LESSONS_LEARNED.md` #23.

## (b) Fragile — will bite us soon

4. **Secrets sitting in a plaintext `.env`** — a commented-out but intact
   NVIDIA API key, and an `ollama=...` line holding what looks like a token
   that isn't even read by any code (`config.py` never calls
   `os.getenv("OLLAMA...")`; Ollama's key is hardcoded to the literal string
   `"ollama"`). No git repo exists yet, so nothing has leaked via history —
   but there's also no `.gitignore`, so the first `git init` + commit would
   bake these into history permanently.
   *Fix*: add `.gitignore` (must include `.env`) before any `git init`;
   replace `.env` with a committed `.env.example` and keep real secrets
   local-only; rotate the NVIDIA key since it's already sat in cleartext.
   **Size: S.**

5. **[Partially resolved, step 7] Child chunks overlap ~50%, inflating
   embedding cost and hurting retrieval precision.** The overlap is now
   an explicit, visible `config.py` value (`CHILD_CHUNK_OVERLAP=200` on
   `CHILD_CHUNK_SIZE=400`) instead of an invisible library default — see
   `LESSONS_LEARNED.md` #22. **Still 200/50%, unchanged** — making it
   visible and shrinking it were deliberately kept as separate decisions;
   this item stays open until the value itself is revisited.
   *Fix*: lower `CHILD_CHUNK_OVERLAP` in `config.py` (e.g. 0–50) once
   there's a reason to spend the (now-visible) cost/precision tradeoff.
   **Size: S.**

6. **[RESOLVED, step 7] No upsert / stable IDs into Chroma — re-running
   over the same site re-embeds and re-inserts everything as new
   vectors.** `chunk_store.py::chunk_id()`/`ChunkStore.add_or_merge_chunk()`
   implement exactly the revised fix below — hash the normalized chunk
   text alone, `sources` as a list, merge (not overwrite) on collision.
   Verified against real archived duplicate data
   (`tests/test_chunk_store_archived_data.py`) and against a real live
   index of two freshly-fetched pages known to share content (46 of 146
   chunks collided) — see `LESSONS_LEARNED.md` #19/#23. The provenance
   tradeoff noted below is honored: `sources` is surfaced in every
   `QueryResult` returned by `query.py`, not stored and ignored.
   *Original fix note, revised (step 4)*: originally planned as `sha256(url + child_text)`
   — wrong once cross-page content duplication is accounted for (step 4's
   chunk-dump analysis found real content genuinely repeated verbatim
   across different pages, e.g. identical install instructions on every
   OS's page — category C in `LESSONS_LEARNED.md` #4's amendment).
   Hashing `url + text` gives each page's copy a different ID, so those
   duplicates would survive upsert entirely and still produce N
   near-identical competing vectors in retrieval. Hash the **normalized
   chunk text alone** — `sha256(child_text)` — so the same content from
   any page maps to the same Chroma id. Carry `sources` as a **list** in
   metadata instead of a single `source` string: first write creates the
   record, a subsequent identical chunk from a different page appends its
   URL to the existing list rather than creating a second vector.
   **Tradeoff, stated explicitly**: one canonical chunk means a retrieval
   hit returns one attribution path, not "this exact sentence also
   appears on 4 other pages" — the `sources` list is what preserves that
   provenance instead, so it must actually get surfaced wherever query
   results are used, not just stored and ignored. **Size: S–M.**

7. **No resumability.** `visited` (`orchestrator.py:61`) is a plain in-memory
   `set()`. If the process dies at page 400 of 500, restarting re-crawls and
   re-pays for LLM extraction on all 400 already-done pages (JSONL text-dedup
   prevents duplicate *rows*, but doesn't save the re-fetch/re-inference
   cost), and re-inserts duplicate Chroma vectors per #6.
   *Fix*: persist visited URLs to a small sqlite file or newline-delimited
   log, reload on startup. **Size: M.**

8. **[RESOLVED, step 7] Embedding-model identity isn't recorded
   anywhere.** `chunk_store.py::get_or_create_collection()` writes
   `embedding_model`/`embedding_dim` into the Chroma collection's own
   metadata at creation; `verify_embedding_identity()` is called on both
   the write path and `query.py::query_chunks()`, raising
   `EmbeddingIdentityMismatch` (loud exception, not a warning) on a
   mismatch. Includes dimensionality alongside the model name as asked
   — see `LESSONS_LEARNED.md` #21.

9. **[RESOLVED -- step 5 (robots.txt respected), Allow/Disallow precedence
   fixed step 8 Part D, per-host politeness added Phase 3 Step 5]
   robots.txt is respected with correct Allow-overrides-Disallow
   precedence; per-host concurrency and Crawl-delay are now enforced too.**
   `robots_cache.py` + `crawl_worker`'s pre-fetch check (`pipeline.py`)
   now refuse a disallowed URL outright (`mark_permanently_failed`, no
   retry, logged loudly) — this applies uniformly, including to a branch
   the user explicitly selected; not configurable to override yet, which
   is a deliberate safety default worth revisiting only if a real need
   for an override shows up. `robots_cache.py` no longer delegates to
   `urllib.robotparser` — it resolved Allow/Disallow by file order
   instead of specificity, which broke real crawls against sites using a
   blanket `Disallow: /` plus a more specific `Allow:` for the one
   version they want crawled (`docs.manim.community`'s real robots.txt
   is exactly this shape) — see `LESSONS_LEARNED.md` #27.
   Was missing until Phase 3 Step 5: `crawl_worker` had no per-host
   concurrency semaphore or inter-request delay at all — N crawl workers
   would hit a single host as fast as they could claim work, with
   nothing throttling concurrent requests to the *same* host
   specifically. Confirmed against real data from the 5 fixture sites
   (`tests/fixtures/robots/`) that this hadn't bitten anything yet (none
   specify `Crawl-delay`), which is exactly why it was still open rather
   than a proven-safe gap. *Fix, built*: `crawl/politeness.py::HostPoliteness`
   — a per-host `asyncio.Semaphore` (default cap 2,
   `config.MAX_CONCURRENT_REQUESTS_PER_HOST`) plus a per-host minimum
   spacing between successive request starts
   (`config.DEFAULT_POLITENESS_DELAY_SECONDS`, default 0.5s), overridden
   by a site's own `Crawl-delay` when robots.txt specifies one.
   `robots_cache.py::_parse_rules()` now collects `Crawl-delay` per
   user-agent group the same way Allow/Disallow are collected — it was
   previously silently dropped, not just unused. One shared
   `HostPoliteness` instance is passed to every `crawl_worker` task from
   `main.py` (per-host state has to be shared across workers to mean
   anything). See `LESSONS_LEARNED.md` #38.

9a. **Sitemap discovery doesn't follow a `sitemapindex`.** Confirmed
    against real data: `blog.cloudflare.com/sitemap.xml` is a
    `<sitemapindex>` (points at further sitemaps, not URLs directly) —
    a common pattern on large sites, not a one-off. `robots_cache.py`
    records the sitemap URL but never fetches or parses its content, so
    this doesn't currently affect anything, but if sitemap-based seeding
    is added later it needs to recurse one level (parse `<sitemapindex>`,
    fetch each child `<sitemap>`, only then expect a `<urlset>`) rather
    than assuming every `/sitemap.xml` is directly a flat URL list.
    *Fix*: when sitemap content is actually consumed, check the root tag
    first (`urlset` vs `sitemapindex`) and recurse one level for the
    latter. **Size: S.**

10. **Unbounded / off-target crawl scope when "all" is selected.**
    `allowed_branch_prefixes = ["all"]` fully disables the scope check in
    `orchestrator.py:41`, and `discovery.py` already buckets external-domain
    links as selectable categories. If the user picks "all", the crawl can
    walk onto arbitrary external domains discovered via links on the seed
    page — bounded only by the `visited` set, which in practice bounds
    nothing. This is a cost risk (LLM calls on off-target pages) and a
    soft SSRF-adjacent risk (the crawler will fetch whatever URL a link on
    the seed page points to, including internal/local addresses if the
    target site is compromised or user-controlled).
    *Fix*: default to same-domain-only even when "all" is chosen; require
    an explicit per-category opt-in to include external domains (the UI
    already supports selecting external categories individually — just stop
    "all" from silently including them). **Size: S.**

10a. **`frontier.py`'s claim query is host-blind.** `_locked_claim` picks
    the oldest `queued` row regardless of host. Fine for a single-host
    crawl (the only case exercised so far), but once cross-host crawling
    with per-host politeness semaphores lands, a worker can claim a URL for
    a host that's currently saturated (semaphore full) and block holding
    that `in_progress` row while other hosts' `queued` rows sit unclaimed —
    other workers can't help since claim() doesn't know to skip a
    host-blocked row and try a different host's. Not fixed now; the
    single-host case this project currently targets doesn't hit it.
    *Fix*: claim query needs a host-aware `WHERE` clause (skip hosts
    currently at their concurrency limit) once multi-host crawling is
    actually exercised. **Size: M.**

11. **[Partially resolved, step 5] LLM JSON output isn't schema-enforced.**
    Described the *old* `_generate_qa` (`output_manager.py:69-97`): prompt
    instructions + manual fence-stripping + `json.loads`, any deviation
    throws inside a bare `except Exception`, silently zero pairs, no
    retry. The *new* pipeline's `extraction.py::parse_qa_json` improves on
    this — tries direct parse, fence-stripped, and prose-substring-salvage
    before raising `MalformedExtractionError`, which `extract_worker`
    retries (up to `MAX_RETRIES`) rather than silently swallowing. Still
    not provider-native JSON mode (`response_format={"type":
    "json_object"}`), which would prevent malformed output rather than
    salvage/retry around it — worth adding on top, not a substitute for
    what's there now. `output_manager.py` itself is unchanged (dead code
    path, not deleted). *Fix, remaining*: add
    `response_format={"type": "json_object"}` where the provider supports
    it, on top of the existing salvage/retry. **Size: S.**

12. **Shutdown swallows a spurious `task_done()` call.**
    `orchestrator.py:52-57` — on cancellation while a worker is blocked
    inside `await queue.get()` (the normal state after `queue.join()`
    returns and all items are drained), `CancelledError` fires before an
    item is dequeued, but the `finally: queue.task_done()` still runs
    unconditionally, raising `ValueError: task_done() called too many
    times`. Currently masked by `asyncio.gather(..., return_exceptions=True)`
    in `start_workers`, so it's silent today — but it could also mask a
    *different* real exception thrown during shutdown by looking identical
    in logs.
    *Fix*: only call `task_done()` in the branch that actually got an item
    (move it out of `finally`, call it explicitly after processing).
    **Size: XS.**

## (c) Missing capability

13. **No token/cost accounting** for paid providers (OpenAI, NVIDIA NIM) — no
    usage capture, no running total, no visibility into spend until the bill
    arrives.
    *Fix*: read `response.usage_metadata` (exposed by langchain's chat
    models) per call, accumulate, print a total at the end of the run.
    **Size: S.**

14. **[Partially resolved, step 7] No config surface** — chunk sizes are
    now explicit in `config.py` (`PARENT_CHUNK_SIZE`/`_OVERLAP`,
    `CHILD_CHUNK_SIZE`/`_OVERLAP`, see `LESSONS_LEARNED.md` #22). Still
    open: no env-var override mechanism for any config value yet
    (these are plain module constants), and the embedding model
    name/dimension (`EMBEDDING_MODEL_NAME`/`EMBEDDING_DIM`) live as
    constants in `main.py`, not `config.py`.
    *Fix*: move `EMBEDDING_MODEL_NAME`/`EMBEDDING_DIM` into `config.py`
    alongside the chunk constants; add env-var overrides for all of them.
    **Size: S.**

15. **No structured logging** — everything is `print()`. A long crawl's
    history disappears once the terminal scrolls past it; no log levels, no
    file output.
    *Fix*: swap `print` calls for stdlib `logging` with a file handler.
    **Size: S.**

15a. **Pagination is in-scope by prefix but usually worthless to crawl.**
    `is_in_scope` (`scope.py`) only checks host + path prefix — query strings
    are normalized (sorted) but never examined for scope decisions. A URL
    like `.../blog/?page=2` is accepted whenever its base path is in-scope,
    same as any other query-param variant. Confirmed as a real, unaddressed
    case during step 3's multi-site testing, though none of the 5 test
    sites' root pages happened to expose live pagination links to verify
    against end-to-end. Deliberately out of scope for the scope predicate
    itself — this is a relevance/extraction-quality concern (a paginated
    listing page's *content* is rarely worth extracting, not that it's
    off-topic), closer to step 6's relevance gating than step 3's host/prefix
    scoping.
    *Fix*: a configurable exclude-pattern list (e.g. glob/regex against path
    or query, like `page=`, `/page/\d+/`) checked in `is_in_scope` or as a
    separate filter — generic config, not site-specific code, per the "no
    site-specific logic in scope.py" rule. **Size: S.**

16. **No tests anywhere in the repo.** The "fully functional, tested" claim
    isn't independently verifiable — there's nothing to run. The branch-scope
    bug (#1) is exactly the kind of thing a unit test on `discover_branches`
    + the orchestrator's scope filter (both pure logic, no network needed)
    would have caught.
    *Fix*: start with unit tests for `discover_branches`'s categorization,
    the orchestrator's `is_allowed` scope filter, and the JSONL dedup —
    none require network or LLM calls. **Size: M.**

## (d) Polish

17. **`duplicate.py` is stale and unwired.** Its own header comment
    (`# deduplicate.py`) doesn't match the filename, it's never imported or
    called by the pipeline, and it hardcodes exactly two filenames
    (`unified.jsonl`, `awesome.jsonl`) — `data/en.jsonl` exists on disk today
    and isn't covered.
    *Fix*: glob `data/*.jsonl` instead of hardcoding names; fix the stale
    comment. **Size: XS.**

18. **Dead import** — `from crawl4ai import cache_context` in
    `llm_factory.py:1`, unused anywhere in the file.
    *Fix*: delete the line. **Size: XS.**

19. **JSONL schema is a custom 2-key format** (`instruction`/`response`), not
    a named standard (not Alpaca's 3-key `instruction/input/output`, not
    ShareGPT, not OpenAI chat-fine-tuning format). Not wrong, but worth
    confirming it matches whatever fine-tuning pipeline will consume it.
    *Fix*: either document this as the intentional target schema, or add a
    converter step. **Size: XS–S.**

20. **[RESOLVED, step 8 Part A] Q&A extraction on a real page with zero
    markdown headings is untested.** Ran the real extraction path against
    `blog.cloudflare.com`'s root listing page (confirmed 0 markdown
    headings after stripping) -- 45 pairs, 7 factual claims spot-checked
    directly against source text, all accurate. See
    `LESSONS_LEARNED.md` #26.

21. **[RESOLVED, step 8 Part A] 4000-char truncation can land the
    extraction window on low-value content when a page front-loads
    boilerplate before its real content.** `extraction_units.py` +
    `config.EXTRACTION_STRATEGY` (default `PER_CHUNK`) replace the single
    truncated call with one call per parent chunk -- confirmed on the
    same FastAPI page: 84% of the resulting pairs (68/81) cover content
    the old 4000-char window could never reach. See
    `LESSONS_LEARNED.md` #26. **This fixed reachability only** -- see
    #22 and #23 below for what it didn't fix.

22. **`per_chunk` extraction doesn't reduce low-value pairs, only
    increases coverage.** Confirmed on the same FastAPI re-run
    (`LESSONS_LEARNED.md` #26): the sponsor/testimonial "low-value"
    pairs #25 flagged didn't disappear under `per_chunk`, they
    multiplied (13 pairs across 5 chunks). Every chunk gets extracted
    regardless of relevance -- a page that front-loads several low-value
    chunks before its real content produces more low-value pairs, not
    fewer.
    *Fix*: `TOP_K_CHUNKS_BY_RELEVANCE` is already implemented in
    `extraction_units.py` for exactly this case, but needs a real intent
    to rank chunks against (falls back to `per_chunk` without one) --
    hasn't been measured on a real page with a real intent yet. Try it
    against a page with a real intent set and compare the low-value-pair
    rate against this step's `per_chunk` baseline. **Size: S (mechanism
    exists; needs a measurement, not new code).**

23. **[RESOLVED, mechanism built -- Phase 3 Step 4] Dedup for
    near-duplicate pairs from chunk-overlap boundaries or same-chunk
    paraphrase padding.** Measured, not assumed (`LESSONS_LEARNED.md`
    #26): ~27% of FastAPI's `per_chunk` pairs and ~47% of Cloudflare's
    are near-duplicates by answer-text similarity, from two distinct
    causes -- adjacent chunks re-covering the ~10% overlap region, and
    the fixed-count prompt instruction padding with rephrasings when a
    chunk only supports one real fact. `export_formats.py::dedup_by_question`'s
    exact-normalized-text dedup catches neither, since every pair is a
    fresh generation with different wording. Re-measured on real Part D
    data in step 8 Phase 2B/2C (`LESSONS_LEARNED.md` #33): 380 same-chunk
    near-duplicate pairs (52.7% of chunks affected) vs. only 24 pairs
    (2.1%) directly attributable to overlap -- same-chunk padding is the
    far bigger of the two causes on real data, confirming semantic dedup
    (catches both) over a chunking-overlap change (catches only the
    smaller one).
    *Fix, built, tested against synthetic data, and now measured against
    a real export -- staying off*: `export_formats.py::semantic_dedup()`
    (Phase 3 Step 4, `LESSONS_LEARNED.md` #37) reuses the already-
    calibrated `find_near_duplicates()` text-similarity detector rather
    than a new embedding-based measure, runs at export time, keeps the
    longer answer on a collision, and defaults to off with a
    `--semantic-dedup-report` dry-run mode. That report mode is what
    caught the reason to leave it off: run against the real Step 6
    corpus at the requested 0.80/0.85/0.90/0.95 thresholds, zero
    candidates at all four (near-verbatim duplicates don't really exist
    post-Steps-1-3); the only range with any candidates (0.4-0.7) has no
    ratio cutoff that separates true from false positives -- **the
    single highest-ratio candidate in the entire set (0.687) is a false
    positive** (two different Scene classes sharing a templated
    sentence, ranked above a confirmed true positive at 0.633) --
    `LESSONS_LEARNED.md` #40. `SequenceMatcher.ratio()` over whole answer
    text measures shared boilerplate phrasing as readily as shared
    meaning, and since the false positive out-scores the true positive,
    raising the threshold discards real duplicates before it discards
    fake ones -- there is no cutoff to tune to. **Not enabled. If
    revisited, the fix is a different similarity signal (shared
    distinctive content words specifically, not character-sequence
    overlap; or an LLM judge) — not a different cutoff on the current
    measure.** The report mode itself stays and is what should be run
    again first against any future corpus, since it's what established
    this. **Size: done, and correctly not applied.**
    **Second independent occurrence of the same false positive**, this
    time outside `semantic_dedup()` entirely: the same
    `SequenceMatcher`-on-answer-text measure, applied as an ad-hoc same-
    chunk redundancy check while testing ROADMAP #32's prompt fix,
    flagged 92-100% of two prompt variants' table-coverage output as
    "redundant" -- a manual read confirmed every flag was template
    similarity ("The `depth` attribute represents the depth of the
    mobject" vs. "The `height` attribute represents the height of the
    mobject" -- different facts, near-identical sentence shape), not
    real duplication. See `LESSONS_LEARNED.md` #46.
    **Third independent occurrence**: the same measure, applied to check
    for genuine near-duplicate content leaking across train/test splits
    during the export-format audit, flagged candidates up to ratio 0.76
    on FastAPI -- reading the top 15 by ratio found every single one was
    the same templated-sentence pattern ("Where can I find the source
    code for X? Located in file Y.py" repeated with a different function
    and file each time; "type is `dict[str, Any] | None`, default
    `None`" repeated across different, unrelated parameters), not one
    genuine duplicated fact. See `LESSONS_LEARNED.md` #49. Three
    independent false positives from the same root cause, in three
    different call sites, is a stronger signal than either of the first
    two alone that this measure specifically fails on short,
    structurally-parallel-but-distinct content -- worth remembering
    before reaching for it again anywhere in this codebase.

24. **Whether a listing/index page should pass `extract_threshold` at
    all is unanswered.** `blog.cloudflare.com`'s root (item 20 above) is
    grounded and accurate but mostly produces "who wrote/when was X
    published" trivia about *other* articles, since that's genuinely
    most of what a listing page's markup contains -- not an extraction
    defect, but a relevance-gating question: is this page worth
    extracting from at all, or should relevance scoring (step 6) learn
    to recognize and skip listing/index pages specifically.
    *Fix, not yet chosen*: no clear mechanism proposed yet -- would need
    either a structural signal (many short same-shaped teaser blocks) or
    a content-based one (relevance score against intent, which already
    exists but wasn't the mechanism that flagged this case). **Size:
    unclear until a detection approach is picked.**

25. **LLaMA-Factory/Axolotl packaging only has verified field mappings
    for 2-3 schemas each.** `export.py`'s `package_llama_factory` (alpaca,
    conversational, openai_finetune) and `package_axolotl` (alpaca,
    conversational, openai_finetune) refuse other schemas rather than
    emit an unverified `columns`/`type` mapping -- deliberate (see the
    comments at `_LLAMA_FACTORY_KNOWN_SCHEMAS`/`_AXOLOTL_TYPE_BY_SCHEMA`
    in `export.py`), not an oversight, but it does mean
    `prompt_completion`/`embedding_pairs`/`rag_eval`/`vertex` can only be
    exported as `plain-jsonl` or `mlx` today.
    *Fix*: check each framework's docs for the exact expected shape
    before adding it (Axolotl's `input_output` or `completion` types are
    plausible fits for `prompt_completion` but weren't confirmed this
    session). **Size: XS per schema, once confirmed.**

26. **[RESOLVED, step 8 Part D] `chrome_strip.py` was never called from
    `main.py`'s real fetch path.** Confirmed by grep across the whole
    codebase, not inference -- `strip_chrome`/`clean_html`/
    `strip_text_patterns` were called nowhere outside the module itself
    and its own test file, despite being built and fixture-validated
    since step 4. `_make_fetch_fn` now passes chrome_strip's excluded-
    tags/selector into the real `CrawlerRunConfig` and applies
    `strip_text_patterns` to the result; a real integration test
    (`tests/test_fetch_fn_integration.py`, via crawl4ai's `raw:` URL
    scheme) exercises this through `main.py` itself, not `strip_chrome()`
    in isolation. See `LESSONS_LEARNED.md` #28.

27. **No per-stage integration test existed for any real pipeline stage
    before step 8 Part D.** The chrome-stripping gap (#26) and the
    robots.txt Allow/Disallow precedence bug (`LESSONS_LEARNED.md` #27)
    were both caught only by a real end-to-end crawl, not by the
    existing test suite -- every prior test exercised a function
    correctly but never confirmed `main.py` actually calls it. One
    integration test now exists for the fetch stage
    (`test_fetch_fn_integration.py`); the same gap-shape could exist for
    other stages not yet covered this way.
    *Fix*: audit each pipeline stage main.py wires up (crawl, extract,
    write, RAG upsert, robots check) for a test that goes in through
    `main.py`'s own constructors (`_make_fetch_fn`, `_make_extract_fn`,
    etc.), not just the stage's underlying function in isolation. The
    step 8 Part D audit (`LESSONS_LEARNED.md` #28) confirmed every
    *other* stage's underlying function is at least correctly wired
    today -- this item is about adding the regression guard, not about
    a currently-known second instance of the bug. **Size: M.**

28. **`max_pages` can overshoot within a single uninterrupted run, not
    just across a resume.** `Frontier.claim()`'s cap check
    (`done+skipped_extract < max_pages`) only gates *new* claims -- it
    can't retroactively cancel rows already claimed and mid-flight.
    Confirmed on both step 8 Part D runs: with 3 crawl workers racing
    ahead of 2 slow (per_chunk, multi-call) extract workers, many rows
    sat `in_progress` simultaneously while `done` was still under the
    cap; all of them finished and incremented `done` regardless, so
    `max_pages=20` produced 35 `done` pages both times, not a hard
    ceiling. Distinct from the already-documented "a resumed run keeps
    claiming past the cap" case (item 7's note, still real) -- this
    overshoot happens within one continuous run, no crash or resume
    needed, and scales with worker-count × per-page latency.
    *Fix, not yet chosen*: options include a soft "stop admitting new
    in-flight work" signal that also reduces effective worker
    concurrency as `done` approaches the cap, or just documenting
    `max_pages` as "budget, not ceiling" more prominently in the CLI
    prompt itself (it currently only says this in `CLAUDE.md`). Whoever
    sizes `max_pages` for cost control needs to know the real ceiling
    can be `max_pages + (concurrent in-flight rows at cap time)`, not
    `max_pages` itself. **Size: S if just documented more prominently in
    the CLI; M if an actual throttle is built.**

29. **[Partially resolved, step 8 Phase 2A] `derive_section` counted
    depth from the domain root, not the crawl's own seed prefix --
    every page in a real crawl got the same section.** Fixed:
    `content/sectioning.py::derive_section()` now accepts an optional
    `seed_prefixes` list and counts depth relative to the longest
    matching seed prefix, reusing `crawl/scope.py::derive_prefix`'s own
    output rather than reimplementing prefix matching. See
    `LESSONS_LEARNED.md` #30 for the measured before/after and the
    depth-1/2/3 comparison. **Still open**: whether `config.
    SECTION_DEPTH`'s default (2) should change -- depth=1 produced the
    expected clean categories on the one real site measured, depth=2/3
    degenerated to near-per-page granularity, but this is one site's
    URL structure, not a robust multi-site conclusion. *Fix*: measure
    against 2-3 more real sites with genuinely deeper category
    structure before changing the default. **Size: XS to change the
    constant, once measured.**

30. **`export/export.py`'s `--section-depth` CLI argument is a no-op.**
    Threaded through to `package_plain_jsonl(..., section_depth)` but
    never read inside that function -- sections are grouped purely by
    the `section` field already baked into the canonical record at
    crawl time. `--section-depth 1` and `--section-depth 3` against the
    same canonical file produce byte-identical output, confirmed by
    running both. Found while measuring `LESSONS_LEARNED.md` #30, not
    previously known.
    *Fix, not yet chosen*: either remove the flag entirely (depth is
    crawl-time-only, so an export-time flag claiming to control it is
    actively misleading) or make export.py actually re-derive `section`
    from `source_url` at the requested depth before grouping -- which
    would need the crawl's seed prefixes recorded somewhere export.py
    can read them (not currently captured anywhere outside the
    now-baked `section` field itself). The dataset card seems like the
    natural place to record seed prefixes if this fix is chosen. **Size:
    XS to remove the flag; S-M to make it real.**

31. **[RESOLVED -- Phase 3 Step 1] Markdown link syntax
    consumes ~44% of every chunk's character budget as pure URL/syntax
    overhead, not content.** Measured across all 264 real chunks in the
    Part D corpus (`LESSONS_LEARNED.md` #31): 46.7% of all chunk
    characters sit inside `[text](url)` link syntax; only 2.9% of that
    is the visible text a reader would see, so **43.8 percentage points
    is pure overhead** -- consistent per-chunk (mean 45.6%, median
    45.0%), not a few outliers, reaching 89.5% on the worst chunk (a
    font-template table where every row is 8 characters of real symbol
    name wrapped in ~230 characters of repeated URL and a duplicated
    title attribute). This taxes everything that touches chunk text:
    `MAX_EXTRACT_CHARS`/`MAX_EMBED_CHARS` truncation windows effectively
    cover about half the real content their character counts suggest on
    a reference-heavy site, and it's a real, previously-unquantified
    contributor to the original pre-rebuild audit's 9,204-vectors-from-
    30-pages figure -- more chunks were needed partly because each one
    carried less actual content than its length implied. Ranked above
    #23's near-duplicate work specifically because the measured impact
    is larger and touches every chunk, not a redundancy subset of pairs.
    *Fix, not yet chosen -- evaluate, don't guess, when this is picked
    up*: crawl4ai's `DefaultMarkdownGenerator` may have options that
    already address this (not checked); a post-conversion transform
    reducing `[text](url "title")` to just its visible text, with URLs
    either dropped entirely or collected into a per-chunk reference
    list, is the other candidate shape. **The tradeoff to settle before
    picking one**: on API reference pages specifically, the link target
    often *is* information -- a method name links to its own canonical
    URL, and stripping that wholesale could lose real signal on exactly
    the pages that are densest with links, not just remove noise. Needs
    real measurement of what's lost, not an assumption that all link
    overhead is equally disposable. **Size: S-M once a direction is
    chosen; the direction itself needs the tradeoff measured first.**
    *Resolved by*: `content/chrome_strip.py::normalize_link_text()`
    (Phase 3 Step 1, `LESSONS_LEARNED.md` #34) -- chose drop-the-URL
    after testing all three candidate shapes on real chunks; measured
    46.7% -> 0.95% mean link-syntax share on the Step 6 re-run
    (`LESSONS_LEARNED.md` #39), and a dedicated cross-site check
    (`LESSONS_LEARNED.md` #42) found zero real content dropped alongside
    a URL across all 5 canonical fixture sites -- every case where
    visible text was also dropped was confirmed navigational boilerplate
    (skip-links, back-to-top, heading pilcrows, empty logo links).

32. **[CONFIRMED on a second, unrelated generator] The extraction prompt
    under-covers tabular/terse facts relative to prose facts, once
    padding is no longer padding it out to compensate.** Found
    diagnosing three facts that vanished from a real VGroup.html
    re-extraction (manim/Sphinx/Furo) -- confirmed by direct keyword
    search against the actual stored `source_chunk` text that all three
    were fully present, cleanly formatted, in the chunk the LLM was
    given (`LESSONS_LEARNED.md` #43). Rules out the content pipeline as
    the cause -- the text was there and the model chose not to write
    pairs about it. **Repeated against fastapi.tiangolo.com
    (MkDocs Material + mkdocstrings, no shared code or theme with
    manim's stack) and the same pattern showed up**: `reference/parameters`
    chunk 1's raw table has 10 distinct parameter rows
    (`default`, `default_factory`, `alias`, `alias_priority`,
    `validation_alias`, `serialization_alias`, `title`, `description`,
    `gt`, ...); the 5 pairs generated from that exact chunk cover 6 of
    them (one pair doing double duty for `validation_alias`/
    `serialization_alias`) and **never mention `alias_priority`,
    `title`, or `description` in either question or answer** -- checked
    against the full answer text, not just question titles. Aggregate
    pairs/chunk stayed statistically identical between the tabular
    `reference/*` branch (4.30 mean) and the prose `tutorial/*` branch
    (4.13 mean) on this same corpus -- the bias is invisible at the
    aggregate chunk-count level on *both* generators, only visible in a
    row-level audit against the actual chunk text, which is exactly why
    it took this specific kind of check to surface at all rather than
    showing up in any of this project's other measurements. See
    `LESSONS_LEARNED.md` #45.
    **No longer a one-page anecdote -- two independent generators, same
    failure shape, strengthens this as a genuine prompt-behavior issue**
    (Step 3's anti-padding instruction: "one pair per genuinely distinct
    fact... do not pad" may bias the model toward richer prose facts and
    away from short/self-evident table rows when self-selecting what
    counts as "genuinely distinct," since those generate less to say per
    pair) rather than a manim-specific or FastAPI-specific artifact.
    *Fix, not yet chosen*: a dedicated pass over table-shaped content
    (detect a markdown table in a chunk, prompt for one pair per row
    unconditionally), or an explicit prompt rule ("if the text contains
    a table, cover every row" as an exception to the anti-padding
    instruction). **Size: S-M -- the diagnosis is now solid enough across
    two generators to justify picking one, not measuring further first.**
    ***RESOLVED***: a coverage rule scoped to "a table, list, or
    enumeration of distinct named items" (leaving the anti-padding rule
    for everything else unchanged) tested clean against 3 alternatives
    offline -- 100% rich-row coverage on both generators, zero bare-row
    padding, no fragmentation regression, verified by manually reading
    every output pair, not just an automated score (which produced a
    false positive here, see #23 above and `LESSONS_LEARNED.md` #46).
    Applied to `content/extraction.py::QA_EXTRACTION_SYSTEM_PROMPT`.

33. **[Found investigating #32] Baseline (pre-fix) extraction can
    fabricate descriptions for table rows whose source cell is blank --
    demonstrated live, but rare in the existing archived corpora.** A
    controlled test (`LESSONS_LEARNED.md` #46) caught the old prompt
    inventing specific, unsupported claims for undescribed VGroup
    attributes ("`n_points_per_curve` relates to curve point density" --
    the source cell is empty). Checked whether this happened in
    practice: of 103 blank-cell rows across the archived manim corpus
    (FastAPI's archived corpus has zero blank-cell rows), 52 pair
    instances mention the row's name at all -- but reading every one
    individually (not just counting word-matches) found **most are not
    fabrication**: 31+ are honest name-only enumeration (several
    literally say "(no description)"), several are false positives of
    plain word-matching (e.g. "fill color" in prose triggering a match
    against the unrelated blank `color` attribute), and several state a
    specific value that turns out to be genuinely grounded elsewhere in
    the same chunk (a constructor signature showing `path_arc
    =3.141592653589793` even though the *attribute table's* description
    cell for `path_arc` is blank). After removing all of those, roughly
    4 distinct pairs (touching ~9 row-instances, all on standard/
    predictable Animation-class parameters like `run_time`/`path_func`)
    make plausible-sounding claims not explicitly grounded in that
    chunk's own text -- a soft version of the same rule violation, none
    verifiably false, none as clearly invented as the live-test example.
    **Not a widespread existing-data problem** on the evidence gathered,
    but the failure mode is real and confirmed reachable. Variant A
    (item #32's fix, now applied) was specifically checked against this
    and produces zero bare-row mentions on the same chunk that triggered
    the live-test fabrication -- going forward this shouldn't recur.
    *Not fixed here*: whether to retroactively review or drop the ~4
    borderline pairs already in `archive/step6-manim-baseline/` is a
    separate, low-priority decision given the small count and the fact
    none are verifiably false. **Size: XS if pursued -- a short manual
    list, not a systematic cleanup.**

34. **`--framework mlx` performs zero schema validation, unlike
    llama-factory/axolotl -- 4 of 7 schemas produce files mlx-lm's LoRA
    loader cannot actually load.** Found doing an end-to-end export
    audit against both archived corpora (`LESSONS_LEARNED.md` #49).
    Verified against mlx-lm's real current docs (`mlx_lm/LORA.md`, not
    guessed): the LoRA trainer auto-detects exactly four record shapes --
    `messages` (chat), `messages`+`tool_calls`/`tools` (tools),
    `prompt`+`completion` (completions), and `text` -- and explicitly
    has no built-in Alpaca support: "a dataset using only Alpaca-style
    keys would... fail automatic detection." Only `conversational`/
    `openai_finetune` (-> chat) and `prompt_completion` (-> completions)
    match a real mlx-lm shape. **`alpaca`, `embedding_pairs`, `rag_eval`,
    and `vertex` all currently succeed and write files under
    `--framework mlx`, but none of the four match a format mlx-lm's
    loader recognizes** -- `alpaca` is the one that matters in practice
    (an extremely common, otherwise-correct instruction-tuning schema);
    the other three are for genuinely different tools anyway
    (sentence-embedding training, RAG evaluation, Vertex AI) and were
    never realistically mlx-lm targets, so their mismatch is less
    surprising even though `package_mlx()` doesn't say so.
    `package_llama_factory()`/`package_axolotl()` already refuse
    schemas with no verified mapping instead of emitting one -- `mlx`
    should follow the same pattern.
    ***RESOLVED***: `package_mlx()` now takes `schema` and refuses
    (`ValueError`) anything outside `_MLX_KNOWN_SCHEMAS =
    {conversational, openai_finetune, prompt_completion}`, same pattern
    as llama-factory/axolotl. Alpaca-to-`text` remapping (the "better"
    alternative considered) was **not** built -- that's new capability,
    not the validation fix this item asked for; left as a real,
    separate option if Alpaca-via-mlx turns out to matter enough to
    build (see `LESSONS_LEARNED.md` #50's framework coverage map: TRL
    and Unsloth already cover Alpaca fine, so mlx-lm is not the only
    path to it). Tested both directions, not just the successes: 4 new
    refusal tests (`mlx`+alpaca/embedding_pairs/rag_eval/vertex all
    raise) plus a positive test that `conversational`/`openai_finetune`
    still succeed under `mlx` -- the fix could otherwise have been
    over-broad and silently broken the combinations that were already
    correct.

35. **No `torchtune` packager exists.** Verified against torchtune's
    real current docs (`meta-pytorch.org/torchtune`, not guessed;
    project moved from `pytorch.org` -- old links redirect):
    `alpaca_dataset` is a built-in instruct-dataset builder expecting
    exactly the `instruction`/`input`/`output` shape our `alpaca`
    schema already produces; `chat_dataset` handles conversational
    data. Unlike Axolotl, torchtune isn't driven by a Python-API
    dataset object alone -- it needs a YAML *recipe config* naming the
    dataset source and any column remapping, e.g.:
    ```yaml
    dataset:
      source: json
      data_files: data/my_data.json
      split: train
      column_map: {input: your_prompt_field, output: your_response_field}
    ```
    This project doesn't generate that config for any schema, so
    there's no `--framework torchtune` today -- a user would have to
    hand-write the YAML pointing at our `plain-jsonl`/`huggingface`
    output themselves. *What it would take*: a `package_torchtune()`
    mirroring `package_axolotl()`'s shape almost exactly -- write the
    dataset JSONL, then a YAML stanza with `source: json`,
    `data_files:`, and (only if our field names ever diverge from
    torchtune's `input`/`output` defaults) a `column_map`. Genuinely
    low effort given `alpaca` already matches out of the box. **Size:
    S, not built -- reported per the explicit ask, not built without
    being asked.**

36. **AWS Bedrock: `prompt_completion` already matches one of its three
    real formats; the more general one doesn't have a projection.**
    Verified against Bedrock's real current docs
    (`docs.aws.amazon.com/bedrock`, not guessed). Bedrock's
    non-conversational fine-tuning format is exactly `{"prompt": ...,
    "completion": ...}` -- our existing `prompt_completion` schema
    already produces this, no new code needed for that path. But most
    conversational models (everything using Bedrock's Converse API,
    which is most of the catalog) need a different, more specific
    shape: `{"schemaVersion": "bedrock-conversation-2024", "system":
    [{"text": ...}], "messages": [{"role": "user", "content":
    [{"text": ...}]}, ...]}` -- note `content` is a list of `{"text":
    ...}` parts, not a plain string the way our `conversational`
    schema's `content` field is. One Bedrock-specific model (Claude 3
    Haiku) uses a closer, flat-string `content` format, but that's a
    single model, not the general case. *What it would take*: a new
    schema projection (`to_bedrock_converse`, alongside the existing
    `to_conversational`/`to_vertex` in `export_formats.py`) producing
    the nested-parts shape with the `schemaVersion` wrapper -- genuinely
    new code, not a packaging-layer fix, since no existing schema
    produces this record shape. **Size: S, not built -- reported per
    the explicit ask.**

37. **RAG retrieval quality measured for real, two findings, neither
    fixed.** 30-query evaluation against both archived Chroma
    collections (`LESSONS_LEARNED.md` #51):
    - **No reliable score floor for "no good answer."** A fixed L2
      distance threshold catches queries about topics semantically
      remote from the corpus (clean gap: manim real-hit max 271 vs.
      absent min 293; FastAPI 202 vs. 230), but a query about something
      topically *adjacent* to real content while not actually present
      scored 170 -- inside the real-hit range on both sides. *Not
      fixed*: no threshold value would separate this case from a
      genuine hit; would need a different signal entirely (e.g. an
      LLM-as-judge pass over the top result, or a learned/calibrated
      confidence score) if "tell the user when there's no good answer"
      needs to be reliable, not just "catch the wildly off-topic case."
    - **Cross-page merged chunks return oversized, low-relevance parent
      text.** Content-hash chunk merging correctly shares one vector
      across pages with identical child text, but the returned *parent*
      text is still one representative page's full ~2000-char context --
      appropriate for a page-specific fact (measured ~90-100% relevant
      for `plain`/`table` category hits), but only ~5-20% relevant when
      the queried fact is generic/shared (measured on the `always`-
      attribute case) since the rest of the parent is that one page's
      unrelated specifics. *Not fixed*: whether merged chunks should
      return a smaller or differently-scoped parent than page-specific
      chunks is an open design question this measurement surfaces, not
      answers. **Size: unclear until a direction is picked for either.**

38. **[Read and reported in contract v2, Brief 3B Step 1: `crawl/sources.py`
    puts Content-Signal lines in the source record. Still not enforced.]
    **`crawl/robots_cache.py` reads robots.txt but not the `Content-Signal`
    directive some sites now publish alongside it.** Noticed inspecting
    `blog.cloudflare.com/robots.txt` before a real crawl there (see
    `LESSONS_LEARNED.md`): it declares
    `Content-Signal: ai-train=yes, search=yes, ai-input=yes` -- a
    machine-readable statement of what the operator permits, separate
    from and more specific than robots.txt's crawl/no-crawl. A tool whose
    entire purpose is turning crawled sites into AI training data should
    at minimum be able to *read* that signal, even before deciding
    whether/how to act on it (e.g. warn or refuse when `ai-train=no` is
    present, since that's exactly the use this project makes of a site).
    *Not fixed*: no parsing, no enforcement, no warning today --
    `RobotsCache` only resolves Allow/Disallow. **Size: S to parse and
    surface (log the values found); a real decision about whether to
    gate the crawl on `ai-train=no` is a separate, bigger conversation.**

39. **Intent-relevance scoring can't separate structurally-low-value
    pages (author bios, tag/listing pages) from real content -- they
    score across almost the entire distribution, not a low cluster.**
    Found picking a real relevance threshold against `blog.cloudflare.com`
    (`LESSONS_LEARNED.md` #54): `/author/*` pages scored from 0.4628 up
    to 0.7208 -- the *second-highest* score in a 109-page sample,
    higher than every genuinely on-topic article except the single best
    match. Read one (`author/celso`, sitting exactly on the chosen
    cutoff): it's a byline card (an author's post blurb plus co-author
    avatar images), not real content, but it embeds close enough to real
    article text that no relevance threshold value can cleanly exclude
    it without also cutting genuinely relevant articles that happen to
    score nearby. `/tag/*` pages (link listings, not prose) are likely
    the same shape, not separately verified. *Not fixed*: the relevance
    gate is the wrong mechanism for this -- would need a structural
    filter (URL pattern, e.g. skip `/author/*`/`/tag/*` from extraction
    regardless of score) as a separate mechanism from intent-relevance
    scoring. **Size: S** (a config-driven exclude-pattern list checked
    before scoring, analogous to how chrome-stripping already excludes
    structural page regions rather than trying to detect them by
    content).

40. **[RESOLVED] No timeout configured on either real network
    `asyncio.to_thread` call site -- a hung connection would wedge a
    thread-pool slot forever.** Found investigating the extract_workers
    throughput/stall tests (`LESSONS_LEARNED.md` #56): confirmed by
    inspecting the live client objects, not the constructor signatures.
    `LocalOllamaEmbeddings.embed_query`/`embed_documents`
    (`llm_factory.py`) called `requests.post(...)` with no `timeout=` at
    all. `ChatOpenAI` (also `llm_factory.py::get_llm`, used for
    extraction) ended up with `Timeout(timeout=None)` on its real
    underlying `httpx.Client` -- `langchain_openai`'s own wrapper
    bypasses the `openai` SDK's normal 600s default when no explicit
    timeout is passed, which this project never did. Never directly
    observed causing a hang in a 71-minute instrumented test run (#56 --
    the "stuck" items in two earlier, externally-truncated runs turned
    out to be ordinary backlog, not wedges), so this was a real gap
    without a confirmed live incident, not a proven-active bug.
    **Fixed** (`LESSONS_LEARNED.md` #57): `config.LLM_EXTRACT_TIMEOUT_SECONDS`
    (600s, matching the SDK default that was being silently dropped) and
    `config.OLLAMA_EMBED_TIMEOUT_SECONDS` (60s, generous headroom over a
    local call's real 2-6s range), wired through both call sites.
    Confirmed (not assumed) that a fired timeout actually reaches the
    existing retry-then-fail path with the reason recorded, via two new
    tests using the real exception types (`requests.exceptions.Timeout`,
    `openai.APITimeoutError`) each site would actually raise.

41. **Worker count doesn't move extraction throughput; per-call LLM
    latency under `PER_CHUNK` does.** Measured directly, not assumed
    (`LESSONS_LEARNED.md` #56): `extract_workers` 2/6/12 all landed at
    ~0.76-0.79 done/min once measured to natural completion instead of a
    truncated window. `PER_CHUNK` makes a page's N chunks cost N
    *sequential* LLM calls (median 12.8s, observed range 1.98s-153.5s) --
    one page occupies one extract_worker for the sum of all its chunks'
    call times, not just the slowest one, so adding workers only helps
    pages *between* each other, never within one. This is the only lever
    that would actually move the number: **batch multiple chunks into
    one LLM call** (fewer, larger calls per page -- prompt engineering +
    output-parsing work to keep per-chunk provenance, since
    `source_chunk` is a non-negotiable per-pair field per CLAUDE.md), or
    **extract a page's chunks concurrently** (`asyncio.gather` over the
    per-chunk loop in `crawl/pipeline.py::extract_worker` instead of the
    current sequential `for` loop -- straightforward given `extract_fn`
    is already async/threaded per call, but changes the page-level
    failure semantics: today one malformed unit doesn't fail the page,
    partial-completion bookkeeping under concurrent chunk calls needs
    the same care). *Not fixed, not attempted*: noted per an explicit
    ask while measuring the ew=2/6/12 comparison, deliberately not
    changed for that comparison's own consistency. **Size: M for either
    direction** -- both are real design changes to the extraction loop,
    not a config tweak.

42. **Map mode never checks sitemap.xml as a fetch-avoiding seed, even
    though the parser exists.** `crawl/sitemap.py::parse_sitemap_urls`
    (offline-tested) turns a sitemap's XML into page URLs / sub-sitemap
    URLs, and `RobotsCache` already discovers a host's `sitemap_urls`
    during its normal robots.txt fetch -- but `main.py::map_main` never
    calls the parser, so map mode always fetches every page even on a
    site whose sitemap.xml would give the same URL list for near-zero
    cost. **Checked live against all 5 fixture sites (`LESSONS_LEARNED.md`
    #60): none support a zero-fetch full map today.**
    `docs.manim.community`'s sitemap is real but only 15 URLs (nowhere
    near the hundreds under `/en/stable/*`); `fastapi.tiangolo.com`'s is
    more substantial (151 URLs) but not verified for completeness;
    `www.manim.community` and `stackblitz.com` declare/imply a sitemap
    that 404s; `blog.cloudflare.com`'s is a `sitemapindex` needing its 4
    child sitemaps followed, not done. **Size: S** to wire the parser
    into map mode's interactive flow anyway (offer sitemap-seeding when a
    urlset resolves, follow a sitemapindex's children, fall back to
    normal crawling on anything missing/malformed/incomplete-looking) --
    still valuable for sites not yet checked, just not proven to fully
    replace a fetch on any of the 5 known ones.

43. **The live feed (`crawl/live_status.py`) is poll-only, as asked for
    this phase.** A UI animating dozens of concurrent in-flight sprites
    at real crawl scale (thousands of nodes) will eventually want a push
    mechanism (SSE/WebSocket over `frontier.db`'s WAL, or a lighter
    diff-since-last-poll response) instead of re-querying the whole
    `in_flight`/`recently_completed` window every tick. Not needed yet --
    `read_live_status()`'s query cost is sub-millisecond against a
    2,000-row frontier (see `LESSONS_LEARNED.md` #59) -- but worth
    re-measuring once a UI actually polls it continuously against a
    much larger, actively-writing frontier. **Size: M**, and only once
    polling is actually measured to be a problem.

44. **`/runs/start`'s `categories: "all"` can pull in off-site branches at
    host-only scope, and a subsequent promoted crawl will follow them.**
    Found live (`LESSONS_LEARNED.md` #61, finding 6): mapping "all"
    branches on a real site includes `External: github.com` /
    `youtube.com` / etc, each with `prefix=None` (host-only, unbounded
    within that host) -- select a same-host subtree and promote to a real
    crawl, and nothing stops the crawl from also following those external
    branches if anything still queued links to them. Caught via
    `--live-status`'s `in_flight` field, not by any error (the run doesn't
    fail, it just does more -- and more costly -- work than intended).
    Two independent fixes, either would help, ideally both: (a) default
    `/runs/start`'s `categories` to same-host branches only unless the
    caller explicitly opts into external ones; (b) a "cancel everything
    except this selection" primitive on `Frontier`, so map-then-select-
    then-crawl isolation is atomic instead of order-dependent (cancel by
    prefix *before* selecting, never after -- selecting first and
    cancelling broadly second re-cancels the very rows just selected,
    since select only moves `mapped`→`queued`). **Size: S** for (a), **M**
    for (b) (a real `Frontier` method + tests, not a query tweak).

45. **`JobManager`'s `result` field for a `'stopped'` job can show a stale
    summary from a previous run of the same `job.log` file.** `job.log` is
    opened in append mode across resumes (by design -- one continuous
    history per run), so a forcibly-killed process that never got to print
    its own final line falls back to whatever JSON-shaped content is last
    in the log, which could be left over from an earlier resume attempt.
    Not caught by any test; noticed live while reading a `stop()` response
    during the demo. `--live-status`/`GET /runs/<id>/live-status` is
    always the authoritative "what actually happened" (reads the frontier
    directly); `job.get_status()`'s `result` for anything other than
    `'done'`/`'failed'` should be treated as best-effort, not
    authoritative. **Size: XS** -- reset/truncate `job.log` at the start of
    each new `start()` call instead of always appending, if a clean
    per-launch log is worth losing the continuous history for.

46. **LLM-assisted branch selection (`crawl/branch_select.py`) has only a
    URL slug of signal for a single-page branch, and that's thin.**
    `extract_branches()`'s `sample_urls` are the entire signal the
    classification prompt gets per branch; for a docs site, a directory
    branch's 3-5 real URLs reveal an actual pattern (`reference/Foo.html`,
    `reference/Bar.html`, ...). For a flat site (a blog), the branch *is*
    one post, so "sample_urls" degenerates to the same one URL the
    `prefix` already is -- no additional signal at all. Confirmed against
    a real test (2026-08-25, `LESSONS_LEARNED.md`): classifying
    blog.cloudflare.com's individual-post branches against a broad intent
    ("how to use Cloudflare products and APIs") selected 18/20 sampled
    posts with generic reasoning ("could contain relevant information"),
    versus a narrow intent ("security research...") which stayed
    plausible throughout -- the same model, same branches, same code,
    worse result purely because the intent was broad enough that a bare
    slug couldn't discriminate. This is a data-availability gap, not a
    prompt-quality one.
    *Fix (proposed, not built)*: store `page_title` on the frontier row
    during `map_worker`'s fetch -- the map already fetches and parses
    every page for link discovery, so the `<title>`/first-heading text is
    already in hand and free to keep; only the fetch itself is billed,
    not this. `extract_branches()` would then report a real title
    alongside each sample URL for a single-page branch, giving the
    classification prompt "Detecting CGN to Reduce Collateral Damage"
    instead of just `/detecting-cgn-to-reduce-collateral-damage` to
    reason from. Needs a `frontier` schema column (additive, like
    `discovery_edges` was) and a small `map_worker` change to populate
    it; `crawl/branch_select.py`'s prompt-building already accepts
    whatever fields are in a branch dict, so the classification side
    barely changes. **Size: S/M** (schema column + populate it + thread
    the field through `extract_branches`/the prompt).

47. **Sample-quality scoring's production call never sends `source_chunk`,
    making "is this grounded in its source" structurally unanswerable as
    currently wired.** `crawl/pipeline.py::extract_worker`'s
    `quality_backend.noul(...)` call builds its `state` from the
    instruction/response pair alone. Found while designing the first real
    test of this decision point (2026-09-23,
    `LESSONS_LEARNED.md` #76): any offline test that wants to check
    groundedness has to add `source_chunk` back into `state` itself to
    mean anything, which is exactly what that test did — production
    doesn't. Whatever a quality backend returns today can only be judging
    fluency/plausibility, not accuracy against source. *Fix (not built,
    report-only phase)*: thread `source_chunk` into the `state` string at
    the real call site, matching what the offline test already proved
    works. **Size: S** (one call site, no schema change).

48. **Extraction under Gemini (now the default, `LESSONS_LEARNED.md` #77)
    shows a pattern deepseek didn't: thin-content over-atomization** —
    splitting a short parameter list into one mechanically-derived,
    low-substance pair per parameter rather than one pair covering all of
    them (`LESSONS_LEARNED.md` #78, the `mobject`/`target_mobject`/
    `path_arc` example). Not fabrication, every claim stays grounded, but
    each pair individually carries little training signal. *Fix
    (proposed, not built)*: either a minimum-answer-substance rule or an
    explicit prompt instruction not to split a single short parameter/
    field list into one pair per field. Needs a few more real chunks to
    confirm this is a pattern and not a one-off before touching the
    prompt — `content/extraction.py`'s `QA_EXTRACTION_SYSTEM_PROMPT` is
    shared with deepseek and any prompt change here must not regress the
    table/list-coverage rule it was already tuned for. **Size: S**
    (prompt wording change + a re-run of the same 10-chunk comparison to
    confirm no regression).

49. **[RESOLVED, 2026-09-23] `content/relevance.py::gate_state()`'s
    headings-first fallback only fell back to full content when
    `extract_headings()` returned nothing at all — not when it returned
    something present but useless.** Root cause of the one known real
    Phase 2 relevance-gate loss (`madeyoureset-an-http-2-...`, a
    6,026-character article entirely about a real DDoS-adjacent HTTP/2
    vulnerability, scored 0.10 by Jev and 0.4325 by traditional — both
    against **66 characters of page-chrome heading text**, "Related tags"/
    "Subscribe to receive notifications", not the article). A length
    threshold was considered and **rejected after measuring both archived
    corpora live** (354 pages, `LESSONS_LEARNED.md` #79): manim's real
    single-class-name page titles run as short as 6 characters ("# Cube"),
    so any length cutoff generous enough to admit those would also admit
    chrome lines, and any cutoff tight enough to exclude chrome would
    exclude real manim headings too — the two populations overlap in
    length. Measuring the actual heading **text** instead found the real
    signal: "Related tags"/"Subscribe to receive notifications of new
    posts" repeat verbatim across 125/313 (40%) of the Cloudflare corpus,
    while no other heading line repeats anywhere near that rate — a
    frequency-based, content-based signature, not a length one. **Fixed**:
    `_strip_chrome_headings()` (new, `content/relevance.py`) drops any
    heading line matching a known page-furniture phrase
    (`DEFAULT_HEADING_CHROME_PATTERNS`, same theme-specific-phrase-lives-
    in-data convention as `chrome_strip.py`'s `DEFAULT_TEXT_PATTERNS`,
    extensible per-theme, nothing hardcoded into the matching logic)
    before `gate_state()`'s empty check — a page whose only heading is
    furniture now falls back to content exactly like a page with no
    headings at all already did. Verified end-to-end against the real
    known-loss page: post-fix, both Jev (0.91) and traditional (0.63,
    real local-embedding cosine similarity on a real content excerpt)
    correctly score it as relevant. 7 new tests in `tests/test_relevance.py`.

50. **[FIXED on Linux (WSL): e2a8a94 reaps our finished job before the POSIX liveness check, merged into main 2026-12-13; macOS check still OPEN] [Found 2026-11-20, Brief 1 Step 0 baseline on macOS] `server/jobs.py::_pid_alive()`
    reports a finished job as `running` forever on POSIX.** On non-Windows
    it checks liveness with `os.kill(pid, 0)`, but `JobManager.start()`
    deliberately never `wait()`s/`poll()`s the `Popen` child (see the
    comments near the top of `server/jobs.py` and in `start()`'s docstring). On
    POSIX an exited-but-unreaped child stays a zombie until its parent
    reaps it, and `os.kill(pid, 0)` succeeds against a zombie — so the
    state never leaves `running`, and `stop()` on an already-finished job
    reports `stopped` rather than `done`. Windows has no zombies (and uses
    `tasklist` there), which is why this never showed up before. Caught by
    the existing suite on macOS, not by a live run: all 10 failures in a
    473-test baseline are this one cause — 8 in `tests/test_server_jobs.py`
    and 2 in `tests/test_server_app.py`
    (`test_start_run_then_poll_job_to_completion`,
    `test_resume_can_promote_a_mapped_run_to_a_real_crawl`), each asserting
    `'running' != 'done'/'failed'/'exited'/'stopped'`. **Doc gap alongside
    it:** `CLAUDE.md`'s control-server section describes job tracking
    (PID file + live OS check, `tasklist`/`taskkill` "on Windows") as if
    it were cross-platform, but it has only ever been verified on Windows
    — the POSIX branch of `_pid_alive`/`_kill_pid` was never exercised
    until this run. Not fixed here (out of scope for Brief 1); any fix has
    to keep `JobManager`'s stateless, survives-a-server-restart design
    (a reaper only works from the process that spawned the child, so a
    POSIX zombie check — e.g. reading process state — is likely needed
    alongside it, not instead of it).

51. **[429 part RESOLVED -- Brief 1 3c item A: the provider's Retry-After /
    retryDelay is now used, capped at `RATE_LIMIT_MAX_BACKOFF_SECONDS`. 503 part
    RESOLVED for v1 headless, opt-in elsewhere -- Brief 3A Step 4:
    `LLM_UNAVAILABLE_MAX_RELEASES` (v1 default 5) releases a 500/502/503/504
    page with a backoff and no retry used; interactive `main()` not wired] [Found 2026-11-20, Brief 1 Step 1] Every extraction 429 backs off a
    flat 5 seconds, whatever the provider asked for.**
    `main.py::_make_extract_fn` turns a 429 into `RateLimitError()` with no
    `retry_after`, so `extract_worker` always falls back to
    `crawl/pipeline.py::DEFAULT_RATE_LIMIT_BACKOFF_SECONDS` (5.0). The
    provider's `Retry-After` header (or Gemini's `retryDelay` in the error
    body), if any, is never read. Against a per-minute quota, 5s is likely
    too short: the released row gets re-claimed, re-fetched and re-sent
    into the same exhausted window. Each retry counts toward `MAX_RETRIES`,
    so a page can end up permanently `failed` purely from rate limiting.
    Same gap for scoring-path 429s (same exception, same default). The 429
    path has never been exercised against a real rate limit (Brief 1 Step
    4 is the first planned attempt). Deliberately not changed in Brief 1:
    any fix should parse the provider's own hint first and keep the
    "release the row, never sleep the worker" design.
    **Extended 2026-11-20 (Brief 1 Step 2): 503/`UNAVAILABLE` is worse
    than a 429 here: it gets no backoff at all.** A real
    `--verify-providers` call to `gemini/gemini-3.6-flash` returned HTTP
    503 `UNAVAILABLE` ("This model is currently experiencing high demand...
    Please try again later"). `_make_extract_fn` only maps a 429 to
    `RateLimitError`, so a 503 propagates as a generic exception and lands
    in `extract_worker`'s `except Exception` branch:
    `mark_extract_outcome(url, "failed", "extraction: ...")` with the default
    `backoff_seconds=0.0`. The row is re-queued straight away, re-fetched
    and re-sent into the same overloaded model, and every attempt counts
    toward `MAX_RETRIES`. A short demand spike at the provider can
    therefore burn every in-flight page's retries in seconds and leave
    them permanently `failed`, and it re-hits the crawled site for each
    retry too (a retry re-fetches; see `CLAUDE.md`). A fix belongs with
    the 429 one above: treat transient provider errors (429, 503, likely
    500/502/504) as retry-later with a backoff, distinct from permanent
    errors (400/401/404). Not changed in Brief 1, and not part of Step 3's
    scope.

52. **[Per-row backoff RESOLVED for v1 headless, opt-in elsewhere -- Brief 3A
    Step 4: `SITE_RETRY_BACKOFF` re-queues a 429/503 after Retry-After, else 5s
    doubling. Still open: slowing or stopping the whole host, and the
    interactive path] [Found 2026-11-20, Brief 1 Step 2] Site-side HTTP 429 is retried
    with zero backoff (the fetch-side twin of #51), and the default crawl
    settings were too fast for docs.manim.community.** `crawl_worker`
    handles `FetchHTTPError` with `frontier.mark_fetch_failed(url,
    f"http_{status}")`, which takes `backoff_seconds` but defaults it to
    0.0. Nothing passes one, and `Retry-After` is never read, so a page
    the site answered with 429 is re-queued straight away and re-fetched.
    Every 429'd page in the run below was hit 3 more times within seconds
    (`retry_count` 3, `http_429`), raising the request rate at exactly the
    point the site asked it to drop. A 429 (and a Cloudflare challenge)
    should at least back off, and probably slow or stop the whole host,
    not just the one row. **Measured:** a real Brief 1 Step 2 crawl of
    `https://docs.manim.community/en/stable/` at the defaults (5 crawl
    workers, `MAX_CONCURRENT_REQUESTS_PER_HOST=2`,
    `DEFAULT_POLITENESS_DELAY_SECONDS=0.5`) got the seed page, then 71 of
    its next 72 fetches were refused within ~40s: 70 × "Blocked by
    anti-bot protection: HTTP 429 Too Many Requests", 1 × "Cloudflare JS
    challenge". The run was stopped by hand. Earlier manim crawls in
    `LESSONS_LEARNED.md` didn't hit this, so the site's protection or
    their settings may have differed; one run is not a calibration.
    Related: `Crawl-delay` is honoured when present (#9), but this site
    specifies none, so only the 0.5s default applied. Not fixed in
    Brief 1.

53. **[RESOLVED for contract v2, Brief 3B Step 1: robots checked and page
    fetched in the discovered request form (`scope.fetch_form`, v2-only
    `fetch_urls` table); legacy/v1 unchanged] [Found 2026-11-20, Brief 1 Step 2] A docs-root index page can't be
    crawled as a discovered link: `normalize_url` strips the trailing
    slash, and the site's robots.txt only allows the slash form.**
    docs.manim.community's robots.txt is `Disallow: /` + `Allow:
    /en/stable/`. `crawl/scope.py::normalize_url` turns
    `https://docs.manim.community/en/stable/` into `.../en/stable`, and
    `crawl/robots_cache.py`'s resolver then (correctly, per RFC 9309)
    finds no matching Allow for the path `/en/stable` and falls back to
    `Disallow: /`. Checked offline against the real rules: `/en/stable` →
    disallowed, `/en/stable/` and everything under it → allowed. Effect:
    any discovered link to the section index lands as `failed`
    (`robots_disallowed`). The page is only fetchable when it's passed
    literally (with the slash) as a seed, because `Frontier.seed()`
    doesn't normalize. A Brief 1 Step 2 attempt seeded with the
    normalized form fetched nothing at all. The robots resolver is not the
    bug. The mismatch is between URL identity (slash-stripped, deliberately,
    so `/x` and `/x/` dedupe) and the robots check, which needs the
    request path as it will actually be sent. Any fix has to keep the
    dedupe and must not make the robots check more permissive than the
    file says. Not fixed in Brief 1.

54. **[Option available -- Brief 1 3c item B: `config.MAX_PAGES_COUNTS_FAILED`
    (off by default) counts genuine failures toward the budget; default
    behaviour unchanged]
    **[Systemic rate-limit case also covered -- Brief 1 3c item C: the LLM
    circuit breaker (`config.LLM_BREAKER_THRESHOLD`, off by default) holds
    pages at its gate instead of failing them, and stops the run cleanly]** [Found 2026-11-20, Brief 1 Step 2] Failed pages don't count toward
    `max_pages`, so a run whose pages keep failing never stops at its
    budget.** `Frontier.claim()`'s cap counts only
    `done`/`skipped_extract`/`mapped` rows (see #28 for the separate
    in-flight overshoot). A page that ends `failed` frees its budget slot,
    and the crawl claims, fetches and extracts a new page in its place.
    **Measured:** a 20-page fastapi.tiangolo.com run whose Gemini quota ran
    out 8 minutes in ended with **247 distinct pages, 741 fetches
    (3 per page), 0 `done`**. It kept going for 16 more minutes with every
    page failing. Any systemic failure (provider quota, outage, bad key
    after a few successes) therefore turns a bounded run into an unbounded
    crawl of the site, and an unbounded stream of billed attempts. Whether
    failed pages should count toward the budget, or a failure rate should
    stop the run, is a design decision. Not fixed in Brief 1 (design
    proposal in Brief 1 Step 3c).

55. **[Found 2026-11-20, Brief 1 Step 2] Per-chunk extraction units are
    far smaller than `PARENT_CHUNK_SIZE` (2000), so pages cost many more
    LLM calls than the config implies.** Measured on fastapi.tiangolo.com
    (247 pages): units per page median 16, p75 28, p90 41, max 317
    (release notes). Successful calls carried 27-1,983 chars, most under
    300. Every unit is one sequential LLM call. At ~33s per call that's
    roughly 9 minutes of extraction for a median page, plus proportionally
    more quota. **Suspected cause (to be confirmed in Brief 1 Step 3a):**
    `content/relevance.py::chunk_text` emits every fenced code block as
    its own chunk and splits each prose gap between fences separately, so
    code-heavy pages become many small fragments. Nothing merges adjacent
    small pieces back up to `chunk_size`. Fence-atomicity itself is
    deliberate (see `chunk_text`'s docstring); the fragmentation it causes
    downstream wasn't measured before.

56. **[RESOLVED -- Brief 1 3c item A: `RateLimitError.from_provider_error()`
    keeps status, retry hint, quota hint and a redacted detail; `last_error`
    and the timing log record them] [Found 2026-11-20, Brief 1 Step 2] The 429 response body is thrown
    away, so the quota that was hit is never recorded.**
    `main.py::_make_extract_fn` raises `RateLimitError() from e`: no
    message, no `retry_after`, no body. `extract_worker` then stores only
    the fixed string "rate_limited (extraction)" in `frontier.last_error`.
    The original exception is reachable only as `__cause__` until the
    handler drops it. Providers put the useful part in that body. Google
    names the exhausted quota metric (per-minute vs per-day, free-tier vs
    paid) and a `retryDelay`. **Cost of not having it:** a real run took
    741 Gemini 429s over 16 minutes, and it's still unknown which quota
    ran out or what tier the key is on. The only evidence is the timing
    pattern. Fixing this belongs with #51 (use the provider's retry hint)
    and should keep the stored text bounded and free of secrets. Not fixed
    in Brief 1 (design proposal in Brief 1 Step 3c).

57. **[Found 2026-11-20, Brief 1 Step 2] One page produced 72% of a run's
    pairs, and nothing caps or balances pairs per page.** In the Step 2
    baseline (fastapi.tiangolo.com, English, 28 pages, `per_chunk`,
    `deepseek-v4.1-flash:cloud`), `release-notes` alone split into 317
    units and yielded **4,308 of 5,986 pairs (72%)**. The other 27 pages
    together produced 1,678. Extraction has no per-page pair cap, the
    canonical file keeps everything, and export's dedup
    (`dedup_by_question`, optional `semantic_dedup`) removes duplicates,
    not over-representation. A dataset built from this run would be
    mostly changelog entries. The page also took 83% of the run's
    wall-clock (`LESSONS_LEARNED.md` #82). Options to weigh later: a
    per-page or per-section pair cap at extraction or export, sampling at
    split time, or flagging outlier pages in `--dataset-report`.
    Measurement first: one run on one site is not a distribution. Not
    changed in Brief 1.

58. **[Found 2026-11-20, Brief 1 Step 3c] "Cancelled" sibling LLM calls
    keep running and are billed: `asyncio.to_thread` can't be
    cancelled.** `extract_fn` (and the quality/decision `chat_fn`) run
    `llm.invoke` via `asyncio.to_thread`. Cancelling the awaiting task
    (what 3b's `_run_in_order` does to siblings when one unit fails)
    only abandons the future. The worker thread finishes the blocking
    HTTP call regardless, the provider generates and bills the
    completion, and the result is discarded. Verified offline: a task
    awaiting `to_thread(blocking 0.5s call)` reported cancelled at 0.05s,
    and the thread still completed. Consequences: (1) 3b's "cancel
    siblings on a RateLimitError" stops no work; it only throws away
    already-paid-for results, and each abandoned call keeps occupying a
    thread-pool slot until it returns. (2) Under a provider rate limit,
    the "cancelled" calls still hit the provider, so the effective
    request rate doesn't drop when a page fails. The deferred Brief 1 3c
    item D (cache finished units, and on a rate limit let in-flight calls
    finish instead of cancelling them) is the proposed fix. Not
    implemented: deferred by decision, no code change in Brief 1.


59. **[Found 2026-11-23, Brief 3A Step 3] Map mode (`headless_map`) has no
    graceful-stop handlers.** v1 crawl runs drain and close Chromium on
    SIGTERM/SIGINT (`crawl/graceful.py`); a v1 *map* run still dies on the
    default signal. It makes no LLM calls, but it does run Chromium, so a stop
    relies on Playwright's driver to close the browser (measured: about 0.25s
    when the scraper's process dies), and a page in flight is lost. Add the
    same handlers to `headless_map` (drain, release, close, result.json).

60. **[Found 2026-11-23, Brief 3A Step 3] `aiofiles` is no longer used by the
    writer.** `storage/writer.py` now appends with `os.write` + `fsync` in
    `asyncio.to_thread` (`append_page_atomically`). `aiofiles==25.1.0` is
    still in `pyproject.toml`. Before removing it: check every import in the
    repo (and in tests), then change `pyproject.toml` and `uv lock` with the
    usual dry-run approval.


61. **[Brief 3B Step 0 decision] Let a real run reuse a dry pass's fetched
    pages.** The v2 dry pass (`dry_run: true`) fetches and chunks pages for
    `estimate.json` but persists no content, and a real run is refused in a
    dry-pass run_dir, so the real run fetches every page again. Persisting the
    dry pass's markdown (or units) and letting a real run start from it would
    halve the site traffic and make the estimate describe exactly the pages the
    real run extracts. Needs a content store and a staleness rule.

62. **[Brief 3B Step 0 decision] A hosted embeddings backend.** Any run with an
    intent, RAG or `top_k_chunks_by_relevance` needs local Ollama
    `nomic-embed-text`. Brief 3B only makes the v2 preflight fail clearly with
    remediation (pull the model, or run with a blank intent and RAG off). A
    public tool needs a real alternative: Gemini's `gemini-embedding-2` exists
    but is deliberately not wired (`config.EMBEDDING_CAPABLE_PROVIDERS`,
    `SYSTEM_ONE_MODELS.md`); it would need the provider-routing invariant in
    `CLAUDE.md` extended, not bypassed, and an embedding-identity check per
    Chroma collection, which already exists.

63. **[Found 2026-11-23, Brief 3B dry pass] Licence evidence picks up
    third-party licences embedded in the page.** On fastapi.tiangolo.com the
    only "licence" found on all 3 pages was Font Awesome's comment inside an
    inline SVG icon ("Icons: CC BY 4.0, Fonts: SIL OFL 1.1, Code: MIT
    License"). That's the icon set's licence, not the site's content. It's
    reported as evidence with its snippet, so it can be checked, but the
    summary line ("Creative Commons named, MIT License") reads as if the site
    were licensed that way. Candidate fix: ignore matches inside HTML comments
    and `<svg>` elements, or report them as a separate "embedded asset" kind.
    **Resolved (Brief 3B, after Step 3):** only site-level evidence counts now
    (rel="license", a link to a licence page or file, licence names in footer
    text). Comments, `<svg>`, `<script>`, `<style>` and body text are ignored.
    The saved fastapi pages give `none_found`.

64. **[Found 2026-11-23, Brief 3B Step 3] A per-page row cap can't bound the
    largest page's share in a small run.** With 3 pages the largest is always
    at least a third; Brief 2c's root page goes from 58.7% to 46.7% under the
    default cap of 100. Bounding a share needs the whole run's rows, i.e. a
    selection after the run (Step 0 decision 2, option (b)), not a cap before
    the writer.

65. **[Found 2026-11-23, Brief 3B Step 4] The chunker splits code from its
    explanation; link this to unit packing (`scraper_changes_needed.md` item
    15, Brief 3C).** On fastapi, 20 of 52 units hold fenced code, and several
    are 27-character units holding only a code block, with the prose that
    explains it in the unit before. `code_example@1` works around it by sending
    up to 1,500 characters of the preceding unit as context (stored on the row
    as `context`, so schema@1's grounding check stays exact). Unit packing
    should keep a code block together with its lead-in text. Then the
    workaround and the extra context tokens can go, and `qa@1` stops spending
    calls on code-only fragments.

66. **[Found 2026-11-23, Brief 3B Step 6] docs.manim.community now puts
    automated browsers behind a Cloudflare JS challenge (served as HTTP 429).**
    The first page request of a v2 dry pass got it, and `stop_on_site_429`
    stopped the run. We must not try to get past bot protection. For the
    scraper, this means:
    - classify a challenge page as its own fetch outcome, `blocked_by_site`,
      rather than a plain 429 retry;
    - report it in the source record;
    - never retry it.

    Earlier manim numbers in this file came from before the challenge
    existed.

67. **[DECISION 2026-11-23, after Brief 3B] The scraper is one connector
    (websites/text) in foundry's data layer.** No new generation features are
    added to web-scraper from here on. Generators (`generators/`) and
    verifiers (`verifiers/`) will move to foundry's dataset builder later.
    Until then they stay as they are, behind contract v2, maintained but not
    extended.
    - **Still in scope:** fetching, scope, robots/politeness, source records,
      chunking/units, provenance, cost, and the contract.
    - **The second-site token-basis check is deferred.** The dry-pass token
      estimate is still fitted on one run (Brief 2c).

68. **[Found 2026-11-23, Brief 2d e2e] `verification.written_rows_by_status`
    counts the rows that left verification, not the rows written.** Balancing
    runs after verification, so on the fastapi run it summed to 309 while 247
    were written (62 cut by the page cap). Either count after balancing (a
    `commit()`-time tally), or rename the field `verified_rows_by_status`.
    Meanwhile foundry's dataset artifact `verification_status` (from the rows
    actually written) is the true count. Measured as well: code_example@1's
    output ratio is about 1.22x input, not the assumed qa 2.45x (11,235 vs
    9,173 tokens).

---

*Nothing in this list has been implemented. Highest-value first pass, if/when
we resume building: #1 (branch scope) and #2 (lockfile) are both small and
block trusting anything else the tool produces — the tool currently can't
reliably scope a crawl, and the environment that made everything else work
isn't reproducible.*

69. **[Done 2026-11-24, branch `items-mode`, foundry P1 Step 2] Items mode.**
    A contract v2 key, `items_mode: true`: fetch + clean, one page record per
    page in `items.jsonl`, zero LLM calls, plus the usual source records.
    Connector work under #67. Chunking, generation, verification and
    balancing happen in foundry. Adding the key changes `headless.V2_KEYS`,
    so foundry's drift guard is updated in the same P1 step. **Open:** page
    records carry no HTTP status or response headers, because the
    content queue passes only (url, markdown). Add them only if a consumer
    needs them.
70. **[RESOLVED 2026-11-24: crawl/browser_flags.py removes it from both crawl4ai launch paths, installed by
    main.py at import; tests/test_browser_flags.py] [HIGH PRIORITY, found 2026-11-24 from foundry P2 Step 3]
    crawl4ai's default launch args hide automation.** `crawl4ai/browser_manager.py::_build_browser_args` (0.9.2) always adds
    `--disable-blink-features=AutomationControlled`, which hides `navigator.webdriver` from sites.
    That is an anti-detection feature, and it conflicts with the never-stealth rule (foundry's agent
    browser refuses stealth outright). The scraper uses crawl4ai's defaults (`AsyncWebCrawler()` with
    no `BrowserConfig`), so every crawl runs with it. **Fix on the next scraper change:** remove the
    flag (e.g. a `BrowserConfig` whose args are filtered, or Playwright's `ignore_default_args` for
    it), and add a test that the launch args never contain it. Related: the scraper's Chromium does
    get `--use-mock-keychain` / `--password-store=basic`, but only implicitly from Playwright's own
    defaults (crawl4ai adds them itself only in `light_mode`); make them explicit in the same change.
    Size: S.
