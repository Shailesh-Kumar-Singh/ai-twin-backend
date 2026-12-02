"""
KB Ingestion Script
Builds the knowledge base for the AI twin from 3 sources:
  1. Resume PDF
  2. Portfolio content (hardcoded from content.ts)
  3. GitHub public repos (READMEs + descriptions)

Run once: python ingest.py
Re-run anytime to refresh the KB.
"""

import os
import requests
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

RESUME_URL = "https://shailesh-kumar-singh.pages.dev/Shailesh_Kumar_Singh_Resume.pdf"
RESUME_PATH = "/tmp/resume.pdf"
GITHUB_USERNAME = os.getenv("GITHUB_USERNAME", "Shailesh-Kumar-Singh")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
CHROMA_PATH = "./chroma_db"

# ------------------------------------------------------------
# Step 1: Load embedding model
# sentence-transformers runs fully locally, no API key needed.
# It converts text into a list of numbers (a "vector") that
# captures the meaning of the text. Similar texts get similar vectors.
# ------------------------------------------------------------
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")  # small, fast, good quality

# ------------------------------------------------------------
# Step 2: Connect to ChromaDB
# ChromaDB is a local vector database — it stores text chunks
# alongside their embeddings so we can search by meaning later.
# ------------------------------------------------------------
client = chromadb.PersistentClient(path=CHROMA_PATH)
# Delete and recreate collection so re-runs start fresh
try:
    client.delete_collection("shailesh_kb")
except:
    pass
collection = client.create_collection("shailesh_kb")

chunks = []  # will collect all (text, metadata) pairs


# ------------------------------------------------------------
# Source 1: Resume PDF
# We read the PDF page by page, then split into ~500 char chunks
# with overlap so context isn't lost at chunk boundaries.
# ------------------------------------------------------------
def chunk_text(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    """Split a long text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end].strip())
        start += size - overlap
    return [c for c in chunks if len(c) > 50]


# download resume from live site if not present
if not os.path.exists(RESUME_PATH):
    print("Downloading resume PDF...")
    r = requests.get(RESUME_URL, timeout=30)
    with open(RESUME_PATH, "wb") as f:
        f.write(r.content)

print("Reading resume PDF...")
reader = PdfReader(RESUME_PATH)
resume_text = "\n".join(page.extract_text() or "" for page in reader.pages)
for i, chunk in enumerate(chunk_text(resume_text)):
    chunks.append((chunk, {"source": "resume", "chunk_id": f"resume_{i}"}))
print(f"  → {len([c for c in chunks if c[1]['source'] == 'resume'])} chunks from resume")


# ------------------------------------------------------------
# Source 2: Portfolio content
# Hardcoded from content.ts — Shailesh's work, projects, tools.
# We write this as structured text so the LLM gets clean facts.
# ------------------------------------------------------------
PORTFOLIO_FACTS = """
Name: Shailesh Kumar Singh
Role: SDE 2 (Software Development Engineer 2) 2 (SDE 2) at Amazon Web Services (AWS), OpenSearch team
Location: India

## Current Work at AWS OpenSearch (Oct 2024 – Present)
- Built a Parquet merge engine in Rust: a k-way cascade that streams sorted batches zero-copy when sort ranges don't overlap. Uses Rayon for parallel column encoding, Tokio for async writing with backpressure. Peak memory stays flat (few hundred MB) whether merging 10 GB or 10 TB.
- Built Star-Tree aggregations in Java: pre-computes aggregations at index time so queries walk a few nodes instead of scanning millions of documents. Added nested group-by aggregations (Terms, Range, Date-Histogram). Up to 300x faster nested queries.
- 14 merged PRs to open-source OpenSearch.
- Speaker at Berlin Buzzwords 2026: "Constant-Time Aggregations with Star-Tree in OpenSearch"

## Previous Experience
- Amazon SDE Intern (Jul 2023 – Dec 2023): Shipped Preferred Safe Place pre-selection to 100% of US, +2.52% purchases in a week, −1.72% first-time delivery failures. Geospatial / Address Experience team.
- Zenon (Jul 2024 – Sep 2024): Software Engineer II, REST APIs and database layers in Spring Boot, Flask and MySQL.
- Teaching Assistant (2024): CS F364 Design and Analysis of Algorithms at BITS Pilani.
- Directorate of Technical Education, Goa (2022): Built assessment backend automating grading for 450+ students across 10+ courses.

## Education
- BITS Pilani, B.E. Computer Science, Nov 2020 – May 2024. CGPA 7.70/10. DRDO-sponsored research on high-speed network flow analysis.
- NO masters degree. Only a B.E. (bachelor's). Never attended IIIT Hyderabad or any other institution for postgrad.
- 12th grade (higher secondary): Mount Carmel School, Delhi. Graduated 2020.
- JEE Mains 2020: 99.07 percentile, top 0.93% of 1.2 million candidates. Joined BITS Pilani directly after.
- Timeline: School (Delhi) → JEE 2020 → BITS Pilani B.E. CS (2020-2024) → Amazon AWS (Oct 2024–present)

## Technical Skills
- Languages: Java, C++, Rust, Python
- Storage: Lucene, OpenSearch, Parquet, Apache Arrow
- Systems: Distributed systems, Concurrency, Indexing
- Tools: Git, Linux, Docker, AWS

## OpenSearch Merged PRs (15 total, opensearch-project/OpenSearch)

### Parquet Merge Engine — PR Summaries

PR #19791 (6 lines, 1 file): The first PR in the merge series. Added `getMerger()` override in `CompositeIndexingExecutionEngine.java` to wire the custom Parquet merge engine into OpenSearch's engine abstraction layer. Small but critical — it's the hook that lets the rest of the merge work plug in.

PR #19811 (560 lines, 14 files): Core merge implementation. Defined the Java interface (`ParquetMergeStrategy`, `ParquetMergeExecutor`, `CompactionStrategy`, `ParquetMerger`) and the Rust implementation in `parquet_merge.rs`. Established the JNI bridge in `RustBridge.java` between Java and Rust. This is the foundational PR for the entire merge engine.

PR #19824 (89 lines, 8 files): Defined `MergeResult` — the return type from the Rust merge that carries `RowIdMapping` (how old row IDs map to new ones after merge) and merged Parquet file metadata. Changed `RustBridge.java`, `parquet_merge.rs`, and merge strategy classes. Critical for correctness: row ID remapping is needed for document deletions to work after a merge.

PR #20223 (140 lines, 7 files): Added resiliency and failure handling. Modified `ParquetMergeExecutor`, `ParquetMergeStrategy`, `RecordBatchMergeStrategy`, and the engine coordinator. Added `MergeFailedEngineException`. Ensures partial merge failures don't corrupt the index state.

PR #20798 (2350 lines, 30 files): Major PR — added sort-order awareness to the merge. When Parquet files are sorted and their sort ranges don't overlap, entire Arrow record batches can be moved zero-copy (no row-level comparison needed). Modified `ParquetMergeStrategy`, added `ParquetSortConfig`, updated the `RustBridge`. Also added JMH benchmarks (`VSRRotationBenchmark`, `ParquetWriterCloseBenchmark`). This is what enables the memory-flat merge regardless of data size.

PR #21079 (4948 lines, 44 files): The main integration PR — "Add merge support for Parquet data format plugin." Full end-to-end integration of the Rust merge engine into the Parquet plugin. Touches 44 files across the sandbox plugin, Rust code, Java bridge, and benchmarks. This is the PR featured on the portfolio.

PR #21576 (1147 lines, 5 files): Added large-file correctness tests and fixed bugs found during testing. Modified `sorted.rs` in Rust and integration tests in `CompositeMergeIT.java`. Found and fixed edge cases in the Rust merge path that only appear at scale.

PR #21665 (3939 lines, 23 files): Added column-level encoding and compression configuration. Users can now set per-column Parquet encoding (PLAIN, DELTA_BINARY_PACKED, etc.) and compression (SNAPPY, ZSTD, etc.) via index settings. Added `ParquetSettings.java`, `NativeSettings.java`, validation, and 3 new integration test classes.

PR #21696 (1522 lines, 19 files): Added segments API and segment stats support for the new engine. Implemented `CatalogSnapshotStatsCache`, updated `DataFormatAwareEngine` and `DataFormatAwareNRTReplicationEngine`. Added 3 integration test classes. Needed so OpenSearch's standard `_cat/segments` and `_stats` APIs work with Parquet-backed indices.

PR #22319 (254 lines, 5 files): Added indexing throttle under merge pressure. When the merge queue (active + pending merges) exceeds `maxMergeCount`, the engine now activates `IndexingThrottler` to serialize write threads to a single thread until pressure subsides. Modified `DataFormatAwareEngine.java` and `MergeScheduler.java`. Mirrors the same behavior in OpenSearch's `InternalEngine` — prevents OOM under write storms.

### Star-Tree Aggregations — PR Summaries

PR #17156 (1226 lines, 30 files): Added unsigned-long as a dimension type in Star-Tree indexing. Created `UnsignedLongDimension.java`, `DimensionDataType.java`, updated the codec reader `Composite912DocValuesReader`, and modified `BaseStarTreeBuilder`. 30 files touched — this was a cross-cutting change since the unsigned-long type had to be plumbed through the entire index build path.

PR #17161: Backport of #17156 to the 2.x stable branch. Same changes, different target branch.

PR #17207 (284 lines, 4 files): Bug fix. The `LongHashSet.java` assertion used signed comparison (`value >= previousValue`) which breaks for unsigned longs (a large unsigned value looks negative in signed comparison). Created `UnsignedLongHashSet.java` using `Long.compareUnsigned()` and `SortedUnsignedLongDocValuesSetQuery.java`. Filed as issue #17206.

PR #17275 (263 lines, 10 files): Query path support for unsigned-long in Star-Tree. Modified `ExactMatchDimFilter`, `RangeMatchDimFilter`, `DimensionFilterMapper`, and `FixedLengthStarTreeNode` to handle unsigned-long dimension values during query traversal. Without this, you could index unsigned-long fields but not query them via Star-Tree.

PR #18048 (832 lines, 15 files): Added nested group-by aggregations to Star-Tree. Modified `DateHistogramAggregator`, `RangeAggregator`, `GlobalOrdinalsStringTermsAggregator`, `NumericTermsAggregator` to use `StarTreePreComputeCollector` when a Star-Tree index is available. Added `StarTreeQueryContext` to carry nested aggregation context through the query. This is the PR that delivers up to 300x speedup on nested queries like "group by status, then region, then day".

## Side Projects
- CoinFlip Labs: YouTube channel animating CS and math algorithms (randomized algorithms, probability). Videos include HyperLogLog, Bloom filters, Random walks.

## Personality / About
- Builds things at the intersection of storage and performance.
- Enjoys making complex systems intuitive — both in code and through animation.
- Based in India, works on open-source search infrastructure at AWS.
"""

for i, chunk in enumerate(chunk_text(PORTFOLIO_FACTS, size=600)):
    chunks.append((chunk, {"source": "portfolio", "chunk_id": f"portfolio_{i}"}))
print(f"  → {len([c for c in chunks if c[1]['source'] == 'portfolio'])} chunks from portfolio")


# ------------------------------------------------------------
# Source 3: GitHub repos
# We fetch Shailesh's public repos and each repo's README.
# This gives the KB real project details, not just summaries.
# ------------------------------------------------------------
print("Fetching GitHub repos...")
headers = {"Accept": "application/vnd.github+json"}
if GITHUB_TOKEN:
    headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"

try:
    resp = requests.get(
        f"https://api.github.com/users/{GITHUB_USERNAME}/repos?per_page=50&sort=updated",
        headers=headers, timeout=10
    )
    repos = resp.json() if resp.ok else []
    github_count = 0
    for repo in repos:
        if repo.get("fork"):
            continue  # skip forks, focus on own work
        name = repo["name"]
        desc = repo.get("description") or ""
        lang = repo.get("language") or ""
        stars = repo.get("stargazers_count", 0)

        # fetch README
        readme_resp = requests.get(
            f"https://api.github.com/repos/{GITHUB_USERNAME}/{name}/readme",
            headers={**headers, "Accept": "application/vnd.github.raw+json"},
            timeout=10
        )
        readme = readme_resp.text[:2000] if readme_resp.ok else ""

        text = f"GitHub repo: {name}\nLanguage: {lang}\nStars: {stars}\nDescription: {desc}\n\nREADME:\n{readme}"
        for i, chunk in enumerate(chunk_text(text, size=600)):
            chunks.append((chunk, {"source": "github", "repo": name, "chunk_id": f"github_{name}_{i}"}))
            github_count += 1
    print(f"  → {github_count} chunks from {len([r for r in repos if not r.get('fork')])} GitHub repos")
except Exception as e:
    print(f"  → GitHub fetch failed: {e} (skipping)")


# ------------------------------------------------------------
# Source 4: PR code diffs (Approach A)
# For each of Shailesh's 15 merged PRs in opensearch-project/OpenSearch,
# fetch the per-file diffs, strip the +/- markers to get clean code,
# and store one chunk per changed file.
# This lets the KB answer specific "how did you implement X" questions.
# ------------------------------------------------------------
PR_NUMBERS = [22319, 21696, 21665, 21576, 21079, 20798, 20223, 19824, 19811, 19791, 18048, 17275, 17207, 17161, 17156]
OPENSEARCH_REPO = "opensearch-project/OpenSearch"

print("Fetching PR diffs from opensearch-project/OpenSearch...")
diff_count = 0
gh_headers = {"Accept": "application/vnd.github+json"}
if GITHUB_TOKEN:
    gh_headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"

for pr_num in PR_NUMBERS:
    try:
        r = requests.get(
            f"https://api.github.com/repos/{OPENSEARCH_REPO}/pulls/{pr_num}/files?per_page=100",
            headers=gh_headers, timeout=10
        )
        if not r.ok:
            continue
        files = r.json()
        for f in files:
            filename = f["filename"]
            patch = f.get("patch", "")
            if not patch:
                continue
            # Strip diff markers: keep only added lines (the actual code written)
            added_lines = [line[1:] for line in patch.split("\n") if line.startswith("+") and not line.startswith("+++")]
            code = "\n".join(added_lines).strip()
            if len(code) < 100:
                continue
            text = f"PR #{pr_num} — file: {filename}\n\n{code[:2000]}"
            chunk_id = f"pr_{pr_num}_{filename.replace('/', '_')}"
            chunks.append((text, {"source": "pr_diff", "pr_number": str(pr_num), "file": filename, "chunk_id": chunk_id}))
            diff_count += 1
    except Exception as e:
        print(f"  PR #{pr_num} failed: {e}")

print(f"  → {diff_count} code chunks from {len(PR_NUMBERS)} PRs")


# ------------------------------------------------------------
# Step 3: Embed all chunks and store in ChromaDB
# We convert every text chunk into a vector using the embedding
# model, then store (text, vector, metadata) in ChromaDB.
# At query time, we'll embed the user's question and find the
# most similar chunks — that's RAG (Retrieval-Augmented Generation).
# ------------------------------------------------------------
print(f"\nEmbedding {len(chunks)} total chunks...")
texts = [c[0] for c in chunks]
metadatas = [c[1] for c in chunks]
ids = [m["chunk_id"] for m in metadatas]

# Embed in batches of 64
batch_size = 64
all_embeddings = []
for i in range(0, len(texts), batch_size):
    batch = texts[i:i + batch_size]
    all_embeddings.extend(embedder.encode(batch, show_progress_bar=False).tolist())
    print(f"  {min(i + batch_size, len(texts))}/{len(texts)} embedded", end="\r")

collection.add(documents=texts, embeddings=all_embeddings, metadatas=metadatas, ids=ids)

print(f"\n\nDone! KB stored at {CHROMA_PATH}")
print(f"Total chunks: {len(chunks)}")
print("Sources:", {m["source"] for m in metadatas})
