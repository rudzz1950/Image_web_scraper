# System Architecture & Project Context (`ARCHITECTURE.md`)

> Living architecture and context document for the **Closed-Loop Image Acquisition, Quality Curation & Continuous-Learning Observer** system.

---

## 1. Vision & Evolution

This project started as a single-file Google Images script (`scraper.py`) that used a deprecated `ichunklite` endpoint (now returning HTTP 429 and hanging in an infinite loop). It has been transformed into a **3-part closed-loop computer vision dataset engine**:

1. **Quantity (`scraper.py` + `providers.py`)** — Fast, resilient, async multi-source image acquisition with streaming, Pillow verification, exact SHA-256 deduplication, atomic writes, and resume manifests.
2. **Quality (`evaluate.py` + `curator/`)** — A 5-stage evaluation and curation pipeline combining the best patterns from CleanVision, fastdup, DataComp / Data-Juicer, and Lightly / SemDeDup.
3. **Continuous Learning (`observer.py` + `curator/observer.py`)** — A persistent Quality Observer that tracks runs, learns from human review (UI clicks or File Explorer folder diffs), trains CV-gated models, detects drift, and feeds learned host/provider policies back into scraping.

---

## 2. End-to-End Closed-Loop Architecture

```mermaid
flowchart LR
    subgraph Acquire["1. Acquisition (Quantity)"]
        P["providers.py\nBing · Openverse · Wikimedia"] --> S["scraper.py\nAsync httpx · Pillow · SHA-256"]
        S --> RAW["Raw Images +\nmanifest.jsonl"]
    end

    subgraph Curate["2. Evaluation & Curation (Quality)"]
        RAW --> T1["Stage 1: technical.py\nBlur · Exposure · Entropy · dHash"]
        T1 --> T2["Stage 2-4: semantic.py\nSigLIP · FAISS Dedupe · kNN Outliers · Diversity"]
        T2 --> T3["evaluate.py\nComposite Score · keep/review/reject · Export"]
        T3 --> REP["report.py\nStandalone report.html"]
    end

    subgraph Learn["3. Continuous-Learning Observer"]
        T3 --> DB[(".observer_state/\nobserver.db + learned_model.pkl")]
        REP -- "feedback.json\n(Keep / Reject clicks)" --> OBS["observer.py\nFeedback · Folder-Diff · Gated CV Train"]
        T3 -. "Folder Diff\n(edited keep/ dir)" .-> OBS
        OBS --> DB
        DB -- "Active Model vN\n+ Active Learning Uncertainty" --> T3
        DB -- "learned_policy.json\n(Blocked Hosts + Provider Order)" --> S
    end
```

---

## 3. Repository Layout & Module Responsibilities

```text
Image_web_scraper-main/
├── build_dataset.py          # One-command autonomous topic -> scrape -> evaluate -> refill -> train/val/test builder
├── synthetic.py              # Synthetic data generator (augment / copypaste) & 4-pillar Real-vs-Synthetic auditor CLI
├── scraper.py                # Async multi-source CLI downloader (100% v1 flag-compatible)
├── providers.py              # Async search providers: BingProvider, OpenverseProvider, WikimediaProvider
├── evaluate.py               # 5-stage dataset quality evaluator, triager, and exporter CLI
├── observer.py               # Continuous-learning Observer CLI (status, feedback, observe, train, policy)
├── curator/
│   ├── __init__.py           # Public exports for technical & observer types
│   ├── technical.py          # Stage 1: CleanVision-inspired [0,1] hygiene metrics & 64-bit dHash
│   ├── detectors.py          # Dedicated OpenCV text/watermark detector + opt-in YOLO-World object check
│   ├── compliance.py         # Safety & compliance: SigLIP NSFW/violence prompts, license allowlist, OpenCV PII face blur
│   ├── semantic.py           # Stages 2-4: SigLIP/CLIP scoring, safety, FAISS dedupe, kNN outliers, diversity, 2D projection
│   ├── recipes.py            # Data-Juicer-style YAML curation recipe loader & --dump-config exporter
│   ├── report.py             # Stage 5: Zero-CDN interactive report.html (Gallery, Clusters, 2D Embedding Map, BBoxes)
│   ├── dashboard.py          # Standalone offline efficiency_dashboard.html (SVG time-series charts)
│   ├── synthetic.py          # Physics/copy-paste synthetic generator & 4-pillar auditor (Fréchet, MMD, Precision/Recall, C2ST)
│   └── observer.py           # SQLite memory, telemetry, multi-layer drift, global + per-query hybrid CV learners
├── configs/
│   ├── general.yaml          # Balanced generic image curation recipe
│   ├── classification.yaml   # High-sharpness, color-preserving classification recipe
│   └── object_detection.yaml # Generic object-detection recipe with YOLO-World presence check
├── distributed/
│   ├── __init__.py           # Distributed package exports
│   ├── config.py             # RabbitMQ exchange/tiered-retry/DLQ topology, Redis & S3/MinIO URLs
│   ├── state.py              # RedisStateStore + InMemoryStateStore (dedupe, rate limit, SET NX locks, policy, emb cache)
│   ├── storage.py            # ObjectStorage abstraction: LocalStorage + S3Storage (AWS S3 / MinIO / R2 via boto3)
│   ├── broker.py             # RabbitMQBroker (Publisher Confirms, tiered q.retry.1s/5s/30s, consume_batch, poison-pill NACK)
│   ├── dlq.py                # Dead-Letter Queue CLI (list, replay, purge)
│   ├── workers.py            # Decoupled ScrapeWorker, TechnicalWorker, Batched Warm GPUWorker, Locked FinalizeWorker
│   └── submit.py             # Distributed job submitter, live Redis progress watcher, & --local-sim
├── docker-compose.yml        # RabbitMQ (:15672) + Redis (:6379) + optional MinIO S3 (--profile s3) stack
├── tests/
│   ├── test_scraper.py       # 7 unit & mocked async scraper tests
│   ├── test_evaluate.py      # 5 technical, FAISS dedupe, diversity & end-to-end eval tests
│   ├── test_observer.py      # 5 continuous-learning, folder-diff, telemetry & dashboard tests
│   ├── test_upgrades.py      # 4 statistical/embedding/concept drift, YAML recipe, detector & 2D map tests
│   ├── test_build_dataset.py # 3 autonomous builder, ImageFolder/YOLO export & multi-round refill tests
│   ├── test_distributed.py   # 4 RabbitMQ ACK/NACK/TTL-retry/poison-pill/DLQ & 4-worker distributed tests
│   ├── test_production_hardening.py # 4 tiered-retry, GPU micro-batching, Redis lock, S3 & compliance tests
│   └── test_synthetic.py     # 3 synthetic generator, 4-pillar auditor & per-query Observer adapter tests
├── .github/workflows/tests.yml # GitHub Actions CI running pytest on Python 3.10 & 3.11
├── LICENSE                   # MIT License
├── requirements.txt          # Core & ML/CV dependencies
├── commands.txt              # User's original scrape command notes (preserved)
├── README.md                 # User-facing installation & CLI usage guide
└── ARCHITECTURE.md           # This document (full system context & roadmap)
```

---

## 4. Design Inspirations (What We Took from Best-in-Class OSS Repos)

Rather than pulling in heavy external infrastructure (MongoDB for FiftyOne, Ray/Dask for Data-Juicer / NeMo Curator), we distilled their core algorithmic patterns into lightweight local modules running directly on PyTorch CUDA + FAISS:

| Source Ecosystem | Pattern Adopted | Where Implemented |
| --- | --- | --- |
| **CleanVision** (`cleanlab/cleanvision`) | Normalized `[0, 1]` technical quality scores (`resolution`, `aspect_ratio`, scale-normalized Laplacian `sharpness`, `exposure`, Shannon `information`), explicit boolean issue tags, and perceptual hashing (`dHash`). | `curator/technical.py` |
| **fastdup** (`visual-layer/fastdup`) | FAISS cosine similarity **connected-component graph clustering** (keep highest-quality winner per cluster, drop transitive near-duplicates) + **kNN similarity outlier detection** + side-by-side duplicate cluster HTML view. | `curator/semantic.py`, `curator/report.py` |
| **DataComp / Data-Juicer** (`mlfoundations/datacomp`, `modelscope/data-juicer`) | **SigLIP** (`google/siglip-base-patch16-224`) query prompt ensembling, calibrated zero-shot negative junk prompts (`text_graphic`, `watermark`, `illustration`, `collage`), and CLIP-IQA visual quality pair. | `curator/semantic.py` |
| **Lightly / SemDeDup** (`lightly-ai/lightly`) | **Cluster-balanced diversity coreset selection** (`--max-keep N`): MiniBatchKMeans over visual embeddings with round-robin selection from top-scoring cluster members to prevent angle/studio collapse. | `curator/semantic.py` |
| **FiftyOne** (`voxel51/fiftyone`) | Uniqueness scoring (`1 - max_non_dup_sim`) and interactive visual triage (`keep` / `review` / `reject`) with human-in-the-loop review directly in a browser dashboard. | `curator/semantic.py`, `curator/report.py` |

---

## 5. Stage-by-Stage Technical Specification

### 5.1 Acquisition (`scraper.py` + `providers.py`)
* **Providers (`auto` default order)**: `bing` → `openverse` (Creative Commons API) → `wikimedia` (MediaWiki API).
* **Concurrency**: `httpx.AsyncClient` with bounded `asyncio.Queue`, connection pooling, connect/read timeouts, per-file byte streaming cap (`--max-size-mb`), and jittered exponential backoff on retryable HTTP codes (`429, 500, 502, 503, 504`).
* **Fast target-count exit**: Holds `state_lock` when `saved == count` and immediately cancels trailing fetches so no half-written files occur and shutdown takes milliseconds.
* **Validation & Preprocessing**: Pillow `verify()`, EXIF auto-transpose, optional `--min-width`/`--min-height`, `--formats`, `--convert jpg|png|webp` (clean RGBA→RGB compositing), `--resize WxH`.
* **Windows-safe atomic writes**: Filenames follow `<sanitized_slug>_<sha256[:12]>.<ext>` written via temp file + `os.replace()`.
* **Resume & Metadata**: Reads/appends `manifest.jsonl` so re-runs or multi-query downloads into the same folder automatically skip seen URLs and SHA-256 hashes.
* **Policy feedback (`--policy`)**: Optionally loads `.observer_state/learned_policy.json` to skip chronic low-quality host domains before downloading and reorder `auto` providers by historical yield.

### 5.2 Evaluation & Curation (`evaluate.py` + `curator/`)
* **Stage 1 (`technical.py`)**: Multi-threaded CPU checks (~95–125 img/s). Normalizes image long side to `512px` before Laplacian blur & exposure computation so thresholds are invariant to image resolution.
* **Stage 2–3 (`semantic.py`)**: Batched SigLIP inference (`batch_size=16`, `torch.amp.autocast("cuda", dtype=torch.float16)` on CUDA, `use_fast=True` processor). Extracts L2-normalized float32 embeddings once and reuses them for:
  1. Query relevance (`relevance_score`, prompt ensemble blended with SigLIP sigmoid calibration)
  2. CLIP-IQA visual quality (`aesthetic_score`, calibrated contrast temperature `25.0`)
  3. Zero-shot junk probabilities (`junk_score` + `junk_label` across `text_graphic`, `watermark`, `illustration`, `collage`)
  4. FAISS `IndexFlatIP` connected-component near-duplicate clustering (unioned with `dHash` Hamming `<= 6`)
  5. kNN outlier detection (MAD-based threshold on mean cosine similarity to top-*k* non-duplicate neighbors) & uniqueness score
* **Composite Quality Score (`0–100`)**:
  * With query + semantic: `30% technical + 35% relevance + 15% aesthetic + 15% (1 - junk) + 5% uniqueness`.
  * When an Observer model is promoted (`v1+`): blended `(1 - w) * rule_score + w * (100 * learned_keep_prob)` (default `w = 0.40`).
* **Triage (`decision`)**:
  * `reject`: any hard issue (`corrupt`, `near_duplicate`, `low_information`, `off_topic`, `junk_content`), `>= 2` soft issues, or score `< min_quality_review` (`38.0`).
  * `review`: 1 soft issue, score in `[38.0, 55.0)`, `observer_disagreement`, `high_uncertainty`, or `diversity_pruned`.
  * `keep`: clean and score `>= min_quality_keep` (`55.0`).
* **Stage 5 (`report.py` + export)**: Outputs `eval_manifest.jsonl`, `eval_summary.json`, offline `report.html` (embedded base64 thumbnails, drift banner, `✓ Keep`/`✗ Reject` buttons, Active Learning sort, Duplicate Clusters tab, `feedback.json` export), and optional `--export` (`copy`/`hardlink`/`symlink`, bucketed or `--flat-export`).

### 5.3 Continuous-Learning Observer (`curator/observer.py` + `observer.py`)
* **Storage (`.observer_state/`)**:
  * `observer.db` (SQLite) with 3 tables:
    * `runs`: per-run aggregate counts, avg quality/relevance/sharpness, active model version.
    * `samples`: `sample_key`, metadata, domain, provider, 14-dim feature vector JSON, reasons JSON, FP16 SigLIP embedding BLOB, and `human_label` (`1=keep`, `0=reject`, `NULL=unlabeled`) with `label_source`.
    * `model_history`: versioned audit trail of every training run (`promoted`, `cv_auc`, `cv_f1`, `cv_precision`, `recommended_threshold`, `notes`).
  * `learned_model.pkl`: active promoted model bundle (`StandardScaler`, `LogisticRegression`, optional `PCA` over SigLIP embeddings, feature weights, threshold).
  * `learned_policy.json`: blocked host domains (`keep_rate < 0.28` with `>= 5` samples) and ranked `preferred_providers`.
* **Feedback Ingestion (2 paths)**:
  1. Explicit: `python observer.py feedback feedback.json` (exported from `report.html`).
  2. Implicit: `python observer.py observe <eval_dir> <curated_dir>` (diffs File Explorer deletions from `keep/` as negative labels and rescues into `keep/` as positive labels).
* **Gated Retraining (`train()`)**:
  * Requires `>= 12` labels (`>= 4` keep, `>= 4` reject).
  * Runs Stratified K-Fold CV on tabular quality features + PCA-compressed SigLIP embeddings.
  * Optimizes keep probability threshold to maximize F1 subject to `precision >= target_precision` (`0.85`).
  * **Promotion gate**: promotes only if `CV AUC >= 0.65` and `CV AUC >= prev_auc - 0.02` (blocks regressions).
* **Drift Detection (4 Layers)**:
  1. **Query-Scoped Scalar Drift**: compares `keep_rate` (−18%), `duplicate_rate` (+18%), `avg_quality` (−10 pts), and `avg_relevance` (−0.15) against the rolling 20-run baseline for the same query (falling back to global).
  2. **Distribution Drift (`PSI` + `scipy.stats.ks_2samp`)**: detects distributional shifts in `quality_score` and `relevance_score` (`PSI >= 0.25` or `KS >= 0.30, p < 0.01`).
  3. **Visual / Embedding Covariate Drift**: computes SigLIP centroid cosine distance (`>= 0.12`) against same-query historical embeddings stored in `observer.db`.
  4. **Concept Drift**: detects rising human override rates (`+15% pts` and `>= 20%`) on recent vs. earlier labeled samples and recommends retraining.

---

## 6. Local Hardware & Verified Runtime Baseline

* **OS / Python**: Windows, Python `3.10.11`
* **GPU**: `NVIDIA GeForce GTX 1650` (4 GB VRAM, CUDA `12.8`, Turing FP16)
* **Key Installed Versions**: `torch 2.11.0+cu128`, `transformers 4.52.4`, `faiss-cpu 1.13.2`, `opencv-python 4.11.0`, `scikit-learn 1.5.2`, `Pillow 11.3.0`, `httpx 0.28.1`, `tqdm 4.67.3`, `pytest 9.0.3`
* **Measured Performance**:
  * Stage 1 technical checks: **~95–125 img/s** (CPU)
  * Stage 2–3 SigLIP (`google/siglip-base-patch16-224`, cached locally): **~1.45 s/batch** on GTX 1650 (FP16)
  * Automated test suite (`pytest`): **16/16 passing** (`test_scraper.py`, `test_evaluate.py`, `test_observer.py`)

---

## 7. Efficiency Monitoring Framework

Efficiency is tracked across **3 layers** so speed, compute, and dataset quality improve together:

| Layer | Core Efficiency KPIs | Goal Direction |
| --- | --- | --- |
| **1. Acquisition (`scraper.py`)** | **Effective Yield** (`kept_after_eval / candidates_fetched`), `images/sec`, provider ROI, pre-download domain blocks via `--policy`, HTTP error/retry rate | Yield ↑, wasted bandwidth ↓ |
| **2. Compute (`evaluate.py`)** | Per-stage latency (`Stage 1 CPU` vs `Stage 2-3 GPU` vs `Stage 4 FAISS`), peak CUDA VRAM (MB), CPU early-exit savings, `seconds / clean kept image` | `sec / clean img` ↓ |
| **3. QC & Learning (`observer.py`)** | **Human Override Rate** (`corrections / reviewed`), `Precision@Keep`, `CV AUC / F1` progression (`v0 → v1 → v2...`), duplicate/junk leakage, downstream CV model mAP/accuracy lift | Override rate ↓, Precision@Keep ↑ |

---

## 8. Standard Operating Workflow

```bash
# ONE-COMMAND AUTONOMOUS BUILD (Topic -> Ready-to-Train Dataset):
python build_dataset.py "your topic" --target 200 --task classification
# (or --task object_detection for YOLO images/labels + data.yaml + pseudo-labels)

# OR STEP-BY-STEP CONTROL:
# 1. Scrape (optionally guided by learned Observer policy)
python scraper.py "auto rickshaw" -c 500 -d ./data/rickshaw -t 30 --min-width 300 --convert jpg --policy .observer_state/learned_policy.json

# 2. Evaluate, deduplicate, score with SigLIP + Observer, export & build report.html
python evaluate.py ./data/rickshaw --max-keep 250 --export ./data/rickshaw_curated

# 3a. Teach via report.html (Sort: Most Uncertain -> Keep/Reject -> Export feedback.json)
python observer.py feedback ./feedback.json

# 3b. OR teach via File Explorer (delete bad files from keep/, rescue good ones into keep/)
python observer.py observe ./data/rickshaw ./data/rickshaw_curated

# 4. Inspect Observer state, efficiency scorecard, and visual dashboard
python observer.py status
python observer.py metrics
python observer.py dashboard

# 5. Run full test suite
pytest -v
```

---

## 9. Current Status & Next Planned Enhancements

### Implemented & Verified
- [x] One-command autonomous dataset builder (`build_dataset.py`) with multi-angle query expansion, adaptive over-fetching & multi-round refill, diversity selection, train/val/test splitting, task-native exports (`ImageFolder` & YOLO `data.yaml` + pseudo-labels), and `dataset_card.md`
- [x] Async multi-source scraper (`Bing`, `Openverse`, `Wikimedia`) with streaming, Pillow validation, SHA-256 dedupe, atomic writes, resume, `--policy` support, and `scrape_stats.json` telemetry
- [x] 5-stage quality evaluation pipeline (`technical.py`, `detectors.py`, `semantic.py`, `recipes.py`, `report.py`, `evaluate.py`) with generic YAML curation recipes (`configs/general.yaml`, `classification.yaml`, `object_detection.yaml`), OpenCV text/corner-watermark detection, opt-in YOLO-World object presence + bounding-box checks, CPU early-exit, per-stage timings, peak CUDA VRAM tracking, and interactive **2D Embedding Map** in `report.html`
- [x] Continuous-learning Observer (`curator/observer.py`, `observer.py`) with SQLite + FP16 embedding memory, UI feedback & folder-diff ingestion, CV-gated hybrid retraining, active-learning uncertainty, 4-layer drift detection (query-scoped scalar, KS/PSI distribution, SigLIP centroid shift, concept drift), and scraping policy export
- [x] 3-layer efficiency monitoring (`observer.py metrics` CLI scorecard + `curator/dashboard.py` standalone `efficiency_dashboard.html` with interactive SVG time-series charts)
- [x] RabbitMQ + Redis distributed worker layer (`docker-compose.yml`, `distributed/broker.py`, `dlq.py`, `state.py`, `storage.py`, `workers.py`, `submit.py`) with Publisher Confirms, manual ACK/NACK, tiered fixed-TTL retry queues (`q.retry.1s/5s/30s`), true GPU micro-batching (`consume_batch` + `GPUWorker.handle_batch`), Redis `SET NX` finalize locks, S3/MinIO object storage (`--profile s3`), poison-pill immediate NACK to `q.dlq`, `on_dead_letter` inflight cleanup, DLQ replay CLI, and `--local-sim`
- [x] Safety & Compliance guardrails (`curator/compliance.py`): zero-shot SigLIP NSFW/violence filter, strict `--cc-only` / `--require-license` Creative Commons allowlist, and opt-in `--blur-pii` OpenCV face anonymization on exported splits
- [x] Synthetic Data Generator & 4-Pillar Quality Auditor (`curator/synthetic.py`, `synthetic.py`): physics domain randomization & copy-paste compositing (with YOLO box transforms), Fréchet distance, RBF MMD, Manifold Precision/Recall, C2ST separability AUC, Val-Leakage detection, and interactive Joint Real-vs-Synthetic 2D Embedding Map (`synthetic_audit_report.html`)
- [x] Per-Query Observer Adapters (`observer.py train --query` / `--all-queries` + automatic per-query routing with global fallback)
- [x] Repo polish: MIT `LICENSE`, renamed `ARCHITECTURE.md`, and GitHub Actions CI (`.github/workflows/tests.yml`)
- [x] 35 passing unit & integration tests + live CUDA GTX 1650 smoke verification

### Planned Next (Optional Scale-Out Only)
- [ ] **PostgreSQL + pgvector backend** if scaling Observer history past ~200k samples across >5 concurrent FinalizeWorkers.
- [ ] **Live Docker Compose Smoke Run** (`docker compose --profile s3 up -d`) once deployed on a Docker host.
