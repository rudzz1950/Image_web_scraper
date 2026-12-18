# Autonomous Image Acquisition, Quality Curation & Continuous-Learning Engine

[![Tests](https://github.com/rudzz1950/Image_web_scraper/actions/workflows/tests.yml/badge.svg)](https://github.com/rudzz1950/Image_web_scraper/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

A production-hardened, closed-loop Computer Vision dataset engine that takes you from **Topic → Quantity → Quality → Synthetic Expansion → Continuous Learning → Training-Ready Dataset** — runnable either as a **single-command local CLI** or as a **distributed RabbitMQ + Redis + S3/MinIO pipeline**.

---

## Table of Contents

1. [Why This Exists & Core Use Cases](#1-why-this-exists--core-use-cases)
2. [Complete System Architecture](#2-complete-system-architecture)
3. [Repository Structure](#3-repository-structure)
4. [Deep Dive Into Every Layer](#4-deep-dive-into-every-layer)
   - [Layer 1: Autonomous Topic-to-Dataset Builder (`build_dataset.py`)](#layer-1-autonomous-topic-to-dataset-builder-build_datasetpy)
   - [Layer 2: Async Multi-Source Scraper (`scraper.py` + `providers.py`)](#layer-2-async-multi-source-scraper-scraperpy--providerspy)
   - [Layer 3: 5-Stage Quality, Safety & Compliance Engine (`evaluate.py` + `curator/`)](#layer-3-5-stage-quality-safety--compliance-engine-evaluatepy--curator)
   - [Layer 4: Continuous-Learning Quality Observer & Efficiency Analytics (`observer.py`)](#layer-4-continuous-learning-quality-observer--efficiency-analytics-observerpy)
   - [Layer 5: Distributed Infrastructure (`distributed/` + `docker-compose.yml`)](#layer-5-distributed-infrastructure-distributed--docker-composeyml)
   - [Layer 6: Synthetic Data Generator & 4-Pillar Quality Auditor (`synthetic.py`)](#layer-6-synthetic-data-generator--4-pillar-quality-auditor-syntheticpy)
5. [Algorithmic Inspirations From Best-in-Class OSS](#5-algorithmic-inspirations-from-best-in-class-oss)
6. [Installation & Hardware Requirements](#6-installation--hardware-requirements)
7. [Quick Start & End-to-End Workflows](#7-quick-start--end-to-end-workflows)
8. [Complete CLI Reference](#8-complete-cli-reference)
9. [Running Tests](#9-running-tests)
10. [License & Responsible Use](#10-license--responsible-use)

---

## 1. Why This Exists & Core Use Cases

Raw web-scraped image folders are typically **50–85% unusable** due to broken files, blurry thumbnails, near-duplicate stock photos, off-topic price charts, watermarks, and class/angle collapse. At the same time, static rule thresholds fail to adapt as your dataset requirements evolve.

This repository solves the entire lifecycle in one cohesive system:

| Use Case | How This System Helps | Recommended Entrypoint |
| --- | --- | --- |
| **v0 Model Cold-Start Bootstrapping** | Go from a topic name to a clean, deduplicated, `train/val/test`-split dataset in minutes before field collection begins. | `python build_dataset.py "<topic>" --target 200` |
| **Image Classification Datasets** | Enforces high sharpness, color preservation, strict deduplication, and exports directly into PyTorch / Ultralytics `ImageFolder` (`train/val/test/<class>/`). | `python build_dataset.py "<topic>" --target 300 --task classification` |
| **YOLO Object-Detection Datasets** | Verifies target object presence & bounding-box coverage via **YOLO-World**, writes YOLO `images/` + `labels/` `.txt` pseudo-labels + ready-to-train `data.yaml`. | `python build_dataset.py "<topic>" --target 200 --task object_detection` |
| **Commercial / Privacy-Safe Datasets** | Enforces strict Creative Commons / open-license allowlists (`CC0`, `PDM`, `CC-BY`, `CC-BY-SA`), SigLIP NSFW/violence filtering, and OpenCV PII face blurring. | `python build_dataset.py "<topic>" --target 200 --cc-only --blur-pii` |
| **Curating Real Field / Camera Datasets** | Run `evaluate.py` + `observer.py` on **any existing local folder or S3 bucket** (even without scraping) to clean blur, dupes, outliers, and drift. | `python evaluate.py ./camera_dump --config configs/general.yaml --export ./clean` |
| **Synthetic Expansion & Sim-to-Real Auditing** | Generate physics domain-randomized or copy-paste synthetic images (+ YOLO labels) and audit realism, coverage, C2ST separability, and val-leakage against real data. | `python synthetic.py generate ...` & `python synthetic.py audit ...` |
| **Multi-Node Team Pipelines (10k–100k+ Images)** | Decouple IO scraping, CPU hygiene, **warm persistent micro-batched GPU inference**, and Observer finalization across machines using RabbitMQ + Redis + S3/MinIO. | `docker compose --profile s3 up -d` + `python -m distributed.submit ...` |

---

## 2. Complete System Architecture

### 2.1 Closed-Loop Acquisition, Curation & Continuous Learning

```mermaid
flowchart LR
    T["Topic + Target\nbuild_dataset.py / submit.py"] --> A

    subgraph A["1. Acquisition (Quantity)"]
        P["providers.py\nBing · Openverse · Wikimedia"] --> S["scraper.py\nAsync httpx · Pillow · SHA-256 · --cc-only"]
        S --> RAW["raw/ + manifest.jsonl\n+ scrape_stats.json"]
    end

    subgraph B["2. Quality, Safety & Compliance (5 Stages)"]
        RAW --> C1["Stage 1 (CPU): technical.py + detectors.py\nBlur · Exposure · Entropy · dHash · OpenCV Watermark"]
        C1 -->|CPU Early-Exit| C2["Stage 2-3 (GPU): semantic.py + compliance.py\nSigLIP Relevance · Aesthetics · Junk · NSFW Safety"]
        C2 --> C3["Stage 4: FAISS Dedupe · kNN Outliers · 2D Map ·\nYOLO-World Boxes · Diversity Coreset · PII Blur"]
    end

    subgraph C["3. Audit & Training Export"]
        C3 --> OUT["dataset/ (train/val/test)\nImageFolder or YOLO + data.yaml\ndataset_card.md · eval/report.html"]
    end

    subgraph D["4. Continuous-Learning Observer"]
        C3 --> OBS["observer.py / .observer_state/observer.db\n4-Layer Drift · Hybrid CV Learner ·\nMetrics & efficiency_dashboard.html"]
        OUT -. "report.html Keep/Reject clicks OR\nFile Explorer folder diff" .-> OBS
        OBS -- "Active Model vN +\nActive Learning Uncertainty" --> C3
        OBS -- "learned_policy.json\n(Blocked Hosts + Provider Priority)" --> S
    end
```

### 2.2 Distributed RabbitMQ + Redis + S3/MinIO Pipeline

```mermaid
flowchart LR
    SUB["distributed.submit\n(Job Submitter)"] --> EX{{"RabbitMQ\ncurator.events (topic)"}}

    EX -->|scrape.query| Q1["q.scrape.queries"]
    Q1 --> W1["ScrapeWorker (N)\nasync httpx + rate limits"]
    W1 -->|put_bytes| ST[("ObjectStorage\nLocal / NFS / S3 / MinIO")]
    W1 -->|eval.technical| Q2["q.eval.technical"]

    Q2 --> W2["TechnicalWorker (M)\nStage 1 CPU + OpenCV"]
    W2 -->|early-exit junk| Q4["q.observer.finalize"]
    W2 -->|eval.gpu| Q3["q.eval.gpu"]

    Q3 --> W3["Warm GPUWorker\nMicro-Batched SigLIP + YOLO-World"]
    W3 -->|observer.finalize| Q4

    Q4 --> W4["FinalizeWorker\nRedis SET NX Lock · FAISS · Drift · Export"]
    W4 -.->|kept < target: Refill Round| Q1
    W4 --> DB[("observer.db")]

    R[("Redis\nDedupe · Rate Limits ·\nEmb Cache · Policy · Inflight")]
    W1 <--> R
    W2 <--> R
    W3 <--> R
    W4 <--> R

    EX -. "Transient Failures\n(zero HoL blocking)" .-> RT["curator.retry (headers)\nq.retry.1s / 5s / 30s"]
    RT -. "TTL expires -> return" .-> EX
    EX -. "Poison Pills / Max Retries\nNACK(requeue=False)" .-> DLQ["curator.dlx -> q.dlq\n(distributed.dlq replay)"]
```

---

## 3. Repository Structure

```text
Image_web_scraper/
├── build_dataset.py              # One-command autonomous topic -> scrape -> evaluate -> refill -> split -> export
├── synthetic.py                  # Synthetic data generator (augment / copypaste) & 4-pillar Real-vs-Synthetic auditor CLI
├── scraper.py                    # Async multi-source CLI downloader (100% backwards-compatible with v1 flags)
├── providers.py                  # Async paginated search providers: BingProvider, OpenverseProvider, WikimediaProvider
├── evaluate.py                   # 5-stage dataset quality evaluator, triager, compliance enforcer & exporter CLI
├── observer.py                   # Continuous-learning Observer CLI (status, feedback, observe, train, policy, metrics, dashboard)
├── curator/
│   ├── __init__.py               # Public module exports
│   ├── technical.py              # Stage 1: CleanVision-style [0,1] technical metrics & 64-bit dHash
│   ├── detectors.py              # OpenCV Sobel/morphological text & corner-watermark detector + YOLO-World object checker
│   ├── compliance.py             # Safety prompts (NSFW/violence), CC/open-license allowlist, OpenCV PII face blur
│   ├── semantic.py               # Stages 2-4: SigLIP/CLIP scoring, FAISS graph dedupe, kNN outliers, K-Means diversity, 2D map
│   ├── recipes.py                # Data-Juicer-style YAML recipe loader & --dump-config exporter
│   ├── report.py                 # Stage 5: Zero-CDN interactive report.html (Gallery, Clusters, 2D Embedding Map, BBoxes, Feedback)
│   ├── observer.py               # SQLite + FP16 embedding memory, 4-layer drift, global + per-query CV learners, 3-layer metrics
│   ├── synthetic.py              # Physics/copy-paste synthetic generator & 4-pillar auditor (Fréchet, MMD, Realism/Recall, C2ST)
│   └── dashboard.py              # Zero-CDN interactive efficiency_dashboard.html (SVG time-series charts)
├── configs/
│   ├── general.yaml              # Generic balanced curation preset
│   ├── classification.yaml       # High-sharpness, color-preserving classification preset
│   └── object_detection.yaml     # Generic object-detection preset (enables YOLO-World bounding-box check)
├── distributed/
│   ├── __init__.py               # Distributed package exports
│   ├── config.py                 # RabbitMQ exchanges/queues/retry tiers & Redis/S3 settings
│   ├── state.py                  # RedisStateStore + InMemoryStateStore (dedupe, rate limit, SET NX lock, policy, emb cache, inflight)
│   ├── storage.py                # ObjectStorage abstraction: LocalStorage + S3Storage (AWS S3 / MinIO / Cloudflare R2 via boto3)
│   ├── broker.py                 # RabbitMQBroker (Publisher Confirms, tiered q.retry.1s/5s/30s, consume_batch, poison-pill NACK)
│   ├── workers.py                # Decoupled ScrapeWorker, TechnicalWorker, Micro-Batched GPUWorker, Locked FinalizeWorker
│   ├── submit.py                 # Job submitter, live Redis progress monitor & zero-Docker --local-sim runner
│   └── dlq.py                    # Dead-Letter Queue CLI (list, replay, purge)
├── docker-compose.yml            # RabbitMQ (:5672 / UI :15672) + Redis (:6379) + optional MinIO S3 (--profile s3)
├── tests/
│   ├── test_scraper.py           # 7 tests: filename safety, CLI compat, provider parsing, Pillow validation & resume
│   ├── test_evaluate.py          # 5 tests: technical hygiene, dHash, FAISS dedupe/outliers, diversity & end-to-end eval
│   ├── test_observer.py          # 5 tests: CV-gated learning, folder-diff, policy blocklist, telemetry & dashboard
│   ├── test_upgrades.py          # 4 tests: 4-layer drift (KS/PSI/SigLIP/concept), YAML recipes, watermark detector & 2D map
│   ├── test_build_dataset.py     # 3 tests: query expansion, ImageFolder/YOLO exports & multi-round adaptive refill
│   ├── test_distributed.py       # 4 tests: ACK/NACK, poison-pill immediate DLQ, DLQ replay & 4-worker distributed flow
│   ├── test_production_hardening.py # 4 tests: tiered TTL retry queues, GPU micro-batching, Redis lock, S3 & compliance
│   └── test_synthetic.py         # 3 tests: augment/copypaste generator, 4-pillar synthetic audit & per-query Observer adapters
├── .github/workflows/tests.yml   # GitHub Actions CI running pytest across Python 3.10 & 3.11
├── LICENSE                       # MIT License
├── requirements.txt              # Core, ML/CV, and distributed dependencies
├── commands.txt                  # Preserved example command notes
├── ARCHITECTURE.md               # Living internal engineering architecture & design notes
└── README.md                     # Complete documentation (this file)
```

---

## 4. Deep Dive Into Every Layer

### Layer 1: Autonomous Topic-to-Dataset Builder (`build_dataset.py`)
Pass a single topic and target size; `build_dataset.py` orchestrates the entire pipeline automatically:
* **Multi-Angle Query Expansion**: Generates generic, domain-agnostic sub-queries across up to 3 rounds (`<topic>`, `<topic> photo`, `<topic> close up` → `real life`, `outdoor`, `different angles`, `side view` → `natural lighting`, `detailed photo`, `top view`) plus optional `--extra-queries`.
* **Adaptive Over-Fetching & Iterative Refill**: Uses the Observer's historical `keep_rate` to estimate an over-fetch multiplier, runs `scraper.py` (with `learned_policy.json`) + `evaluate.py`, and automatically triggers refill rounds if `kept < target`.
* **Diversity-Balanced Selection & Splits**: Caps cleanly to `--target` using spatial/visual diversity binning, splits into `train/val/test` (default `80/10/10`, configurable via `--split`), and exports in task-native layouts:
  * `classification`: `dataset/{train,val,test}/<class_slug>/...` (PyTorch `ImageFolder` / Ultralytics classify ready).
  * `object_detection`: `dataset/{images,labels}/{train,val,test}/...` + `data.yaml` + YOLO-format `.txt` pseudo-labels from YOLO-World.
  * `general`: `dataset/{train,val,test}/...` + `dataset_manifest.jsonl`.
* **Complete Deliverables**: Generates `dataset_card.md` (yield, score stats, queries, source attribution, licenses), `eval/report.html`, and `efficiency_dashboard.html`.

### Layer 2: Async Multi-Source Scraper (`scraper.py` + `providers.py`)
* **Pluggable Providers (`--source auto`)**: Queries **Bing Images** (`bing`), **Openverse** Creative Commons API (`openverse`), and **Wikimedia Commons** MediaWiki API (`wikimedia`) with pagination ceilings and HTTP 429 handling (zero infinite loops).
* **Async Streaming (`httpx` + `asyncio`)**: Connection pooling, connect/read timeouts, per-file byte limits (`--max-size-mb`), jittered exponential backoff retries on transient HTTP codes (`429, 500, 502, 503, 504`), and instant cancellation once `saved == count`.
* **Pillow Verification & Preprocessing**: Verifies every downloaded image in memory (`Image.verify()`), auto-orients EXIF rotation, enforces `--min-width`/`--min-height`/`--formats`, supports `--convert jpg|png|webp` (compositing alpha over white cleanly for JPEG) and `--resize WxH`.
* **Atomic Writes, Resume & Telemetry**: Windows-safe filename sanitization (`<slug>_<sha256[:12]>.<ext>`), atomic temp-file replacement, automatic URL + SHA-256 resume via `manifest.jsonl`, `--policy` host blocking, `--cc-only` license filtering, and `scrape_stats.json` export.

### Layer 3: 5-Stage Quality, Safety & Compliance Engine (`evaluate.py` + `curator/`)
1. **Stage 1 — Technical Hygiene & Watermark Detection (CPU, ~95–125 img/s)**:
   * Normalized `[0, 1]` scores for `resolution`, `aspect_ratio`, scale-normalized Laplacian `sharpness` (long side normalized to 512px for resolution invariance), `exposure` & clipping, Shannon `information` entropy, JPEG/WebP `bpp` compression, grayscale flag, and 64-bit `dHash`.
   * **OpenCV Text & Corner-Watermark Detector** (`curator/detectors.py`): Separates tophat/blackhat horizontal Sobel stroke gradients + morphological text-line grouping to catch promotional text banners and stock watermark strips (~2 ms/img on CPU).
   * **CPU Early-Exit**: Corrupt and blank/`low_information` images skip GPU inference completely.
2. **Stage 2–3 — SigLIP Semantic & Safety Scoring (GPU FP16 / CPU)**:
   * Single batched pass of `google/siglip-base-patch16-224` (auto-FP16 on CUDA, `use_fast=True`) reused for:
     * **Query Relevance**: prompt ensemble (`"a clear real photograph of <q>"`, `"a photo of <q>"`, `"<q>"`) blended with calibrated SigLIP sigmoid scores.
     * **CLIP-IQA Visual Quality**: calibrated photo quality contrast pair (`aesthetic_score`).
     * **Junk / Non-Photo Detection**: zero-shot negative prompts (`text_graphic`, `watermark`, `illustration`, `collage`).
     * **Safety Filter** (`curator/compliance.py`): zero-shot `nsfw_explicit` and `graphic_violence` screening (`< 1 ms` extra cost, hard-rejecting `unsafe_content`).
3. **Stage 4 — Graph Dedupe, Outliers, Diversity & Object Presence**:
   * **FAISS + `dHash` Connected-Component Deduplication**: Builds a cosine similarity graph (`faiss.IndexFlatIP`, default `>= 0.92`) unioned with `dHash` Hamming (`<= 6`), groups full transitive clusters, and keeps only the single highest-quality winner per cluster.
   * **kNN Outlier Detection & Uniqueness**: MAD-based cutoff on mean cosine similarity to top-*k* non-duplicate neighbors (`semantic_outlier`) + `uniqueness_score`.
   * **Cluster-Balanced Diversity (`--max-keep N`)**: `MiniBatchKMeans` clustering with round-robin selection across visual clusters to prevent studio-angle collapse.
   * **Opt-In YOLO-World Object Verification (`--check-objects`)**: Runs `ultralytics.YOLOWorld` (`yolov8s-worldv2.pt`) on non-duplicate images to validate target bounding-box presence (`object_missing`) and frame area (`object_too_small`/`object_too_large`).
   * **Compliance Guardrails**: Strict `--require-license` allowlist (`CC0`, `PDM`, `CC-BY`, `CC-BY-SA`; blocks `by-nc`, `by-nd`, unspecified) and `--blur-pii` OpenCV Haar-cascade face anonymization on exported copies.
4. **Stage 5 — Interactive Visual Audit (`report.html`) & YAML Recipes (`configs/*.yaml`)**:
   * Zero-CDN offline `report.html` with KPI cards, quality histogram, clickable issue filters, sortable **Gallery**, side-by-side **Duplicate Clusters** (`WINNER` vs `DROPPED`), interactive **2D Embedding Map** (PCA/UMAP scatter plot with hover thumbnail previews), YOLO bounding-box modal overlays, drift banner, and one-click `✓ Keep` / `✗ Reject` review buttons exporting `feedback.json`.
   * Generic YAML presets (`configs/general.yaml`, `configs/classification.yaml`, `configs/object_detection.yaml`) via `--config` (explicit CLI flags override YAML) and `--dump-config`.

### Layer 4: Continuous-Learning Quality Observer & Efficiency Analytics (`observer.py`)
* **Persistent Memory (`.observer_state/observer.db`)**: Auto-migrated SQLite database storing `runs` (counts, timings, peak CUDA VRAM, early-exit saves, scrape telemetry), `samples` (14-dim feature vectors, domain/provider, FP16 SigLIP embeddings, human labels), and `model_history`.
* **Two Zero-Friction Feedback Loops**:
  1. **Explicit UI Feedback**: Click `✓ Keep` / `✗ Reject` in `report.html` (sort by *Most Uncertain* for active learning) → Export `feedback.json` → `python observer.py feedback ./feedback.json`.
  2. **Implicit File Explorer Folder Diff**: Simply delete bad images from `keep/` or move good ones into `keep/`, then run `python observer.py observe <eval_dir> <curated_dir>` — the Observer diffs the folder against `eval_manifest.jsonl` and infers every label automatically.
* **CV-Gated Hybrid Retraining (`train()`) & Per-Query Adapters**: Trains a regularized `LogisticRegression` on tabular quality metrics + PCA-compressed SigLIP embeddings with Stratified K-Fold CV, optimizes the keep threshold for target precision (`0.85`), and **only promotes a new version when CV AUC clears quality gates**. Supports both a global model (`learned_model.pkl`) and specialized **per-query adapters** (`train --query "<q>"` or `train --all-queries`) that automatically activate for matching queries and fall back to the global model for unseen topics.
* **4-Layer Drift Detection**:
  1. **Query-Scoped Scalar Drift**: tracks `keep_rate`, `duplicate_rate`, `avg_quality`, and `avg_relevance` against the same query's rolling 20-run baseline (falling back to global).
  2. **Distribution Drift**: Population Stability Index (`PSI >= 0.25`) + `scipy.stats.ks_2samp` (`KS >= 0.30, p < 0.01`) on `quality_score` and `relevance_score`.
  3. **Visual / Embedding Covariate Drift**: SigLIP centroid cosine shift (`>= 0.12`) against same-query historical embeddings.
  4. **Concept Drift**: detects rising human override rates (`+15% pts` and `>= 20%`) on recent vs. earlier labeled samples and prompts retraining.
* **Closed-Loop Scraping Policy**: Exports `.observer_state/learned_policy.json` (Bayesian-smoothed host blocklist & ranked providers) back into `scraper.py --policy` and live Redis workers.
* **3-Layer Efficiency Monitoring**:
  * `python observer.py metrics` — CLI scorecard covering Acquisition (effective yield, policy-blocked URLs), Compute (`sec/clean_img`, stage latency breakdown, peak VRAM, early-exit skips), and QC Learning (`v0` rules vs. active Observer `Precision@Keep`, `Override Rate`, `CV AUC/F1`).
  * `python observer.py dashboard` — Generates standalone offline `efficiency_dashboard.html` with interactive inline SVG time-series charts.

### Layer 5: Distributed Infrastructure (`distributed/` + `docker-compose.yml`)
* **Complete RabbitMQ ACK / NACK Guarantees (`distributed/broker.py`)**:
  * **Publisher Confirms (`confirm_delivery()` + `mandatory=True`)** on durable `curator.events` topic exchange.
  * **Manual Consumer ACK (`auto_ack=False`)**: messages are ACKed only after processing succeeds.
  * **Tiered Fixed-TTL Retry Queues (`q.retry.1s`, `q.retry.5s`, `q.retry.30s`)** via a `headers` exchange (`curator.retry`) preserving original routing keys — zero head-of-line blocking and zero worker `time.sleep()`.
  * **Poison-Pill Immediate NACK**: malformed JSON, `KeyError`, `ValueError`, `FileNotFoundError`, or `NonRetryableError` bypass retries and NACK (`requeue=False`) directly to `curator.dlx` → `q.dlq`.
  * **In-Flight Safety (`on_dead_letter`)**: permanently NACKed messages decrement atomic job `inflight` counters so a poison pill never stalls a job.
  * **DLQ CLI (`distributed/dlq.py`)**: `list` (non-destructive peek), `replay` (with `--routing-key` filter & retry reset), and `purge --yes`.
* **True GPU Micro-Batching (`consume_batch` + `GPUWorker.handle_batch`)**: Keeps SigLIP + YOLO-World warm in VRAM across jobs (eliminating ~25s cold-load overhead), drains up to `16` queued images within `150ms` into a single batched CUDA forward pass, checks Redis embedding cache first, and individually ACKs/retries/NACKs per item.
* **Redis Shared State (`distributed/state.py`)**: Atomic `inflight` termination counters, `SET NX EX` distributed locks on `FinalizeWorker`, URL & SHA-256 deduplication sets, shared provider rate limiter, live policy mirror, FP16 embedding cache, and live progress counters.
* **Multi-Node Storage (`distributed/storage.py`)**: `LocalStorage` (default) or `S3Storage` (`boto3` for AWS S3, MinIO, or Cloudflare R2) with optional MinIO service via `docker compose --profile s3 up -d`.

### Layer 6: Synthetic Data Generator & 4-Pillar Quality Auditor (`synthetic.py`)
* **Local Synthetic Generation (`synthetic.py generate`)**:
  * `augment` mode: physics-based domain randomization (exposure/contrast/saturation jitter, warm/cool color temperature shifts, directional shadows, atmospheric haze, motion blur/defocus, sensor noise, horizontal flips) that transforms YOLO bounding boxes cleanly when `--labels-dir` is supplied.
  * `copypaste` mode: extracts foreground objects (from YOLO boxes or central crops with feathered alpha edges) and composites onto randomized real or procedural backgrounds with scale/lighting jitter and exact regenerated YOLO labels.
* **4-Pillar Real-vs-Synthetic Quality Audit (`synthetic.py audit`)**:
  1. **Fidelity / Sim-to-Real Gap**: **Fréchet Embedding Distance** (FID-style in SigLIP space) + multi-scale **RBF-Kernel MMD** (CMMD-style).
  2. **Manifold Realism & Coverage *(Kynkäänniemi et al.)***: kNN **Manifold Precision** (detects uncanny/off-manifold renders) and **Manifold Recall** (detects mode collapse).
  3. **C2ST Separability**: 5-fold CV `LogisticRegression` ROC-AUC (`real=1` vs. `synthetic=0`) measuring how easily a classifier distinguishes synthetic from real.
  4. **Integrity Checks**: **Real-Val Leakage** (`max_cosine >= 0.94`) and **Intra-Synthetic Mode-Collapse Duplicate Rate**.
  * Outputs `synthetic_audit.json` (`PASS` / `WARN` / `FAIL` + actionable diagnostics) and a zero-CDN **`synthetic_audit_report.html`** featuring an interactive **Joint Real-vs-Synthetic 2D Embedding Map**.

---

## 5. Algorithmic Inspirations From Best-in-Class OSS

All modules are clean-room Python implementations inspired by proven ideas across leading open-source data-centric AI ecosystems:

| Ecosystem | Concept Adopted | Implementation |
| --- | --- | --- |
| **CleanVision** | Normalized `[0, 1]` technical quality scores, boolean issue flags, `dHash` | `curator/technical.py` |
| **fastdup** | FAISS connected-component duplicate graphs (keep best winner), kNN outlier detection, cluster galleries | `curator/semantic.py`, `curator/report.py` |
| **DataComp / Data-Juicer** | Staged cheap→expensive funnel, SigLIP prompt ensembling, negative junk/safety prompts, YAML curation recipes | `curator/semantic.py`, `curator/recipes.py`, `configs/*.yaml` |
| **NVIDIA NeMo Curator / Lightly** | Batched FP16 GPU embedding reuse + cluster-balanced diversity coreset (`SemDeDup`) | `curator/semantic.py`, `distributed/workers.py` |
| **FiftyOne** | Uniqueness scoring, interactive visual filtering, 2D embedding scatter map, human-in-the-loop review | `curator/report.py` |
| **imagededup** | Combined perceptual hashing (`dHash`) + deep embedding cosine deduplication | `curator/technical.py`, `curator/semantic.py` |

---

## 6. Installation & Hardware Requirements

* **Python**: 3.10+
* **GPU (Recommended)**: Any CUDA GPU with `>= 4 GB` VRAM (verified end-to-end on an **NVIDIA GeForce GTX 1650 4 GB** running FP16 SigLIP at ~1 GB peak VRAM). Full CPU-only mode is also supported via `--no-semantic` or `--device cpu`.
* **Optional Distributed Stack**: Docker + Docker Compose (or any hosted RabbitMQ + Redis + S3/MinIO endpoints via `RABBITMQ_URL`, `REDIS_URL`, `S3_BUCKET`, `S3_ENDPOINT_URL`).

```bash
git clone https://github.com/rudzz1950/Image_web_scraper.git
cd Image_web_scraper
pip install -r requirements.txt
```

---

## 7. Quick Start & End-to-End Workflows

### A. One-Command Autonomous Dataset Build (Recommended)

```bash
# General dataset (100 clean, diverse images split 80/10/10)
python build_dataset.py "solar panels" --target 100

# Classification dataset (PyTorch/Ultralytics ImageFolder: train/val/test/<class>/)
python build_dataset.py "peppermint leaves" --target 300 --task classification

# Object-detection dataset (YOLO images/labels + data.yaml + YOLO-World pseudo-labels)
python build_dataset.py "traffic cone" --target 200 --task object_detection

# Commercial-safe & privacy-safe dataset (CC license allowlist + PII face blurring)
python build_dataset.py "street scene" --target 200 --cc-only --blur-pii
```

### B. Step-by-Step Control + Continuous-Learning Loop

```bash
# 1. Scrape raw candidates (guided by Observer's learned host/provider policy)
python scraper.py "auto rickshaw" -c 500 -d ./data/raw -t 30 --min-width 300 --convert jpg --policy .observer_state/learned_policy.json

# 2. Evaluate, deduplicate, score with SigLIP + Observer, export & build report.html
python evaluate.py ./data/raw --config configs/object_detection.yaml --max-keep 250 --export ./data/curated

# 3a. Teach Observer from report.html (click Keep/Reject -> Export feedback.json)
python observer.py feedback ./feedback.json

# 3b. OR teach Observer from File Explorer (delete bad files from keep/, rescue good ones into keep/)
python observer.py observe ./data/raw ./data/curated

# 4. Monitor learning progress & 3-layer efficiency
python observer.py status
python observer.py metrics
python observer.py dashboard
```

### C. Distributed Mode (RabbitMQ + Redis + Optional MinIO S3)

```bash
# 1. Start RabbitMQ (:5672 / UI :15672) + Redis (:6379) [+ MinIO S3 :9000 with --profile s3]
docker compose up -d
# docker compose --profile s3 up -d

# 2. Start decoupled worker processes (scale scrape/technical horizontally, 1 warm gpu worker per GPU)
python -m distributed.workers scrape
python -m distributed.workers technical
python -m distributed.workers gpu
python -m distributed.workers finalize

# 3. Submit any topic and stream live progress from Redis
python -m distributed.submit "solar panels" --target 200 --task classification

# 4. Test the full 4-worker distributed topology locally with ZERO Docker required:
python -m distributed.submit "solar panels" --target 10 --task classification --local-sim

# 5. Inspect or replay Dead-Letter Queue (q.dlq) messages
python -m distributed.dlq list --limit 20
python -m distributed.dlq replay --routing-key eval.gpu
```

### D. Synthetic Data Generation & 4-Pillar Quality Auditing (`synthetic.py`)

```bash
# 1a. Generate physics domain-randomized synthetic images (preserving YOLO bounding boxes if provided)
python synthetic.py generate ./datasets/topic/dataset/train -o ./synth_aug --count 100 --mode augment

# 1b. OR generate Copy-Paste composited scenes onto diverse backgrounds (regenerating exact YOLO boxes)
python synthetic.py generate ./datasets/topic/dataset/images/train --labels-dir ./datasets/topic/dataset/labels/train -o ./synth_cp --count 100 --mode copypaste

# 2. Audit synthetic quality against a 100% REAL validation set (Fréchet, CMMD, Realism, Recall, C2ST, Leakage + Joint 2D Map)
python synthetic.py audit ./datasets/topic/dataset/val ./synth_aug -o ./synth_audit
```

---

## 8. Complete CLI Reference

### `build_dataset.py`
| Flag | Description | Default |
| --- | --- | --- |
| `topic` | Target topic/class phrase | Required |
| `-n, --target` | Target number of clean, unique final images | `100` |
| `--task` | `general`, `classification`, or `object_detection` | `general` |
| `-o, --output` | Output workspace directory | `./datasets/<topic>` |
| `--config` | Custom YAML recipe overriding `--task` preset | Task preset |
| `--extra-queries` | Comma-separated synonym queries for broader diversity | None |
| `--split` / `--no-split` | Train/val/test ratio (e.g. `80/10/10`) or disable splitting | `80/10/10` |
| `--max-rounds` | Max adaptive scrape+evaluate refill rounds | `3` |
| `--cc-only` | Strict Creative Commons / open-license mode | Off |
| `--blur-pii` | Blur detected faces in exported training splits | Off |
| `--no-semantic` | Fast CPU-only curation (skip SigLIP) | Off |

### `scraper.py` *(100% v1 flag-compatible)*
| Flag | Description | Default |
| --- | --- | --- |
| `keyword` | Search phrase (quotes optional) | Required |
| `-c, --count` | Target number of valid images to save | `10` |
| `-d, --directory` | Output directory | `~/Downloads/image-scraper/<query>` |
| `-t, --threads, --concurrency` | Max concurrent async downloads | `16` |
| `-s, --source` | `auto`, `all`, `bing`, `openverse`, `wikimedia`, or comma-separated | `auto` |
| `--min-width` / `--min-height` | Minimum image dimensions in pixels | `0` |
| `--formats` | Allowed formats (`jpg,png,webp,bmp,gif`) | All common |
| `--convert` / `--resize` | Convert to `jpg`/`png`/`webp`; resize within `WxH` | Off |
| `--policy` | Path to Observer's `learned_policy.json` | None |
| `--cc-only` | Restrict to CC providers & enforce license allowlist | Off |
| `--no-dedupe` / `--no-resume` | Disable SHA-256 dedupe or `manifest.jsonl` resume | Enabled |

### `evaluate.py`
| Flag | Description | Default |
| --- | --- | --- |
| `input_dir` | Image folder (auto-loads `manifest.jsonl` & `scrape_stats.json`) | Required |
| `--config` / `--dump-config` | Load YAML curation recipe / export effective config to YAML | None |
| `-q, --query` | Target concept for SigLIP & YOLO-World | Auto-inferred |
| `-e, --export` / `--flat-export` | Export `keep/review/reject` folders (or flat `keep` only) | None |
| `--export-mode` | `copy`, `hardlink`, or `symlink` | `copy` |
| `--dedupe-threshold` | FAISS cosine similarity cutoff for near-duplicates | `0.92` |
| `--min-relevance` / `--max-junk-prob` | SigLIP alignment & junk thresholds | `0.35` / `0.62` |
| `--max-watermark-score` | OpenCV text/watermark threshold (`--no-text-watermark` to disable) | `0.55` |
| `--check-objects` / `--object-classes` | Enable YOLO-World bounding-box verification | Off |
| `--no-safety-filter` / `--max-unsafe-prob` | SigLIP NSFW/violence safety filter controls | Enabled (`0.65`) |
| `--require-license` / `--allowed-licenses` | Enforce Creative Commons / open-license allowlist | Off |
| `--blur-pii` | Blur human faces on exported `keep` images | Off |
| `--max-keep` | Cluster-balanced diversity coreset cap | None |
| `--observer-dir` / `--no-observer` | Observer state path / stateless mode | `.observer_state` |

### `observer.py`
* `python observer.py status [--json]` — Runs observed, label counts, active model CV metrics, learned weights, provider yield.
* `python observer.py feedback <feedback.json>` — Ingest `report.html` feedback and trigger CV-gated retraining.
* `python observer.py observe <eval_dir> <curated_dir> [--flat]` — Infer labels from File Explorer edits and retrain.
* `python observer.py train [--query "<q>" | --all-queries] [--min-labels 12] [--target-precision 0.85]` — Run CV-gated retraining for the global model and/or per-query adapters.
* `python observer.py policy` — Export and print `learned_policy.json`.
* `python observer.py metrics [--json]` — Print the 3-layer efficiency scorecard.
* `python observer.py dashboard [-o efficiency_dashboard.html]` — Generate offline SVG efficiency dashboard.

### `synthetic.py`
* `python synthetic.py generate <source_dir> -o <out_dir> [-n 50] [--mode augment|copypaste] [--labels-dir <dir>] [--backgrounds-dir <dir>] [--strength 0.7]` — Generate synthetic images (+ transformed/regenerated YOLO labels).
* `python synthetic.py audit <real_dir> <synth_dir> [-o <out_dir>] [--no-semantic] [--leakage-threshold 0.94] [--json]` — Run 4-pillar real-vs-synthetic quality audit and write `synthetic_audit_report.html`.

### `distributed.*`
* `python -m distributed.workers <scrape|technical|gpu|finalize>` — Run any horizontally scalable worker role (`--rabbitmq-url`, `--redis-url`, `--device`).
* `python -m distributed.submit "<topic>" -n <target> [--task general|classification|object_detection] [--local-sim]` — Submit a job and stream live Redis progress (or run locally in threads with `--local-sim`).
* `python -m distributed.dlq <list|replay|purge>` — Inspect, selectively replay (`--routing-key`), or purge (`--yes`) dead-lettered messages in `q.dlq`.

---

## 9. Running Tests

The repository includes **35 unit and integration tests** (run automatically via GitHub Actions CI in `.github/workflows/tests.yml`) covering all layers (scraper, technical/semantic curation, 4-layer drift, YAML recipes, autonomous multi-round builder, synthetic generator & 4-pillar auditor, per-query Observer adapters, RabbitMQ ACK/NACK/tiered-retries/DLQ, GPU micro-batching, Redis locks, S3 storage, and compliance):

```bash
pytest -v
```

---

## 10. License & Responsible Use

Open source under the **MIT License**. Always respect source terms of service, copyright laws, and image licenses (use `--cc-only` / `--require-license` for Creative Commons datasets and `--blur-pii` when human faces may appear in training imagery).
