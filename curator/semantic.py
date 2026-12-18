"""Stages 2-4: SigLIP/CLIP semantic scoring, FAISS graph dedupe, kNN outliers, and diversity."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from curator.compliance import SAFE_PHOTO_ANCHOR, UNSAFE_PROMPTS
from curator.technical import hamming_distance

logger = logging.getLogger("image_curator.semantic")

DEFAULT_MODEL_ID = "google/siglip-base-patch16-224"

JUNK_PROMPTS: dict[str, str] = {
    "text_graphic": "a screenshot, price table, chart, document, or graphic with lots of text",
    "watermark": "a stock photo covered in watermarks, logos, or copyright text",
    "illustration": "a cartoon drawing, clip art, vector illustration, or sketch",
    "collage": "a collage of multiple photos with borders and text banners",
}

CLEAN_PHOTO_ANCHOR = "a clean real photograph taken with a camera without text or watermarks"
QUALITY_POS_PROMPT = "a sharp, well-composed, high-resolution real photograph"
QUALITY_NEG_PROMPT = "a blurry, noisy, pixelated, poorly lit, low-quality bad photo"
UNRELATED_ANCHOR = "a random unrelated background, blank graphic, or off-topic object"


@dataclass
class SemanticConfig:
    """Configuration for semantic scoring, FAISS deduplication, and diversity selection."""

    model_id: str = DEFAULT_MODEL_ID
    device: str = "auto"  # auto | cuda | cpu
    batch_size: int = 16
    dedupe_threshold: float = 0.92
    phash_threshold: int = 6
    min_relevance: float = 0.35
    max_junk_prob: float = 0.62
    outlier_z: float = 2.6
    min_knn_similarity: float = 0.42


@dataclass
class SemanticMetrics:
    """Per-image semantic, clustering, and outlier metrics."""

    relevance_score: float | None = None
    raw_query_cosine: float | None = None
    aesthetic_score: float | None = None
    junk_score: float | None = None
    junk_label: str = ""
    unsafe_score: float | None = None
    unsafe_label: str = ""
    knn_similarity: float | None = None
    uniqueness_score: float | None = None
    is_semantic_outlier: bool = False
    is_near_duplicate: bool = False
    duplicate_of: str = ""
    duplicate_cluster_id: int | None = None
    duplicate_cluster_size: int = 1
    duplicate_similarity: float | None = None
    visual_cluster_id: int | None = None
    issues: list[str] = field(default_factory=list)


class _UnionFind:
    """Disjoint-set data structure for connected-component duplicate clustering."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


class VisionTextScorer:
    """Batched SigLIP / CLIP embedder and zero-shot relevance/quality/junk scorer."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "auto") -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self._torch = torch
        self.model_id = model_id
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info("Loading vision-text model '%s' on %s...", model_id, self.device)
        try:
            self.processor = AutoProcessor.from_pretrained(model_id, use_fast=True)
        except TypeError:
            self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.is_siglip = "siglip" in model_id.lower() or hasattr(self.model, "logit_bias")

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        pad_mode = "max_length" if self.is_siglip else True
        inputs = self.processor(
            text=texts,
            padding=pad_mode,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            if self.device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats = self.model.get_text_features(**inputs)
            else:
                feats = self.model.get_text_features(**inputs)
            feats = feats.float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return feats.cpu().numpy().astype(np.float32)

    def encode_images(
        self,
        image_paths: Sequence[Path],
        *,
        batch_size: int = 16,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Extract L2-normalized float32 embeddings for all *image_paths*."""
        torch = self._torch
        all_embeds: list[np.ndarray] = []
        iterator = range(0, len(image_paths), batch_size)
        if show_progress:
            iterator = tqdm(
                iterator,
                desc=f"Embedding ({self.device})",
                unit="batch",
                dynamic_ncols=True,
            )

        for start in iterator:
            batch_paths = image_paths[start : start + batch_size]
            pil_images: list[Image.Image] = []
            for p in batch_paths:
                with Image.open(p) as raw:
                    img = ImageOps.exif_transpose(raw).convert("RGB")
                    pil_images.append(img)

            inputs = self.processor(images=pil_images, return_tensors="pt").to(self.device)
            with torch.no_grad():
                if self.device == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        feats = self.model.get_image_features(**inputs)
                else:
                    feats = self.model.get_image_features(**inputs)
                feats = feats.float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            all_embeds.append(feats.cpu().numpy().astype(np.float32))

        if not all_embeds:
            return np.zeros((0, 1), dtype=np.float32)
        return np.vstack(all_embeds)

    def _logit_scale_and_bias(self) -> tuple[float, float]:
        scale_param = getattr(self.model, "logit_scale", None)
        bias_param = getattr(self.model, "logit_bias", None)
        scale = float(scale_param.exp().item()) if scale_param is not None else 100.0
        bias = float(bias_param.item()) if bias_param is not None else 0.0
        return scale, bias

    def score_embeddings(
        self,
        embeddings: np.ndarray,
        query: str | None = None,
    ) -> dict[str, np.ndarray | list[str]]:
        """Compute relevance, aesthetic, and junk scores from precomputed embeddings."""
        n = len(embeddings)
        if n == 0:
            return {
                "relevance_score": np.array([], dtype=np.float32),
                "raw_query_cosine": np.array([], dtype=np.float32),
                "aesthetic_score": np.array([], dtype=np.float32),
                "junk_score": np.array([], dtype=np.float32),
                "junk_label": [],
                "unsafe_score": np.array([], dtype=np.float32),
                "unsafe_label": [],
            }

        scale, bias = self._logit_scale_and_bias()
        # Use a calibrated contrast temperature (~25) for 2-way prompt comparisons
        # so probabilities span [0, 1] smoothly without saturating at 0.0/1.0.
        pair_temp = 25.0

        # 1. Aesthetic / CLIP-IQA prompt pair
        qa_embeds = self._encode_texts([QUALITY_POS_PROMPT, QUALITY_NEG_PROMPT])
        qa_logits = (embeddings @ qa_embeds.T) * pair_temp
        aesthetic_score = _binary_softmax_first(qa_logits[:, 0], qa_logits[:, 1])

        # 2. Junk / non-photo prompts contrasted against a clean photo anchor
        junk_keys = list(JUNK_PROMPTS.keys())
        junk_texts = [CLEAN_PHOTO_ANCHOR, *[JUNK_PROMPTS[k] for k in junk_keys]]
        junk_embeds = self._encode_texts(junk_texts)
        clean_logits = (embeddings @ junk_embeds[0]) * pair_temp
        junk_probs = np.zeros((n, len(junk_keys)), dtype=np.float32)
        for j_idx in range(len(junk_keys)):
            j_logits = (embeddings @ junk_embeds[j_idx + 1]) * pair_temp
            junk_probs[:, j_idx] = _binary_softmax_first(j_logits, clean_logits)

        max_junk_idx = np.argmax(junk_probs, axis=1)
        junk_score = junk_probs[np.arange(n), max_junk_idx]
        junk_labels = [junk_keys[int(idx)] for idx in max_junk_idx]

        # 2b. Zero-shot safety filter (NSFW / graphic violence) at <1ms extra cost
        unsafe_keys = list(UNSAFE_PROMPTS.keys())
        unsafe_texts = [SAFE_PHOTO_ANCHOR, *[UNSAFE_PROMPTS[k] for k in unsafe_keys]]
        unsafe_embeds = self._encode_texts(unsafe_texts)
        safe_logits = (embeddings @ unsafe_embeds[0]) * pair_temp
        unsafe_probs = np.zeros((n, len(unsafe_keys)), dtype=np.float32)
        for u_idx in range(len(unsafe_keys)):
            u_logits = (embeddings @ unsafe_embeds[u_idx + 1]) * pair_temp
            unsafe_probs[:, u_idx] = _binary_softmax_first(u_logits, safe_logits)
        max_unsafe_idx = np.argmax(unsafe_probs, axis=1)
        unsafe_score = unsafe_probs[np.arange(n), max_unsafe_idx]
        unsafe_labels = [unsafe_keys[int(idx)] for idx in max_unsafe_idx]

        # 3. Query relevance (prompt ensemble contrasted against unrelated anchor + SigLIP calibration)
        relevance_score = np.full(n, np.nan, dtype=np.float32)
        raw_query_cosine = np.full(n, np.nan, dtype=np.float32)
        if query and query.strip():
            q = query.strip()
            pos_prompts = [
                f"a clear real photograph of {q}",
                f"a photo of {q}",
                q,
            ]
            rel_embeds = self._encode_texts([*pos_prompts, UNRELATED_ANCHOR])
            pos_vec = rel_embeds[: len(pos_prompts)].mean(axis=0)
            pos_vec = pos_vec / max(float(np.linalg.norm(pos_vec)), 1e-8)
            neg_vec = rel_embeds[-1]

            cos_pos = embeddings @ pos_vec
            cos_neg = embeddings @ neg_vec
            raw_query_cosine = cos_pos.astype(np.float32)

            contrast_prob = _binary_softmax_first(cos_pos * pair_temp, cos_neg * pair_temp)
            if self.is_siglip and bias != 0.0:
                siglip_prob = _sigmoid(cos_pos * scale + bias)
                # Blend calibrated SigLIP probability with contrastive probability so
                # scores stay well-behaved across both specific and broad queries.
                relevance_score = (0.5 * contrast_prob + 0.5 * siglip_prob).astype(np.float32)
            else:
                relevance_score = contrast_prob.astype(np.float32)

        return {
            "relevance_score": relevance_score,
            "raw_query_cosine": raw_query_cosine,
            "aesthetic_score": aesthetic_score.astype(np.float32),
            "junk_score": junk_score.astype(np.float32),
            "junk_label": junk_labels,
            "unsafe_score": unsafe_score.astype(np.float32),
            "unsafe_label": unsafe_labels,
        }


def find_near_duplicates_and_outliers(
    filenames: Sequence[str],
    dhashes: Sequence[str],
    pre_scores: Sequence[float],
    embeddings: np.ndarray | None,
    config: SemanticConfig,
) -> tuple[list[SemanticMetrics], dict[int, list[int]]]:
    """Run FAISS + pHash connected-component deduplication and fastdup-style kNN outlier scoring.

    Returns (per_image_metrics, duplicate_clusters_by_id).
    """
    n = len(filenames)
    results = [SemanticMetrics() for _ in range(n)]
    if n == 0:
        return results, {}

    uf = _UnionFind(n)
    pair_sims: dict[tuple[int, int], float] = {}

    # 1. Perceptual hash pass (fast, works even in CPU-only mode)
    for i in range(n):
        hi = dhashes[i]
        if not hi:
            continue
        for j in range(i + 1, n):
            hj = dhashes[j]
            if not hj:
                continue
            dist = hamming_distance(hi, hj)
            if dist <= config.phash_threshold:
                uf.union(i, j)
                sim = 1.0 - (dist / 64.0)
                key = (i, j)
                pair_sims[key] = max(pair_sims.get(key, 0.0), sim)

    # 2. FAISS cosine similarity graph (near-duplicates + kNN outlier + uniqueness)
    knn_indices: np.ndarray | None = None
    knn_sims: np.ndarray | None = None
    if embeddings is not None and len(embeddings) == n and n >= 2:
        emb = np.ascontiguousarray(embeddings, dtype=np.float32)
        k = min(20, n)
        try:
            import faiss

            index = faiss.IndexFlatIP(emb.shape[1])
            index.add(emb)
            knn_sims, knn_indices = index.search(emb, k)
        except ImportError:
            sim_mat = emb @ emb.T
            order = np.argsort(-sim_mat, axis=1)[:, :k]
            knn_indices = order
            knn_sims = np.take_along_axis(sim_mat, order, axis=1)

        for i in range(n):
            for col in range(k):
                j = int(knn_indices[i, col])
                if j < 0 or j == i:
                    continue
                sim = float(knn_sims[i, col])
                if sim >= config.dedupe_threshold:
                    uf.union(i, j)
                    key = (min(i, j), max(i, j))
                    pair_sims[key] = max(pair_sims.get(key, 0.0), sim)

    # 3. Group connected components; pick highest pre_score image as cluster winner
    root_to_members: dict[int, list[int]] = {}
    for i in range(n):
        root_to_members.setdefault(uf.find(i), []).append(i)

    duplicate_clusters: dict[int, list[int]] = {}
    next_cluster_id = 1
    root_of = [uf.find(i) for i in range(n)]

    for members in root_to_members.values():
        if len(members) < 2:
            continue
        # Deterministic tie-breaker on filename so winner is reproducible.
        members_sorted = sorted(
            members,
            key=lambda idx: (pre_scores[idx], filenames[idx]),
            reverse=True,
        )
        winner = members_sorted[0]
        cluster_id = next_cluster_id
        next_cluster_id += 1
        duplicate_clusters[cluster_id] = members_sorted

        results[winner].duplicate_cluster_id = cluster_id
        results[winner].duplicate_cluster_size = len(members_sorted)

        for dup in members_sorted[1:]:
            key = (min(winner, dup), max(winner, dup))
            sim = pair_sims.get(key)
            if sim is None and embeddings is not None:
                sim = float(np.dot(embeddings[winner], embeddings[dup]))
            results[dup].is_near_duplicate = True
            results[dup].duplicate_of = filenames[winner]
            results[dup].duplicate_cluster_id = cluster_id
            results[dup].duplicate_cluster_size = len(members_sorted)
            results[dup].duplicate_similarity = round(sim, 4) if sim is not None else None
            results[dup].issues.append("near_duplicate")

    # 4. fastdup-style kNN outlier score & FiftyOne-style uniqueness score
    if knn_indices is not None and knn_sims is not None and n >= 3:
        knn_mean_sims = np.zeros(n, dtype=np.float32)
        uniqueness = np.zeros(n, dtype=np.float32)
        target_k = min(10, n - 1)

        for i in range(n):
            non_dup_sims: list[float] = []
            for col in range(knn_indices.shape[1]):
                j = int(knn_indices[i, col])
                if j < 0 or j == i:
                    continue
                if root_of[j] == root_of[i]:
                    continue
                non_dup_sims.append(float(knn_sims[i, col]))
                if len(non_dup_sims) >= target_k:
                    break
            if not non_dup_sims:
                # Fallback if all neighbors were in the same duplicate cluster.
                non_dup_sims = [
                    float(knn_sims[i, c])
                    for c in range(knn_indices.shape[1])
                    if int(knn_indices[i, c]) != i and int(knn_indices[i, c]) >= 0
                ][:target_k]
            if non_dup_sims:
                mean_sim = float(np.mean(non_dup_sims))
                knn_mean_sims[i] = mean_sim
                uniqueness[i] = max(0.0, min(1.0, 1.0 - max(non_dup_sims[:3])))
                results[i].knn_similarity = round(mean_sim, 4)
                results[i].uniqueness_score = round(float(uniqueness[i]), 4)

        # Robust MAD-based outlier thresholding (needs >= 8 images to be meaningful).
        if n >= 8:
            med = float(np.median(knn_mean_sims))
            mad = float(1.4826 * np.median(np.abs(knn_mean_sims - med)))
            dynamic_cutoff = med - config.outlier_z * max(mad, 0.03)
            cutoff = min(dynamic_cutoff, config.min_knn_similarity)
            for i in range(n):
                if knn_mean_sims[i] < cutoff:
                    results[i].is_semantic_outlier = True
                    results[i].issues.append("semantic_outlier")

    return results, duplicate_clusters


def select_diverse_subset(
    candidate_indices: Sequence[int],
    quality_scores: Sequence[float],
    embeddings: np.ndarray | None,
    max_keep: int,
) -> tuple[set[int], dict[int, int]]:
    """Lightly/SemDeDup-inspired cluster-balanced coreset selection.

    Partitions *candidate_indices* into visual clusters via KMeans and selects
    round-robin from the top-scoring images in each cluster until *max_keep*
    items are chosen.

    Returns (selected_index_set, index_to_visual_cluster_map).
    """
    if not candidate_indices:
        return set(), {}
    if len(candidate_indices) <= max_keep or embeddings is None:
        ranked = sorted(candidate_indices, key=lambda idx: quality_scores[idx], reverse=True)
        return set(ranked[:max_keep]), {}

    n_cand = len(candidate_indices)
    n_clusters = min(max_keep, max(2, int(math.sqrt(n_cand) * 1.5)), n_cand)
    sub_emb = embeddings[list(candidate_indices)]

    try:
        from sklearn.cluster import MiniBatchKMeans

        km = MiniBatchKMeans(
            n_clusters=n_clusters,
            random_state=42,
            batch_size=min(256, n_cand),
            n_init=3,
        )
        labels = km.fit_predict(sub_emb)
    except Exception as exc:  # pragma: no cover - fallback if sklearn unavailable
        logger.warning("Diversity clustering failed (%s); falling back to score ranking.", exc)
        ranked = sorted(candidate_indices, key=lambda idx: quality_scores[idx], reverse=True)
        return set(ranked[:max_keep]), {}

    clusters: dict[int, list[int]] = {}
    cluster_map: dict[int, int] = {}
    for pos, orig_idx in enumerate(candidate_indices):
        cid = int(labels[pos])
        cluster_map[orig_idx] = cid
        clusters.setdefault(cid, []).append(orig_idx)

    # Sort each cluster descending by quality score, and order clusters by their best image.
    for cid in clusters:
        clusters[cid].sort(key=lambda idx: quality_scores[idx], reverse=True)
    cluster_order = sorted(
        clusters.keys(),
        key=lambda cid: quality_scores[clusters[cid][0]],
        reverse=True,
    )

    selected: list[int] = []
    depth = 0
    while len(selected) < max_keep:
        picked_this_round = False
        for cid in cluster_order:
            members = clusters[cid]
            if depth < len(members):
                selected.append(members[depth])
                picked_this_round = True
                if len(selected) >= max_keep:
                    break
        if not picked_this_round:
            break
        depth += 1

    return set(selected), cluster_map


def project_embeddings_2d(embeddings: np.ndarray | None) -> list[tuple[float, float]]:
    """Project (N, D) embeddings into normalized [0, 1] 2D coordinates for report scatter plots.

    Uses UMAP when installed and N >= 15, falling back cleanly to fast sklearn PCA.
    """
    if embeddings is None or len(embeddings) == 0:
        return []
    n = len(embeddings)
    if n == 1:
        return [(0.5, 0.5)]
    if n == 2:
        return [(0.25, 0.5), (0.75, 0.5)]

    coords: np.ndarray | None = None
    if n >= 15:
        try:
            import umap  # type: ignore

            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=min(15, n - 1),
                min_dist=0.15,
                metric="cosine",
                random_state=42,
            )
            coords = np.asarray(reducer.fit_transform(embeddings), dtype=np.float32)
        except Exception:
            coords = None

    if coords is None:
        from sklearn.decomposition import PCA

        pca = PCA(n_components=2, random_state=42)
        coords = np.asarray(pca.fit_transform(embeddings), dtype=np.float32)

    out: list[tuple[float, float]] = []
    mins = coords.min(axis=0)
    spans = np.maximum(coords.max(axis=0) - mins, 1e-6)
    normed = (coords - mins) / spans
    for row in normed:
        out.append((round(float(row[0]), 4), round(float(row[1]), 4)))
    return out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def _binary_softmax_first(logit_pos: np.ndarray, logit_neg: np.ndarray) -> np.ndarray:
    diff = np.clip(logit_pos - logit_neg, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-diff))
