"""
Explainable AI (XAI) Module for Academic Project Novelty Detection.

Provides transparent, evidence-based explanations for why a candidate academic proposal
is similar to historical projects in the corpus:
1. Section-level similarity scores across all 8 text sections.
2. Ranking of sections by degree of overlap.
3. Informative shared keywords and n-grams with source text snippets.
4. Additive Ridge model feature contributions reconstructing the exact predicted score.
5. Strict exclusion of self-matching proposals.
6. Transparent communication regarding lexical vs semantic limitations and benchmark caveats.
"""

from typing import Dict, List, Any, Optional, Tuple, Union
import os
import re
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS

from src.features.section_tfidf import SECTION_COLUMNS, FEATURE_NAMES
from src.utils.metrics import calculate_novelty_score, get_novelty_level

# Sensible low-information and generic academic boilerplate terms
GENERIC_LOW_INFO_TERMS = {
    "using", "use", "uses", "used", "based", "project", "projects", "proposed",
    "proposal", "proposes", "propose", "study", "studies", "paper", "papers",
    "ug", "mini", "solution", "solutions", "work", "works", "approach", "approaches",
    "method", "methods", "methodology", "methodologies", "application", "applications",
    "develop", "developed", "develops", "developing", "development", "build", "builds",
    "building", "implement", "implements", "implemented", "implementing", "implementation",
    "generate", "generates", "generated", "generating", "useful", "analysis", "analyzes",
    "analyzed", "analyzing", "analyze", "evaluation", "evaluates", "evaluated", "evaluating",
    "evaluate", "results", "result", "performance", "technique", "techniques", "system",
    "systems", "domain", "domains", "effort", "efforts", "provide", "provides", "provided",
    "providing", "includes", "including", "include", "included", "presents", "present",
    "presented", "presenting", "various", "different", "overall", "primary", "secondary",
    "aims", "aim", "focuses", "focus", "improving", "practical", "reducing", "manual",
    "decision", "support", "classifications", "classification", "predictions", "prediction"
}

def is_informative_term(term: str) -> bool:
    """
    Check if a term or n-gram is informative (i.e. not a stop-word or generic filler).
    Preserves legitimate technical terms (algorithm names, datasets, frameworks).
    """
    if not term:
        return False
    term_lower = term.strip().lower()
    if len(term_lower) < 2:
        return False

    tokens = term_lower.split()
    # Unigram: reject if in stop words, generic list, or purely digits
    if len(tokens) == 1:
        if term_lower in ENGLISH_STOP_WORDS or term_lower in GENERIC_LOW_INFO_TERMS:
            return False
        if term_lower.isdigit():
            return False
        return True

    # N-gram:
    # 1. Reject if all tokens are generic or stop words
    if all(t in ENGLISH_STOP_WORDS or t in GENERIC_LOW_INFO_TERMS for t in tokens):
        return False
    # 2. Reject if starts or ends with generic filler/stop word
    if tokens[0] in ENGLISH_STOP_WORDS or tokens[0] in GENERIC_LOW_INFO_TERMS:
        return False
    if tokens[-1] in ENGLISH_STOP_WORDS or tokens[-1] in GENERIC_LOW_INFO_TERMS:
        return False
    return True

# Common bidirectional technical acronym / synonym clusters for short technical sections
TECHNICAL_SYNONYM_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("cnn", "convolutional neural network", "convolutional neural networks", "convnet"),
    ("ml", "machine learning"),
    ("dl", "deep learning"),
    ("iot", "internet of things"),
    ("nlp", "natural language processing"),
    ("rl", "reinforcement learning"),
    ("rnn", "recurrent neural network", "recurrent neural networks"),
    ("lstm", "long short-term memory"),
    ("gan", "generative adversarial network", "generative adversarial networks"),
    ("svm", "support vector machine", "support vector machines"),
    ("knn", "k-nearest neighbors", "k nearest neighbors"),
    ("llm", "large language model", "large language models"),
    ("rag", "retrieval-augmented generation", "retrieval augmented generation"),
    ("xai", "explainable ai", "explainable artificial intelligence"),
    ("fedavg", "federated averaging"),
    ("ann", "artificial neural network", "artificial neural networks"),
    ("ppo", "proximal policy optimization"),
    ("dqn", "deep q-learning", "deep q-network"),
)

_HYPHEN_COMPOUND_RE = re.compile(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b")
_SENTENCE_UNIT_RE = re.compile(r"[^.!?\n;]+(?:[.!?]+|$)")


def _find_whole_spans(text: str, phrase: str) -> List[Tuple[int, int]]:
    """
    Find all character offset spans (start, end) where `phrase` matches with whole-word
    AND non-hyphen boundary guards, preventing fragments like 'time' inside 'real-time'.
    """
    if not text or not phrase:
        return []
    pattern = re.compile(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", re.IGNORECASE)
    return [m.span() for m in pattern.finditer(text)]


def _compute_snapped_window(text: str, target_start: int, target_end: int, window: int = 90) -> Tuple[int, int]:
    """Compute word-boundary-snapped character bounds [start, end) around a target span."""
    n = len(text)
    if n <= 220:
        return 0, n

    raw_start = max(0, target_start - window)
    raw_end = min(n, target_end + window)

    if raw_start <= 0:
        start = 0
    else:
        space_before = max((i for i in range(raw_start - 1, -1, -1) if text[i].isspace()), default=-1)
        space_after = next((i for i in range(raw_start, target_start) if text[i].isspace()), -1)
        if space_after != -1 and (space_after - raw_start <= 15):
            start = space_after + 1
        elif space_before != -1:
            start = space_before + 1
        elif space_after != -1:
            start = space_after + 1
        else:
            start = 0

    if raw_end >= n:
        end = n
    else:
        space_after = next((i for i in range(raw_end, n) if text[i].isspace()), -1)
        space_before = max((i for i in range(raw_end - 1, target_end - 1, -1) if text[i].isspace()), default=-1)
        if space_after != -1 and (space_after - raw_end <= 15):
            end = space_after
        elif space_before != -1:
            end = space_before
        elif space_after != -1:
            end = space_after
        else:
            end = n

    return start, end


def _format_window_snippet(text: str, win_start: int, win_end: int) -> Tuple[str, int, int]:
    """Slice text for [win_start, win_end), adding ellipses only when clipped."""
    raw_slice = text[win_start:win_end].strip()
    if not raw_slice:
        return "", win_start, win_end
    body_start = text.find(raw_slice, max(0, win_start - 5))
    if body_start == -1:
        body_start = text.find(raw_slice)
    body_end = body_start + len(raw_slice)
    prefix = "..." if body_start > 0 else ""
    suffix = "..." if body_end < len(text) else ""
    return prefix + raw_slice + suffix, body_start, len(prefix)


def _split_semantic_units(text: str) -> List[Tuple[int, int, str]]:
    """Split text into non-empty sentence/clause units with exact character offsets."""
    units: List[Tuple[int, int, str]] = []
    for match in _SENTENCE_UNIT_RE.finditer(text):
        raw = match.group(0)
        stripped = raw.strip()
        if not stripped:
            continue
        leading = len(raw) - len(raw.lstrip())
        start = match.start() + leading
        end = start + len(stripped)
        units.append((start, end, stripped))
    if not units and text.strip():
        s = text.strip()
        idx = text.find(s)
        units.append((idx, idx + len(s), s))
    return units


def _merge_contiguous_span_clusters(text: str, span_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Merge overlapping or space/hyphen-adjacent matched spans into contiguous phrases.
    Deduplicates constituent TF-IDF contributions per cluster.
    """
    if not span_records:
        return []

    sorted_recs = sorted(span_records, key=lambda r: (r["start"], -(r["end"] - r["start"])))
    clusters: List[Dict[str, Any]] = []

    for rec in sorted_recs:
        if not clusters:
            clusters.append({
                "start": rec["start"],
                "end": rec["end"],
                "term_weights": {rec["term_key"]: rec["contribution"]},
                "match_type": rec["match_type"],
            })
            continue

        prev = clusters[-1]
        gap = text[prev["end"]:rec["start"]] if rec["start"] >= prev["end"] else ""
        is_overlapping = rec["start"] <= prev["end"]
        is_adjacent = bool(gap) and bool(re.fullmatch(r"[\s\-]+", gap))

        if (is_overlapping or is_adjacent) and prev["match_type"] == rec["match_type"]:
            prev["end"] = max(prev["end"], rec["end"])
            prev["term_weights"][rec["term_key"]] = max(
                prev["term_weights"].get(rec["term_key"], 0.0),
                rec["contribution"],
            )
        else:
            clusters.append({
                "start": rec["start"],
                "end": rec["end"],
                "term_weights": {rec["term_key"]: rec["contribution"]},
                "match_type": rec["match_type"],
            })

    for cl in clusters:
        cl["text"] = text[cl["start"]:cl["end"]]
        cl["contribution"] = round(sum(cl["term_weights"].values()), 5)
    return clusters


def extract_snippet(text: str, term: str, window: int = 45) -> str:
    """
    Extract a concise snippet from source text centered around the search term.
    Preserves exact source wording, uses word-boundary-aware context windows,
    and adds ellipses only when text has been omitted.
    """
    if not text or not term:
        return ""
    text_str = str(text).strip()
    if not text_str:
        return ""

    match = re.search(rf"(?<!\w){re.escape(term.lower())}(?!\w)", text_str.lower())
    if match:
        term_start, term_end = match.span()
    else:
        idx = text_str.lower().find(term.lower())
        if idx == -1:
            return ""
        term_start, term_end = idx, idx + len(term)

    raw_start = max(0, term_start - window)
    raw_end = min(len(text_str), term_end + window)

    # Word-boundary snapping for start
    if raw_start <= 0:
        start = 0
    else:
        space_before = -1
        for i in range(raw_start - 1, -1, -1):
            if text_str[i].isspace():
                space_before = i
                break
        space_after = -1
        for i in range(raw_start, term_start):
            if text_str[i].isspace():
                space_after = i
                break

        if space_after != -1 and (space_after - raw_start <= 15):
            start = space_after + 1
        elif space_before != -1:
            start = space_before + 1
        elif space_after != -1:
            start = space_after + 1
        else:
            start = 0

    # Word-boundary snapping for end
    if raw_end >= len(text_str):
        end = len(text_str)
    else:
        space_after = -1
        for i in range(raw_end, len(text_str)):
            if text_str[i].isspace():
                space_after = i
                break
        space_before = -1
        for i in range(raw_end - 1, term_end - 1, -1):
            if text_str[i].isspace():
                space_before = i
                break

        if space_after != -1 and (space_after - raw_end <= 15):
            end = space_after
        elif space_before != -1:
            end = space_before
        elif space_after != -1:
            end = space_after
        else:
            end = len(text_str)

    snippet_body = text_str[start:end].strip()
    if not snippet_body:
        return ""

    body_start = text_str.find(snippet_body, max(0, start - 5))
    if body_start == -1:
        body_start = text_str.find(snippet_body)
    body_end = body_start + len(snippet_body)

    prefix = "..." if body_start > 0 else ""
    suffix = "..." if body_end < len(text_str) else ""
    return prefix + snippet_body + suffix

def verify_snippet(snippet: str, source_text: str, term: str) -> bool:
    """Verify that a snippet matches the source text without mid-word truncations."""
    if not snippet or not source_text or not term:
        return False
    body = snippet
    if body.startswith("..."):
        body = body[3:]
    if body.endswith("..."):
        body = body[:-3]
    body = body.strip()
    return (body in source_text) and (term.lower() in body.lower())

class NoveltyExplainer:
    """
    Explainable AI Engine for Academic Project Novelty Detection.
    
    Attributes:
        tfidf_extractor: Fitted SectionTFIDFExtractor instance.
        model: Fitted Ridge regression model (or wrapper/dict with coef_ and intercept_).
        projects_df: DataFrame of historical projects in the reference corpus.
    """

    def __init__(
        self,
        tfidf_extractor,
        model,
        projects_df: Optional[pd.DataFrame] = None,
        dense_extractor: Optional[Any] = None,
        scoring_mode: str = "tfidf",
        hybrid_alpha: float = 0.50,
        candidate_limit: int = 50
    ):
        self.tfidf_extractor = tfidf_extractor
        self.projects_df = (
            projects_df if projects_df is not None else getattr(tfidf_extractor, "projects_df", None)
        )
        if self.projects_df is None:
            raise ValueError("Historical projects_df must be provided or attached to tfidf_extractor.")

        self.section_cols = getattr(tfidf_extractor, "section_cols", SECTION_COLUMNS)
        self.section_names = list(self.section_cols.keys())
        self.feature_names = [f"{sec}_similarity" for sec in self.section_names]

        # Validate scoring mode
        mode_clean = str(scoring_mode).strip().lower()
        if mode_clean in {"tuned", "tuned_hybrid"}:
            mode_clean = "tuned_hybrid"
        elif mode_clean not in {"tfidf", "hybrid"}:
            raise ValueError(f"Unsupported scoring_mode: '{scoring_mode}'. Must be 'tfidf', 'hybrid', or 'tuned_hybrid'.")
        self.scoring_mode = mode_clean

        # Validate hybrid alpha
        try:
            alpha_val = float(hybrid_alpha)
        except (ValueError, TypeError):
            raise ValueError(f"hybrid_alpha must be a float between 0.0 and 1.0, got: {hybrid_alpha}")
        if not (0.0 <= alpha_val <= 1.0):
            raise ValueError(f"hybrid_alpha must be between 0.0 and 1.0, got: {hybrid_alpha}")
        self.hybrid_alpha = alpha_val

        # Configurable Stage 1 candidate limit (default: 50)
        env_limit = os.getenv("TWO_STAGE_CANDIDATE_LIMIT")
        try:
            self.candidate_limit = int(env_limit) if env_limit is not None else int(candidate_limit)
        except (ValueError, TypeError):
            self.candidate_limit = 50
        if self.candidate_limit <= 0:
            self.candidate_limit = 50

        self.dense_extractor = dense_extractor
        if self.scoring_mode in {"hybrid", "tuned_hybrid"} and self.dense_extractor is None:
            raise ValueError("SectionDenseEmbeddingExtractor (dense_extractor) is required when scoring_mode is 'hybrid' or 'tuned_hybrid'.")

        # Extract model coefficients and intercept
        self._extract_model_parameters(model)

    def _extract_model_parameters(self, model: Any):
        """Extract coefficients and intercept from Ridge model, dict, or wrapper."""
        if hasattr(model, "coef_") and hasattr(model, "intercept_"):
            self.model = model
            self.coef_ = np.asarray(model.coef_, dtype=float).ravel()
            self.intercept_ = float(model.intercept_)
        elif isinstance(model, dict) and "model" in model and hasattr(model["model"], "coef_"):
            self.model = model["model"]
            self.coef_ = np.asarray(self.model.coef_, dtype=float).ravel()
            self.intercept_ = float(self.model.intercept_)
        elif isinstance(model, dict) and "coefficients" in model and "intercept" in model:
            self.model = None
            coef_dict = model["coefficients"]
            self.coef_ = np.array([coef_dict.get(feat, 0.0) for feat in self.feature_names], dtype=float)
            self.intercept_ = float(model["intercept"])
        else:
            raise TypeError("Unsupported model type. Expected Ridge instance or dict with coef_/intercept_.")

        if len(self.coef_) != len(self.feature_names):
            raise ValueError(f"Coefficient dimension mismatch: expected {len(self.feature_names)}, got {len(self.coef_)}")

    def _collect_lexical_and_synonym_matches(
        self,
        sec_name: str,
        text_cand_str: str,
        text_hist_str: str,
        top_n: int = 5,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Collect matched TF-IDF n-grams, hyphenated compounds, and acronym/synonym matches,
        merge adjacent/overlapping spans into contiguous phrases, and eliminate subsumed unigrams.
        Returns (merged_terms, legacy_shared_terms, snippet_groups).
        """
        vec: Optional[TfidfVectorizer] = self.tfidf_extractor.vectorizers.get(sec_name)
        overlap_weights: Dict[str, float] = {}

        if vec is not None:
            v_cand = vec.transform([text_cand_str]).tocsr()
            v_hist = vec.transform([text_hist_str]).tocsr()
            overlap = v_cand.multiply(v_hist).tocoo()
            inv_vocab = {idx: term for term, idx in vec.vocabulary_.items()}
            for col_idx, val in zip(overlap.col, overlap.data):
                term = inv_vocab.get(col_idx)
                if term and float(val) > 1e-6 and is_informative_term(term):
                    overlap_weights[term.lower()] = float(val)

        # Recover hyphenated compounds present in both texts (prevents split artifacts like 'time crop')
        cand_hyphens = {m.group(0).lower() for m in _HYPHEN_COMPOUND_RE.finditer(text_cand_str)}
        hist_hyphens = {m.group(0).lower() for m in _HYPHEN_COMPOUND_RE.finditer(text_hist_str)}
        for compound in cand_hyphens & hist_hyphens:
            if not is_informative_term(compound):
                continue
            if compound not in overlap_weights:
                part_sum = sum(overlap_weights.get(p, 0.0) for p in compound.split("-"))
                overlap_weights[compound] = max(part_sum, 0.0001)

        cand_spans: List[Dict[str, Any]] = []
        hist_spans: List[Dict[str, Any]] = []
        matched_term_keys: set[str] = set()

        for term_lower, contrib in overlap_weights.items():
            c_locs = _find_whole_spans(text_cand_str, term_lower)
            h_locs = _find_whole_spans(text_hist_str, term_lower)
            if not c_locs or not h_locs:
                continue
            matched_term_keys.add(term_lower)
            for s, e in c_locs:
                cand_spans.append({
                    "start": s,
                    "end": e,
                    "term_key": term_lower,
                    "contribution": contrib,
                    "match_type": "lexical",
                })
            for s, e in h_locs:
                hist_spans.append({
                    "start": s,
                    "end": e,
                    "term_key": term_lower,
                    "contribution": contrib,
                    "match_type": "lexical",
                })

        # Synonym / acronym matching (e.g. CNN <-> Convolutional Neural Network)
        synonym_entries: List[Dict[str, Any]] = []
        for group in TECHNICAL_SYNONYM_GROUPS:
            cand_hits: List[Tuple[str, List[Tuple[int, int]]]] = []
            hist_hits: List[Tuple[str, List[Tuple[int, int]]]] = []
            for variant in group:
                c_locs = _find_whole_spans(text_cand_str, variant)
                h_locs = _find_whole_spans(text_hist_str, variant)
                if c_locs:
                    cand_hits.append((variant, c_locs))
                if h_locs:
                    hist_hits.append((variant, h_locs))

            if not cand_hits or not hist_hits:
                continue

            # Skip if already matched as an exact term
            if any(v in matched_term_keys for v, _ in cand_hits if any(v == hv for hv, _ in hist_hits)):
                continue

            c_var, c_locs = max(cand_hits, key=lambda x: len(x[0]))
            h_var, h_locs = max(hist_hits, key=lambda x: len(x[0]))
            if c_var == h_var:
                # Same surface variant in both texts but wasn't in TF-IDF vocabulary (e.g. short section vocab)
                overlap_weights[c_var] = max(overlap_weights.get(c_var, 0.0), 0.0001)
                matched_term_keys.add(c_var)
                for s, e in c_locs:
                    cand_spans.append({
                        "start": s, "end": e, "term_key": c_var,
                        "contribution": overlap_weights[c_var], "match_type": "lexical",
                    })
                for s, e in h_locs:
                    hist_spans.append({
                        "start": s, "end": e, "term_key": c_var,
                        "contribution": overlap_weights[c_var], "match_type": "lexical",
                    })
            else:
                c_surface = text_cand_str[c_locs[0][0]:c_locs[0][1]]
                h_surface = text_hist_str[h_locs[0][0]:h_locs[0][1]]
                synonym_entries.append({
                    "term": f"{c_surface} ↔ {h_surface}",
                    "contribution": 0.0,
                    "match_type": "synonym",
                    "candidate_spans": [{"start": s, "end": e, "text": text_cand_str[s:e]} for s, e in c_locs],
                    "historical_spans": [{"start": s, "end": e, "text": text_hist_str[s:e]} for s, e in h_locs],
                })

        # Merge contiguous / overlapping spans in both texts
        cand_clusters = _merge_contiguous_span_clusters(text_cand_str, cand_spans)
        hist_clusters = _merge_contiguous_span_clusters(text_hist_str, hist_spans)

        merged_terms: List[Dict[str, Any]] = []
        legacy_shared_terms: List[Dict[str, Any]] = []
        seen_merged_lower: set[str] = set()

        # Track multi-word merged cluster texts to filter subsumed standalone unigrams
        multiword_phrases_lower: List[str] = [
            cl["text"].lower()
            for cl in cand_clusters
            if len(cl["text"].split()) > 1
        ]

        # Align candidate clusters against historical text
        for cl in cand_clusters:
            phrase = cl["text"]
            phrase_lower = phrase.lower()

            # Skip standalone unigram if it only duplicates part of a larger merged phrase
            if len(phrase.split()) == 1 and any(
                re.search(rf"(?<![\w-]){re.escape(phrase_lower)}(?![\w-])", mw)
                for mw in multiword_phrases_lower
            ):
                # Keep only if this unigram also exists outside multiword clusters in both texts
                # (already included inside its own cluster if separate)
                continue

            if phrase_lower in seen_merged_lower:
                continue

            h_exact_locs = _find_whole_spans(text_hist_str, phrase_lower)
            if h_exact_locs:
                seen_merged_lower.add(phrase_lower)
                c_all_locs = _find_whole_spans(text_cand_str, phrase_lower)
                merged_terms.append({
                    "term": phrase,
                    "contribution": cl["contribution"],
                    "match_type": "lexical",
                    "candidate_spans": [{"start": s, "end": e, "text": text_cand_str[s:e]} for s, e in c_all_locs],
                    "historical_spans": [{"start": s, "end": e, "text": text_hist_str[s:e]} for s, e in h_exact_locs],
                })
                c_snip = extract_snippet(text_cand_str, phrase)
                h_snip = extract_snippet(text_hist_str, phrase)
                if c_snip and h_snip and verify_snippet(c_snip, text_cand_str, phrase) and verify_snippet(h_snip, text_hist_str, phrase):
                    legacy_shared_terms.append({
                        "term": phrase,
                        "term_cosine_contribution": cl["contribution"],
                        "candidate_snippet": c_snip,
                        "historical_snippet": h_snip,
                    })
            else:
                # Candidate merged phrase spans non-contiguous pieces in historical text
                keys = set(cl["term_weights"].keys())
                matching_h_clusters = [
                    hc for hc in hist_clusters if keys & set(hc["term_weights"].keys())
                ]
                if matching_h_clusters:
                    seen_merged_lower.add(phrase_lower)
                    merged_terms.append({
                        "term": phrase,
                        "contribution": cl["contribution"],
                        "match_type": "lexical",
                        "candidate_spans": [{"start": cl["start"], "end": cl["end"], "text": phrase}],
                        "historical_spans": [
                            {"start": hc["start"], "end": hc["end"], "text": hc["text"]}
                            for hc in matching_h_clusters
                        ],
                    })
                    for hc in matching_h_clusters:
                        h_phrase = hc["text"]
                        if _find_whole_spans(text_cand_str, h_phrase.lower()):
                            c_snip = extract_snippet(text_cand_str, h_phrase)
                            h_snip = extract_snippet(text_hist_str, h_phrase)
                            if c_snip and h_snip and verify_snippet(c_snip, text_cand_str, h_phrase) and verify_snippet(h_snip, text_hist_str, h_phrase):
                                legacy_shared_terms.append({
                                    "term": h_phrase,
                                    "term_cosine_contribution": hc["contribution"],
                                    "candidate_snippet": c_snip,
                                    "historical_snippet": h_snip,
                                })

        # Add synonym entries
        for syn in synonym_entries:
            merged_terms.append(syn)

        merged_terms.sort(key=lambda x: x["contribution"], reverse=True)
        legacy_shared_terms.sort(key=lambda x: x["term_cosine_contribution"], reverse=True)

        # Deduplicate legacy_shared_terms by lowercased term
        dedup_legacy: List[Dict[str, Any]] = []
        seen_leg: set[str] = set()
        for item in legacy_shared_terms:
            tl = item["term"].lower()
            if tl not in seen_leg:
                seen_leg.add(tl)
                dedup_legacy.append(item)

        top_merged = merged_terms[:top_n]
        snippet_groups = self._build_grouped_snippets(
            text_cand_str=text_cand_str,
            text_hist_str=text_hist_str,
            merged_terms=top_merged,
            match_type="lexical",
        )
        return top_merged, dedup_legacy[:top_n], snippet_groups

    def _build_grouped_snippets(
        self,
        text_cand_str: str,
        text_hist_str: str,
        merged_terms: List[Dict[str, Any]],
        match_type: str = "lexical",
        semantic_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Group all highlight spans into unique non-overlapping snippet windows so each
        Candidate <-> Historical text pair is returned once instead of per-term duplicates.
        """
        if not merged_terms:
            return []

        def _collect_windows(text: str, span_key: str) -> List[Tuple[int, int, List[Dict[str, Any]]]]:
            raw_wins: List[Tuple[int, int, Dict[str, Any]]] = []
            for mt in merged_terms:
                for sp in mt.get(span_key, []):
                    ws, we = _compute_snapped_window(text, sp["start"], sp["end"], window=90)
                    raw_wins.append((
                        ws,
                        we,
                        {
                            "start": sp["start"],
                            "end": sp["end"],
                            "text": sp["text"],
                            "term": mt["term"],
                            "contribution": mt["contribution"],
                            "match_type": mt["match_type"],
                        },
                    ))
            if not raw_wins:
                return []
            raw_wins.sort(key=lambda x: (x[0], x[1]))
            grouped: List[Tuple[int, int, List[Dict[str, Any]]]] = []
            for ws, we, hl in raw_wins:
                if grouped and ws <= grouped[-1][1] + 40:
                    prev_ws, prev_we, prev_hls = grouped[-1]
                    prev_hls.append(hl)
                    grouped[-1] = (prev_ws, max(prev_we, we), prev_hls)
                else:
                    grouped.append((ws, we, [hl]))
            return grouped

        cand_wins = _collect_windows(text_cand_str, "candidate_spans")
        hist_wins = _collect_windows(text_hist_str, "historical_spans")
        if not cand_wins or not hist_wins:
            return []

        snippet_groups: List[Dict[str, Any]] = []
        # Pair each candidate window with the historical window sharing the most matched terms
        for c_ws, c_we, c_hls in cand_wins:
            c_terms = {h["term"] for h in c_hls}
            best_h_win = max(
                hist_wins,
                key=lambda hw: len(c_terms & {h["term"] for h in hw[2]}),
            )
            h_ws, h_we, h_hls = best_h_win

            c_snip, c_body_start, c_prefix_len = _format_window_snippet(text_cand_str, c_ws, c_we)
            h_snip, h_body_start, h_prefix_len = _format_window_snippet(text_hist_str, h_ws, h_we)

            def _rebase_highlights(hls: List[Dict[str, Any]], body_start: int, prefix_len: int, snip: str) -> List[Dict[str, Any]]:
                out: List[Dict[str, Any]] = []
                seen_spans: set[Tuple[int, int]] = set()
                for hl in hls:
                    rel_s = hl["start"] - body_start + prefix_len
                    rel_e = hl["end"] - body_start + prefix_len
                    if 0 <= rel_s < rel_e <= len(snip) and (rel_s, rel_e) not in seen_spans:
                        seen_spans.add((rel_s, rel_e))
                        out.append({
                            "start": rel_s,
                            "end": rel_e,
                            "text": snip[rel_s:rel_e],
                            "term": hl["term"],
                            "contribution": hl["contribution"],
                            "match_type": hl["match_type"],
                        })
                out.sort(key=lambda x: x["start"])
                return out

            rebased_c = _rebase_highlights(c_hls, c_body_start, c_prefix_len, c_snip)
            rebased_h = _rebase_highlights(h_hls, h_body_start, h_prefix_len, h_snip)
            group_terms = list(dict.fromkeys(h["term"] for h in rebased_c + rebased_h))

            snippet_groups.append({
                "candidate_snippet": c_snip,
                "historical_snippet": h_snip,
                "match_type": match_type,
                "semantic_score": semantic_score,
                "terms": group_terms,
                "candidate_highlights": rebased_c,
                "historical_highlights": rebased_h,
            })

        # Deduplicate identical snippet pairs
        seen_pairs: set[Tuple[str, str]] = set()
        unique_groups: List[Dict[str, Any]] = []
        for sg in snippet_groups:
            key = (sg["candidate_snippet"], sg["historical_snippet"])
            if key not in seen_pairs:
                seen_pairs.add(key)
                unique_groups.append(sg)
        return unique_groups

    def _extract_semantic_fallback(
        self,
        text_cand_str: str,
        text_hist_str: str,
        sim_semantic: float,
        top_n: int = 2,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Compute sentence/clause-level dense cosine similarity when lexical TF-IDF has 0 matches
        but semantic similarity is positive, returning aligned Semantic Match snippets.
        """
        if self.dense_extractor is None or sim_semantic <= 0.0 or not text_cand_str or not text_hist_str:
            return [], []

        cand_units = _split_semantic_units(text_cand_str)
        hist_units = _split_semantic_units(text_hist_str)
        if not cand_units or not hist_units:
            return [], []

        self.dense_extractor._lazy_load_model()
        c_vecs = self.dense_extractor.model.encode(
            [u[2] for u in cand_units], convert_to_numpy=True, normalize_embeddings=True
        )
        h_vecs = self.dense_extractor.model.encode(
            [u[2] for u in hist_units], convert_to_numpy=True, normalize_embeddings=True
        )
        sim_matrix = np.clip(c_vecs @ h_vecs.T, 0.0, 1.0)

        # Pick top non-overlapping unit alignments
        flat_indices = np.argsort(sim_matrix, axis=None)[::-1]
        used_c: set[int] = set()
        used_h: set[int] = set()
        merged_terms: List[Dict[str, Any]] = []
        best_score = float(np.max(sim_matrix))

        for flat_idx in flat_indices:
            ci, hi = divmod(int(flat_idx), len(hist_units))
            score = float(sim_matrix[ci, hi])
            if ci in used_c or hi in used_h:
                continue
            if merged_terms and score < 0.20:
                break
            if score <= 0.05 and merged_terms:
                break
            used_c.add(ci)
            used_h.add(hi)

            c_start, c_end, c_txt = cand_units[ci]
            h_start, h_end, h_txt = hist_units[hi]
            label = f"Semantic Match ({score:.3f})" if len(merged_terms) == 0 else f"Semantic Match #{len(merged_terms) + 1} ({score:.3f})"
            merged_terms.append({
                "term": label,
                "contribution": round(score, 4),
                "match_type": "semantic",
                "candidate_spans": [{"start": c_start, "end": c_end, "text": c_txt}],
                "historical_spans": [{"start": h_start, "end": h_end, "text": h_txt}],
            })
            if len(merged_terms) >= top_n:
                break

        if not merged_terms:
            return [], []

        snippets = self._build_grouped_snippets(
            text_cand_str=text_cand_str,
            text_hist_str=text_hist_str,
            merged_terms=merged_terms,
            match_type="semantic",
            semantic_score=round(best_score, 4),
        )
        return merged_terms, snippets

    def extract_section_evidence_details(
        self,
        sec_name: str,
        text_candidate: str,
        text_historical: str,
        sim_semantic: float = 0.0,
        top_n: int = 5,
    ) -> Dict[str, Any]:
        """
        Extract complete evidence for a section: merged lexical/synonym phrases,
        semantic fallback snippets when lexical overlap is 0, and raw texts.
        """
        text_cand_str = str(text_candidate or "").strip()
        text_hist_str = str(text_historical or "").strip()

        if not text_cand_str or not text_hist_str:
            return {
                "candidate_text": text_cand_str,
                "historical_text": text_hist_str,
                "match_type": "none",
                "merged_terms": [],
                "snippets": [],
                "shared_terms": [],
                "message": "No informative shared terms identified for this section.",
            }

        merged_terms, legacy_shared, snippet_groups = self._collect_lexical_and_synonym_matches(
            sec_name=sec_name,
            text_cand_str=text_cand_str,
            text_hist_str=text_hist_str,
            top_n=top_n,
        )

        if merged_terms:
            return {
                "candidate_text": text_cand_str,
                "historical_text": text_hist_str,
                "match_type": "lexical",
                "merged_terms": merged_terms,
                "snippets": snippet_groups,
                "shared_terms": legacy_shared,
                "message": "Shared lexical evidence identified.",
            }

        # Semantic Evidence Fallback when lexical overlap is 0 but semantic similarity > 0
        sem_terms, sem_snippets = self._extract_semantic_fallback(
            text_cand_str=text_cand_str,
            text_hist_str=text_hist_str,
            sim_semantic=sim_semantic,
            top_n=2,
        )
        if sem_terms:
            return {
                "candidate_text": text_cand_str,
                "historical_text": text_hist_str,
                "match_type": "semantic",
                "merged_terms": sem_terms,
                "snippets": sem_snippets,
                "shared_terms": [],
                "message": "Semantic conceptual alignment detected via dense embeddings.",
            }

        return {
            "candidate_text": text_cand_str,
            "historical_text": text_hist_str,
            "match_type": "none",
            "merged_terms": [],
            "snippets": [],
            "shared_terms": [],
            "message": "No informative shared terms identified for this section.",
        }

    def extract_shared_terms(
        self,
        sec_name: str,
        text_candidate: str,
        text_historical: str,
        top_n: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Identify deduplicated, merged shared informative terms verified against both source texts.
        """
        details = self.extract_section_evidence_details(
            sec_name=sec_name,
            text_candidate=text_candidate,
            text_historical=text_historical,
            sim_semantic=0.0,
            top_n=top_n,
        )
        return details["shared_terms"]

    def explain_pair(
        self,
        candidate_dict: Dict[str, Any],
        historical_row: Union[pd.Series, Dict[str, Any]],
        top_n_terms: int = 5,
        scoring_mode: Optional[str] = None,
        hybrid_alpha: Optional[float] = None,
        cand_dense_embeddings: Optional[Dict[str, Optional[np.ndarray]]] = None
    ) -> Dict[str, Any]:
        """
        Generate a transparent section-by-section and model-contribution breakdown
        for a pair of proposals (candidate vs historical).
        Computes both lexical (TF-IDF) and semantic (Dense) section similarities.
        """
        if isinstance(historical_row, pd.Series):
            historical_dict = historical_row.to_dict()
        else:
            historical_dict = dict(historical_row)

        mode = (scoring_mode or self.scoring_mode).lower()
        if mode in {"tuned", "tuned_hybrid"}:
            mode = "tuned_hybrid"
        alpha = float(hybrid_alpha if hybrid_alpha is not None else self.hybrid_alpha)

        section_scores = {}
        section_lexical = {}
        section_semantic = {}
        section_hybrid = {}
        section_contributions = {}
        section_evidence = {}
        unrounded_contribs = []

        hist_id = str(historical_dict.get("project_id", ""))
        hist_idx = self.dense_extractor.project_to_index.get(hist_id) if self.dense_extractor is not None else None

        # 1. Compute section similarities & signed model contributions
        for idx, sec_name in enumerate(self.section_names):
            col = self.section_cols[sec_name]
            cand_text = str(candidate_dict.get(col, "")).strip()
            hist_text = str(historical_dict.get(col, "")).strip()

            # --- A. Lexical Similarity (TF-IDF) ---
            vec: TfidfVectorizer = self.tfidf_extractor.vectorizers.get(sec_name)
            if cand_text and hist_text and vec is not None:
                v_cand = vec.transform([cand_text])
                v_hist = vec.transform([hist_text])
                raw_tf = float(cosine_similarity(v_cand, v_hist)[0, 0])
                sim_lexical = float(np.clip(raw_tf, 0.0, 1.0))
            else:
                sim_lexical = 0.0

            # --- B. Semantic Similarity (Dense) ---
            if self.dense_extractor is not None and hist_idx is not None and cand_text and hist_text:
                if cand_dense_embeddings and cand_dense_embeddings.get(sec_name) is not None:
                    cand_emb = cand_dense_embeddings[sec_name]
                else:
                    self.dense_extractor._lazy_load_model()
                    cand_emb = self.dense_extractor.model.encode(
                        [cand_text], convert_to_numpy=True, normalize_embeddings=True
                    )[0]

                hist_emb = self.dense_extractor.embeddings[sec_name][hist_idx]
                raw_cosine = float(np.dot(hist_emb, cand_emb))
                # Production scoring layer clamps negative semantic cosines to [0.0, 1.0]
                sim_semantic = float(np.clip(raw_cosine, 0.0, 1.0))
            else:
                sim_semantic = 0.0

            # --- C. Convex Hybrid Combination ---
            sim_hybrid_val = float(alpha * sim_lexical + (1.0 - alpha) * sim_semantic)
            sim_hybrid_val = float(np.clip(sim_hybrid_val, 0.0, 1.0))

            effective_sim = sim_hybrid_val if mode in {"hybrid", "tuned_hybrid"} else sim_lexical

            weight = float(self.coef_[idx])
            signed_contrib = effective_sim * weight
            unrounded_contribs.append(signed_contrib)

            section_scores[sec_name] = round(effective_sim, 4)
            section_lexical[sec_name] = round(sim_lexical, 4)
            section_semantic[sec_name] = round(sim_semantic, 4)
            section_hybrid[sec_name] = round(sim_hybrid_val, 4)
            section_contributions[sec_name] = round(signed_contrib, 4)

            # Deduplicated lexical/synonym evidence + semantic fallback + raw texts
            ev_details = self.extract_section_evidence_details(
                sec_name=sec_name,
                text_candidate=cand_text,
                text_historical=hist_text,
                sim_semantic=sim_semantic,
                top_n=top_n_terms,
            )
            shared_terms = ev_details["shared_terms"]
            merged_terms = ev_details["merged_terms"]
            lexical_count = len(merged_terms) if ev_details["match_type"] == "lexical" else len(shared_terms)
            section_evidence[sec_name] = {
                "similarity_score": round(effective_sim, 4),
                "model_weight": round(weight, 4),
                "signed_contribution": round(signed_contrib, 4),
                "shared_terms_count": lexical_count,
                "shared_terms": shared_terms,
                "candidate_text": ev_details["candidate_text"],
                "historical_text": ev_details["historical_text"],
                "match_type": ev_details["match_type"],
                "merged_terms": merged_terms,
                "snippets": ev_details["snippets"],
                "message": ev_details["message"],
            }

        # 2. Additive Reconstruction Check
        sum_of_contributions = float(sum(section_contributions.values()))
        raw_prediction = float(round(float(self.intercept_), 4) + sum_of_contributions)
        clipped_prediction = float(np.clip(raw_prediction, 0.0, 4.0))
        novelty_score_pct = calculate_novelty_score(clipped_prediction)
        novelty_tier = get_novelty_level(novelty_score_pct)

        # 3. Ranked Sections (by effective similarity descending)
        ranked_sections = sorted(
            [
                {
                    "section": sec,
                    "column": self.section_cols[sec],
                    "raw_similarity": section_scores[sec],
                    "lexical_similarity": section_lexical[sec],
                    "semantic_similarity": section_semantic[sec],
                    "hybrid_similarity": section_hybrid[sec],
                    "model_weight": round(float(self.coef_[i]), 4),
                    "signed_contribution": section_contributions[sec]
                }
                for i, sec in enumerate(self.section_names)
            ],
            key=lambda x: x["raw_similarity"],
            reverse=True
        )

        return {
            "historical_project_id": str(historical_dict.get("project_id", "UNKNOWN")),
            "historical_project_title": str(historical_dict.get("project_title", "N/A")),
            "historical_domain": str(historical_dict.get("domain", "N/A")),
            "scoring_mode": mode,
            "hybrid_alpha": round(alpha, 4) if mode in {"hybrid", "tuned_hybrid"} else 1.0,
            "predicted_similarity": round(clipped_prediction, 4),
            "raw_similarity_prediction": round(raw_prediction, 4),
            "clipped_prediction": round(clipped_prediction, 4),
            "novelty_score_pct": round(novelty_score_pct, 2),
            "novelty_category": novelty_tier,
            "intercept": round(float(self.intercept_), 4),
            "sum_of_contributions": round(sum_of_contributions, 4),
            "reconstructed_raw_prediction": round(raw_prediction, 4),
            "section_similarity_scores": section_scores,
            "section_lexical_scores": section_lexical,
            "section_semantic_scores": section_semantic,
            "section_hybrid_scores": section_hybrid,
            "section_signed_contributions": section_contributions,
            "ranked_sections": ranked_sections,
            "section_evidence": section_evidence,
            "disclaimers": {
                "corpus_relativity": (
                    "Novelty score is an estimated heuristic relative to the current database. "
                    "It does not establish absolute originality or prove plagiarism."
                ),
                "lexical_vs_semantic": (
                    "Lexical similarity (TF-IDF) captures exact n-gram and vocabulary overlap, while "
                    "semantic similarity (Dense embeddings) captures conceptual and topical resemblance. "
                    "High conceptual resemblance indicates shared academic themes, not copying or plagiarism."
                ),
                "model_attribution": (
                    "Model feature contributions represent linear additive associations (sum(w_i * s_i) + b), "
                    "not causal explanations of copying, duplication, or lack of merit."
                ),
                "evidence_integrity": (
                    "Shared keywords indicate lexical topic overlap, not academic plagiarism or definitive lack of novelty."
                )
            }
        }

    def explain_proposal(
        self,
        candidate_dict: Dict[str, Any],
        top_k: int = 5,
        exclude_self: bool = True,
        scoring_mode: Optional[str] = None,
        hybrid_alpha: Optional[float] = None,
        candidate_limit: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Rank historical projects against candidate proposal, exclude self-matching,
        and generate explainable reports for the top K similar prior projects.
        Implements a Two-Stage Candidate Retrieval Architecture:
          Stage 1: Lexical TF-IDF candidate retrieval across all eligible corpus projects (Top 50 shortlisted).
          Stage 2: Dense transformer semantic similarity evaluated ONLY on the shortlisted candidates.
          Stage 3: Hybrid 60:40 ranking and top-K selection.
          Stage 4: Corpus-relative novelty score calculation and section evidence generation.
        """
        mode = (scoring_mode or self.scoring_mode).lower()
        if mode in {"tuned", "tuned_hybrid", "two_stage", "two_stage_hybrid"}:
            mode = "tuned_hybrid"
        elif mode not in {"tfidf", "hybrid"}:
            raise ValueError(f"Unsupported scoring_mode: '{mode}'. Must be 'tfidf', 'hybrid', or 'tuned_hybrid'.")

        alpha = float(hybrid_alpha if hybrid_alpha is not None else self.hybrid_alpha)
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"hybrid_alpha must be between 0.0 and 1.0, got: {alpha}")

        limit = int(candidate_limit if candidate_limit is not None else self.candidate_limit)
        if limit <= 0:
            limit = 50

        if mode in {"hybrid", "tuned_hybrid"} and self.dense_extractor is None:
            raise RuntimeError(
                "Hybrid scoring mode requested, but no SectionDenseEmbeddingExtractor is loaded. "
                "Ensure dense model artifact is initialized."
            )

        # ---------------------------------------------------------------------
        # Stage 1: TF-IDF Candidate Retrieval across all reference corpus projects
        # ---------------------------------------------------------------------
        sim_df = self.tfidf_extractor.compute_candidate_similarity(candidate_dict)

        # Merge metadata (project_title, domain), restricting strictly to active projects_df
        merged_df = pd.merge(
            sim_df,
            self.projects_df[["project_id", "project_title", "domain"]],
            on="project_id",
            how="inner"
        )

        # Exclude self-matching strictly by reliable, explicit project identity
        eligible_df = merged_df.copy()
        candidate_id = candidate_dict.get("project_id")

        if exclude_self and candidate_id:
            cand_id_str = str(candidate_id).strip().lower()
            if cand_id_str and cand_id_str != "new_proposal":
                exclude_mask = eligible_df["project_id"].astype(str).str.strip().str.lower() == cand_id_str
                eligible_df = eligible_df[~exclude_mask]

        if len(eligible_df) == 0:
            raise ValueError("No eligible historical projects available for comparison after self-exclusion.")

        stage1_candidates_evaluated = len(eligible_df)
        cand_dense_embeddings: Optional[Dict[str, Optional[np.ndarray]]] = None

        if mode in {"hybrid", "tuned_hybrid"}:
            # Stage 1: Rank all eligible projects by TF-IDF similarity to select candidate matches (Top 50)
            X_tfidf = eligible_df[self.feature_names].to_numpy(dtype=float)
            tfidf_raw = self.intercept_ + (X_tfidf @ self.coef_)
            tfidf_clipped = np.clip(tfidf_raw, 0.0, 4.0)
            eligible_df["tfidf_score"] = tfidf_clipped
            eligible_df["tfidf_raw"] = tfidf_raw

            ranked_stage1_df = eligible_df.sort_values(
                by=["tfidf_score", "tfidf_raw", "project_id"],
                ascending=[False, False, True]
            ).reset_index(drop=True)

            # Select Top 50 candidates (or fewer if corpus is smaller)
            shortlist_n = min(limit, len(ranked_stage1_df))
            shortlisted_df = ranked_stage1_df.iloc[:shortlist_n].copy().reset_index(drop=True)
            shortlist_pids = list(shortlisted_df["project_id"])

            # -----------------------------------------------------------------
            # Stage 2: Semantic Similarity (Restricted ONLY to shortlisted candidates)
            # -----------------------------------------------------------------
            self.dense_extractor._lazy_load_model()
            cand_dense_embeddings = {}
            for sec_name, col in self.section_cols.items():
                cand_text = str(candidate_dict.get(col, "")).strip()
                if cand_text:
                    cand_dense_embeddings[sec_name] = self.dense_extractor.model.encode(
                        [cand_text], convert_to_numpy=True, normalize_embeddings=True
                    )[0]
                else:
                    cand_dense_embeddings[sec_name] = None

            # Map project IDs to row indices in stored dense embedding matrix
            shortlist_indices = [
                self.dense_extractor.project_to_index.get(pid, -1)
                for pid in shortlist_pids
            ]

            dense_sims = {}
            for sec_name in self.section_names:
                cand_vec = cand_dense_embeddings[sec_name]
                clamped_dots = np.zeros(len(shortlist_pids), dtype=float)
                if cand_vec is not None:
                    valid_mask = [idx != -1 for idx in shortlist_indices]
                    if any(valid_mask):
                        valid_sub_indices = [idx for idx in shortlist_indices if idx != -1]
                        shortlist_embs = self.dense_extractor.embeddings[sec_name][valid_sub_indices]
                        raw_dots = np.dot(shortlist_embs, cand_vec)
                        valid_clamped = np.clip(raw_dots, 0.0, 1.0)

                        v_i = 0
                        for i, is_valid in enumerate(valid_mask):
                            if is_valid:
                                clamped_dots[i] = valid_clamped[v_i]
                                v_i += 1
                dense_sims[f"{sec_name}_dense_similarity"] = clamped_dots

            # -----------------------------------------------------------------
            # Stage 3: Hybrid Ranking (Fixed 60:40 formula)
            # -----------------------------------------------------------------
            for sec_name in self.section_names:
                tf_col = f"{sec_name}_similarity"
                dn_col = f"{sec_name}_dense_similarity"
                shortlisted_df[f"{sec_name}_lexical_similarity"] = shortlisted_df[tf_col]
                shortlisted_df[f"{sec_name}_semantic_similarity"] = dense_sims[dn_col]
                shortlisted_df[tf_col] = alpha * shortlisted_df[tf_col] + (1.0 - alpha) * dense_sims[dn_col]

            X_hybrid = shortlisted_df[self.feature_names].to_numpy(dtype=float)
            hybrid_raw = self.intercept_ + (X_hybrid @ self.coef_)
            hybrid_clipped = np.clip(hybrid_raw, 0.0, 4.0)

            shortlisted_df["predicted_similarity"] = hybrid_clipped
            shortlisted_df["raw_prediction"] = hybrid_raw

            # Sort shortlisted candidates by descending hybrid score
            ranked_df = shortlisted_df.sort_values(
                by=["predicted_similarity", "raw_prediction", "project_id"],
                ascending=[False, False, True]
            ).reset_index(drop=True)

            stage2_shortlist_size = shortlist_n
            retrieval_stage_str = "two_stage"
        else:
            # Single-stage TF-IDF baseline mode
            X = eligible_df[self.feature_names].to_numpy(dtype=float)
            raw_preds = self.intercept_ + (X @ self.coef_)
            clipped_preds = np.clip(raw_preds, 0.0, 4.0)

            eligible_df["predicted_similarity"] = clipped_preds
            eligible_df["raw_prediction"] = raw_preds

            ranked_df = eligible_df.sort_values(
                by=["predicted_similarity", "raw_prediction", "project_id"],
                ascending=[False, False, True]
            ).reset_index(drop=True)

            stage2_shortlist_size = 0
            retrieval_stage_str = "stage1_tfidf_only"

        # ---------------------------------------------------------------------
        # Stage 4: Novelty Evaluation
        # ---------------------------------------------------------------------
        top_k_actual = min(top_k, len(ranked_df))
        top_matches_df = ranked_df.iloc[:top_k_actual]

        max_sim = float(ranked_df.iloc[0]["predicted_similarity"])
        overall_novelty_pct = calculate_novelty_score(max_sim)
        novelty_tier = get_novelty_level(overall_novelty_pct)

        # Generate detailed section-level evidence and keyword overlap for top matches
        match_explanations = []
        for _, row in top_matches_df.iterrows():
            hist_proj_row = self.projects_df[self.projects_df["project_id"] == row["project_id"]].iloc[0]
            exp = self.explain_pair(
                candidate_dict=candidate_dict,
                historical_row=hist_proj_row,
                scoring_mode=mode,
                hybrid_alpha=alpha,
                cand_dense_embeddings=cand_dense_embeddings
            )
            match_explanations.append(exp)

        if mode == "tuned_hybrid":
            formula_str = (
                f"two_stage_hybrid_similarity = {alpha:.2f} * tfidf_similarity + {1.0 - alpha:.2f} * semantic_similarity; "
                "predicted_similarity = sum(w_i * hybrid_similarity_i) + intercept"
            )
            model_ver_str = "phase5_tuned_hybrid_v1.0"
        elif mode == "hybrid":
            formula_str = (
                f"hybrid_similarity = {alpha:.2f} * tfidf_similarity + {1.0 - alpha:.2f} * semantic_similarity; "
                "predicted_similarity = sum(w_i * hybrid_similarity_i) + intercept"
            )
            model_ver_str = "1.0-hybrid"
        else:
            formula_str = "predicted_similarity = sum(w_i * tfidf_similarity_i) + intercept"
            model_ver_str = "1.0-tfidf"

        return {
            "candidate_proposal_title": candidate_dict.get("project_title", "N/A"),
            "candidate_project_id": candidate_dict.get("project_id", "NEW_PROPOSAL"),
            "scoring_mode": mode,
            "hybrid_alpha": round(alpha, 4) if mode in {"hybrid", "tuned_hybrid"} else 1.0,
            "scoring_formula": formula_str,
            "model_version": model_ver_str,
            "retrieval_stage": retrieval_stage_str,
            "stage1_candidates_evaluated": stage1_candidates_evaluated,
            "stage2_shortlist_size": stage2_shortlist_size,
            "candidate_limit": limit,
            "corpus_size_evaluated": stage1_candidates_evaluated,
            "max_similarity_score": round(max_sim, 4),
            "overall_novelty_score_pct": round(overall_novelty_pct, 2),
            "novelty_assessment_tier": novelty_tier,
            "top_k_requested": top_k,
            "top_k_returned": top_k_actual,
            "top_matches": match_explanations,
            "framework_disclaimers": {
                "corpus_relativity": (
                    "Novelty score is an estimated heuristic relative to the current database, "
                    "not proof of absolute academic originality, and does not prove plagiarism."
                ),
                "threshold_notice": (
                    "Novelty assessment tiers are heuristic benchmark rules relative to the indexed database "
                    "and require faculty panel review and domain-specific validation."
                ),
                "lexical_vs_semantic": (
                    "Lexical similarity evaluates exact wording and n-gram overlap, whereas semantic similarity "
                    "captures high-level conceptual alignment. High semantic similarity indicates topical "
                    "resemblance in embedding space, not proof of copying or plagiarism."
                ),
                "synthetic_ground_truth": (
                    "All benchmark similarity ratings in this system originate from synthetic heuristic labels, "
                    "not verified faculty adjudications."
                ),
                "non_causal_attribution": (
                    "Linear model feature attributions represent statistical associations rather than causal evidence, "
                    "and are not SHAP or LIME surrogate model explanations."
                )
            }
        }
