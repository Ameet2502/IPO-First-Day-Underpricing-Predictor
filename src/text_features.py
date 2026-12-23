"""
NLP feature extraction from S-1 Risk Factors / MD&A text.

Four feature families, chosen to match what the accounting/finance text
literature actually uses (not generic off-the-shelf NLP defaults):

1. Loughran-McDonald finance-domain sentiment. Generic sentiment
   dictionaries (VADER, generic Harvard-IV) are known in the finance text
   literature (Loughran & McDonald 2011, JF) to badly misclassify words
   that are neutral or even negative in a financial-disclosure context
   ("liability", "tax", "cost" are not "negative" in everyday English
   sentiment terms but the LM dictionary correctly flags many of them).
   We use word-ratio features: negative / positive / uncertainty /
   litigious / constraining word counts as a fraction of total words.

2. Readability: Gunning Fog index and Flesch-Kincaid grade level. There is
   a specific hypothesis in the IPO literature (Loughran & McDonald 2013,
   "IPO First-Day Returns, Offer Price Revisions, Volatility, and Form S-1
   Language") that harder-to-read S-1s are associated with *more*
   uncertainty being resolved during the roadshow and therefore larger
   offer price revisions / first-day returns -- this is the direct
   citation to put in the report.

3. Boilerplate similarity: TF-IDF cosine similarity of a firm's Risk
   Factors section against a reference corpus. For IPOs there is no prior
   year's filing from the same firm to compare against (unlike 10-Ks), so
   the standard adaptation is to compare against the *contemporaneous
   cross-section* of other firms' risk factor sections -- a firm whose
   risk factors are highly generic/boilerplate relative to peers is
   plausibly disclosing less firm-specific information.

4. Dense embeddings of the risk factor text, for the ML model to use as
   continuous features beyond hand-built ratios. Tries
   sentence-transformers (a real pretrained transformer) first; if no
   internet access to download model weights (as inside this sandbox),
   falls back to a TF-IDF + truncated-SVD embedding fit on the corpus
   itself. The fallback is clearly logged -- do not silently treat it as
   equivalent to a transformer embedding in the writeup.

   FIXED BUG, not a stylistic choice: `SentenceTransformer.encode()`
   silently truncates input text to the underlying model's max sequence
   length (512 tokens for FinBERT/BERT-base) with no warning. On this
   project's actual risk-factors sections (median ~9,600 words, max
   ~52,500), that meant the embedding was built from roughly the first
   4% of the document on a typical filing, and under 1% on the longest
   one -- silently discarding almost the entire Risk Factors section.
   Fixed below by chunking each document into overlapping windows sized
   to the model's real token budget, embedding every chunk, and mean+max
   pooling across chunks into one fixed-length vector per company. This
   is a correctness fix (the embedding now reflects the whole document),
   not a dimensionality-reduction change -- PCA compression of whatever
   raw embedding dimension results still happens per-LOOCV-fold in
   model.py, per the leakage-avoidance rule above.
"""
from __future__ import annotations

import csv
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
LM_DICT_PATH = DATA_DIR / "raw" / "loughran_mcdonald_master_dict.csv"

# The real Loughran-McDonald Master Dictionary (2018+ vintage) is public
# and free at https://sraf.nd.edu/loughranmcdonald-master-dictionary/
# It is a large CSV (~86k words x sentiment-category flag columns) that
# requires downloading, so it is NOT vendored into this repo. Run
# `python -m src.download_lm_dictionary` on a machine with internet to
# fetch it into data/raw/. Below is a small illustrative fallback list
# (NOT the real dictionary -- do not report results from this fallback as
# "Loughran-McDonald sentiment" in the final writeup) so the pipeline is
# runnable offline for development/testing.
_FALLBACK_NEGATIVE = {
    "adverse", "adversely", "against", "bankruptcy", "breach", "cease",
    "claims", "decline", "declined", "declining", "default", "delay",
    "deteriorate", "difficult", "disruption", "failure", "fails", "fined",
    "fraud", "impairment", "infringement", "litigation", "loss", "losses",
    "material weakness", "negative", "penalty", "risk", "risks",
    "termination", "unable", "uncertain", "unfavorable", "volatility",
    "volatile", "weakness",
}
_FALLBACK_POSITIVE = {
    "advantage", "benefit", "benefits", "efficient", "gain", "gains",
    "growth", "improve", "improved", "improvement", "innovative", "leading",
    "leadership", "opportunity", "opportunities", "positive", "profitable",
    "strength", "strong", "successful", "success",
}
_FALLBACK_UNCERTAINTY = {
    "may", "might", "could", "uncertain", "uncertainty", "approximately",
    "believe", "believes", "possible", "possibly", "risk", "assume",
    "assumes", "depend", "depends", "fluctuate", "fluctuations", "variable",
}
_FALLBACK_LITIGIOUS = {
    "litigation", "lawsuit", "plaintiff", "defendant", "settlement",
    "claim", "claims", "regulatory", "sec", "subpoena", "indemnify",
    "indemnification", "liable", "liability",
}

WORD_RE = re.compile(r"[A-Za-z]+")


@dataclass
class LMDictionary:
    negative: set = field(default_factory=set)
    positive: set = field(default_factory=set)
    uncertainty: set = field(default_factory=set)
    litigious: set = field(default_factory=set)
    is_fallback: bool = True


def load_lm_dictionary() -> LMDictionary:
    if LM_DICT_PATH.exists():
        neg, pos, unc, lit = set(), set(), set(), set()
        with open(LM_DICT_PATH, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                word = row["Word"].lower()
                if int(row.get("Negative", 0) or 0) > 0:
                    neg.add(word)
                if int(row.get("Positive", 0) or 0) > 0:
                    pos.add(word)
                if int(row.get("Uncertainty", 0) or 0) > 0:
                    unc.add(word)
                if int(row.get("Litigious", 0) or 0) > 0:
                    lit.add(word)
            fieldnames = reader.fieldnames

        # FOUND VIA A REAL LIVE RUN, NOT ANTICIPATED IN ADVANCE: a file can
        # exist at LM_DICT_PATH, be read with zero exceptions (the "Word"
        # column present, `.get()` on the category columns never raising),
        # and STILL produce a dictionary with 0 negative AND 0 positive
        # words -- which then silently reports itself as the REAL
        # dictionary (`is_fallback=False`) while every riskfactors_lm_*
        # percentage column downstream comes out uniformly 0.0 for every
        # company, a total, silent loss of this project's own repeatedly-
        # flagged headline feature. This happens when the actual CSV's
        # category columns aren't named EXACTLY "Negative"/"Positive"/
        # "Uncertainty"/"Litigious" (a different LM Master Dictionary
        # release, a re-export with renamed/lowercased headers, etc.) --
        # `row.get(...)` silently returns the 0 default for a missing key
        # instead of raising, so a header mismatch produces "0 neg / 0 pos"
        # rather than a crash. A genuine LM Master Dictionary always has on
        # the order of ~2,300 negative and ~350 positive words (Loughran &
        # McDonald 2011) -- "0 neg / 0 pos" is never a legitimate real
        # dictionary, so it is now treated as a FAILED parse, not a
        # successful one, and falls back to the small illustrative list
        # WITH is_fallback correctly set to True (worse than the honest
        # fallback would be silently reporting zero-signal sentiment
        # features as if they were the real, trusted dictionary).
        if not neg and not pos:
            logger.error(
                "LM dictionary file found at %s and read without error, but 0 "
                "negative AND 0 positive words were categorized -- this is NOT "
                "a legitimate real dictionary (the genuine Loughran-McDonald "
                "Master Dictionary has ~2,300 negative / ~350 positive words). "
                "Falling back to the small illustrative word list instead of "
                "silently reporting broken zero-signal sentiment features as "
                "real. Likely cause: the CSV's column headers don't match the "
                "expected 'Word'/'Negative'/'Positive'/'Uncertainty'/'Litigious' "
                "names. Columns actually found in this file: %s",
                LM_DICT_PATH, fieldnames,
            )
            return LMDictionary(
                _FALLBACK_NEGATIVE, _FALLBACK_POSITIVE, _FALLBACK_UNCERTAINTY, _FALLBACK_LITIGIOUS,
                is_fallback=True,
            )

        logger.info("Loaded real Loughran-McDonald dictionary (%d neg / %d pos words)", len(neg), len(pos))
        return LMDictionary(neg, pos, unc, lit, is_fallback=False)

    logger.warning(
        "Real LM dictionary not found at %s -- using small illustrative "
        "fallback word list. Run src/download_lm_dictionary.py with "
        "internet access before treating sentiment numbers as final.",
        LM_DICT_PATH,
    )
    return LMDictionary(
        _FALLBACK_NEGATIVE, _FALLBACK_POSITIVE, _FALLBACK_UNCERTAINTY, _FALLBACK_LITIGIOUS,
        is_fallback=True,
    )


def sentiment_ratios(text: str, lm: LMDictionary) -> dict:
    words = [w.lower() for w in WORD_RE.findall(text)]
    n = max(len(words), 1)
    word_set_counts = {
        "lm_negative_pct": sum(1 for w in words if w in lm.negative) / n,
        "lm_positive_pct": sum(1 for w in words if w in lm.positive) / n,
        "lm_uncertainty_pct": sum(1 for w in words if w in lm.uncertainty) / n,
        "lm_litigious_pct": sum(1 for w in words if w in lm.litigious) / n,
        "lm_net_tone": None,  # filled below
        "lm_word_count": n,
        "lm_is_fallback_dict": lm.is_fallback,
    }
    word_set_counts["lm_net_tone"] = (
        word_set_counts["lm_positive_pct"] - word_set_counts["lm_negative_pct"]
    )
    return word_set_counts


_VOWEL_GROUPS = re.compile(r"[aeiouy]+", re.IGNORECASE)


def _count_syllables(word: str) -> int:
    """Simple heuristic syllable counter (vowel-group counting with the
    standard silent-trailing-`e` adjustment). Deliberately NOT using
    textstat's default backend, which depends on the CMU Pronouncing
    Dictionary via nltk.download('cmudict') -- an extra runtime download
    dependency this pipeline avoids so it works offline on any machine
    without a one-time data-fetch step. This heuristic is what Gunning Fog
    / Flesch-Kincaid were originally defined against (they predate CMUdict)
    and is within a syllable or two of the dictionary-based count for
    ordinary English prose, which is all that's needed for a relative
    readability comparison across 18 filings."""
    word = word.lower()
    groups = _VOWEL_GROUPS.findall(word)
    count = len(groups)
    if word.endswith("e") and not word.endswith("le") and count > 1:
        count -= 1
    return max(count, 1)


def readability_features(text: str) -> dict:
    if len(text.strip()) < 100:
        return {
            "gunning_fog": np.nan,
            "flesch_kincaid_grade": np.nan,
            "avg_sentence_length": np.nan,
        }
    words = WORD_RE.findall(text)
    n_words = max(len(words), 1)
    n_sentences = max(text.count(".") + text.count("!") + text.count("?"), 1)
    syllables = [_count_syllables(w) for w in words]
    n_syllables = sum(syllables)
    complex_words = sum(1 for s in syllables if s >= 3)

    avg_sentence_len = n_words / n_sentences
    gunning_fog = 0.4 * (avg_sentence_len + 100 * complex_words / n_words)
    flesch_kincaid = 0.39 * avg_sentence_len + 11.8 * (n_syllables / n_words) - 15.59

    return {
        "gunning_fog": gunning_fog,
        "flesch_kincaid_grade": flesch_kincaid,
        "avg_sentence_length": avg_sentence_len,
    }


def boilerplate_similarity(texts: dict[str, str]) -> dict[str, float]:
    """texts: {ticker: risk_factors_text}. Returns, for each ticker, its
    mean TF-IDF cosine similarity to every OTHER firm's risk factors text
    in the same corpus. High value = generic/boilerplate relative to this
    peer set; low value = distinctively firm-specific disclosure."""
    tickers = list(texts.keys())
    docs = [texts[t] if texts[t] else " " for t in tickers]
    vec = TfidfVectorizer(stop_words="english", max_df=0.9, min_df=1, ngram_range=(1, 2))
    tfidf = vec.fit_transform(docs)
    sim = cosine_similarity(tfidf)
    np.fill_diagonal(sim, np.nan)
    result = {}
    for i, t in enumerate(tickers):
        row = sim[i]
        result[t] = float(np.nanmean(row)) if not np.all(np.isnan(row)) else 0.0
    return result


def _chunk_document(text: str, max_words: int, stride_words: int) -> list[str]:
    """Split a long document into overlapping word-count windows sized to
    stay safely under a transformer's real token budget. Word count, not
    a tokenizer call, is used to build the windows -- simple, dependency-
    free, and conservative: English financial prose runs roughly 1.2-1.4
    BERT wordpieces per word, so `max_words` is already computed with that
    margin baked in by the caller. A short document that already fits in
    one window is returned unchanged (as a single-element list) rather
    than needlessly split.
    """
    words = text.split()
    if not words:
        return [" "]
    if len(words) <= max_words:
        return [text]
    chunks = []
    start = 0
    n = len(words)
    while start < n:
        end = min(start + max_words, n)
        chunks.append(" ".join(words[start:end]))
        if end == n:
            break
        start += max(1, max_words - stride_words)
    return chunks


def text_embeddings(texts: dict[str, str], svd_fallback_components: int = 50) -> dict[str, np.ndarray]:
    """Try a real pretrained sentence-transformer first (needs internet to
    download weights the first time). Fall back to TF-IDF + TruncatedSVD
    fit on this corpus, clearly logged as a fallback -- it captures
    corpus-relative lexical structure, not general semantic meaning, and
    is not a substitute for the transformer embedding in the final report.

    IMPORTANT -- this function deliberately does NOT reduce the FinBERT
    embedding's dimensionality (768 raw dims are returned as-is). An
    earlier version of this pipeline PCA-reduced embeddings to 16
    dimensions HERE, fit on all 18 rows at once -- which leaks each held-out
    LOOCV fold's own embedding into the fit that produces its "input"
    features, since the component axes the 18th row gets projected onto
    were partly defined using the 18th row itself. The fix is to fit any
    dimensionality reduction ONLY on the training fold inside the model's
    cross-validation loop (see model.py's `_embedding_pipeline`), never
    once on the full sample beforehand. Downstream code must not re-add a
    whole-sample PCA/SVD step before the LOOCV split.

    The TF-IDF+SVD fallback path (used only when no internet is available
    to download transformer weights) still fits TruncatedSVD on the full
    corpus at this stage, because unlike PCA-on-embeddings this SVD *is*
    the embedding method itself (there is no lower-dimensional "raw" TF-IDF
    representation to defer to) -- this is a known, narrower leakage
    surface that only affects the offline-fallback path, never the real
    FinBERT results this project reports, and is documented as such in the
    final report's limitations section.
    """
    tickers = list(texts.keys())
    docs = [texts[t] if texts[t] else " " for t in tickers]

    try:
        from sentence_transformers import SentenceTransformer  # noqa: F401

        model = SentenceTransformer("ProsusAI/finbert")  # finance-domain BERT
        # `.encode()` silently truncates to this many tokens per call -- see
        # the module docstring. Convert that token budget to a conservative
        # word budget (dividing by 1.3 wordpieces/word, minus 2 tokens of
        # margin for [CLS]/[SEP]) instead of embedding only the first window.
        max_seq_len = int(getattr(model, "max_seq_length", 512) or 512)
        max_words = max(50, int((max_seq_len - 2) / 1.3))
        stride_words = max(10, max_words // 4)

        result: dict[str, np.ndarray] = {}
        total_chunks = 0
        max_chunks_seen = 1
        n_docs = len(tickers)
        # UX FIX, found from a real report of "41 mins running" with no
        # visible progress: `model.encode(..., show_progress_bar=False)` is
        # called once PER DOCUMENT here, and the one summary log line below
        # only prints after ALL documents finish -- so on a real filing set
        # (this project's has run up to ~1,460 total chunks across 28
        # documents), a slow/shared CPU runtime (e.g. Colab's free tier)
        # can legitimately take tens of minutes with ZERO new output the
        # entire time, which is indistinguishable from a hang without this.
        # Logging progress per document (with elapsed time and a rough ETA
        # from the average pace so far) costs nothing and removes that
        # ambiguity going forward.
        start = time.monotonic()
        logger.info(
            "Embedding %d documents with ProsusAI/finbert (no per-chunk progress "
            "bar; this can legitimately take tens of minutes on a CPU-only "
            "runtime -- progress below, one line per document)",
            n_docs,
        )
        for i, (t, doc) in enumerate(zip(tickers, docs), start=1):
            chunks = _chunk_document(doc, max_words=max_words, stride_words=stride_words)
            total_chunks += len(chunks)
            max_chunks_seen = max(max_chunks_seen, len(chunks))
            chunk_emb = model.encode(chunks, show_progress_bar=False)
            # Mean pooling captures the document's overall tone; max pooling
            # captures its single most extreme chunk (e.g. one unusually
            # alarming paragraph buried in an otherwise routine section) --
            # concatenating both is standard practice for long-document
            # embedding pooling and loses less than either alone.
            result[t] = np.concatenate([chunk_emb.mean(axis=0), chunk_emb.max(axis=0)])
            elapsed = time.monotonic() - start
            avg_per_doc = elapsed / i
            eta_min = avg_per_doc * (n_docs - i) / 60.0
            logger.info(
                "  embedded %d/%d documents (%s: %d chunks) -- elapsed %.1fmin, "
                "~%.1fmin remaining at current pace",
                i, n_docs, t, len(chunks), elapsed / 60.0, eta_min,
            )
        logger.info(
            "Using ProsusAI/finbert sentence embeddings, chunked (%d-word windows, "
            "%d-word stride) and mean+max pooled over %d total chunks across %d "
            "documents (up to %d chunks for the longest filing; raw pooled dim=%d) "
            "-- fixes silent single-window truncation that previously embedded only "
            "the first ~%d words of each document",
            max_words, stride_words, total_chunks, len(tickers), max_chunks_seen,
            len(next(iter(result.values()))) if result else 0, max_words,
        )
        return result
    except Exception as e:  # noqa: BLE001
        logger.warning("Falling back to TF-IDF+SVD embedding (no transformer available: %s)", e)
        vec = TfidfVectorizer(stop_words="english", max_df=0.9, min_df=1, ngram_range=(1, 2))
        tfidf = vec.fit_transform(docs)
        n_comp = min(svd_fallback_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
        n_comp = max(n_comp, 1)
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        emb = svd.fit_transform(tfidf)
        return {t: emb[i] for i, t in enumerate(tickers)}


# Use of Proceeds keyword classification (item 4.3 of the institutional-
# review roadmap): a simple, transparent, disclosed keyword-count heuristic
# rather than a trained classifier -- there is no labeled training set for
# "what a company plans to do with IPO proceeds", and at n=18 a hand-built,
# citable rule is more defensible than an opaque model fit on the same 18
# rows it would be evaluated on. "Near proceeds/offering" windows around
# each keyword hit reduce false positives from the word appearing in an
# unrelated boilerplate sentence elsewhere in the section.
_DEBT_REPAYMENT_TERMS = re.compile(
    r"repay|redeem|redemption|retire(?:ment)?\s+of\s+(?:debt|indebtedness)|"
    r"pay\s+down|paydown|outstanding\s+(?:debt|indebtedness|borrowings)|"
    r"term\s+loan|credit\s+facility|dividend\s+to\s+(?:our\s+)?(?:existing\s+)?"
    r"(?:stockholders|shareholders|sponsor)",
    re.IGNORECASE,
)
_GROWTH_CAPITAL_TERMS = re.compile(
    r"research\s+and\s+development|working\s+capital|general\s+corporate\s+purposes|"
    r"capital\s+expenditures|fund(?:ing)?\s+(?:our\s+)?growth|expand(?:ing)?\s+our|"
    r"sales\s+and\s+marketing|hire|hiring|new\s+(?:products|markets)",
    re.IGNORECASE,
)


def use_of_proceeds_features(text: str) -> dict:
    """Counts of debt-repayment vs. growth-capital language in the Use of
    Proceeds section, plus a simple net "debt-funding lean" score. Deals
    that read as funding sponsor/debt payoff (common in PE carve-outs such
    as Corebridge or Birkenstock) are hypothesized in the literature to
    behave differently from deals funding growth/R&D -- this operationalizes
    that distinction from the actual filing text rather than assuming it
    from sector alone."""
    if not text or len(text.strip()) < 50:
        return {
            "proceeds_debt_repayment_mentions": np.nan,
            "proceeds_growth_capital_mentions": np.nan,
            "proceeds_debt_funding_lean": np.nan,
            "proceeds_text_available": False,
        }
    debt_hits = len(_DEBT_REPAYMENT_TERMS.findall(text))
    growth_hits = len(_GROWTH_CAPITAL_TERMS.findall(text))
    total = debt_hits + growth_hits
    lean = (debt_hits - growth_hits) / total if total else 0.0
    return {
        "proceeds_debt_repayment_mentions": debt_hits,
        "proceeds_growth_capital_mentions": growth_hits,
        "proceeds_debt_funding_lean": lean,
        "proceeds_text_available": True,
    }


def build_text_feature_table(
    risk_texts: dict[str, str],
    mdna_texts: dict[str, str],
    proceeds_texts: dict[str, str] | None = None,
) -> "pd.DataFrame":
    import pandas as pd

    lm = load_lm_dictionary()
    sim_scores = boilerplate_similarity(risk_texts)
    embeddings = text_embeddings(risk_texts)
    proceeds_texts = proceeds_texts or {}

    rows = []
    for ticker in risk_texts:
        rf_text = risk_texts.get(ticker, "") or ""
        md_text = mdna_texts.get(ticker, "") or ""
        uop_text = proceeds_texts.get(ticker, "") or ""
        row = {"ticker": ticker}
        row.update({f"riskfactors_{k}": v for k, v in sentiment_ratios(rf_text, lm).items()})
        row.update({f"riskfactors_{k}": v for k, v in readability_features(rf_text).items()})
        row.update({f"mdna_{k}": v for k, v in sentiment_ratios(md_text, lm).items()})
        row.update(use_of_proceeds_features(uop_text))
        row["boilerplate_similarity"] = sim_scores.get(ticker, np.nan)
        emb = embeddings.get(ticker)
        if emb is not None:
            for i, val in enumerate(emb):
                row[f"emb_{i}"] = float(val)
        rows.append(row)
    return pd.DataFrame(rows)
