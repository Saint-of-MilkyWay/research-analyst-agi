"""
Evidence Engine — owns source gathering and evidence normalization.

Inputs:  ticker, hypothesis claims, source policies, retrieval skills.
Outputs: evidence_registry.json, source_notes.md, contradictions.json

Responsibilities:
  - ingest filings, transcripts, news, estimates, alt-data, prior notes
  - assign provenance to every fact
  - score evidence quality
  - detect conflicting evidence
  - track stale vs fresh data
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from v2.schemas.artifacts import (
    Claim,
    Contradiction,
    EvidenceItem,
    EvidenceRegistry,
    ProvenanceTag,
)
from v2.schemas.serialization import save_artifact

logger = logging.getLogger(__name__)

_SEC_BASE = "https://www.sec.gov"
_SEC_DATA_BASE = "https://data.sec.gov"
_SEC_ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"
_SEC_HEADERS = {
    "User-Agent": "ResearchAnalyst research@example.com",
    "Accept-Encoding": "gzip, deflate",
}
_SOURCE_PRIORITY = {
    "filing": 0.9,
    "transcript": 0.8,
    "news": 0.65,
    "estimate": 0.7,
    "alt_data": 0.55,
    "note": 0.5,
}
_NEGATIVE_MARKERS = {
    "decline",
    "decreased",
    "decrease",
    "down",
    "lower",
    "fell",
    "drop",
    "weak",
    "miss",
    "pressure",
    "headwind",
    "risk",
    "slower",
    "contracted",
}
_POSITIVE_MARKERS = {
    "increase",
    "increased",
    "grew",
    "growth",
    "up",
    "higher",
    "strong",
    "beat",
    "improved",
    "expand",
    "expanded",
    "tailwind",
    "record",
}
_STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "with",
    "from",
    "this",
    "have",
    "were",
    "which",
    "into",
    "their",
    "about",
    "there",
    "would",
    "could",
    "should",
    "because",
    "while",
    "after",
    "before",
    "under",
    "between",
    "through",
    "company",
    "quarter",
    "fiscal",
    "reported",
    "report",
    "annual",
    "million",
    "billion",
}


class EvidenceEngine:
    """
    Collects, normalizes, and scores evidence for a set of hypothesis claims.

    All outputs are written to ``workspace/evidence/``.
    """

    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.output_dir = workspace / "evidence"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def collect(
        self,
        ticker: str,
        claims: list[Claim],
        source_policy: dict | None = None,
    ) -> EvidenceRegistry:
        """
        Execute evidence collection for the given claims.

        Returns an EvidenceRegistry and persists all artifacts to disk.
        """
        logger.info(
            "EvidenceEngine.collect — ticker=%s, claims=%d", ticker, len(claims)
        )

        raw_items = self._gather_sources(ticker, claims, source_policy or {})
        evidence_items = self._normalize(raw_items, claims)
        contradictions = self._detect_contradictions(evidence_items)
        coverage = self._compute_coverage(evidence_items)

        registry = EvidenceRegistry(
            items=evidence_items,
            contradictions=contradictions,
            source_coverage=coverage,
        )

        save_artifact(registry, self.output_dir / "evidence_registry.json")
        save_artifact(
            {"contradictions": [c.__dict__ for c in contradictions]},
            self.output_dir / "contradictions.json",
        )
        self._write_source_notes(evidence_items)

        return registry

    def _gather_sources(
        self, ticker: str, claims: list[Claim], policy: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """
        Gather raw evidence sources for a ticker.

        The primary connector is SEC EDGAR, using the company submissions API and
        filing index pages to retrieve recent 10-K / 10-Q documents. The method
        also emits lightweight claim-derived internal notes so the engine always
        returns a non-empty source set for valid inputs.
        """
        normalized_ticker = ticker.strip().upper()
        if not normalized_ticker:
            raise ValueError("ticker must be a non-empty string")

        logger.info("  _gather_sources — ticker=%s", normalized_ticker)
        sources: list[dict[str, Any]] = []

        forms = policy.get("forms", ["10-K", "10-Q"])
        filing_limit = int(policy.get("filing_limit", 3))
        include_claim_notes = bool(policy.get("include_claim_notes", True))

        companyfacts = self._fetch_company_submissions(normalized_ticker)
        cik = str(companyfacts.get("cik", "")).zfill(10)
        recent = companyfacts.get("filings", {}).get("recent", {})
        accessions = recent.get("accessionNumber", [])
        form_types = recent.get("form", [])
        filing_dates = recent.get("filingDate", [])
        primary_docs = recent.get("primaryDocument", [])

        per_form_count: dict[str, int] = {form: 0 for form in forms}
        for idx, form_type in enumerate(form_types):
            if form_type not in forms:
                continue
            if per_form_count[form_type] >= filing_limit:
                continue

            accession = accessions[idx]
            filing_date = filing_dates[idx]
            primary_doc = primary_docs[idx]
            archive_accession = accession.replace("-", "")
            filing_url = (
                f"{_SEC_ARCHIVES_BASE}/{int(cik)}/{archive_accession}/{quote(primary_doc)}"
            )
            index_url = (
                f"{_SEC_ARCHIVES_BASE}/{int(cik)}/{archive_accession}/"
                f"{archive_accession}-index.html"
            )
            raw_text = self._fetch_text_document(filing_url)
            if not raw_text:
                raw_text = self._fetch_text_document(index_url)
            if not raw_text:
                continue

            sources.append(
                {
                    "source_type": "filing",
                    "source_date": filing_date,
                    "source_url": filing_url,
                    "raw_text": raw_text,
                    "form_type": form_type,
                    "ticker": normalized_ticker,
                    "cik": cik,
                }
            )
            per_form_count[form_type] += 1

        if include_claim_notes:
            today = date.today().isoformat()
            for claim in claims:
                claim_text = claim.text.strip()
                if not claim_text:
                    continue
                sources.append(
                    {
                        "source_type": "note",
                        "source_date": today,
                        "source_url": f"internal://claim/{claim.claim_id}",
                        "raw_text": claim_text,
                        "form_type": "internal-claim",
                        "ticker": normalized_ticker,
                        "claim_id": claim.claim_id,
                    }
                )

        if not sources:
            raise ValueError(
                f"No sources gathered for ticker={normalized_ticker}; SEC retrieval failed"
            )

        logger.info("  _gather_sources — gathered %d sources", len(sources))
        return sources

    def _normalize(
        self, raw_items: list[dict[str, Any]], claims: list[Claim]
    ) -> list[EvidenceItem]:
        """
        Normalize raw source records into EvidenceItem objects.

        This implementation uses deterministic extraction heuristics rather than
        an external LLM so it can run in local/offline CI while still assigning
        provenance, linked claims, and bounded confidence scores.
        """
        evidence_items: list[EvidenceItem] = []
        claim_keywords = {
            claim.claim_id: self._tokenize(claim.text) for claim in claims if claim.text.strip()
        }

        for raw in raw_items:
            raw_text = str(raw.get("raw_text", "")).strip()
            if not raw_text:
                continue

            source_type = str(raw.get("source_type", "note"))
            snippets = self._extract_candidate_snippets(raw_text)
            if not snippets:
                snippets = [raw_text[:400]]

            ranked_snippets = self._rank_snippets_against_claims(snippets, claims)
            top_snippets = ranked_snippets[: max(1, min(3, len(ranked_snippets)))]

            for snippet in top_snippets:
                linked_claim_ids = self._link_claims(snippet, claims, claim_keywords)
                normalized_claim = self._normalize_claim_text(snippet, source_type)
                confidence = self._score_confidence(source_type, snippet, linked_claim_ids)
                evidence_id = self._stable_evidence_id(
                    source_type,
                    str(raw.get("source_date", "")),
                    str(raw.get("source_url", "")),
                    snippet,
                )
                evidence_items.append(
                    EvidenceItem(
                        evidence_id=evidence_id,
                        source_type=source_type,
                        source_date=str(raw.get("source_date", "")),
                        source_url=str(raw.get("source_url", "")),
                        quoted_snippet=snippet,
                        normalized_claim=normalized_claim,
                        linked_claim_ids=linked_claim_ids,
                        confidence=confidence,
                        provenance=ProvenanceTag.SOURCED
                        if source_type != "note"
                        else ProvenanceTag.UNVERIFIED,
                        contradiction_tags=[],
                        stale=self._is_stale(str(raw.get("source_date", ""))),
                    )
                )

        deduped_items = self._deduplicate_evidence_items(evidence_items)
        if not deduped_items:
            raise ValueError("Normalization produced no evidence items")
        return deduped_items

    def _detect_contradictions(self, items: list[EvidenceItem]) -> list[Contradiction]:
        """
        Detect conflicts across evidence items.

        Contradictions are flagged when two items discuss overlapping claim IDs or
        similar topics but differ in polarity, quantified values, or stale-vs-fresh
        guidance. Each conflicting item is also annotated with contradiction tags.
        """
        contradictions: list[Contradiction] = []
        seen_pairs: set[tuple[str, str]] = set()

        for index, item_a in enumerate(items):
            tokens_a = self._tokenize(item_a.normalized_claim)
            nums_a = self._extract_numbers(item_a.normalized_claim)
            polarity_a = self._polarity(item_a.normalized_claim)

            for item_b in items[index + 1 :]:
                pair = tuple(sorted((item_a.evidence_id, item_b.evidence_id)))
                if pair in seen_pairs:
                    continue

                tokens_b = self._tokenize(item_b.normalized_claim)
                nums_b = self._extract_numbers(item_b.normalized_claim)
                polarity_b = self._polarity(item_b.normalized_claim)
                shared_claims = set(item_a.linked_claim_ids) & set(item_b.linked_claim_ids)
                topic_overlap = self._jaccard(tokens_a, tokens_b)

                polarity_conflict = (
                    polarity_a != 0 and polarity_b != 0 and polarity_a != polarity_b
                )
                numeric_conflict = self._numbers_conflict(nums_a, nums_b)
                freshness_conflict = item_a.stale != item_b.stale and topic_overlap >= 0.35

                if not shared_claims and topic_overlap < 0.35:
                    continue
                if not any((polarity_conflict, numeric_conflict, freshness_conflict)):
                    continue

                reasons: list[str] = []
                if polarity_conflict:
                    reasons.append("opposite directional language")
                if numeric_conflict:
                    reasons.append("materially different numeric values")
                if freshness_conflict:
                    reasons.append("stale evidence conflicts with fresher evidence")
                severity = self._contradiction_severity(
                    item_a, item_b, polarity_conflict, numeric_conflict, freshness_conflict
                )
                description = (
                    f"Conflict between {item_a.evidence_id} and {item_b.evidence_id}: "
                    + "; ".join(reasons)
                )
                contradictions.append(
                    Contradiction(
                        evidence_id_a=item_a.evidence_id,
                        evidence_id_b=item_b.evidence_id,
                        description=description,
                        resolution="",
                        severity=severity,
                    )
                )
                item_a.contradiction_tags.append(item_b.evidence_id)
                item_b.contradiction_tags.append(item_a.evidence_id)
                seen_pairs.add(pair)

        return contradictions

    def _compute_coverage(self, items: list[EvidenceItem]) -> dict[str, int]:
        """Count evidence items by source type."""
        coverage: dict[str, int] = {}
        for item in items:
            coverage[item.source_type] = coverage.get(item.source_type, 0) + 1
        return coverage

    def _write_source_notes(self, items: list[EvidenceItem]) -> None:
        path = self.output_dir / "source_notes.md"
        lines = ["# Source Notes\n"]
        if not items:
            lines.append("_No evidence collected._\n")
        for item in items:
            lines.append(f"## [{item.evidence_id}] {item.source_type}")
            lines.append(f"- Date: {item.source_date}")
            lines.append(f"- URL: {item.source_url}")
            lines.append(f"- Snippet: {item.quoted_snippet[:200]}")
            lines.append(f"- Confidence: {item.confidence}")
            lines.append("")
        path.write_text("\n".join(lines) + "\n")

    def _fetch_company_submissions(self, ticker: str) -> dict[str, Any]:
        url = f"{_SEC_BASE}/files/company_tickers.json"
        payload = self._get_json(url)
        records = payload.values() if isinstance(payload, dict) else payload
        for record in records:
            if str(record.get("ticker", "")).upper() == ticker:
                cik = str(record.get("cik_str", "")).zfill(10)
                submissions_url = f"{_SEC_BASE}/Archives/edgar/data/{int(cik)}/{cik}-index.html"
                logger.info("  matched ticker=%s to cik=%s", ticker, cik)
                company_url = f"{_SEC_DATA_BASE}/submissions/CIK{cik}.json"
                data = self._get_json(company_url)
                data["_company_index_url"] = submissions_url
                return data
        raise ValueError(f"Ticker {ticker} was not found in SEC company_tickers.json")

    def _fetch_text_document(self, url: str) -> str:
        try:
            response = self._http_get(url)
        except (HTTPError, URLError) as exc:
            logger.warning("  failed to fetch SEC document %s: %s", url, exc)
            return ""
        text = response.decode("utf-8", errors="ignore")
        cleaned = self._clean_html_to_text(text)
        return cleaned[:25000]

    def _get_json(self, url: str) -> dict[str, Any]:
        response = self._http_get(url)
        return json.loads(response.decode("utf-8"))

    def _http_get(self, url: str) -> bytes:
        request = Request(url, headers=_SEC_HEADERS)
        with urlopen(request, timeout=30) as response:
            payload = response.read()
            encoding = response.headers.get("Content-Encoding", "")
            if payload[:2] == b"\x1f\x8b" or "gzip" in encoding.lower():
                return gzip.decompress(payload)
            return payload

    def _clean_html_to_text(self, text: str) -> str:
        cleaned = re.sub(r"(?is)<script.*?>.*?</script>", " ", text)
        cleaned = re.sub(r"(?is)<style.*?>.*?</style>", " ", cleaned)
        cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
        cleaned = cleaned.replace("&nbsp;", " ")
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned.strip()

    def _extract_candidate_snippets(self, raw_text: str) -> list[str]:
        chunks = re.split(r"(?<=[.!?])\s+", raw_text)
        snippets: list[str] = []
        for chunk in chunks:
            normalized = chunk.strip()
            if len(normalized) < 80:
                continue
            if not re.search(r"\d|revenue|margin|guidance|growth|cash flow|demand|capex|market", normalized, re.I):
                continue
            snippets.append(normalized[:500])
        if snippets:
            return snippets
        fallback = raw_text[:500].strip()
        return [fallback] if fallback else []

    def _rank_snippets_against_claims(
        self, snippets: list[str], claims: list[Claim]
    ) -> list[str]:
        if not claims:
            return snippets
        scored: list[tuple[int, str]] = []
        for snippet in snippets:
            snippet_tokens = self._tokenize(snippet)
            score = 0
            for claim in claims:
                score = max(score, len(snippet_tokens & self._tokenize(claim.text)))
            scored.append((score, snippet))
        scored.sort(key=lambda item: (item[0], len(item[1])), reverse=True)
        return [snippet for _, snippet in scored]

    def _link_claims(
        self,
        snippet: str,
        claims: list[Claim],
        claim_keywords: dict[str, set[str]],
    ) -> list[str]:
        snippet_tokens = self._tokenize(snippet)
        matches: list[tuple[int, str]] = []
        for claim in claims:
            keywords = claim_keywords.get(claim.claim_id, set())
            overlap = len(snippet_tokens & keywords)
            if overlap > 0:
                matches.append((overlap, claim.claim_id))
        matches.sort(reverse=True)
        linked = [claim_id for _, claim_id in matches[:3]]
        if linked:
            return linked
        if claims:
            return [claims[0].claim_id]
        return []

    def _normalize_claim_text(self, snippet: str, source_type: str) -> str:
        trimmed = re.sub(r"\s+", " ", snippet).strip()
        if len(trimmed) > 220:
            trimmed = trimmed[:217].rstrip() + "..."
        prefix = "Management / filing evidence" if source_type == "filing" else "Source evidence"
        return f"{prefix}: {trimmed}"

    def _score_confidence(
        self, source_type: str, snippet: str, linked_claim_ids: list[str]
    ) -> float:
        base = _SOURCE_PRIORITY.get(source_type, 0.5)
        if re.search(r"\d", snippet):
            base += 0.05
        if len(linked_claim_ids) > 0:
            base += 0.03
        if len(snippet) >= 140:
            base += 0.02
        return max(0.0, min(1.0, round(base, 2)))

    def _stable_evidence_id(
        self, source_type: str, source_date: str, source_url: str, snippet: str
    ) -> str:
        payload = f"{source_type}|{source_date}|{source_url}|{snippet[:120]}"
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]

    def _is_stale(self, source_date: str) -> bool:
        try:
            source_dt = datetime.fromisoformat(source_date).date()
        except ValueError:
            try:
                source_dt = datetime.strptime(source_date, "%Y-%m-%d").date()
            except ValueError:
                return False
        age_days = (date.today() - source_dt).days
        return age_days > 400

    def _deduplicate_evidence_items(
        self, items: list[EvidenceItem]
    ) -> list[EvidenceItem]:
        deduped: dict[str, EvidenceItem] = {}
        for item in items:
            key = item.evidence_id
            existing = deduped.get(key)
            if existing is None or item.confidence > existing.confidence:
                deduped[key] = item
        return list(deduped.values())

    def _tokenize(self, text: str) -> set[str]:
        return {
            token
            for token in re.findall(r"[a-zA-Z]{3,}", text.lower())
            if token not in _STOPWORDS
        }

    def _extract_numbers(self, text: str) -> list[float]:
        numbers: list[float] = []
        for match in re.findall(r"\b\d+(?:\.\d+)?%?\b", text):
            try:
                numbers.append(float(match.rstrip("%")))
            except ValueError:
                continue
        return numbers

    def _polarity(self, text: str) -> int:
        tokens = self._tokenize(text)
        pos = len(tokens & _POSITIVE_MARKERS)
        neg = len(tokens & _NEGATIVE_MARKERS)
        if pos > neg:
            return 1
        if neg > pos:
            return -1
        return 0

    def _jaccard(self, left: set[str], right: set[str]) -> float:
        if not left or not right:
            return 0.0
        union = left | right
        if not union:
            return 0.0
        return len(left & right) / len(union)

    def _numbers_conflict(self, nums_a: list[float], nums_b: list[float]) -> bool:
        if not nums_a or not nums_b:
            return False
        for a in nums_a[:3]:
            for b in nums_b[:3]:
                max_value = max(abs(a), abs(b), 1.0)
                if abs(a - b) / max_value >= 0.2:
                    return True
        return False

    def _contradiction_severity(
        self,
        item_a: EvidenceItem,
        item_b: EvidenceItem,
        polarity_conflict: bool,
        numeric_conflict: bool,
        freshness_conflict: bool,
    ) -> str:
        weight = item_a.confidence + item_b.confidence
        if numeric_conflict and polarity_conflict and weight >= 1.4:
            return "high"
        if numeric_conflict or freshness_conflict or polarity_conflict:
            return "medium"
        return "low"
