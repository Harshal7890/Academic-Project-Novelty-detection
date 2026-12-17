"""
Section-wise PDF Proposal Parser using pymupdf4llm and Groq fallback.

Extracts structured Markdown from uploaded PDF bytes, maps content into the
8 canonical proposal sections using deterministic heading/regex matching first,
and falls back to Groq (qwen/qwen3.8-27b) when fewer than 4 sections are found.
"""

from typing import Dict, List, Any, Optional, Tuple
import logging
import re

import pymupdf
import pymupdf4llm

from src.explainability.groq_explainer import (
    CANONICAL_PROPOSAL_SECTIONS,
    PDF_EXTRACTION_GROQ_MODEL,
    GroqError,
    GroqExplainer,
    get_groq_explainer,
)

logger = logging.getLogger(__name__)

CANONICAL_SECTIONS = CANONICAL_PROPOSAL_SECTIONS
HEURISTIC_MIN_SECTIONS = 4


class PDFParseError(Exception):
    """Raised when an uploaded PDF cannot be read or contains no extractable text."""


# Canonical section aliases (all normalized lowercase alphanumeric + spaces)
SECTION_ALIASES: Dict[str, Tuple[str, ...]] = {
    "project_title": (
        "project title",
        "title",
        "proposal title",
        "research title",
        "project name",
        "topic",
    ),
    "abstract": (
        "abstract",
        "executive summary",
        "project summary",
        "summary",
        "synopsis",
        "overview",
    ),
    "problem_statement": (
        "problem statement",
        "statement of the problem",
        "problem definition",
        "problem formulation",
        "research problem",
        "background and problem",
        "motivation and problem",
        "problem",
        "motivation",
    ),
    "objectives": (
        "objectives",
        "primary objectives",
        "secondary objectives",
        "project objectives",
        "research objectives",
        "specific objectives",
        "aims and objectives",
        "aims & objectives",
        "goals and objectives",
        "objectives and scope",
        "specific aims",
        "goals",
        "aims",
        "aim",
        "deliverables",
    ),
    "proposed_methodology": (
        "proposed methodology",
        "methodology",
        "research methodology",
        "proposed system",
        "proposed approach",
        "technical approach",
        "system architecture",
        "design and methodology",
        "implementation methodology",
        "implementation plan",
        "approach",
        "methods",
        "workflow",
    ),
    "dataset": (
        "dataset",
        "datasets",
        "dataset and benchmarks",
        "datasets and benchmarks",
        "dataset & benchmarks",
        "datasets & benchmarks",
        "data collection",
        "data source",
        "data sources",
        "benchmark",
        "benchmarks",
        "experimental data",
        "data description",
    ),
    "algorithm_model": (
        "algorithm model",
        "algorithm & model",
        "algorithm and model",
        "algorithms & models",
        "algorithms and models",
        "algorithm",
        "algorithms",
        "proposed model",
        "model architecture",
        "models",
        "model",
        "machine learning models",
        "deep learning models",
    ),
    "technology_tools": (
        "technology tools",
        "technology & tools",
        "technology and tools",
        "technologies & tools",
        "technologies and tools",
        "tools and technologies",
        "tools & technologies",
        "tech stack",
        "technology stack",
        "software and hardware",
        "hardware and software",
        "implementation tools",
        "frameworks and tools",
        "technologies",
        "technology",
        "tools",
        "libraries",
    ),
}

_DOMAIN_ALIASES: Tuple[str, ...] = (
    "domain",
    "research area",
    "domain research area",
    "domain and research area",
    "field of study",
    "subject area",
    "research domain",
)

# Build exact normalized lookup map once
_ALIAS_TO_SECTION: Dict[str, str] = {}
for _sec_key, _aliases in SECTION_ALIASES.items():
    for _alias in _aliases:
        _ALIAS_TO_SECTION[_alias] = _sec_key
for _domain_alias in _DOMAIN_ALIASES:
    _ALIAS_TO_SECTION[_domain_alias] = "domain"

ALL_EXTRACTED_SECTIONS = (*CANONICAL_SECTIONS, "domain")

# Pre-compiled heading detectors
_MD_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
_BOLD_LINE_RE = re.compile(r"^\s*(?:\*\*|__)(.+?)(?:\*\*|__)\s*:?\s*$")
_INLINE_KEY_VAL_RE = re.compile(
    r"^\s*(?:#{1,6}\s+)?(?:\*\*|__)?([A-Za-z0-9 &/\-\.]{2,60}?)(?:\*\*|__)?\s*:\s+(.+?)\s*$"
)
_NUMBERED_PREFIX_RE = re.compile(
    r"^(?:section\s+)?(?:(?:\d+(?:\.\d+)*|[ivxlcdm]+)\s*[\.\)\-:]\s+)",
    re.IGNORECASE,
)
_PAGE_FOOTER_RE = re.compile(
    r"^(?:\*{0,2}\d+\s*\|\*{0,2}\s*p\s*a\s*g\s*e\b.*|page\s+\d+(?:\s+of\s+\d+)?)$",
    re.IGNORECASE,
)

# Longest aliases first for inline numbered heading segmentation (e.g. "1. Abstract ...")
_SORTED_ALIASES = sorted(_ALIAS_TO_SECTION.keys(), key=len, reverse=True)
_ALIAS_ALTERNATION = "|".join(
    re.escape(alias).replace(r"\ ", r"\s+") for alias in _SORTED_ALIASES
)
_INLINE_NUMBERED_SPLIT_RE = re.compile(
    rf"(?<!\w)(\d{{1,2}}(?:\.\d+)?\.\s+(?:{_ALIAS_ALTERNATION}))(?=\s|:|$)",
    re.IGNORECASE,
)
_INLINE_NUMBERED_START_RE = re.compile(
    rf"^\s*\d{{1,2}}(?:\.\d+)?\.\s+({_ALIAS_ALTERNATION})\s*(?::\s*)?(.*)$",
    re.IGNORECASE,
)


def _normalize_heading_text(raw: str) -> str:
    """Strip markdown styling, section numbers, and punctuation for alias matching."""
    cleaned = raw.strip()
    # Remove wrapping bold/italic markers
    cleaned = re.sub(r"[*_`]+", "", cleaned).strip()
    # Remove trailing colon/dash
    cleaned = re.sub(r"[:\-–—]+$", "", cleaned).strip()
    # Remove numbering prefixes such as '1.', '2.1', 'Section 3:', 'IV.'
    cleaned = _NUMBERED_PREFIX_RE.sub("", cleaned).strip()
    # Normalize & and whitespace
    cleaned = cleaned.replace("&", " and ")
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def _match_canonical_section(heading_text: str) -> Optional[str]:
    """Match a candidate heading string to one of the 8 canonical sections."""
    norm = _normalize_heading_text(heading_text)
    if not norm:
        return None
    if norm in _ALIAS_TO_SECTION:
        return _ALIAS_TO_SECTION[norm]

    # Also match without ' and ' collapse (e.g. 'algorithm model')
    compact = norm.replace(" and ", " ")
    if compact in _ALIAS_TO_SECTION:
        return _ALIAS_TO_SECTION[compact]

    # Check if heading starts with a known multi-word alias (e.g. "Abstract (Max 300 words)")
    for alias, sec_key in sorted(_ALIAS_TO_SECTION.items(), key=lambda x: len(x[0]), reverse=True):
        if len(alias) >= 6 and (norm.startswith(alias + " ") or norm == alias):
            return sec_key

    return None


def _clean_section_body(lines: List[str]) -> str:
    """Normalize extracted lines for a section into clean readable text."""
    text = "\n".join(lines).strip()
    # Collapse 3+ consecutive newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip outer bold/italic formatting if the entire short value was wrapped
    if text.startswith("**") and text.endswith("**") and text.count("**") == 2:
        text = text[2:-2].strip()
    return text.strip()


def extract_markdown_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """
    Extract structured Markdown text from raw PDF bytes using pymupdf4llm.
    Raises PDFParseError for invalid, empty, or non-extractable PDFs.
    """
    if not pdf_bytes or not pdf_bytes.lstrip().startswith(b"%PDF"):
        raise PDFParseError("Uploaded file is not a valid PDF document.")

    doc = None
    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        if doc.is_encrypted:
            raise PDFParseError("Encrypted or password-protected PDFs are not supported.")
        if doc.page_count == 0:
            raise PDFParseError("Uploaded PDF contains zero pages.")

        markdown_text = pymupdf4llm.to_markdown(doc)
    except PDFParseError:
        raise
    except Exception as exc:
        raise PDFParseError(f"Failed to parse PDF document: {exc}") from exc
    finally:
        if doc is not None:
            doc.close()

    normalized_md = (markdown_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized_md:
        raise PDFParseError(
            "No extractable text found in the uploaded PDF (the file may be scanned or image-only)."
        )
    return normalized_md


def _preprocess_markdown_lines(markdown_text: str) -> List[str]:
    """
    Split flattened inline numbered section markers (e.g. '... 1. Abstract ... 2. Objectives ...')
    into distinct lines when pymupdf4llm merges adjacent blocks into one paragraph.
    """
    expanded: List[str] = []
    for raw_line in markdown_text.splitlines():
        if _MD_HEADING_RE.match(raw_line):
            expanded.append(raw_line)
            continue
        # Insert newline before inline numbered canonical headings
        segmented = _INLINE_NUMBERED_SPLIT_RE.sub(r"\n\1", raw_line)
        for sub_line in segmented.splitlines():
            expanded.append(sub_line)
    return expanded


def parse_markdown_heuristically(markdown_text: str) -> Dict[str, str]:
    """
    Deterministically map structured Markdown headings and inline labels
    into the 8 canonical academic proposal sections plus optional domain.
    """
    sections: Dict[str, List[str]] = {key: [] for key in ALL_EXTRACTED_SECTIONS}
    current_section: Optional[str] = None
    fallback_title_candidate: Optional[str] = None
    intro_buffer: List[str] = []
    in_intro_section = False

    for raw_line in _preprocess_markdown_lines(markdown_text):
        line = raw_line.rstrip()
        stripped = line.strip()

        if not stripped:
            if current_section is not None and sections[current_section]:
                sections[current_section].append("")
            elif in_intro_section and intro_buffer:
                intro_buffer.append("")
            continue

        if _PAGE_FOOTER_RE.match(stripped) or stripped == "---":
            continue

        # 1. Check inline "Label: value" pattern (e.g., "**Project Title:** Smart Grid" or "Dataset: BraTS")
        inline_match = _INLINE_KEY_VAL_RE.match(stripped)
        if inline_match:
            label_part, value_part = inline_match.group(1), inline_match.group(2)
            matched_inline = _match_canonical_section(label_part)
            if matched_inline:
                current_section = matched_inline
                in_intro_section = False
                clean_val = re.sub(r"^\*{1,2}|\*{1,2}$", "", value_part).strip()
                if clean_val:
                    sections[current_section].append(clean_val)
                continue

        # 2. Check inline numbered heading followed by body text (e.g., "1. Abstract We propose...")
        numbered_start_match = _INLINE_NUMBERED_START_RE.match(stripped)
        if numbered_start_match:
            heading_part, remainder = numbered_start_match.group(1), numbered_start_match.group(2).strip()
            matched_num = _match_canonical_section(heading_part)
            if matched_num:
                current_section = matched_num
                in_intro_section = False
                if remainder:
                    sections[current_section].append(remainder)
                continue

        # 2. Check Markdown heading (# Heading)
        md_match = _MD_HEADING_RE.match(stripped)
        if md_match:
            heading_level = len(md_match.group(1))
            heading_body = md_match.group(2).strip()
            matched = _match_canonical_section(heading_body)
            if matched:
                current_section = matched
                in_intro_section = False
                continue

            # Track secondary fallback for Introduction/Background if problem_statement is absent
            norm_h = _normalize_heading_text(heading_body)
            if norm_h in {"introduction", "background", "introduction and background"}:
                current_section = None
                in_intro_section = True
                continue

            # Top-level non-section heading at the start of document is likely the paper/proposal title
            if (
                fallback_title_candidate is None
                and heading_level <= 2
                and current_section is None
                and 4 <= len(heading_body) <= 220
            ):
                fallback_title_candidate = re.sub(r"[*_`]+", "", heading_body).strip()
                continue

            # Unrecognized heading ends the active section
            current_section = None
            in_intro_section = False
            continue

        # 3. Check bold-only line (**Section Name**) or plain short heading line ("Objectives:" / "2. Objectives")
        bold_match = _BOLD_LINE_RE.match(stripped)
        if bold_match:
            matched = _match_canonical_section(bold_match.group(1))
            if matched:
                current_section = matched
                in_intro_section = False
                continue
            norm_b = _normalize_heading_text(bold_match.group(1))
            if norm_b in {"introduction", "background"}:
                current_section = None
                in_intro_section = True
                continue

        if len(stripped) <= 75 and not stripped.endswith("."):
            matched_plain = _match_canonical_section(stripped)
            if matched_plain:
                current_section = matched_plain
                in_intro_section = False
                continue

        # 4. Append body content to the active section
        if current_section is not None:
            sections[current_section].append(line)
        elif in_intro_section:
            intro_buffer.append(line)

    cleaned: Dict[str, str] = {
        key: _clean_section_body(lines) for key, lines in sections.items()
    }

    # Fallback: infer project_title from document top heading if not explicitly labeled
    if not cleaned["project_title"] and fallback_title_candidate:
        cleaned["project_title"] = fallback_title_candidate

    # Fallback: use Introduction as problem_statement only if no explicit problem_statement matched
    if not cleaned["problem_statement"] and intro_buffer:
        cleaned["problem_statement"] = _clean_section_body(intro_buffer)

    return cleaned


async def parse_proposal_pdf(
    pdf_bytes: bytes,
    explainer: Optional[GroqExplainer] = None,
) -> Dict[str, Any]:
    """
    Parse a proposal PDF into the 8 canonical sections.
    Runs deterministic Markdown heading parsing first and falls back to Groq
    (qwen/qwen3.8-27b) when fewer than 4 sections are extracted.
    """
    markdown_text = extract_markdown_from_pdf_bytes(pdf_bytes)
    sections = parse_markdown_heuristically(markdown_text)

    detected_count = sum(1 for key in CANONICAL_SECTIONS if sections.get(key, "").strip())
    extraction_method = "heuristic"
    model_used: Optional[str] = None
    warning: Optional[str] = None

    if detected_count < HEURISTIC_MIN_SECTIONS:
        active_explainer = explainer if explainer is not None else get_groq_explainer()
        if active_explainer is not None and active_explainer.is_available():
            try:
                llm_sections = await active_explainer.extract_proposal_sections(
                    markdown_text=markdown_text,
                    model=PDF_EXTRACTION_GROQ_MODEL,
                )
                for key in ALL_EXTRACTED_SECTIONS:
                    if not sections.get(key, "").strip() and llm_sections.get(key, "").strip():
                        sections[key] = llm_sections[key].strip()
                extraction_method = "hybrid_llm"
                model_used = PDF_EXTRACTION_GROQ_MODEL
            except GroqError as exc:
                logger.warning("Groq PDF fallback failed (%s); returning heuristic result.", exc)
                warning = (
                    f"AI fallback extraction could not complete ({exc.message}). "
                    "Showing heuristically detected sections."
                )
            except Exception as exc:
                logger.warning("Unexpected error during Groq PDF fallback (%s); returning heuristic result.", exc)
                warning = (
                    "AI fallback extraction encountered an unexpected error. "
                    "Showing heuristically detected sections."
                )
        else:
            warning = (
                f"Only {detected_count} section(s) detected heuristically and GROQ_API_KEY is not configured "
                "for AI fallback. Please review and fill the remaining fields manually."
            )

    missing_sections = [key for key in CANONICAL_SECTIONS if not sections.get(key, "").strip()]
    extracted_count = len(CANONICAL_SECTIONS) - len(missing_sections)

    return {
        "sections": sections,
        "extraction_method": extraction_method,
        "missing_sections": missing_sections,
        "extracted_count": extracted_count,
        "total_sections": len(CANONICAL_SECTIONS),
        "model_used": model_used,
        "warning": warning,
    }
