"""
FastAPI Backend Application for Academic Project Novelty Detection.
Provides endpoints for health monitoring, candidate proposal evaluation,
deferred non-leaking proposal saving, and historical submission audit retrieval.
"""

from typing import Dict, List, Any, Optional
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.auth import (
    ClerkUser,
    get_current_user,
    get_optional_current_user,
)
from src.api.schemas import (
    ProposalInput,
    HealthResponse,
    ProposalEvaluationResponse,
    SaveProposalRequest,
    SaveProposalResponse,
    ProposalListResponse,
    ProposalSummaryItem,
    ExplainProposalRequest,
    ExplainProposalResponse,
    ParsePDFResponse,
)
from src.api.service import NoveltyService, get_novelty_service
from src.utils.pdf_parser import PDFParseError, parse_proposal_pdf
from src.explainability.groq_explainer import (
    GroqExplainer,
    get_groq_explainer,
    GroqKeyMissingError,
    GroqRateLimitError,
    GroqTimeoutError,
    GroqAPIError,
)
from src.storage.db import (
    DatabaseManager,
    get_default_manager,
    DuplicateProposalError,
    StorageError,
    normalize_title,
)


MAX_PDF_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB


def get_db() -> DatabaseManager:
    """FastAPI dependency for database manager (can be overridden in tests)."""
    return get_default_manager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load machine learning models once at application startup."""
    try:
        get_novelty_service()
    except Exception as e:
        # Allow server to start even if models need lazy loading
        pass
    yield


app = FastAPI(
    title="Academic Project Novelty Detection API",
    description="Explainable AI API for scoring academic project proposals against historical reference corpora.",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(DuplicateProposalError)
async def duplicate_proposal_exception_handler(request, exc: DuplicateProposalError):
    return JSONResponse(
        status_code=status.HTTP_409_CONFLICT,
        content=exc.to_dict()
    )


@app.exception_handler(StorageError)
async def storage_error_exception_handler(request, exc: StorageError):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "StorageError", "message": "A database storage error occurred."}
    )


@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
def get_health(
    service: NoveltyService = Depends(get_novelty_service),
    db: DatabaseManager = Depends(get_db),
    current_user: Optional[ClerkUser] = Depends(get_optional_current_user),
):
    """
    Check API health and report reference corpus size vs. submitted user proposals count,
    including the active scoring mode, hybrid alpha, and two-stage retrieval settings.
    """
    ref_count = service.reference_corpus_size
    sub_count = db.count_proposals(user_id=current_user.user_id) if current_user else 0
    return HealthResponse(
        status="healthy",
        reference_corpus_size=ref_count,
        submitted_proposals_count=sub_count,
        model_loaded=True,
        active_scoring_mode=service.scoring_mode,
        hybrid_alpha=service.hybrid_alpha,
        retrieval_architecture="two_stage",
        two_stage_candidate_limit=service.candidate_limit,
        available_scoring_modes=["tfidf", "hybrid", "tuned_hybrid"],
        tuned_hybrid_config=service.tuned_config,
        message=(
            f"Active. Reference corpus contains {ref_count} baseline historical projects. "
            f"Database contains {sub_count} user-submitted proposals. "
            f"Active scoring mode: {service.scoring_mode} (alpha={service.hybrid_alpha:.2f}, candidate_limit={service.candidate_limit})."
        )
    )


@app.post("/api/parse-pdf", response_model=ParsePDFResponse, tags=["Proposal Parsing"])
async def parse_pdf_proposal_endpoint(
    file: UploadFile = File(..., description="Academic project proposal PDF (max 10 MB)"),
    explainer: GroqExplainer = Depends(get_groq_explainer),
    current_user: ClerkUser = Depends(get_current_user),
):
    """
    Extract structured sections from an uploaded PDF proposal into the 8 canonical fields.
    Validates .pdf extension and maximum 10 MB file size.
    """
    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file type. Only .pdf files are supported.",
        )

    # Read up to MAX_PDF_SIZE_BYTES + 1 to enforce size limit without unbounded buffering
    pdf_bytes = await file.read(MAX_PDF_SIZE_BYTES + 1)
    if not pdf_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded PDF file is empty.",
        )
    if len(pdf_bytes) > MAX_PDF_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="PDF file exceeds the maximum allowed size of 10 MB.",
        )

    try:
        parsed = await parse_proposal_pdf(pdf_bytes, explainer=explainer)
        return ParsePDFResponse(
            filename=filename,
            **parsed,
        )
    except PDFParseError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred while parsing the PDF: {exc}",
        )


@app.post("/api/score", response_model=ProposalEvaluationResponse, tags=["Evaluation"])
def score_proposal(
    proposal: ProposalInput,
    mode: Optional[str] = Query(None, description="Optional override for scoring mode: 'tfidf', 'hybrid', or 'tuned_hybrid'"),
    alpha: Optional[float] = Query(None, description="Optional override for hybrid alpha between 0.0 and 1.0"),
    candidate_limit: Optional[int] = Query(None, description="Optional override for Stage 1 candidate shortlist limit (default: 50)"),
    service: NoveltyService = Depends(get_novelty_service),
    current_user: ClerkUser = Depends(get_current_user),
):
    """
    Evaluate a candidate academic proposal against the historical reference corpus.
    Does NOT save the proposal to SQLite or mutate the reference corpus.
    Candidate is strictly excluded from matching itself.
    Uses Two-Stage Retrieval (Top 50 TF-IDF shortlist evaluated with dense embeddings).
    """
    try:
        candidate_dict = proposal.model_dump()
        result = service.score_proposal(
            candidate_dict=candidate_dict,
            top_k=5,
            scoring_mode=mode,
            hybrid_alpha=alpha,
            candidate_limit=candidate_limit
        )
        return result
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e)
        )
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during proposal evaluation: {e}"
        )


@app.post("/api/explain", response_model=ExplainProposalResponse, tags=["Explainability"])
async def explain_proposal_with_ai(
    request: ExplainProposalRequest,
    explainer: GroqExplainer = Depends(get_groq_explainer),
    current_user: ClerkUser = Depends(get_current_user),
):
    """
    Generate an on-demand Groq-powered academic Explainable AI (XAI) report
    for a previously evaluated proposal.

    IMPORTANT: This endpoint is called ONLY when the student explicitly clicks
    'Generate AI Explanation'. It is NEVER called during standard scoring.
    """
    proposal_dict = request.proposal.model_dump()
    eval_report = request.evaluation_report

    if "overall_novelty_score_pct" not in eval_report or "max_similarity_score" not in eval_report:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Evaluation report is incomplete: missing 'overall_novelty_score_pct' or 'max_similarity_score'."
        )

    try:
        result = await explainer.explain_proposal(
            proposal=proposal_dict,
            evaluation_report=eval_report,
            force_regenerate=bool(request.force_regenerate)
        )
        return ExplainProposalResponse(**result)
    except GroqKeyMissingError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=e.message
        )
    except GroqRateLimitError as e:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=e.message
        )
    except GroqTimeoutError as e:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=e.message
        )
    except GroqAPIError as e:
        raise HTTPException(
            status_code=e.status_code if 400 <= e.status_code <= 599 else status.HTTP_502_BAD_GATEWAY,
            detail=e.message
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred during AI explanation generation: {str(e)}"
        )


@app.post("/api/save", response_model=SaveProposalResponse, status_code=status.HTTP_201_CREATED, tags=["Proposals"])
def save_proposal(
    request: SaveProposalRequest,
    db: DatabaseManager = Depends(get_db),
    current_user: ClerkUser = Depends(get_current_user),
):
    """
    Save a previously evaluated proposal and its verified XAI report into SQLite.
    Verifies that the evaluation report matches the candidate proposal title.
    Rejects duplicate records with HTTP 409 Conflict without silent overwrites.
    """
    proposal_data = request.proposal.model_dump()
    evaluation_report = request.evaluation_report

    # Content verification: report candidate title must match proposal project_title
    report_title = evaluation_report.get("candidate_proposal_title", "")
    if normalize_title(proposal_data["project_title"]) != normalize_title(report_title):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Evaluation report does not match the submitted proposal content. "
                f"Proposal title is '{proposal_data['project_title']}', but report is for '{report_title}'."
            )
        )

    # Verification of evaluation report essential fields
    required_eval_keys = ["max_similarity_score", "novelty_assessment_tier", "top_matches"]
    for key in required_eval_keys:
        if key not in evaluation_report:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Evaluation report is incomplete: missing required field '{key}'."
            )

    try:
        project_id = db.save_proposal(
            proposal_data=proposal_data,
            evaluation_report=evaluation_report,
            user_id=current_user.user_id,
        )
        saved_record = db.get_proposal_by_id(project_id, user_id=current_user.user_id)
        if not saved_record:
            raise HTTPException(status_code=500, detail="Proposal saved but could not be retrieved.")

        return SaveProposalResponse(
            status="saved",
            project_id=project_id,
            project_title=saved_record["project_title"],
            novelty_score_pct=saved_record["novelty_score_pct"],
            novelty_assessment_tier=saved_record["novelty_assessment_tier"],
            created_at=str(saved_record["created_at"]),
            message=f"Proposal '{saved_record['project_title']}' successfully saved as {project_id}."
        )
    except DuplicateProposalError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=e.to_dict()
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e)
        )


@app.get("/api/proposals", response_model=ProposalListResponse, tags=["Proposals"])
def list_proposals(
    limit: int = Query(50, ge=1, le=200, description="Number of proposals to return"),
    offset: int = Query(0, ge=0, description="Offset for pagination"),
    db: DatabaseManager = Depends(get_db),
    current_user: ClerkUser = Depends(get_current_user),
):
    """
    List previously submitted proposals for the authenticated user, newest first, with pagination.
    """
    rows = db.list_proposals(limit=limit, offset=offset, user_id=current_user.user_id)
    total = db.count_proposals(user_id=current_user.user_id)

    summary_items = [
        ProposalSummaryItem(
            id=row["id"],
            project_id=row["project_id"],
            project_title=row["project_title"],
            domain=row.get("domain") or "General",
            max_similarity_score=row["max_similarity_score"],
            raw_similarity_score=row["raw_similarity_score"],
            novelty_score_pct=row["novelty_score_pct"],
            novelty_assessment_tier=row["novelty_assessment_tier"],
            top_match_project_id=row.get("top_match_project_id"),
            top_match_title=row.get("top_match_title"),
            created_at=str(row["created_at"])
        )
        for row in rows
    ]

    return ProposalListResponse(
        total=total,
        limit=limit,
        offset=offset,
        proposals=summary_items
    )


@app.get("/api/proposals/{project_id}", tags=["Proposals"])
def get_proposal_by_id(
    project_id: str,
    db: DatabaseManager = Depends(get_db),
    current_user: ClerkUser = Depends(get_current_user),
):
    """
    Retrieve one saved proposal belonging to the authenticated user and its complete XAI report.
    Returns HTTP 404 if not found or owned by another user.
    """
    record = db.get_proposal_by_id(project_id, user_id=current_user.user_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Proposal with ID '{project_id}' not found."
        )
    return record
