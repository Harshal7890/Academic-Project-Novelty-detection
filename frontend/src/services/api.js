/**
 * Centralized API client for Academic Project Novelty Detection.
 * Integrates with FastAPI backend endpoints and attaches Clerk Bearer JWTs.
 */

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

let authTokenProvider = null;

/**
 * Register a Clerk token getter (e.g. `() => getToken()`) for authenticated API calls.
 */
export function setAuthTokenProvider(providerFn) {
  authTokenProvider = providerFn;
}

class ApiError extends Error {
  constructor(message, status, details = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.details = details;
  }
}

/**
 * Perform fetch with optional Clerk Bearer token attached.
 */
async function authFetch(url, options = {}) {
  const headers = new Headers(options.headers || {});
  if (!headers.has('Accept')) {
    headers.set('Accept', 'application/json');
  }

  if (typeof authTokenProvider === 'function') {
    try {
      const token = await authTokenProvider();
      if (token) {
        headers.set('Authorization', `Bearer ${token}`);
      }
    } catch {
      // Proceed without token; backend will return 401 if required
    }
  }

  return fetch(url, {
    ...options,
    headers,
  });
}

/**
 * Helper to handle fetch responses and standardize error messages.
 */
async function handleResponse(response) {
  if (!response.ok) {
    let errorMessage = `HTTP Error ${response.status}: ${response.statusText}`;
    let details = null;

    try {
      const data = await response.json();
      if (data && data.detail) {
        if (typeof data.detail === 'string') {
          errorMessage = data.detail;
        } else if (Array.isArray(data.detail)) {
          errorMessage = data.detail.map(err => {
            const field = err.loc ? err.loc.join('.') : 'field';
            return `${field}: ${err.msg}`;
          }).join('; ');
          details = data.detail;
        } else {
          errorMessage = JSON.stringify(data.detail);
        }
      }
    } catch {
      // Body wasn't JSON or could not be parsed
    }

    if (response.status === 401) {
      errorMessage = errorMessage || 'Authentication required or session expired. Please sign in again.';
    }

    throw new ApiError(errorMessage, response.status, details);
  }

  return response.json();
}

/**
 * Fetch system health and corpus statistics.
 */
export async function getHealth() {
  try {
    const res = await authFetch(`${API_BASE_URL}/api/health`, {
      method: 'GET',
    });
    return await handleResponse(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError('Unable to connect to the backend server. Please verify the API is running.', 0);
  }
}

/**
 * Score a proposal (evaluate novelty).
 * Does NOT save the proposal to the database.
 * @param {Object} proposalData - 8 required sections + optional domain/project_id
 * @param {string|null} mode - 'tfidf', 'hybrid', or 'tuned_hybrid'
 * @param {number|null} alpha - Optional alpha parameter
 */
export async function scoreProposal(proposalData, mode = 'tuned_hybrid', alpha = null) {
  try {
    const params = new URLSearchParams();
    if (mode) params.append('mode', mode);
    if (alpha !== null && alpha !== undefined) params.append('alpha', alpha);
    const queryString = params.toString() ? `?${params.toString()}` : '';

    const res = await authFetch(`${API_BASE_URL}/api/score${queryString}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(proposalData),
    });
    return await handleResponse(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError('Network error while evaluating proposal.', 0);
  }
}

/**
 * Save an evaluated proposal into the SQLite database.
 * @param {Object} proposal - ProposalInput matching 8 sections
 * @param {Object} evaluationReport - Exact report object returned by scoreProposal
 */
export async function saveProposal(proposal, evaluationReport) {
  try {
    const res = await authFetch(`${API_BASE_URL}/api/save`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        proposal,
        evaluation_report: evaluationReport,
      }),
    });
    return await handleResponse(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError('Network error while saving proposal.', 0);
  }
}

/**
 * Fetch paginated list of submitted proposals for the signed-in user.
 * @param {number} limit
 * @param {number} offset
 */
export async function getProposals(limit = 20, offset = 0) {
  try {
    const res = await authFetch(`${API_BASE_URL}/api/proposals?limit=${limit}&offset=${offset}`, {
      method: 'GET',
    });
    return await handleResponse(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError('Network error while fetching proposals.', 0);
  }
}

/**
 * Fetch full proposal details and saved evaluation report by project ID.
 * @param {string} projectId
 */
export async function getProposalById(projectId) {
  try {
    const encodedId = encodeURIComponent(projectId);
    const res = await authFetch(`${API_BASE_URL}/api/proposals/${encodedId}`, {
      method: 'GET',
    });
    return await handleResponse(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError(`Network error while fetching proposal "${projectId}".`, 0);
  }
}

/**
 * Request an on-demand Groq AI explanation for an evaluated proposal.
 */
export async function generateAIExplanation(proposalData, evaluationReport, forceRegenerate = false) {
  try {
    const res = await authFetch(`${API_BASE_URL}/api/explain`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        proposal: proposalData,
        evaluation_report: evaluationReport,
        force_regenerate: forceRegenerate,
      }),
    });
    return await handleResponse(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError('Network error while requesting AI explanation.', 0);
  }
}

/**
 * Upload a PDF proposal and extract the 8 canonical sections via POST /api/parse-pdf.
 * @param {File} file - PDF file object (max 10 MB)
 */
export async function parseProposalPdf(file) {
  try {
    const formData = new FormData();
    formData.append('file', file);

    const res = await authFetch(`${API_BASE_URL}/api/parse-pdf`, {
      method: 'POST',
      body: formData,
    });
    return await handleResponse(res);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError('Network error while parsing PDF proposal.', 0);
  }
}
