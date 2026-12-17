"""
Clerk Authentication & RS256 JWKS JWT Verification for FastAPI.

Verifies Clerk-issued Bearer session tokens against Clerk's JWKS endpoint
using PyJWT + cryptography, failing closed when authentication is missing,
invalid, expired, or misconfigured.
"""

from typing import Optional, Set
import os

import jwt
from jwt import PyJWKClient, PyJWTError
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


_bearer_scheme = HTTPBearer(auto_error=False)


class ClerkUser(BaseModel):
    """Authenticated Clerk user identity extracted from a verified session JWT."""
    user_id: str
    email: Optional[str] = None
    name: Optional[str] = None
    session_id: Optional[str] = None


class ClerkConfigError(Exception):
    """Raised when Clerk JWKS / Issuer settings are not configured on the backend."""


class ClerkTokenError(Exception):
    """Raised when a Clerk JWT fails signature, expiration, or claim verification."""


class ClerkJWTVerifier:
    """
    Verifies RS256 JWTs issued by Clerk using Clerk's public JWKS keys.
    Caches JWKS keys in memory for 1 hour to avoid per-request network overhead.
    """

    def __init__(
        self,
        jwks_url: Optional[str] = None,
        issuer: Optional[str] = None,
        authorized_parties: Optional[Set[str]] = None,
    ):
        self._jwks_url = jwks_url
        self._issuer = issuer
        self._authorized_parties = authorized_parties
        self._jwk_client: Optional[PyJWKClient] = None
        self._jwk_client_url: Optional[str] = None

    @property
    def issuer(self) -> Optional[str]:
        raw = self._issuer if self._issuer is not None else os.getenv("CLERK_ISSUER", "")
        cleaned = raw.strip().rstrip("/")
        return cleaned or None

    @property
    def jwks_url(self) -> Optional[str]:
        raw = self._jwks_url if self._jwks_url is not None else os.getenv("CLERK_JWKS_URL", "")
        cleaned = raw.strip()
        if cleaned:
            return cleaned
        if self.issuer:
            return f"{self.issuer}/.well-known/jwks.json"
        return None

    @property
    def authorized_parties(self) -> Optional[Set[str]]:
        if self._authorized_parties is not None:
            return self._authorized_parties
        raw = os.getenv("CLERK_AUTHORIZED_PARTIES", "").strip()
        if not raw:
            return None
        parties = {item.strip() for item in raw.split(",") if item.strip()}
        return parties or None

    def _get_jwk_client(self, url: str) -> PyJWKClient:
        if self._jwk_client is None or self._jwk_client_url != url:
            self._jwk_client = PyJWKClient(url, cache_keys=True, lifespan=3600)
            self._jwk_client_url = url
        return self._jwk_client

    def verify_token(self, token: str) -> ClerkUser:
        """
        Verify a Clerk RS256 session JWT and return the authenticated ClerkUser.
        Raises ClerkConfigError if server is unconfigured or ClerkTokenError if invalid.
        """
        if not token or not token.strip():
            raise ClerkTokenError("Missing authentication token.")

        url = self.jwks_url
        if not url:
            raise ClerkConfigError(
                "Clerk authentication is not configured on the backend. "
                "Set CLERK_JWKS_URL or CLERK_ISSUER in your environment."
            )

        try:
            jwk_client = self._get_jwk_client(url)
            signing_key = jwk_client.get_signing_key_from_jwt(token)

            decode_options = {
                "require": ["exp", "sub"],
                "verify_signature": True,
                "verify_exp": True,
                "verify_nbf": True,
                "verify_iss": bool(self.issuer),
            }
            payload = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],
                issuer=self.issuer,
                leeway=10,
                options=decode_options,
            )
        except PyJWTError as exc:
            raise ClerkTokenError(f"Invalid or expired Clerk session token: {exc}") from exc
        except Exception as exc:
            raise ClerkTokenError(f"Unable to verify Clerk session token: {exc}") from exc

        azp = payload.get("azp")
        allowed_parties = self.authorized_parties
        if allowed_parties is not None and azp not in allowed_parties:
            raise ClerkTokenError("Token authorized party (azp) is not permitted.")

        user_id = str(payload.get("sub", "")).strip()
        if not user_id:
            raise ClerkTokenError("Token is missing subject (sub) claim.")

        email = payload.get("email") or payload.get("primary_email")
        name = payload.get("name") or payload.get("full_name")
        session_id = payload.get("sid")

        return ClerkUser(
            user_id=user_id,
            email=str(email) if email else None,
            name=str(name) if name else None,
            session_id=str(session_id) if session_id else None,
        )


_clerk_verifier_instance: Optional[ClerkJWTVerifier] = None


def get_clerk_verifier() -> ClerkJWTVerifier:
    """Return singleton ClerkJWTVerifier instance."""
    global _clerk_verifier_instance
    if _clerk_verifier_instance is None:
        _clerk_verifier_instance = ClerkJWTVerifier()
    return _clerk_verifier_instance


def set_clerk_verifier(verifier: Optional[ClerkJWTVerifier]) -> None:
    """Explicitly override ClerkJWTVerifier instance (useful in unit tests)."""
    global _clerk_verifier_instance
    _clerk_verifier_instance = verifier


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    verifier: ClerkJWTVerifier = Depends(get_clerk_verifier),
) -> ClerkUser:
    """
    FastAPI dependency enforcing Clerk Bearer JWT authentication.
    Fails closed with HTTP 401 on missing/invalid tokens or HTTP 503 if unconfigured.
    """
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Provide a valid Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        return verifier.verify_token(credentials.credentials)
    except ClerkConfigError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )
    except ClerkTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        )


def get_optional_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    verifier: ClerkJWTVerifier = Depends(get_clerk_verifier),
) -> Optional[ClerkUser]:
    """
    Optional Clerk user dependency for public endpoints (such as /api/health).
    Returns ClerkUser if a valid Bearer token is provided, or None otherwise.
    """
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        return None
    try:
        return verifier.verify_token(credentials.credentials)
    except (ClerkConfigError, ClerkTokenError):
        return None
