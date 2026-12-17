"""
Unit and Integration Tests for Clerk Authentication & Per-User SQLite Isolation.

Verifies:
1. All protected endpoints fail closed with HTTP 401 when Authorization Bearer token is missing/invalid.
2. Backend fails closed with HTTP 503 when Clerk JWKS/Issuer configuration is absent.
3. Valid RS256 Clerk JWTs (verified via mocked PyJWKClient) succeed and extract user claims;
   expired, wrong-issuer, and bad-signature JWTs are rejected with HTTP 401.
4. GET /api/health remains public and reports 0 submitted proposals anonymously,
   or the authenticated user's count when a valid token is provided.
5. Per-user SQLite isolation: two Clerk users can independently save identical proposals,
   list only their own proposals, and receive 404 when requesting another user's proposal ID.
6. Safe migration of legacy pre-auth SQLite schemas without user_id.
"""

import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from src.api.auth import (
    ClerkJWTVerifier,
    ClerkUser,
    get_clerk_verifier,
    get_current_user,
    get_optional_current_user,
    set_clerk_verifier,
)
from src.api.main import app, get_db
from src.api.service import get_novelty_service
from src.storage.db import DatabaseManager

pytestmark = pytest.mark.real_auth


def _generate_rsa_keypair():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    return private_key, public_key


def _make_rs256_token(
    private_key,
    sub: str = "user_clerk_alpha",
    issuer: str = "https://clerk.example.dev",
    exp_delta: timedelta = timedelta(minutes=15),
    email: str = "alpha@university.edu",
    name: str = "Alpha Researcher",
    kid: str = "test_kid_1",
) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": sub,
        "iss": issuer,
        "iat": int(now.timestamp()),
        "nbf": int((now - timedelta(seconds=5)).timestamp()),
        "exp": int((now + exp_delta).timestamp()),
        "email": email,
        "name": name,
        "sid": f"sess_{sub}",
    }
    return jwt.encode(payload, private_key, algorithm="RS256", headers={"kid": kid})


class TestClerkAuthAndIsolation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        get_novelty_service()
        cls.client = TestClient(app)
        cls.private_key, cls.public_key = _generate_rsa_keypair()
        cls.other_private_key, _ = _generate_rsa_keypair()

    def setUp(self):
        self.test_db = DatabaseManager(":memory:")
        self._prev_verifier = get_clerk_verifier()
        app.dependency_overrides.clear()
        app.dependency_overrides[get_db] = lambda: self.test_db

        self.valid_proposal = {
            "project_title": "Clerk Authenticated Federated Healthcare AI",
            "domain": "Healthcare AI",
            "abstract": "Privacy-preserving federated diagnostic pipeline with encrypted model updates across clinical nodes.",
            "problem_statement": "Hospital neuroimaging cohorts remain siloed due to strict regulatory compliance constraints.",
            "objectives": "Train accurate multi-institutional models without centralizing patient records.",
            "proposed_methodology": "Apply FedAvg with calibrated Gaussian differential privacy noise per training round.",
            "dataset": "BraTS multimodal MRI benchmark.",
            "algorithm_model": "3D Attention U-Net and ResNet-50.",
            "technology_tools": "PyTorch, Flower, Python, CUDA.",
        }

    def tearDown(self):
        app.dependency_overrides.clear()
        set_clerk_verifier(self._prev_verifier)
        self.test_db.close()

    def test_protected_endpoints_reject_missing_auth_with_401(self):
        """All protected endpoints must fail closed with HTTP 401 when no Bearer token is provided."""
        set_clerk_verifier(ClerkJWTVerifier(issuer="https://clerk.example.dev"))

        checks = [
            ("POST", "/api/score", {"json": self.valid_proposal}),
            ("POST", "/api/save", {"json": {"proposal": self.valid_proposal, "evaluation_report": {}}}),
            ("POST", "/api/explain", {"json": {"proposal": self.valid_proposal, "evaluation_report": {}}}),
            ("POST", "/api/parse-pdf", {"files": {"file": ("p.pdf", b"%PDF-1.4\nhello", "application/pdf")}}),
            ("GET", "/api/proposals", {}),
            ("GET", "/api/proposals/SUB-0001", {}),
        ]

        for method, path, kwargs in checks:
            resp = self.client.request(method, path, **kwargs)
            self.assertEqual(resp.status_code, 401, f"{method} {path} should return 401 without token")
            self.assertIn("bearer", resp.headers.get("www-authenticate", "").lower())

    def test_health_endpoint_is_public(self):
        """GET /api/health remains accessible without auth and hides user counts anonymously."""
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["submitted_proposals_count"], 0)

    def test_unconfigured_clerk_fails_closed_with_503(self):
        """Missing CLERK_JWKS_URL / CLERK_ISSUER returns HTTP 503 instead of bypassing auth."""
        set_clerk_verifier(ClerkJWTVerifier(jwks_url="", issuer=""))
        resp = self.client.get(
            "/api/proposals",
            headers={"Authorization": "Bearer header.payload.signature"},
        )
        self.assertEqual(resp.status_code, 503)
        self.assertIn("not configured", resp.json()["detail"].lower())

    @patch("src.api.auth.PyJWKClient.get_signing_key_from_jwt")
    def test_rs256_jwt_verification_valid_expired_and_invalid_tokens(self, mock_get_key):
        """Real RS256 verification accepts valid Clerk JWTs and rejects expired/forged/wrong-issuer tokens."""
        mock_get_key.return_value = SimpleNamespace(key=self.public_key)
        set_clerk_verifier(
            ClerkJWTVerifier(
                jwks_url="https://clerk.example.dev/.well-known/jwks.json",
                issuer="https://clerk.example.dev",
            )
        )

        # 1. Valid token -> 200 OK
        valid_token = _make_rs256_token(self.private_key, sub="user_valid_1")
        resp_ok = self.client.get(
            "/api/proposals",
            headers={"Authorization": f"Bearer {valid_token}"},
        )
        self.assertEqual(resp_ok.status_code, 200)
        self.assertEqual(resp_ok.json()["total"], 0)

        # 2. Expired token -> 401
        expired_token = _make_rs256_token(
            self.private_key,
            sub="user_valid_1",
            exp_delta=timedelta(minutes=-5),
        )
        resp_exp = self.client.get(
            "/api/proposals",
            headers={"Authorization": f"Bearer {expired_token}"},
        )
        self.assertEqual(resp_exp.status_code, 401)

        # 3. Wrong issuer -> 401
        wrong_iss_token = _make_rs256_token(
            self.private_key,
            sub="user_valid_1",
            issuer="https://attacker.example.com",
        )
        resp_iss = self.client.get(
            "/api/proposals",
            headers={"Authorization": f"Bearer {wrong_iss_token}"},
        )
        self.assertEqual(resp_iss.status_code, 401)

        # 4. Signed with wrong private key -> 401
        forged_token = _make_rs256_token(self.other_private_key, sub="user_valid_1")
        resp_forged = self.client.get(
            "/api/proposals",
            headers={"Authorization": f"Bearer {forged_token}"},
        )
        self.assertEqual(resp_forged.status_code, 401)

    @patch("src.api.auth.PyJWKClient.get_signing_key_from_jwt")
    def test_per_user_proposal_isolation_and_cross_user_access_denied(self, mock_get_key):
        """Users only see their own saved proposals and cannot collide or read another user's records."""
        mock_get_key.return_value = SimpleNamespace(key=self.public_key)
        set_clerk_verifier(
            ClerkJWTVerifier(
                jwks_url="https://clerk.example.dev/.well-known/jwks.json",
                issuer="https://clerk.example.dev",
            )
        )

        token_a = _make_rs256_token(self.private_key, sub="user_clerk_A")
        token_b = _make_rs256_token(self.private_key, sub="user_clerk_B")
        headers_a = {"Authorization": f"Bearer {token_a}"}
        headers_b = {"Authorization": f"Bearer {token_b}"}

        # User A scores and saves proposal -> SUB-0001
        score_resp = self.client.post("/api/score", json=self.valid_proposal, headers=headers_a)
        self.assertEqual(score_resp.status_code, 200)
        eval_report = score_resp.json()

        save_a = self.client.post(
            "/api/save",
            json={"proposal": self.valid_proposal, "evaluation_report": eval_report},
            headers=headers_a,
        )
        self.assertEqual(save_a.status_code, 201)
        id_a = save_a.json()["project_id"]

        # User A saving identical proposal again -> 409 Conflict
        dup_a = self.client.post(
            "/api/save",
            json={"proposal": self.valid_proposal, "evaluation_report": eval_report},
            headers=headers_a,
        )
        self.assertEqual(dup_a.status_code, 409)

        # User B saving the exact same proposal -> 201 Created (isolated per user)
        save_b = self.client.post(
            "/api/save",
            json={"proposal": self.valid_proposal, "evaluation_report": eval_report},
            headers=headers_b,
        )
        self.assertEqual(save_b.status_code, 201)
        id_b = save_b.json()["project_id"]
        self.assertNotEqual(id_a, id_b)

        # User A list returns only SUB-0001
        list_a = self.client.get("/api/proposals", headers=headers_a).json()
        self.assertEqual(list_a["total"], 1)
        self.assertEqual(list_a["proposals"][0]["project_id"], id_a)

        # User B list returns only SUB-0002
        list_b = self.client.get("/api/proposals", headers=headers_b).json()
        self.assertEqual(list_b["total"], 1)
        self.assertEqual(list_b["proposals"][0]["project_id"], id_b)

        # User A cannot read User B's proposal detail -> 404
        cross_read = self.client.get(f"/api/proposals/{id_b}", headers=headers_a)
        self.assertEqual(cross_read.status_code, 404)

        # /api/health scopes count to authenticated user
        health_a = self.client.get("/api/health", headers=headers_a).json()
        self.assertEqual(health_a["submitted_proposals_count"], 1)

    def test_legacy_sqlite_schema_migration_preserves_rows(self):
        """DatabaseManager safely migrates pre-auth tables lacking user_id without losing existing data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "legacy_proposals.db"
            conn = sqlite3.connect(str(db_path))
            conn.execute("""
                CREATE TABLE submitted_proposals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT UNIQUE NOT NULL,
                    project_title TEXT NOT NULL,
                    normalized_title TEXT NOT NULL,
                    domain TEXT DEFAULT 'General',
                    abstract TEXT NOT NULL,
                    problem_statement TEXT NOT NULL,
                    objectives TEXT NOT NULL,
                    proposed_methodology TEXT NOT NULL,
                    dataset TEXT NOT NULL,
                    algorithm_model TEXT NOT NULL,
                    technology_tools TEXT NOT NULL,
                    content_hash TEXT UNIQUE NOT NULL,
                    max_similarity_score REAL NOT NULL,
                    raw_similarity_score REAL NOT NULL,
                    novelty_score_pct REAL NOT NULL,
                    novelty_assessment_tier TEXT NOT NULL,
                    top_match_project_id TEXT,
                    top_match_title TEXT,
                    evaluation_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            conn.execute("""
                INSERT INTO submitted_proposals (
                    project_id, project_title, normalized_title, domain,
                    abstract, problem_statement, objectives, proposed_methodology,
                    dataset, algorithm_model, technology_tools, content_hash,
                    max_similarity_score, raw_similarity_score, novelty_score_pct,
                    novelty_assessment_tier, top_match_project_id, top_match_title,
                    evaluation_json
                ) VALUES (
                    'SUB-0001', 'Legacy Project', 'legacyproject', 'General',
                    'Legacy abstract text.', 'Legacy problem.', 'Legacy objectives.',
                    'Legacy methodology.', 'Legacy dataset.', 'Legacy model.',
                    'Python', 'abc123hash', 0.25, 0.25, 93.75,
                    'High Estimated Novelty', 'SYN-0001', 'Ref Project', '{}'
                );
            """)
            conn.commit()
            conn.close()

            migrated_db = DatabaseManager(db_path)
            legacy_record = migrated_db.get_proposal_by_id("SUB-0001")
            self.assertIsNotNone(legacy_record)
            self.assertEqual(legacy_record["user_id"], "legacy")
            self.assertEqual(legacy_record["project_title"], "Legacy Project")

            # Verify new user_id column permits a new Clerk user to save a proposal
            saved_id = migrated_db.save_proposal(
                self.valid_proposal,
                {
                    "overall_novelty_score_pct": 85.0,
                    "novelty_assessment_tier": "High Estimated Novelty",
                    "max_similarity_score": 0.6,
                    "top_matches": [],
                },
                user_id="user_new_clerk",
            )
            self.assertEqual(saved_id, "SUB-0002")
            self.assertEqual(migrated_db.count_proposals(user_id="legacy"), 1)
            self.assertEqual(migrated_db.count_proposals(user_id="user_new_clerk"), 1)


if __name__ == "__main__":
    unittest.main()
