"""
Unit and Integration Tests for Section-Wise PDF Proposal Parsing
(src/utils/pdf_parser.py & POST /api/parse-pdf).

Tests:
1. Valid multi-section PDF parsing via deterministic heading/regex parser.
2. Missing sections handling with accurate missing_sections reporting.
3. Invalid file type (.txt), corrupted PDF, empty PDF (400), and >10 MB (413) rejection.
4. Mocked Groq fallback (qwen/qwen3.8-27b with strict JSON output) when < 4 sections detected.
5. Graceful heuristic fallback when < 4 sections detected and GROQ_API_KEY is absent.
"""

import json
import unittest
from unittest.mock import MagicMock, patch

import pymupdf
from fastapi.testclient import TestClient

from src.api.auth import ClerkUser, get_current_user
from src.api.main import MAX_PDF_SIZE_BYTES, app
from src.explainability.groq_explainer import (
    GroqExplainer,
    get_groq_explainer,
    set_groq_explainer,
)


def _build_pdf_bytes(lines: list[str], heading_prefixes: tuple[str, ...] = ()) -> bytes:
    """Create a valid multi-line PDF document in memory using PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    y = 50
    for line in lines:
        if y > 770:
            page = doc.new_page(width=595, height=842)
            y = 50
        is_heading = any(line.startswith(prefix) for prefix in heading_prefixes)
        if is_heading:
            y += 6
            page.insert_text((50, y), line, fontsize=15)
            y += 22
        else:
            page.insert_text((50, y), line, fontsize=11)
            y += 20
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class TestPDFProposalParser(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def setUp(self):
        self._previous_explainer = get_groq_explainer()
        self.mock_explainer = GroqExplainer(api_key="test_mock_groq_key")
        set_groq_explainer(self.mock_explainer)
        app.dependency_overrides[get_current_user] = lambda: ClerkUser(user_id="test_user_pdf")

    def tearDown(self):
        set_groq_explainer(self._previous_explainer)
        app.dependency_overrides.pop(get_current_user, None)

    def test_parse_valid_multi_section_pdf_heuristic(self):
        """Valid 8-section PDF should parse deterministically without calling Groq."""
        pdf_bytes = _build_pdf_bytes([
            "Project Title: Federated Learning for Privacy-Preserving Medical Diagnostics",
            "1. Abstract",
            "We propose a federated learning framework for distributed hospital diagnostics.",
            "2. Problem Statement",
            "Medical imaging datasets are siloed across hospitals due to strict privacy regulations.",
            "3. Objectives",
            "Train accurate diagnostic classifiers across multi-site clinical nodes.",
            "4. Proposed Methodology",
            "Use FedAvg aggregation combined with calibrated differential privacy noise.",
            "5. Dataset",
            "BraTS multi-institutional magnetic resonance imaging benchmark.",
            "6. Algorithm and Model",
            "3D U-Net and ResNet-50 convolutional neural networks.",
            "7. Technologies and Tools",
            "PyTorch, Flower Federated Framework, Python 3.12, CUDA.",
        ])

        with patch("httpx.AsyncClient.post") as mock_post:
            resp = self.client.post(
                "/api/parse-pdf",
                files={"file": ("proposal.pdf", pdf_bytes, "application/pdf")},
            )

        self.assertEqual(resp.status_code, 200)
        mock_post.assert_not_called()

        data = resp.json()
        self.assertEqual(data["extraction_method"], "heuristic")
        self.assertEqual(data["extracted_count"], 8)
        self.assertEqual(data["total_sections"], 8)
        self.assertEqual(data["missing_sections"], [])
        self.assertEqual(data["filename"], "proposal.pdf")

        sections = data["sections"]
        self.assertIn("Federated Learning", sections["project_title"])
        self.assertIn("federated learning framework", sections["abstract"])
        self.assertIn("siloed", sections["problem_statement"])
        self.assertIn("multi-site", sections["objectives"])
        self.assertIn("FedAvg", sections["proposed_methodology"])
        self.assertIn("BraTS", sections["dataset"])
        self.assertIn("3D U-Net", sections["algorithm_model"])
        self.assertIn("PyTorch", sections["technology_tools"])

    def test_parse_pdf_missing_sections_handling(self):
        """PDF with >= 4 sections but missing some fields should report missing_sections accurately."""
        pdf_bytes = _build_pdf_bytes([
            "Project Title: Smart Campus Energy Forecasting",
            "1. Abstract",
            "Time-series forecasting for campus microgrid demand optimization.",
            "2. Problem Statement",
            "Peak load spikes increase utility costs and grid instability.",
            "3. Objectives",
            "Forecast hourly building energy consumption with low error.",
            "4. Proposed Methodology",
            "Preprocess smart meter telemetry and train temporal fusion models.",
        ])

        resp = self.client.post(
            "/api/parse-pdf",
            files={"file": ("partial_proposal.pdf", pdf_bytes, "application/pdf")},
        )

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["extraction_method"], "heuristic")
        self.assertEqual(data["extracted_count"], 5)
        self.assertEqual(
            set(data["missing_sections"]),
            {"dataset", "algorithm_model", "technology_tools"},
        )
        self.assertEqual(data["sections"]["dataset"], "")
        self.assertEqual(data["sections"]["algorithm_model"], "")
        self.assertEqual(data["sections"]["technology_tools"], "")

    def test_parse_pdf_invalid_file_type_and_validation_errors(self):
        """Non-PDF extensions, corrupted PDF bytes, empty files, and >10 MB files must be rejected."""
        # 1. Invalid extension (.txt) -> 400
        resp_txt = self.client.post(
            "/api/parse-pdf",
            files={"file": ("proposal.txt", b"Abstract: plain text", "text/plain")},
        )
        self.assertEqual(resp_txt.status_code, 400)
        self.assertIn("only .pdf", resp_txt.json()["detail"].lower())

        # 2. Fake .pdf extension with non-PDF bytes -> 400
        resp_corrupt = self.client.post(
            "/api/parse-pdf",
            files={"file": ("broken.pdf", b"not actually a pdf stream", "application/pdf")},
        )
        self.assertEqual(resp_corrupt.status_code, 400)
        self.assertIn("valid pdf", resp_corrupt.json()["detail"].lower())

        # 3. Empty file -> 400
        resp_empty = self.client.post(
            "/api/parse-pdf",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        self.assertEqual(resp_empty.status_code, 400)

        # 4. Oversized file (> 10 MB) -> 413
        oversized = b"%PDF-1.4\n" + (b"0" * MAX_PDF_SIZE_BYTES)
        resp_big = self.client.post(
            "/api/parse-pdf",
            files={"file": ("huge.pdf", oversized, "application/pdf")},
        )
        self.assertEqual(resp_big.status_code, 413)

    @patch("httpx.AsyncClient.post")
    def test_parse_pdf_mocked_groq_fallback(self, mock_post):
        """When < 4 sections are detected heuristically, fall back to Groq qwen/qwen3.8-27b."""
        llm_json = {
            "project_title": "Autonomous Warehouse Robot Navigation",
            "abstract": "A SLAM and reinforcement learning pipeline for warehouse robots.",
            "problem_statement": "Dynamic obstacles degrade classical static path planning.",
            "objectives": "Achieve collision-free navigation in cluttered aisles.",
            "proposed_methodology": "Fuse LiDAR occupancy grids with PPO policy learning.",
            "dataset": "Simulated Gazebo multi-aisle warehouse environment.",
            "algorithm_model": "Proximal Policy Optimization (PPO) with CNN encoder.",
            "technology_tools": "ROS 2, Gazebo, PyTorch, Python.",
        }
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{"message": {"content": json.dumps(llm_json)}}]
        }
        mock_post.return_value = mock_response

        # Only 1 recognizable section heading (< 4 threshold)
        sparse_pdf = _build_pdf_bytes([
            "Overview",
            "This proposal describes an autonomous warehouse robot using ROS 2,",
            "Gazebo simulation, LiDAR occupancy grids, and Proximal Policy Optimization.",
        ])

        resp = self.client.post(
            "/api/parse-pdf",
            files={"file": ("unstructured.pdf", sparse_pdf, "application/pdf")},
        )

        self.assertEqual(resp.status_code, 200)
        mock_post.assert_called_once()

        # Verify Groq API request used qwen/qwen3.8-27b and strict JSON response_format
        _, kwargs = mock_post.call_args
        sent_payload = kwargs["json"]
        self.assertEqual(sent_payload["model"], "qwen/qwen3.8-27b")
        self.assertEqual(sent_payload["response_format"], {"type": "json_object"})

        data = resp.json()
        self.assertEqual(data["extraction_method"], "hybrid_llm")
        self.assertEqual(data["model_used"], "qwen/qwen3.8-27b")
        self.assertEqual(data["extracted_count"], 8)
        self.assertEqual(data["missing_sections"], [])
        self.assertEqual(data["sections"]["project_title"], llm_json["project_title"])
        self.assertEqual(data["sections"]["algorithm_model"], llm_json["algorithm_model"])

    @patch("httpx.AsyncClient.post")
    def test_parse_pdf_strips_think_tags_and_extracts_domain(self, mock_post):
        """Groq thinking tags are stripped cleanly and Domain is extracted when present."""
        llm_json = {
            "project_title": "Smart Grid Anomaly Detector",
            "domain": "Energy & Power Systems",
            "abstract": "Detects power grid anomalies with transformer telemetry.",
            "problem_statement": "Manual grid monitoring misses transient faults.",
            "objectives": "Achieve low-latency fault detection.",
            "proposed_methodology": "Train temporal autoencoders on PMU streams.",
            "dataset": "IEEE 118-bus synthetic PMU benchmark.",
            "algorithm_model": "Transformer Autoencoder.",
            "technology_tools": "PyTorch, Python, NumPy.",
        }
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{"message": {"content": f"<think>Analyzing document {{internal}}</think>\n{json.dumps(llm_json)}"}}]
        }
        mock_post.return_value = mock_response

        sparse_pdf = _build_pdf_bytes(["Overview", "Unstructured smart grid proposal."])
        resp = self.client.post(
            "/api/parse-pdf",
            files={"file": ("grid.pdf", sparse_pdf, "application/pdf")},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["extraction_method"], "hybrid_llm")
        self.assertEqual(data["sections"]["domain"], "Energy & Power Systems")
        self.assertEqual(data["sections"]["project_title"], "Smart Grid Anomaly Detector")

    def test_parse_pdf_sparse_without_groq_key_graceful_fallback(self):
        """Sparse PDF without GROQ_API_KEY should still return 200 with heuristic sections and warning."""
        set_groq_explainer(GroqExplainer(api_key=""))
        sparse_pdf = _build_pdf_bytes([
            "Abstract",
            "A brief unstructured summary without remaining section headers.",
        ])

        resp = self.client.post(
            "/api/parse-pdf",
            files={"file": ("sparse.pdf", sparse_pdf, "application/pdf")},
        )

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["extraction_method"], "heuristic")
        self.assertEqual(data["extracted_count"], 1)
        self.assertEqual(len(data["missing_sections"]), 7)
        self.assertTrue(data["warning"])


if __name__ == "__main__":
    unittest.main()
