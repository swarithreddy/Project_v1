"""End-to-end FastAPI endpoint tests using TestClient."""

import unittest

from fastapi.testclient import TestClient

from backend.app.main import app


class TestFastAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("model_version", body["versions"])

    def test_empty_input_returns_insufficient_evidence(self) -> None:
        resp = self.client.post("/api/v1/analyze", json={"enable_network": False})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["classification"], "insufficient_evidence")
        self.assertEqual(body["coverage"]["modality_mask_bits"], "0000")
        self.assertIsNone(body["calibrated_probability"])

    def test_analyze_phishing_sample_and_history_logging(self) -> None:
        payload = {
            "subject": "URGENT: Account Suspended - Action Required Immediately",
            "sender": "alert@paypa1-verify-2026.xyz",
            "body": "Click here immediately to verify your account and enter your OTP code: http://login-secure-paypal.example-test.xyz/verify?token=abc",
            "enable_network": False,
        }
        resp = self.client.post("/api/v1/analyze", json=payload)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["classification"], "phishing")
        self.assertIn(body["risk_band"], ("review", "high"))
        self.assertEqual(body["coverage"]["modality_mask_bits"], "1100")
        self.assertGreater(len(body["explanations"]), 0)
        self.assertIn("analysis_id", body)

        hist = self.client.get("/api/v1/history?limit=5")
        self.assertEqual(hist.status_code, 200)
        self.assertGreaterEqual(len(hist.json()["items"]), 1)

    def test_polarity_phishing_outscores_benign(self) -> None:
        phish_resp = self.client.post(
            "/api/v1/analyze",
            json={
                "subject": "URGENT: Your Account Has Been Suspended - Action Required",
                "sender": "security-alert@paypa1-verify-2026.xyz",
                "body": "Dear customer, click here immediately to verify your account and enter your OTP verification code: http://login-secure-paypal.example-test.xyz/auth?redirect=login&token=9182",
                "enable_network": False,
            },
        ).json()
        legit_resp = self.client.post(
            "/api/v1/analyze",
            json={
                "subject": "Weekly Engineering Standup Notes",
                "sender": "alex.chen@company.org",
                "body": "Hi team, attached are the notes from today's sprint review. Next meeting is Thursday at 10 AM.",
                "enable_network": False,
            },
        ).json()
        self.assertEqual(phish_resp["classification"], "phishing")
        self.assertEqual(legit_resp["classification"], "legitimate")
        self.assertGreater(phish_resp["calibrated_probability"], legit_resp["calibrated_probability"])

    def test_ssrf_internal_url_blocked_gracefully(self) -> None:
        resp = self.client.post(
            "/api/v1/analyze",
            json={"url": "http://169.254.169.254/latest/meta-data/", "enable_network": True},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("html_ssrf", body["coverage"]["extraction_errors"])
        self.assertEqual(body["coverage"]["modality_mask"]["website_features"], 0)


if __name__ == "__main__":
    unittest.main()
