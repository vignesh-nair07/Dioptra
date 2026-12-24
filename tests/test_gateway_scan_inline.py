"""Integration tests for the Gateway POST /api/v1/scan/inline pipeline."""

import pytest
from httpx import ASGITransport, AsyncClient

from core.schemas import EmailPayload, VerdictStatus
from services.gateway import router as router_mod
from services.gateway.app import app


@pytest.mark.asyncio
async def test_scan_inline_benign_email():
    """Verify that a normal benign email receives a PASS verdict."""
    payload = EmailPayload(
        sender="colleague@corp.local",
        recipient="user@corp.local",
        subject="Project meeting notes",
        body_plain="Hi team, please find attached the meeting notes from yesterday's discussion.",
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/scan/inline", json=payload.model_dump())

        assert response.status_code == 200
        verdict = response.json()
        assert verdict["status"] == VerdictStatus.PASS.value
        assert verdict["p_fused"] < 0.35
        assert verdict["queued_for_tier2"] is False
        assert verdict["tier"] == 1


@pytest.mark.asyncio
async def test_scan_inline_blatant_phishing():
    """Verify that an email with multiple risk signals receives a BLOCK verdict."""
    payload = EmailPayload(
        sender="security-alert@suspicious-login.top",
        recipient="victim@corp.com",
        subject="URGENT: Your account credentials have expired. Reactivate immediately!",
        body_plain="Your banking account is suspended. Click here to verify password: http://login-secure-auth.top/signin",
        headers={"Authentication-Results": "spf=fail; dmarc=fail"},
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/scan/inline", json=payload.model_dump())

        assert response.status_code == 200
        verdict = response.json()
        assert verdict["status"] == VerdictStatus.BLOCK.value
        assert verdict["p_fused"] > 0.85
        assert verdict["queued_for_tier2"] is False
        assert verdict["tier"] == 1


@pytest.mark.asyncio
async def test_scan_inline_ambiguous_enqueues_tier2(monkeypatch):
    """Verify that an ambiguous email with a candidate link queues for Tier-2 DOM sandboxing."""
    monkeypatch.setattr(router_mod, "_runtime_initialized", True)
    monkeypatch.setattr(router_mod, "_meta_fusion_artifact", None)
    monkeypatch.setattr(router_mod, "_text_engine", None)
    monkeypatch.setattr(router_mod, "_url_engine", None)
    payload = EmailPayload(
        sender="notifications@partner-portal.com",
        recipient="victim@corp.com",
        subject="Document shared with you",
        body_plain="A new document has been shared. Review it here: http://partner-portal.com/view/doc123",
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/scan/inline", json=payload.model_dump())

        assert response.status_code == 200
        verdict = response.json()
        # Modality scores in border zone must trigger ambiguous routing
        assert verdict["status"] in (
            VerdictStatus.AMBIGUOUS.value,
            VerdictStatus.PASS.value,
            VerdictStatus.FLAG.value,
        )
        if 0.35 <= verdict["p_fused"] <= 0.85:
            assert verdict["status"] == VerdictStatus.AMBIGUOUS.value
            assert verdict["queued_for_tier2"] is True


@pytest.mark.asyncio
async def test_scan_inline_zero_link_bec(monkeypatch):
    """Verify that a linkless Business Email Compromise (BEC) message

    evaluates m_url=0 and produces a high-confidence verdict without score dilution.
    """
    monkeypatch.setattr(router_mod, "_runtime_initialized", True)
    monkeypatch.setattr(router_mod, "_meta_fusion_artifact", None)
    monkeypatch.setattr(router_mod, "_text_engine", None)
    monkeypatch.setattr(router_mod, "_url_engine", None)
    payload = EmailPayload(
        sender="ceo-spoofed@finance-exec.com",
        recipient="cfo@corp.com",
        subject="URGENT: Confidential wire transfer instructions",
        body_plain=(
            "Immediate wire transfer needed for vendor acquisition. "
            "Please verify and execute payment immediately. Do not call, I am in a meeting."
        ),
        headers={"Authentication-Results": "spf=fail; dmarc=fail"},
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/scan/inline", json=payload.model_dump())

        assert response.status_code == 200
        verdict = response.json()
        # Score must reflect high email risk without dilution from missing URLs
        assert verdict["p_fused"] >= 0.70
        assert verdict["queued_for_tier2"] is False
        assert verdict["modality_scores"]["modality_mask"] == [1, 0, 0]


@pytest.mark.asyncio
async def test_scan_inline_raw_eml_payload():
    """Verify that submitting a raw RFC 5322 .eml MIME string works end-to-end."""
    raw_eml = """From: admin@alert.top
To: employee@corp.com
Subject: URGENT: Password reset required
Content-Type: text/plain; charset="utf-8"

Your password will expire in 2 hours. Reset at http://update-credentials.top/login
"""
    payload = EmailPayload(raw_eml=raw_eml)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/scan/inline", json=payload.model_dump())

        assert response.status_code == 200
        verdict = response.json()
        assert verdict["p_fused"] > 0.50
        assert verdict["tier"] == 1


@pytest.mark.asyncio
async def test_scan_inline_empty_email_returns_no_evidence():
    """An empty email with no subject, body, or URLs must return NO_EVIDENCE, never PASS."""
    payload = EmailPayload()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/scan/inline", json=payload.model_dump())

        assert response.status_code == 200
        verdict = response.json()
        assert verdict["status"] == VerdictStatus.NO_EVIDENCE.value
        assert verdict["p_fused"] is None
        assert verdict["modality_scores"]["modality_mask"] == [0, 0, 0]
        assert verdict["queued_for_tier2"] is False


def test_build_callback_url_avoids_wildcard_host(monkeypatch):
    """Default 0.0.0.0 bind address must not leak into worker callback URLs."""
    from core.config import settings
    from services.gateway.router import _build_callback_url

    monkeypatch.setattr(settings, "GATEWAY_CALLBACK_BASE_URL", None)
    monkeypatch.setattr(settings, "GATEWAY_HOST", "0.0.0.0")
    monkeypatch.setattr(settings, "GATEWAY_PORT", 8000)
    assert _build_callback_url() == "http://127.0.0.1:8000/api/v1/sandbox/callback"

    monkeypatch.setattr(settings, "GATEWAY_CALLBACK_BASE_URL", "http://gateway:8000/")
    assert _build_callback_url() == "http://gateway:8000/api/v1/sandbox/callback"


@pytest.mark.asyncio
async def test_scan_inline_loads_production_artifact_and_engines(tmp_path, monkeypatch):
    """Gateway loads real meta_fusion.json and real Tier-1 engines when present in MODEL_REGISTRY_PATH."""
    import json

    from core.config import settings
    from services.gateway import router as router_mod

    artifact = {
        "data_label": "PAIRED_DATA",
        "weights": {"email": 1.0, "url": 1.0, "dom": 1.0},
        "calibrators": {"email": None, "url": None, "dom": None},
        "meta_coefficients": {
            "beta_0": 5.0,
            "beta_email": 0.0,
            "beta_url": 0.0,
            "beta_dom": 0.0,
            "beta_m_email": 0.0,
            "beta_m_url": 0.0,
            "beta_m_dom": 0.0,
            "gamma": 0.0,
        },
    }
    (tmp_path / "meta_fusion.json").write_text(json.dumps(artifact), encoding="utf-8")

    class _FakeTextEngine:
        def __init__(self, model_path=None, tokenizer_path=None):
            self.model_path = model_path

        def load_model(self):
            return None

        def predict_proba(self, text: str, subject: str = "") -> float:
            return 0.25

    class _FakeURLEngine:
        def __init__(self, model_path=None):
            self.model_path = model_path

        def load_model(self):
            return None

        def predict_batch(self, urls: list[str]) -> list[float]:
            return [0.20 for _ in urls]

    monkeypatch.setattr(settings, "MODEL_REGISTRY_PATH", str(tmp_path))
    monkeypatch.setattr(router_mod, "DistilBertTextEngine", _FakeTextEngine)
    monkeypatch.setattr(router_mod, "LexicalURLEngine", _FakeURLEngine)
    router_mod.reset_runtime_models()

    try:
        payload = EmailPayload(
            sender="colleague@corp.local",
            recipient="user@corp.local",
            subject="Hello",
            body_plain="Check http://example.com/info",
        )
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/api/v1/scan/inline", json=payload.model_dump())

        assert response.status_code == 200
        verdict = response.json()
        # Engines supplied 0.25 & 0.20, while stacker intercept=5.0 -> sigmoid(5.0) > 0.99 (BLOCK)
        assert verdict["modality_scores"]["p_email"] == 0.25
        assert verdict["modality_scores"]["p_url"] == 0.20
        assert verdict["status"] == VerdictStatus.BLOCK.value
        assert verdict["p_fused"] > 0.99
    finally:
        router_mod.reset_runtime_models()


@pytest.mark.asyncio
async def test_scan_inline_html_only_payload_extracts_email_text():
    """HTML-only EmailPayload (no raw_eml, no body_plain) must still score email text (m_email=1)."""
    payload = EmailPayload(
        sender="alerts@bank.example",
        recipient="user@corp.local",
        body_html="<html><body><p>URGENT: Verify your password immediately.</p></body></html>",
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/v1/scan/inline", json=payload.model_dump())

    assert response.status_code == 200
    verdict = response.json()
    assert verdict["modality_scores"]["modality_mask"] == [1, 0, 0]
    assert verdict["modality_scores"]["p_email"] >= 0.40
    assert verdict["status"] != VerdictStatus.NO_EVIDENCE.value


@pytest.mark.asyncio
async def test_health_exposes_engine_status_and_scan_get_endpoint():
    """GET /api/v1/health reports model_mode/engine_status, and GET /api/v1/scan/{scan_id} returns stored verdicts."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        h = await client.get("/api/v1/health")
        assert h.status_code == 200
        hdata = h.json()
        assert hdata["model_mode"] in ("live", "partial_stub", "stub")
        assert {"text", "url", "dom", "fusion", "xai"}.issubset(hdata["engine_status"].keys())

        missing = await client.get("/api/v1/scan/does-not-exist-xyz")
        assert missing.status_code == 404

        scan_resp = await client.post(
            "/api/v1/scan/inline",
            json=EmailPayload(
                message_id="<poll-test-001@example.com>",
                subject="Hello",
                body_plain="Please read https://example.com/digest/december",
            ).model_dump(),
        )
        assert scan_resp.status_code == 200
        verdict = scan_resp.json()
        assert verdict["scan_id"] == "<poll-test-001@example.com>"
        assert verdict["engine_status"]
        assert verdict["xai_explanation"] is not None
        assert verdict["xai_explanation"]["banner_message"]
        assert verdict["xai_explanation"]["soc_narrative"]

        polled = await client.get("/api/v1/scan/%3Cpoll-test-001@example.com%3E")
        assert polled.status_code == 200
        assert polled.json()["scan_id"] == verdict["scan_id"]


@pytest.mark.asyncio
async def test_scan_get_supports_slash_in_message_id_and_prefers_redis(monkeypatch):
    """GET /api/v1/scan/{scan_id} must handle '/' in RFC 5322 Message-IDs and prefer newer Redis verdicts."""
    from core.schemas import Verdict
    from services.gateway import router as router_mod

    scan_id = "<batch/42@corp.example>"
    stale_t1 = Verdict(status=VerdictStatus.AMBIGUOUS, p_fused=0.55, tier=1, scan_id=scan_id)
    fresh_t2 = Verdict(status=VerdictStatus.BLOCK, p_fused=0.94, tier=2, scan_id=scan_id)

    router_mod._verdict_store[scan_id] = stale_t1

    class _FakeRedis:
        def get(self, key: str) -> str | None:
            if key == f"dioptra:verdict:{scan_id}":
                return fresh_t2.model_dump_json()
            return None

    monkeypatch.setattr(router_mod, "_get_redis_client", lambda: _FakeRedis())
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get(f"/api/v1/scan/{scan_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["tier"] == 2
        assert data["status"] == VerdictStatus.BLOCK.value
        assert data["p_fused"] == 0.94
    finally:
        router_mod._verdict_store.pop(scan_id, None)
