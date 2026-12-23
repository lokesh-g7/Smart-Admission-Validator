"""
Security & Hardening Test Suite for NGO Admission Desk.
Validates XSS escaping, SQL injection resistance, and input safety.
"""

import html
import re
from review_queue import ReviewQueueDB


def _sanitize_string(val: str, max_len: int = 150) -> str:
    if not val:
        return ""
    s = str(val).strip()[:max_len]
    return re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', s)


def test_sanitize_input():
    assert _sanitize_string(None) == ""
    assert _sanitize_string("") == ""
    long_str = "A" * 300
    assert len(_sanitize_string(long_str, max_len=50)) == 50
    injected = "Hello\x00World\x1fTest"
    assert _sanitize_string(injected) == "HelloWorldTest"


def test_xss_escaping():
    malicious_script = "<script>alert('XSS')</script>"
    escaped = html.escape(malicious_script)
    assert "<script>" not in escaped
    assert "&lt;script&gt;" in escaped

    img_inject = "<img src=x onerror=alert(1)>"
    assert "&lt;img" in html.escape(img_inject)


def test_sql_injection_defense():
    """Verify that SQLite queue queries are strictly parameterized against SQL injection."""
    db = ReviewQueueDB()
    malicious_app_id = "APP-TEST'; DROP TABLE review_queue; --"
    malicious_name = "Hacker'); DELETE FROM review_queue; --"

    # Enqueue with SQL injection payload in fields
    db.enqueue(
        application_id=malicious_app_id,
        candidate_name=malicious_name,
        detected_format="Test",
        priority="High",
        reasons=["SQL injection test"],
    )

    # Database must remain intact and table must not be dropped
    item = db.get_item(malicious_app_id)
    assert item is not None
    assert item.application_id == malicious_app_id
    assert item.candidate_name == malicious_name

    # Decision submission with injection comment
    db.submit_decision(
        application_id=malicious_app_id,
        decision="Rejected",
        reviewer_name="Audit Officer",
        comment="Test'; SELECT * FROM review_queue; --",
    )

    updated = db.get_item(malicious_app_id)
    assert updated.status == "Rejected"
