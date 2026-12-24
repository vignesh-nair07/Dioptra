"""Lexical and host-level URL analysis engine (Tier 1B).

Assigned Subsystem Focus: Shaurya Jain (C145).

Scores URLs strictly from their lexical string representation using LightGBM
with zero network or DNS calls. Follows Dioptra's shared Pydantic contracts:
- Scores parseable URLs in [0.0, 1.0] (higher = more likely phishing).
- Aggregates multiple URLs in an email via max(scores) while retaining per-URL scores.
- Reports "no evidence" (p_url=None, m_url=0) when an email has no URLs or none can be parsed.
"""

from __future__ import annotations

import ipaddress
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import tldextract

from core.schemas import ModalityScores, ParsedEmail

# Default saved LightGBM model and metadata paths (committed text format, no network fetch).
DEFAULT_ARTIFACTS_DIR: Path = Path(__file__).resolve().parent / "artifacts"
DEFAULT_MODEL_PATH: Path = DEFAULT_ARTIFACTS_DIR / "url_lgbm.txt"

# Strictly offline, in-memory tldextract instance: suffix_list_urls=() disables all HTTP fetches,
# and cache_dir=False avoids filesystem lock overhead on every lookup.
_OFFLINE_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=False)

# Valid DNS hostname label pattern (ASCII + punycode; IDN handled via idna encoding).
_HOST_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_CONTROL_OR_WS_RE = re.compile(r"[\s\x00-\x1f\x7f]")

# Suspicious lexical tokens frequently abused in phishing URLs.
SUSPICIOUS_WORDS: tuple[str, ...] = (
    "login",
    "signin",
    "sign-in",
    "logon",
    "verify",
    "verification",
    "account",
    "secure",
    "security",
    "update",
    "confirm",
    "password",
    "passwd",
    "credential",
    "bank",
    "banking",
    "wallet",
    "paypal",
    "appleid",
    "microsoft",
    "office365",
    "webscr",
    "auth",
    "authenticate",
    "recover",
    "recovery",
    "unlock",
    "suspend",
    "suspended",
    "billing",
    "invoice",
    "support",
    "helpdesk",
    "alert",
    "expire",
    "reactivate",
    "validate",
    "bonus",
    "claim",
    "gift",
)

# Known URL shortener registered domains.
URL_SHORTENERS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "adf.ly",
        "bit.do",
        "mcaf.ee",
        "su.pr",
        "tiny.cc",
        "lnkd.in",
        "db.tt",
        "qr.ae",
        "cur.lv",
        "ity.im",
        "q.gs",
        "po.st",
        "bc.vc",
        "u.to",
        "j.mp",
        "cutt.us",
        "u.bb",
        "yourls.org",
        "x.co",
        "scrnch.me",
        "vzturl.com",
        "qr.net",
        "1url.com",
        "tweez.me",
        "v.gd",
        "tr.im",
        "rb.gy",
        "cutt.ly",
        "shorturl.at",
        "rebrand.ly",
        "bl.ink",
        "s.id",
        "short.io",
        "t.ly",
        "dub.sh",
        "clck.ru",
        "short.gy",
        "shrtco.de",
        "chilp.it",
        "ln.run",
        "linktr.ee",
        "shorturl.asia",
        "tiny.one",
        "cutt.to",
        "qrco.de",
        "q-r.to",
        "ead.me",
        "me-qr.com",
        "qr.codes",
        "aka.ms",
    }
)

# High-abuse / frequently phished TLDs (effective suffixes).
SUSPICIOUS_TLDS: frozenset[str] = frozenset(
    {
        "tk",
        "ml",
        "ga",
        "cf",
        "gq",
        "top",
        "xyz",
        "buzz",
        "icu",
        "click",
        "work",
        "zip",
        "mov",
        "loan",
        "wang",
        "club",
        "online",
        "site",
        "website",
        "space",
        "live",
        "life",
        "info",
        "bid",
        "trade",
        "stream",
        "download",
        "racing",
        "win",
        "date",
        "faith",
        "review",
        "accountant",
        "science",
        "party",
        "cam",
        "cfd",
        "sbs",
        "shop",
        "cc",
        "pw",
        "su",
        "ru",
        "cn",
        "rest",
        "bar",
        "monster",
        "vip",
        "cyou",
        "quest",
    }
)

# Common TLD tokens checked when embedded inside subdomain labels (e.g. paypal.com.evil.xyz).
COMMON_TLDS_IN_SUBDOMAIN: frozenset[str] = frozenset(
    {
        "com",
        "net",
        "org",
        "gov",
        "edu",
        "co",
        "uk",
        "de",
        "fr",
        "jp",
        "ru",
        "cn",
        "io",
        "info",
        "biz",
        "xyz",
        "top",
        "app",
        "bank",
    }
)

SPECIAL_CHARS: frozenset[str] = frozenset("-_@?=&%~+!")


@dataclass(frozen=True)
class ParsedURLParts:
    """Validated, string-only decomposition of an HTTP(S) URL."""

    raw_url: str
    scheme: str
    host: str
    ascii_host: str
    port: int | None
    path: str
    query: str
    fragment: str
    subdomain: str
    domain: str
    suffix: str
    registered_domain: str
    is_ip: bool
    is_punycode: bool


@dataclass(frozen=True)
class URLScoreResult:
    """Email-level URL scoring output preserving per-URL scores alongside Dioptra's modality mask.

    When no URLs are provided or none can be parsed, p_url is None and m_url is 0 ("no evidence").
    """

    p_url: float | None
    m_url: int
    url_scores: dict[str, float] = field(default_factory=dict)
    unparseable_urls: list[str] = field(default_factory=list)
    top_url: str | None = None

    def to_modality_scores(
        self,
        p_email: float | None = None,
        p_dom: float | None = None,
    ) -> ModalityScores:
        """Convert this URL result into Dioptra's shared ModalityScores schema."""
        m_email = 1 if p_email is not None else 0
        m_dom = 1 if p_dom is not None else 0
        return ModalityScores(
            p_email=p_email,
            p_url=self.p_url,
            p_dom=p_dom,
            modality_mask=[m_email, self.m_url, m_dom],
        )


def _shannon_entropy(text: str) -> float:
    """Compute Shannon character entropy in bits."""
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    entropy = 0.0
    for count in counts.values():
        p = count / length
        entropy -= p * math.log2(p)
    return entropy


def _sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _parse_ip_host(host: str) -> str | None:
    """Return normalized IP string if host is an IPv4, IPv6, or decimal-encoded IPv4 literal."""
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        pass

    # Detect obfuscated 32-bit decimal IPv4 hostnames (e.g. http://2130706433/login)
    if host.isdigit():
        try:
            val = int(host)
            if 0 <= val <= 0xFFFFFFFF:
                return str(ipaddress.IPv4Address(val))
        except ValueError:
            pass

    return None


def parse_url_strict(url: str) -> ParsedURLParts | None:
    """Strictly parse and validate an HTTP(S) URL string without any network activity.

    Returns None for empty, whitespace-containing, non-HTTP(S), hostless, or malformed URLs.
    """
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    if not cleaned or _CONTROL_OR_WS_RE.search(cleaned):
        return None

    try:
        parts = urlsplit(cleaned)
    except ValueError:
        return None

    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.netloc:
        return None

    # Validate explicit port if present (urlsplit.port raises ValueError on invalid ports).
    try:
        port = parts.port
    except ValueError:
        return None

    raw_host = parts.hostname
    if not raw_host:
        return None

    host = raw_host.rstrip(".").lower()
    if not host:
        return None

    # Check IP address literal first.
    normalized_ip = _parse_ip_host(host)
    if normalized_ip is not None:
        return ParsedURLParts(
            raw_url=cleaned,
            scheme=scheme,
            host=normalized_ip,
            ascii_host=normalized_ip,
            port=port,
            path=parts.path,
            query=parts.query,
            fragment=parts.fragment,
            subdomain="",
            domain=normalized_ip,
            suffix="",
            registered_domain=normalized_ip,
            is_ip=True,
            is_punycode=False,
        )

    # Convert IDN hostnames to ASCII punycode offline so xn-- labels and validation work uniformly.
    has_non_ascii = any(ord(ch) > 127 for ch in host)
    try:
        ascii_host = host.encode("idna").decode("ascii").lower() if has_non_ascii else host
    except UnicodeError:
        return None

    if len(ascii_host) > 253 or "." not in ascii_host:
        return None

    labels = ascii_host.split(".")
    if any(not _HOST_LABEL_RE.match(label) for label in labels):
        return None

    is_punycode = has_non_ascii or any(label.startswith("xn--") for label in labels)

    ext = _OFFLINE_TLD_EXTRACTOR(ascii_host)
    subdomain = ext.subdomain.lower() if ext.subdomain else ""
    domain = ext.domain.lower() if ext.domain else ""
    suffix = ext.suffix.lower() if ext.suffix else ""

    if domain and suffix:
        registered_domain = f"{domain}.{suffix}"
    elif len(labels) >= 2:
        # Fallback for private/unrecognized TLDs (e.g. corp.local)
        registered_domain = f"{labels[-2]}.{labels[-1]}"
        if not suffix:
            suffix = labels[-1]
        if not domain:
            domain = labels[-2]
        if not subdomain and len(labels) > 2:
            subdomain = ".".join(labels[:-2])
    else:
        registered_domain = ascii_host

    return ParsedURLParts(
        raw_url=cleaned,
        scheme=scheme,
        host=host,
        ascii_host=ascii_host,
        port=port,
        path=parts.path,
        query=parts.query,
        fragment=parts.fragment,
        subdomain=subdomain,
        domain=domain,
        suffix=suffix,
        registered_domain=registered_domain,
        is_ip=False,
        is_punycode=is_punycode,
    )


def extract_registered_domain(url: str) -> str | None:
    """Return the offline registered domain (eTLD+1 or normalized IP) for a URL, or None."""
    parsed = parse_url_strict(url)
    return parsed.registered_domain if parsed is not None else None


class LexicalURLEngine:
    """Lexical and host-level URL classifier powered by LightGBM.

    Operates strictly on URL strings (no network/DNS access) and conforms to
    Dioptra's modality mask contract (p_url=None, m_url=0 for no-evidence emails).
    """

    FEATURE_NAMES: list[str] = [
        "url_length",
        "host_length",
        "path_length",
        "query_length",
        "subdomain_depth",
        "ip_address_flag",
        "at_symbol_count",
        "punycode_flag",
        "hyphen_count",
        "digit_count",
        "digit_letter_ratio",
        "suspicious_word_count",
        "char_entropy",
        "host_entropy",
        "is_url_shortener",
        "tld_length",
        "tld_in_subdomain",
        "suspicious_tld_flag",
        "slash_count",
        "num_params",
        "special_char_count",
        "dot_count",
        "non_standard_port_flag",
    ]

    @staticmethod
    def _resolve_model_path(model_path: str | Path | None) -> Path:
        """Resolve a model file, registry directory, or bundled default artifact."""
        if model_path is None:
            return DEFAULT_MODEL_PATH
        candidate = Path(model_path)
        if candidate.is_dir():
            for rel in (Path("url_lgbm.txt"), Path("url_engine/url_lgbm.txt")):
                nested = candidate / rel
                if nested.is_file():
                    return nested
            if DEFAULT_MODEL_PATH.is_file():
                return DEFAULT_MODEL_PATH
        return candidate

    def __init__(self, model_path: str | Path | None = None) -> None:
        """Initialize the URL engine and load LightGBM weights if available.

        Args:
            model_path: Optional path to a saved LightGBM Booster text file or a
                model registry directory (e.g. ``services/models/weights``).
                Defaults to ``services/tier1_models/artifacts/url_lgbm.txt``.
        """
        self.model_path: Path = self._resolve_model_path(model_path)
        self._model: Any = None
        self._calibration: dict[str, Any] | None = None
        self._metadata: dict[str, Any] = {}
        self._is_loaded: bool = False

        if self.model_path.is_file():
            self.load_model()

    @property
    def is_loaded(self) -> bool:
        """Whether the LightGBM Booster model is loaded and ready for inference."""
        return self._is_loaded and self._model is not None

    def load_model(self) -> None:
        """Load the saved LightGBM Booster and optional sidecar metadata/calibration."""
        resolved = self._resolve_model_path(self.model_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"LightGBM URL model not found at: {resolved}")
        self.model_path = resolved

        import lightgbm as lgb

        # Load via model_str so Python normalizes CRLF -> LF on Windows checkouts
        booster = lgb.Booster(model_str=self.model_path.read_text(encoding="utf-8"))

        meta_path = self.model_path.with_name(f"{self.model_path.stem}_meta.json")
        metadata: dict[str, Any] = {}
        calibration: dict[str, Any] | None = None
        if meta_path.exists():
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            saved_features = metadata.get("feature_names")
            if saved_features is not None and list(saved_features) != self.FEATURE_NAMES:
                raise ValueError(
                    f"Model feature mismatch: artifact expects {saved_features}, "
                    f"engine defines {self.FEATURE_NAMES}"
                )
            cal = metadata.get("platt_calibration")
            if isinstance(cal, dict) and "coef" in cal and "intercept" in cal:
                calibration = cal

        self._model = booster
        self._metadata = metadata
        self._calibration = calibration
        self._is_loaded = True

    def extract_features(self, url: str) -> dict[str, float | int]:
        """Extract string-only lexical and host-level features from a single URL.

        Never opens, resolves, or fetches the URL.

        Args:
            url: Input HTTP(S) URL string.

        Returns:
            Dictionary mapping each feature name in ``FEATURE_NAMES`` to a numeric value.

        Raises:
            ValueError: If the URL string cannot be parsed as a valid HTTP(S) URL.
        """
        parsed = parse_url_strict(url)
        if parsed is None:
            raise ValueError(f"Unparseable URL: {url!r}")

        raw = parsed.raw_url
        host = parsed.ascii_host
        url_lower = raw.lower()

        subdomain_labels = [lbl for lbl in parsed.subdomain.split(".") if lbl]
        subdomain_depth = 0 if parsed.is_ip else len(subdomain_labels)

        digit_count = sum(1 for ch in raw if ch.isdigit())
        letter_count = sum(1 for ch in raw if ch.isalpha())
        digit_letter_ratio = float(digit_count / max(1, letter_count))

        # Count distinct suspicious words present in host + path + query
        searchable = f"{host}{parsed.path}?{parsed.query}".lower()
        suspicious_word_count = sum(1 for word in SUSPICIOUS_WORDS if word in searchable)

        # TLD features (suffix may be multi-part like co.uk; also check final label)
        suffix_leaf = parsed.suffix.rsplit(".", 1)[-1] if parsed.suffix else ""
        tld_in_subdomain = int(any(lbl in COMMON_TLDS_IN_SUBDOMAIN for lbl in subdomain_labels))
        suspicious_tld_flag = int(
            bool(parsed.suffix)
            and (parsed.suffix in SUSPICIOUS_TLDS or suffix_leaf in SUSPICIOUS_TLDS)
        )

        is_shortener = int(
            not parsed.is_ip
            and (parsed.registered_domain in URL_SHORTENERS or host in URL_SHORTENERS)
        )

        num_params = len(parse_qsl(parsed.query, keep_blank_values=True)) if parsed.query else 0
        special_char_count = sum(1 for ch in raw if ch in SPECIAL_CHARS)
        non_standard_port = int(parsed.port is not None and parsed.port not in (80, 443))

        return {
            "url_length": len(raw),
            "host_length": len(host),
            "path_length": len(parsed.path),
            "query_length": len(parsed.query),
            "subdomain_depth": subdomain_depth,
            "ip_address_flag": int(parsed.is_ip),
            "at_symbol_count": url_lower.count("@"),
            "punycode_flag": int(parsed.is_punycode),
            "hyphen_count": host.count("-"),
            "digit_count": digit_count,
            "digit_letter_ratio": round(digit_letter_ratio, 6),
            "suspicious_word_count": suspicious_word_count,
            "char_entropy": round(_shannon_entropy(raw), 6),
            "host_entropy": round(_shannon_entropy(host), 6),
            "is_url_shortener": is_shortener,
            "tld_length": len(parsed.suffix),
            "tld_in_subdomain": tld_in_subdomain,
            "suspicious_tld_flag": suspicious_tld_flag,
            "slash_count": parsed.path.count("/"),
            "num_params": num_params,
            "special_char_count": special_char_count,
            "dot_count": host.count("."),
            "non_standard_port_flag": non_standard_port,
        }

    def _features_to_vector(self, features: dict[str, float | int]) -> list[float]:
        return [float(features[name]) for name in self.FEATURE_NAMES]

    def _predict_vectors(self, vectors: list[list[float]]) -> list[float]:
        if not self.is_loaded:
            raise RuntimeError(
                f"LexicalURLEngine model is not loaded (expected weights at {self.model_path})."
            )

        if self._calibration is not None:
            coef = float(self._calibration["coef"])
            intercept = float(self._calibration["intercept"])
            cal_input = self._calibration.get("input", "raw_margin")
            raw_preds = self._model.predict(
                vectors, raw_score=(cal_input == "raw_margin"), num_threads=1
            )
            probs = [_sigmoid(coef * float(v) + intercept) for v in raw_preds]
        else:
            raw_preds = self._model.predict(vectors, num_threads=1)
            probs = [float(v) for v in raw_preds]

        return [float(max(0.0, min(1.0, p))) for p in probs]

    def predict_proba(self, url: str) -> float | None:
        """Compute calibrated phishing probability for a single URL.

        Args:
            url: Candidate URL string.

        Returns:
            Float probability in [0.0, 1.0], or None if the URL cannot be parsed.
        """
        try:
            features = self.extract_features(url)
        except ValueError:
            return None
        return self._predict_vectors([self._features_to_vector(features)])[0]

    def predict_batch(self, urls: list[str]) -> list[float | None]:
        """Score a list of candidate URLs while preserving positional alignment.

        Unparseable URLs yield ``None`` at their respective index (never ``0.0``).

        Args:
            urls: List of candidate URL strings.

        Returns:
            List of probabilities in [0.0, 1.0] or None for unparseable entries.
        """
        if not urls:
            return []

        results: list[float | None] = [None] * len(urls)
        valid_indices: list[int] = []
        valid_vectors: list[list[float]] = []

        for idx, url in enumerate(urls):
            try:
                feats = self.extract_features(url)
            except ValueError:
                continue
            valid_indices.append(idx)
            valid_vectors.append(self._features_to_vector(feats))

        if valid_vectors:
            preds = self._predict_vectors(valid_vectors)
            for idx, prob in zip(valid_indices, preds, strict=True):
                results[idx] = prob

        return results

    def score_urls(self, urls: list[str]) -> URLScoreResult:
        """Score all URLs in an email and aggregate using max score.

        If ``urls`` is empty or no URL can be parsed, returns ``URLScoreResult(p_url=None, m_url=0)``
        to indicate "no evidence" rather than treating the email as safe.
        """
        if not urls:
            return URLScoreResult(p_url=None, m_url=0)

        batch_scores = self.predict_batch(urls)
        url_scores: dict[str, float] = {}
        unparseable: list[str] = []

        for url, score in zip(urls, batch_scores, strict=True):
            if score is None:
                unparseable.append(url)
            else:
                # Keep max if the exact same string appears more than once.
                prev = url_scores.get(url)
                url_scores[url] = score if prev is None else max(prev, score)

        if not url_scores:
            return URLScoreResult(
                p_url=None,
                m_url=0,
                url_scores={},
                unparseable_urls=unparseable,
                top_url=None,
            )

        top_url, max_score = max(url_scores.items(), key=lambda kv: kv[1])
        return URLScoreResult(
            p_url=float(max_score),
            m_url=1,
            url_scores=url_scores,
            unparseable_urls=unparseable,
            top_url=top_url,
        )

    def score_email(self, parsed_email: ParsedEmail) -> URLScoreResult:
        """Score all extracted URLs on a ``ParsedEmail`` instance."""
        return self.score_urls(parsed_email.extracted_urls)
