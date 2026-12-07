"""Lexical features computed from the URL string only.

The API receives a raw URL and must compute exactly the same features as the
training script, so both import this module. No network access is needed:
the page is never downloaded, which keeps predictions fast and safe.
"""

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import urlsplit

SUSPICIOUS_WORDS = (
    "login", "signin", "verify", "account", "update", "secure", "bank",
    "confirm", "password", "wallet", "webscr", "billing", "support", "free",
)
SHORTENERS = ("bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "cutt.ly", "rb.gy")

FEATURE_NAMES = [
    "url_length", "host_length", "path_length", "query_length",
    "num_dots", "num_hyphens", "num_underscores", "num_slashes",
    "num_digits", "digit_ratio", "num_special_chars",
    "num_subdomains", "tld_length", "has_ip_host", "has_at_sign",
    "has_port", "is_https", "has_punycode", "is_shortener",
    "num_query_params", "num_suspicious_words", "host_entropy",
]

# Features that only look at the host name, without a leading "www.".
# In the PhiUSIIL dataset, legitimate URLs are bare domains over HTTPS, almost
# always starting with "www.", so the scheme, the path and the "www." mostly
# teach the model that artefact. The domain-only model ignores all three.
HOST_FEATURE_NAMES = [
    "domain_length", "domain_num_dots", "domain_num_hyphens", "domain_num_digits",
    "domain_digit_ratio", "domain_num_subdomains", "tld_length", "has_ip_host",
    "has_port", "has_punycode", "is_shortener", "domain_suspicious_words",
    "domain_entropy",
]


def _entropy(text: str) -> float:
    """Shannon entropy in bits per character (random-looking hosts score high)."""
    if not text:
        return 0.0
    counts = Counter(text)
    return -sum(c / len(text) * math.log2(c / len(text)) for c in counts.values())


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def extract_features(url: str, names: list[str] = FEATURE_NAMES) -> list[float]:
    """Return the requested features (FEATURE_NAMES by default), in that order."""
    url = url.strip()
    # urlsplit only finds the host when a scheme is present.
    parsed = urlsplit(url if "://" in url else "http://" + url)
    host = (parsed.hostname or "").lower()
    lower = url.lower()
    labels = [p for p in host.split(".") if p]
    is_ip = _is_ip(host)
    domain = host.removeprefix("www.")

    try:
        has_port = parsed.port is not None
    except ValueError:  # malformed port, itself a red flag
        has_port = True

    values = {
        "url_length": len(url),
        "host_length": len(host),
        "path_length": len(parsed.path),
        "query_length": len(parsed.query),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_slashes": url.count("/"),
        "num_digits": sum(ch.isdigit() for ch in url),
        "digit_ratio": sum(ch.isdigit() for ch in url) / max(len(url), 1),
        "num_special_chars": len(re.findall(r"[^A-Za-z0-9./:\-_]", url)),
        "num_subdomains": 0 if is_ip else max(len(labels) - 2, 0),
        "tld_length": 0 if is_ip or not labels else len(labels[-1]),
        "has_ip_host": int(is_ip),
        "has_at_sign": int("@" in url),
        "has_port": int(has_port),
        "is_https": int(lower.startswith("https://")),
        "has_punycode": int("xn--" in host),
        "is_shortener": int(host.removeprefix("www.") in SHORTENERS),
        "num_query_params": len([p for p in parsed.query.split("&") if p]),
        "num_suspicious_words": sum(word in lower for word in SUSPICIOUS_WORDS),
        "host_entropy": _entropy(host),
        "domain_length": len(domain),
        "domain_num_dots": domain.count("."),
        "domain_num_hyphens": domain.count("-"),
        "domain_num_digits": sum(ch.isdigit() for ch in domain),
        "domain_digit_ratio": sum(ch.isdigit() for ch in domain) / max(len(domain), 1),
        "domain_num_subdomains": 0 if is_ip else max(domain.count(".") - 1, 0),
        "domain_suspicious_words": sum(word in domain for word in SUSPICIOUS_WORDS),
        "domain_entropy": _entropy(domain),
    }
    return [float(values[name]) for name in names]
