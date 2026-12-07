import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features import FEATURE_NAMES, HOST_FEATURE_NAMES, extract_features  # noqa: E402


def feat(url: str) -> dict:
    return dict(zip(FEATURE_NAMES, extract_features(url)))


def test_one_value_per_feature():
    assert len(extract_features("https://www.example.com")) == len(FEATURE_NAMES)


def test_simple_https_url():
    f = feat("https://www.example.com")
    assert f["is_https"] == 1
    assert f["has_ip_host"] == 0
    assert f["num_subdomains"] == 1
    assert f["tld_length"] == 3


def test_ip_host_and_port():
    f = feat("http://192.168.1.10:8080/login.php")
    assert f["has_ip_host"] == 1
    assert f["has_port"] == 1
    assert f["num_subdomains"] == 0
    assert f["num_suspicious_words"] == 1


def test_url_without_scheme():
    f = feat("paypal-verify-account.xyz/update")
    assert f["host_length"] == len("paypal-verify-account.xyz")
    assert f["is_https"] == 0
    assert f["num_suspicious_words"] == 3


def test_at_sign_punycode_and_shortener():
    assert feat("http://user@evil.com")["has_at_sign"] == 1
    assert feat("http://xn--pypal-4ve.com")["has_punycode"] == 1
    assert feat("https://bit.ly/abc")["is_shortener"] == 1


def test_malformed_port_does_not_crash():
    assert feat("http://example.com:99999999/")["has_port"] == 1


def test_host_features_ignore_scheme_and_path():
    a = extract_features("https://www.example.com", HOST_FEATURE_NAMES)
    b = extract_features("http://www.example.com/a/b/login?x=1", HOST_FEATURE_NAMES)
    assert a == b
    assert len(a) == len(HOST_FEATURE_NAMES)


def test_domain_features_ignore_www():
    assert extract_features("https://www.example.com", HOST_FEATURE_NAMES) == \
        extract_features("https://example.com", HOST_FEATURE_NAMES)
