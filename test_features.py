"""
Unit tests for Stage 2 URL feature extraction (features.py).

Run with:
    python -m unittest test_features.py -v
"""

import math
import unittest

from features import FEATURE_NAMES, extract_features, extract_features_df, get_registered_domain


class TestFeatureExtraction(unittest.TestCase):
    def test_feature_count_and_keys_order(self) -> None:
        self.assertGreaterEqual(len(FEATURE_NAMES), 25)
        self.assertLessEqual(len(FEATURE_NAMES), 40)
        feats = extract_features("https://www.wikipedia.org/wiki/Phishing")
        self.assertEqual(list(feats.keys()), FEATURE_NAMES)

    def test_legitimate_https_url(self) -> None:
        feats = extract_features("https://www.google.com/search?q=python")
        self.assertEqual(feats["is_https"], 1.0)
        self.assertEqual(feats["has_ip_host"], 0.0)
        self.assertEqual(feats["is_shortener"], 0.0)
        self.assertEqual(feats["subdomain_count"], 1.0)
        self.assertEqual(feats["brand_in_non_brand_url"], 0.0)
        self.assertEqual(feats["question_count"], 1.0)
        self.assertEqual(feats["equals_count"], 1.0)

    def test_suspicious_phishing_url(self) -> None:
        url = "http://paypal.com.login-verify.xyz/account/update?confirm=1&bank=2"
        feats = extract_features(url)
        self.assertEqual(feats["is_https"], 0.0)
        self.assertEqual(feats["is_abused_tld"], 1.0)
        self.assertEqual(feats["brand_in_non_brand_url"], 1.0)
        self.assertGreaterEqual(feats["suspicious_keyword_count"], 5.0)
        self.assertGreaterEqual(feats["subdomain_count"], 2.0)
        self.assertEqual(feats["ampersand_count"], 1.0)

    def test_ip_address_host(self) -> None:
        feats = extract_features("http://192.168.1.50:8080/login.php")
        self.assertEqual(feats["has_ip_host"], 1.0)
        self.assertEqual(feats["has_port"], 1.0)
        self.assertEqual(feats["subdomain_count"], 0.0)
        self.assertEqual(feats["suspicious_keyword_count"], 1.0)

    def test_url_shortener(self) -> None:
        feats = extract_features("https://bit.ly/3xYzAbC")
        self.assertEqual(feats["is_shortener"], 1.0)

    def test_missing_scheme(self) -> None:
        feats = extract_features("example.com/verify/password?a=1&b=2")
        self.assertEqual(feats["is_https"], 0.0)
        self.assertEqual(feats["hostname_length"], float(len("example.com")))
        self.assertEqual(feats["question_count"], 1.0)
        self.assertEqual(feats["ampersand_count"], 1.0)
        self.assertEqual(feats["suspicious_keyword_count"], 2.0)

    def test_malformed_and_empty_inputs_never_crash(self) -> None:
        bad_inputs = [None, "", "   ", 12345, "http://example.com:badport/test", "http://[broken-ipv6/login", "///@@@???"]
        for bad in bad_inputs:
            feats = extract_features(bad)
            self.assertEqual(list(feats.keys()), FEATURE_NAMES)
            for k, v in feats.items():
                self.assertFalse(math.isnan(v), f"NaN in {k} for input {bad!r}")
                self.assertFalse(math.isinf(v), f"Inf in {k} for input {bad!r}")

    def test_registered_domain_helper(self) -> None:
        self.assertEqual(get_registered_domain("paypal.com.evil.xyz"), "evil.xyz")
        self.assertEqual(get_registered_domain("www.bbc.co.uk"), "bbc.co.uk")
        self.assertEqual(get_registered_domain("192.168.0.1"), "")

    def test_batch_dataframe(self) -> None:
        df = extract_features_df(["https://github.com", "http://bit.ly/abc"])
        self.assertEqual(df.shape, (2, len(FEATURE_NAMES)))
        self.assertEqual(list(df.columns), FEATURE_NAMES)


if __name__ == "__main__":
    unittest.main()
