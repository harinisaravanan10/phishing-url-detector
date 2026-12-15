import math
import time
import unittest

import pandas as pd

from features_v2 import (
    FEATURE_NAMES,
    ABLATION_FEATURE_NAMES,
    extract_features,
    extract_features_df,
    get_domain_parts
)


class TestFeaturesV2(unittest.TestCase):

    def test_feature_count(self):

        features = extract_features(
            "https://www.google.com"
        )

        self.assertEqual(len(features), 53)
        self.assertEqual(
            len(set(FEATURE_NAMES)), 53
        )

    def test_feature_order(self):

        features = extract_features(
            "https://example.com"
        )

        self.assertEqual(
            list(features.keys()),
            FEATURE_NAMES
        )

    def test_numeric_features(self):

        features = extract_features(
            "https://example.com/login?id=123"
        )

        for name, value in features.items():

            self.assertIsInstance(
                value, (int, float), name
            )

            self.assertTrue(
                math.isfinite(value), name
            )

    def test_legitimate_brand(self):

        features = extract_features(
            "https://www.paypal.com/signin"
        )

        self.assertEqual(
            features["has_brand_lookalike"], 0
        )

        self.assertEqual(
            features["brand_in_subdomain"], 0
        )

    def test_brand_lookalike(self):
    
            features = extract_features(
                "https://paypa1.com/login"
            )
    
            self.assertEqual(
                features["has_brand_lookalike"], 1.0
            )
    
            self.assertGreaterEqual(
                features["brand_similarity_score"], 0.85
            )

            

    def test_brand_in_subdomain(self):
    
            features = extract_features(
                "https://paypal.example.com/login"
            )
    
            self.assertEqual(
                features["brand_in_subdomain"], 1.0
            )

    def test_public_suffix(self):

        domain, label, subdomain, suffix = (
            get_domain_parts("news.bbc.co.uk")
        )

        self.assertEqual(domain, "bbc.co.uk")
        self.assertEqual(label, "bbc")
        self.assertEqual(subdomain, "news")
        self.assertEqual(suffix, "co.uk")

    def test_private_suffix(self):

        domain, label, subdomain, suffix = (
            get_domain_parts("student.github.io")
        )

        self.assertEqual(
            domain, "student.github.io"
        )

        self.assertEqual(label, "student")
        self.assertEqual(suffix, "github.io")

    def test_subdomain_count(self):

        features = extract_features(
            "https://a.b.example.co.in"
        )

        self.assertEqual(
            features["subdomain_count"], 2
        )

    def test_ipv4(self):

        features = extract_features(
            "http://192.0.2.10/login"
        )

        self.assertEqual(
            features["has_ip_host"], 1
        )

    def test_ipv6(self):

        features = extract_features(
            "http://[2001:db8::1]/login"
        )

        self.assertEqual(
            features["has_ip_host"], 1
        )

    def test_userinfo(self):

        features = extract_features(
            "https://user@example.com"
        )

        self.assertEqual(
            features["has_userinfo"], 1
        )

    def test_path_depth(self):

        features = extract_features(
            "https://example.com/a/b/c"
        )

        self.assertEqual(
            features["path_depth"], 3
        )

    def test_query_parameters(self):

        features = extract_features(
            "https://example.com/search?q=java&page=2"
        )

        self.assertEqual(
            features["query_parameter_count"], 2
        )

    def test_encoded_characters(self):

        features = extract_features(
            "https://example.com/%61%62%63"
        )

        self.assertEqual(
            features["encoded_character_count"], 3
        )

    def test_decoded_keywords(self):

        features = extract_features(
            "https://example.com/%6Cogin"
        )

        self.assertGreaterEqual(
            features["path_keyword_count"], 1
        )

    def test_https(self):

        secure = extract_features(
            "https://example.com"
        )

        insecure = extract_features(
            "http://example.com"
        )

        self.assertEqual(
            secure["is_https"], 1
        )

        self.assertEqual(
            insecure["is_https"], 0
        )

    def test_missing_scheme(self):

        features = extract_features(
            "example.com/login"
        )

        self.assertEqual(
            features["registered_label_length"], 7
        )

    def test_punycode(self):

        features = extract_features(
            "https://xn--bcher-kva.example"
        )

        self.assertEqual(
            features["has_punycode"], 1
        )

    def test_unicode_hostname(self):

        features = extract_features(
            "https://bücher.example"
        )

        self.assertEqual(
            features["has_non_ascii_host"], 1
        )

    def test_empty_inputs(self):

        for url in ["", " ", None, 123]:

            features = extract_features(url)

            self.assertEqual(len(features), 53)

            self.assertTrue(
                all(v == 0 for v in features.values())
            )

    def test_malformed_inputs(self):

        urls = [
            "https://",
            "http://[invalid",
            "https://example.com:abc",
            "not a valid url",
            "https://example.com:99999"
        ]

        for url in urls:

            features = extract_features(url)

            self.assertEqual(len(features), 53)

            self.assertTrue(
                all(
                    math.isfinite(v)
                    for v in features.values()
                )
            )

    def test_batch_extraction(self):

        urls = [
            "https://google.com",
            "https://github.com/login",
            "https://example.com/search?q=java"
        ]

        df = extract_features_df(urls)

        self.assertEqual(df.shape, (3, 53))

        self.assertEqual(
            list(df.columns),
            FEATURE_NAMES
        )

        self.assertFalse(
            df.isna().any().any()
        )

    def test_ablation_features(self):

        self.assertEqual(
            len(ABLATION_FEATURE_NAMES), 50
        )

        for feature in [
            "is_https",
            "slash_count",
            "path_length"
        ]:

            self.assertNotIn(
                feature,
                ABLATION_FEATURE_NAMES
            )


def benchmark():

    print("\n" + "=" * 60)
    print("FEATURE EXTRACTION BENCHMARK")
    print("=" * 60)

    df = pd.read_csv(
        "data/train_dataset.csv",
        usecols=["url"]
    )

    sample = df.sample(
        n=min(1000, len(df)),
        random_state=42
    )

    start = time.perf_counter()

    features = extract_features_df(
        sample["url"]
    )

    elapsed = time.perf_counter() - start

    speed = len(sample) / elapsed

    print(f"URLs processed: {len(sample):,}")
    print(f"Feature matrix shape: {features.shape}")
    print(f"Missing values: {features.isna().sum().sum()}")
    print(f"Execution time: {elapsed:.2f} seconds")
    print(f"Processing speed: {speed:.2f} URLs/second")

    estimated = 251097 / speed

    print(
        f"Estimated full dataset extraction time: "
        f"{estimated / 60:.2f} minutes"
    )


if __name__ == "__main__":

    print("=" * 60)
    print("FEATURE EXTRACTOR V2 UNIT TESTING")
    print("=" * 60)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestFeaturesV2
    )

    result = unittest.TextTestRunner(
        verbosity=2
    ).run(suite)

    if result.wasSuccessful():

        print("\nALL FEATURE TESTS PASSED")

        benchmark()

    else:

        print("\nFEATURE TESTING FAILED")
        print("Resolve the failures before retraining.")

        raise SystemExit(1)