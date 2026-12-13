"""
Stage 5 verification & unit tests for the 3-layer reliability pipeline (layers.py).

Run with:
    python stage5_test_layers.py
"""

from __future__ import annotations

import unittest

from layers import PhishingDetectorPipeline
from stage4_honest_test import HAND_PICKED_URLS


class TestReliabilityLayers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = PhishingDetectorPipeline()

    def test_allowlist_never_uses_substring_matching(self) -> None:
        spoofed = [
            "http://paypal.com.evil.xyz/login",
            "https://accounts.google.com@evil-login-portal.xyz/signin",
            "http://microsoft.com.account-check.top/verify",
        ]
        for url in spoofed:
            res = self.pipeline.predict_url(url)
            self.assertNotEqual(res.deciding_layer, "Layer 1: Trusted Domain Allowlist")
            self.assertEqual(res.verdict, "Phishing", f"Expected Phishing for {url}")

    def test_allowlist_matches_registered_domain_and_subdomains(self) -> None:
        for url in [
            "https://www.paypal.com/us/home",
            "https://scholar.google.com/scholar?q=phishing",
            "https://www.bbc.co.uk/news/technology",
        ]:
            res = self.pipeline.predict_url(url)
            self.assertEqual(res.deciding_layer, "Layer 1: Trusted Domain Allowlist")
            self.assertEqual(res.verdict, "Legitimate")

    def test_uncertain_band_configuration(self) -> None:
        # Force an Uncertain outcome if we set a wide threshold band (0.0 to 1.0)
        res = self.pipeline.predict_url("https://some-unknown-site-12345.org/about", low_threshold=0.0, high_threshold=1.0)
        self.assertEqual(res.verdict, "Uncertain")

    def test_layer2_disabled_gracefully_when_unconfigured(self) -> None:
        p = PhishingDetectorPipeline(gsb_api_key="")
        if not p.openphish_urls:
            enabled, msg = p.layer2_is_configured()
            self.assertFalse(enabled)
            self.assertIn("Disabled", msg)


def run_layered_benchmark() -> None:
    pipeline = PhishingDetectorPipeline()
    l2_enabled, l2_msg = pipeline.layer2_is_configured()

    print("=" * 84)
    print("STAGE 5: 3-LAYER PIPELINE TEST ON THE 24 HAND-PICKED URLs")
    print("=" * 84)
    print(f"Layer 1 Allowlist domains : {len(pipeline.allowlist)}")
    print(f"Layer 2 Threat Feed       : {l2_msg} (enabled={l2_enabled})")
    print(f"Layer 3 ML Model          : {pipeline.model_name} (Uncertain band: 0.35 - 0.65)")
    print("-" * 84)

    correct = 0
    for idx, (url, true_lbl) in enumerate(HAND_PICKED_URLS, start=1):
        res = pipeline.predict_url(url)
        true_str = "Phishing" if true_lbl == 1 else "Legitimate"
        is_ok = res.verdict == true_str
        if is_ok:
            correct += 1
        layer_short = res.deciding_layer.split(":")[0]
        print(f"{idx:>2} True={true_str:<10} Pred={res.verdict:<10} [{layer_short}] {url}")

    print("-" * 84)
    print(f"Layered Pipeline Accuracy on these 24 URLs: {correct}/{len(HAND_PICKED_URLS)} ({100*correct/len(HAND_PICKED_URLS):.1f}%)")
    print("NOTE: Popular domains were rescued by Layer 1; unknown legitimate domains NOT in")
    print("      data/allowlist.txt may still trigger false positives due to PhiUSIIL bias.")
    print("=" * 84)


if __name__ == "__main__":
    run_layered_benchmark()
    print("\nRunning Stage 5 unit tests...")
    unittest.main(argv=["stage5_test_layers.py", "-v"])
