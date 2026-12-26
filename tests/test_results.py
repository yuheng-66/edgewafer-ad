import json
import unittest
from pathlib import Path

RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "results.json"


class TestEdgeWaferResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    def test_dataset_split_integrity(self):
        ds = self.data["dataset"]
        self.assertEqual(ds["total_samples"], 38015)
        self.assertEqual(
            ds["id_train"] + ds["id_val"] + ds["id_test"] + ds["ood_unseen_3_4_mix"],
            ds["total_samples"],
        )

    def test_track_a_quantization_speedup_and_fidelity(self):
        qa = self.data["track_a_quantization"]
        fp32 = qa["fp32"]
        int8 = qa["static_int8"]
        mixed = qa["mixed_precision_int8"]
        self.assertLess(int8["size_mb"], fp32["size_mb"] * 0.35)
        self.assertGreater(int8["throughput_wps"], fp32["throughput_wps"] * 2.5)
        self.assertGreaterEqual(int8["calibrated_macro_f1"], 0.95)
        self.assertGreaterEqual(mixed["calibrated_macro_f1"], 0.95)

    def test_track_b_ood_and_calibration(self):
        tb = self.data["track_b_ood"]
        self.assertLess(tb["ece_calibrated"], tb["ece_raw"])
        methods = tb["methods"]
        self.assertGreater(methods["Expected Defect Multiplicity"]["auroc"], 0.95)
        self.assertGreater(
            methods["Expected Defect Multiplicity"]["auroc"],
            methods["Naive MSP (1 - max p)"]["auroc"],
        )

    def test_gradcam_samples_valid(self):
        samples = self.data["samples"]
        self.assertGreaterEqual(len(samples), 6)
        for s in samples:
            self.assertEqual(len(s["wafer"]), 52)
            self.assertEqual(len(s["wafer"][0]), 52)
            self.assertEqual(len(s["gradcam"]), 52)
            self.assertEqual(len(s["gradcam"][0]), 52)


if __name__ == "__main__":
    unittest.main()
