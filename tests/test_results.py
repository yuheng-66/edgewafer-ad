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

    def test_v2_3seed_and_wm811k_lot_aware(self):
        v2_path = RESULTS_PATH.parent / "v2_ablation.json"
        v2 = json.loads(v2_path.read_text(encoding="utf-8"))
        s = v2["mixedwm38_3seed"]["summary"]
        self.assertGreaterEqual(s["id_macro_f1"]["mean"], 0.97)
        self.assertLessEqual(s["id_macro_f1"]["std"], 0.01)
        self.assertGreaterEqual(s["ood_auroc"]["mean"], 0.97)

        wm = v2["wm811k_lot_aware"]
        self.assertEqual(wm["lot_aware_split_lot_overlap"], 0)
        self.assertGreater(wm["random_split_lot_overlap"], 1000)
        self.assertGreater(wm["random_split"]["macro_f1_defects8"], wm["lot_aware_split"]["macro_f1_defects8"])


if __name__ == "__main__":
    unittest.main()
