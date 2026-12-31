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

    def test_v3_paper_ablation(self):
        v3_path = RESULTS_PATH.parent / "v3_paper_ablation.json"
        v3 = json.loads(v3_path.read_text(encoding="utf-8"))

        # Stage 1: Progressive ablation & bootstrap significance
        s1 = v3["stage1_mixedwm38_ablation"]
        self.assertEqual([x["id"] for x in s1["ablation"]], ["M0", "M1", "M2", "M3", "M4"])
        self.assertGreater(s1["bootstrap_m4_vs_m0"]["ci95_low"], 0.0)
        self.assertEqual(s1["bootstrap_m4_vs_m0"]["B"], 1000)

        # Stage 2: 4-backbone Pareto & INT8 compression ratio
        s2 = v3["stage2_backbone_pareto"]
        self.assertEqual(len(s2["pareto"]), 4)
        for item in s2["pareto"]:
            self.assertGreaterEqual(item["onnx"]["size_reduction_pct"], 70.0)

        # Stage 3: 3-seed MixedWM38 paper-grade verification
        s3 = v3["stage3_mixedwm38_3seed"]["summary"]
        self.assertGreaterEqual(s3["d4_tta_macro_f1"]["mean"], 0.985)
        self.assertGreaterEqual(s3["ood_auroc"]["mean"], 0.99)
        self.assertLessEqual(s3["ood_fpr95"]["mean"], 0.01)

        # Stage 4: WM-811K 3-way zero-leakage & bootstrap CI
        s4 = v3["stage4_wm811k_lot_aware"]
        self.assertEqual(s4["lot_overlap_train_val"], 0)
        self.assertEqual(s4["lot_overlap_train_test"], 0)
        self.assertEqual(s4["lot_overlap_val_test"], 0)
        self.assertGreater(s4["w3_3seed"]["bootstrap_w3_vs_w0_seed42"]["ci95_low"], 0.0)
        self.assertGreaterEqual(s4["w3_3seed"]["summary"]["macro_f1_defects8"]["mean"], 0.90)
        self.assertGreaterEqual(s4["w3_3seed"]["onnx_benchmark_seed42"]["size_reduction_pct"], 70.0)

    def test_v3_ood_baselines(self):
        ood_path = RESULTS_PATH.parent / "v3_ood_baselines.json"
        ood = json.loads(ood_path.read_text(encoding="utf-8"))

        ds = ood["dataset"]
        self.assertEqual(ds["total_samples"], 38015)
        self.assertEqual(ds["id_train"], 15761)
        self.assertEqual(ds["id_val"], 2101)
        self.assertEqual(ds["id_test"], 3153)
        self.assertEqual(ds["ood_unseen_3_4_mix"], 17000)
        self.assertTrue(ds["zero_leakage_asserted"])
        self.assertAlmostEqual(ds["ood_prevalence"], 17000 / 20153, places=3)

        proto = ood["protocol"]
        self.assertEqual(proto["arch"], "resnet18_wafer")
        self.assertEqual(proto["seeds"], [42, 123, 2026])
        self.assertEqual(proto["mahalanobis_params"]["fit_split"], "id_train_only")
        self.assertEqual(proto["edm_params"]["temperature_fit_split"], "id_val_only")

        expected_methods = {
            "msp_std", "msp_pos",
            "maxlogit_std", "maxlogit_pos",
            "joint_energy_std", "joint_energy_pos",
            "lse_energy_std", "lse_energy_pos",
            "odin_std", "odin_pos",
            "mahalanobis", "edm",
        }
        for mode in ["d4_tta", "single_pass"]:
            self.assertEqual(len(ood[mode]["per_seed"]), 3)
            self.assertTrue(expected_methods.issubset(set(ood[mode]["summary"].keys())))
            for m in expected_methods:
                for metric in ["auroc", "aupr", "fpr95"]:
                    self.assertIn("mean", ood[mode]["summary"][m][metric])
                    self.assertIn("std", ood[mode]["summary"][m][metric])
            self.assertGreaterEqual(ood[mode]["summary"]["edm"]["auroc"]["mean"], 0.985)
            self.assertIn("joint_energy_pos", ood[mode]["bootstrap_seed42_vs_edm"])
            self.assertIn("mahalanobis", ood[mode]["bootstrap_seed42_vs_edm"])
            self.assertEqual(ood[mode]["bootstrap_seed42_vs_edm"]["joint_energy_pos"]["B"], 1000)

        curves = ood["d4_tta"]["seed42_curves"]
        self.assertTrue(expected_methods.issubset(set(curves.keys())))
        self.assertGreaterEqual(len(curves["edm"]["roc"]["fpr"]), 20)
        self.assertEqual(len(curves["edm"]["hist"]["id_density"]), 60)


if __name__ == "__main__":
    unittest.main()
