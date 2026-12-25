"""Protocol checks; fixture tensors are not experiment results."""
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from run import ROOT, read, write
from src.retrieval.tiger.sid.rqvae import ResidualQuantizer
from src.retrieval.tiger.generation.build_generation_data import build_samples
from src.retrieval.tiger.generation.build_sid_sequences import convert_sequences
from src.retrieval.tiger.generation.model import SIDTokenizer
from src.retrieval.tiger.generation.retrieve import build_sid_index, rank_items
from src.evaluation.evaluate import evaluate
from analyze import analyze, correlation


class ProtocolTests(unittest.TestCase):
    def test_report_before_selection_exists(self):
        source = Path(__file__).with_name("results_gpu")
        if len(list(source.glob("beta_*/validation.done.json"))) != 5: self.skipTest("Requires all five real validation results")
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary)
            shutil.copyfile(source / "manifest.json", target / "manifest.json")
            for group in source.glob("beta_*/"):
                (target / group.name).mkdir()
                for name in ("rqvae.done.json", "rqvae_metrics.json", "tiger.done.json", "validation.done.json", "val_metrics.json"):
                    shutil.copyfile(group / name, target / group.name / name)
            self.assertFalse((target / "selection.json").exists())
            analyze(target)
            self.assertTrue((target / "beta_analysis.md").exists())
            self.assertTrue((target / "beta_comparison.csv").exists())
            manifest = read(target / "manifest.json")
            manifest["config"]["betas"] += [4, 6, 8, 10, 20]
            manifest["test_policy"] = "validation_only"
            write(target / "manifest.json", manifest)
            analyze(target)
            report = (target / "beta_analysis.md").read_text()
            self.assertIn("验证召回完成 5/10", report)
            self.assertIn("各组结果未齐", report)
            self.assertEqual(len((target / "beta_comparison.csv").read_text().splitlines()), 11)

    def test_beta_changes_encoder_gradient_only(self):
        torch.manual_seed(42)
        low = ResidualQuantizer(latent_dim=2, num_codebooks=1, codebook_size=3, commitment_weight=0.1)
        high = ResidualQuantizer(latent_dim=2, num_codebooks=1, codebook_size=3, commitment_weight=2.0)
        high.load_state_dict(low.state_dict())
        x = torch.tensor([[0.8, -0.7], [0.2, 0.6]], requires_grad=True)
        y = x.detach().clone().requires_grad_(True)
        low(x)[2].backward()
        high(y)[2].backward()
        torch.testing.assert_close(y.grad, 20 * x.grad)
        torch.testing.assert_close(low.codebooks.grad, high.codebooks.grad)

    def test_split_history_and_sid_collision_mapping(self):
        item_sids = {"0": [0, 0], "1": [0, 0], "2": [1, 1], "3": [1, 0]}
        train = {"u": [0, 2]}
        val, test = {"u": [1]}, {"u": [3]}
        converted = [convert_sequences(split, item_sids, "fixture", 2)[0] for split in (train, val, test)]
        samples = build_samples(*converted)
        self.assertEqual(samples["train"], [{"user_id": "u", "history_sids": [[0, 0]], "target_sid": [1, 1]}])
        self.assertEqual(samples["val"][0]["history_sids"], [[0, 0], [1, 1]])
        self.assertEqual(samples["test"][0]["history_sids"], [[0, 0], [1, 1], [0, 0]])
        index = build_sid_index(item_sids, SIDTokenizer([2, 2]))
        ranked, _ = rank_items([[0, 0], [1, 1]], [0.0, -1.0], index, {0}, 50)
        self.assertEqual(ranked, [1, 2])
        with self.assertRaises(KeyError): convert_sequences({"u": [99]}, item_sids, "fixture", 2)

    def test_single_target_metric_denominator(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write(directory / "predictions.json", {"a": [7, 8], "b": []})
            write(directory / "truth.json", {"a": [8], "b": [9]})
            result = evaluate(directory / "predictions.json", directory / "truth.json", directory / "metrics.json", [10, 20, 50])
            self.assertEqual(result["num_users"], 2)
            self.assertEqual(result["Recall@50"], 0.5)
            self.assertAlmostEqual(result["NDCG@50"], 0.5 / math.log2(3))

    def test_config_and_correlations(self):
        config = read(Path(__file__).with_name("config.json"))
        self.assertEqual(config["betas"], [0.1, 0.25, 0.5, 1.0, 2.0])
        self.assertAlmostEqual(correlation([1, 1, 3, 4], [4, 4, 2, 1], True), -1)
        self.assertIsNone(correlation([1, 1, 1], [2, 3, 4]))
        data = ROOT / "data/processed"
        train, val, test = [read(data / f"{split}.json") for split in ("train", "val", "test")]
        sequences = read(data / "user_sequences.json")
        self.assertEqual(set(train), set(val))
        self.assertEqual(set(train), set(test))
        for user, sequence in sequences.items(): self.assertEqual(train[user] + val[user] + test[user], sequence)
        item_ids = read(data / "tiger/item_ids.json")
        embedding = np.load(data / "tiger/item_semantic_embeddings.npy")
        self.assertEqual(embedding.shape, (len(item_ids), 384))
        self.assertEqual(len(set(item_ids)), len(item_ids))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
