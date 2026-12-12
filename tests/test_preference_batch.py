"""Offline CPU tests for response-only preference batching, scoring and selection."""

import contextlib
import csv
import hashlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from src.training import adapf_dpo_runner as dpo
from src.training import count_matched_control_runner as static
from src.training import count_only_runner as paired
from src.training import selection_rule_ablation_runner as ablation
from src.training.preference_batch import build_dpo_batch_features


VOCAB = {text: i for i, text in enumerate(
    ["<eos>", "<unk>", "<|user|>", "<|assistant|>"] + list("abcdefghijklmnop")
)}
ROWS = [
    {"prompt": p, "chosen": c, "rejected": r, "example_id": i + 100}
    for i, (p, c, r) in enumerate([
        ("a", "b c d e f", "a"),
        ("b c", "", "d e"),
        ("d e f g h i j", "a a", "b c d e f g h i j"),
        ("c", "a <eos> b", "g h"),
        ("e f", "i", "b b"),
        ("j k", "c b", "f h h"),
    ])
]
CPU = torch.device("cpu")
ATOL = 2e-6


def tokenizer():
    backend = Tokenizer(WordLevel(VOCAB, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<eos>", eos_token="<eos>", unk_token="<unk>"
    )


def model(seed, attention="sdpa", dtype=torch.float64):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        config = LlamaConfig(
            vocab_size=len(VOCAB), hidden_size=24, intermediate_size=40,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=1024, attention_dropout=0.0, use_cache=False,
            eos_token_id=0, pad_token_id=0, attn_implementation=attention,
        )
        net = LlamaForCausalLM(config).to(dtype).eval()
        with torch.no_grad():
            net.lm_head.weight.mul_(10)
        return net


def oracle_tokens(row, field, prompt_limit=5, limit=12, truncate_left=False):
    # Construct IDs directly from the fixture vocabulary, without a batch tokenizer.
    prefix = ["<|user|>", *row["prompt"].split(), "<|assistant|>"]
    n = min(prompt_limit, limit - 1)
    prefix = prefix[-n:] if truncate_left else prefix[:n]
    words = row[field].split()
    room = limit - len(prefix) - 1
    words = words[-room:] if truncate_left and room else words[:room]
    ids = [VOCAB[word] for word in prefix + words + ["<eos>"]]
    return ids, len(prefix)


def oracle_score(net, row, field):
    ids, first_target = oracle_tokens(row, field)
    scores = net(torch.tensor([ids])).logits[0]
    terms = []
    for pos in range(first_target, len(ids)):
        previous = scores[pos - 1]
        terms.append(previous[ids[pos]] - torch.logsumexp(previous, dim=-1))
    return torch.stack(terms).mean()


def kept_indices(mode, ref, margins, rule="small_margin", schedule=2):
    eligible = [i for i, gap in enumerate(ref) if gap <= (0.5 if mode == "rappo" else 0.75)]
    if mode == "vanilla":
        return list(range(len(ref)))
    if mode == "fixedq":
        pool, q = range(len(ref)), min(4, len(ref) - 1)
    elif mode == "rappo":
        pool, q, rule = eligible, min(4, max(0, len(eligible) - 1)), "dpo_loss"
    elif mode == "count_matched_static":
        pool, q = eligible, min(schedule, len(eligible))
    else:
        prevalence = 0.8 * 0.5 + 0.2 * len(eligible) / len(ref)
        pool, q = eligible, min(math.floor(0.75 * prevalence * len(ref)), len(eligible))
    if rule == "random":
        digest = hashlib.sha256(b"42|1|random|selection_rule_random").digest()
        generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "big") % (2**63 - 1))
        order = [pool[i] for i in torch.randperm(len(pool), generator=generator).tolist()]
    elif rule == "dpo_loss":
        order = sorted(pool, key=lambda i: margins[i])
    else:
        order = sorted(pool, key=lambda i: abs(margins[i]), reverse=(rule == "large_margin"))
    dropped = set(order[:q])
    return [i for i in range(len(ref)) if i not in dropped]


class ReachedLoss(Exception):
    """Stop a fixture run after checking its first retained loss."""


class PreferenceBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        cls.policy, cls.reference = model(3), model(27)
        with torch.no_grad():
            cls.oracle = {
                (net, field): torch.stack([oracle_score(net, row, field) for row in ROWS])
                for net in (cls.policy, cls.reference) for field in ("chosen", "rejected")
            }
        cls.policy_gap = cls.oracle[cls.policy, "chosen"] - cls.oracle[cls.policy, "rejected"]
        cls.ref_gap = cls.oracle[cls.reference, "chosen"] - cls.oracle[cls.reference, "rejected"]
        cls.margin = cls.policy_gap - cls.ref_gap
        cls.loss = torch.logaddexp(torch.zeros_like(cls.margin), -0.1 * cls.margin)

    def setUp(self):
        self.tok = tokenizer()

    def test_token_positions_and_truncation(self):
        cases = [(ROWS, 5, 12), (ROWS, 7, 8), (ROWS, 12, 2),
                 ([dict(ROWS[0], chosen="a " * 700, prompt="c " * 400)], 256, 512)]
        for rows, pl, ml in cases:
            for truncation in ("left", "right"):
                for side in ("left", "right"):
                    with self.subTest(prompt_limit=pl, limit=ml, truncation=truncation, padding=side):
                        self.tok.truncation_side = truncation
                        self.tok.padding_side = side
                        batch = build_dpo_batch_features(rows, self.tok, pl, ml, CPU,
                                                         include_example_ids=True)
                        expected_width = max(len(oracle_tokens(r, k, pl, ml)[0])
                                             for r in rows for k in ("chosen", "rejected"))
                        self.assertEqual(batch["example_ids"], [r["example_id"] for r in rows])
                        for field in ("chosen", "rejected"):
                            for i, row in enumerate(rows):
                                ids, start = oracle_tokens(row, field, pl, ml, truncation == "left")
                                pad = expected_width - len(ids)
                                left = pad if side == "left" else 0
                                right = pad - left
                                for key, expected in (
                                    ("input_ids", [0]*left + ids + [0]*right),
                                    ("attention_mask", [0]*left + [1]*len(ids) + [0]*right),
                                    ("labels", [-100]*(left + start) + ids[start:] + [-100]*right),
                                ):
                                    self.assertEqual(batch[field][key][i].tolist(), expected)
                                self.assertEqual(batch[field]["labels"][i, left + len(ids) - 1], 0)

    def test_distinct_pad_id_can_also_be_a_real_response_token(self):
        self.tok.pad_token = "<unk>"
        rows = [dict(ROWS[0], chosen="<unk>"), ROWS[1]]
        for side in ("left", "right"):
            features = build_dpo_batch_features(rows, self.tok, 5, 12, CPU, padding_side=side)
            f = features["chosen"]
            self.assertEqual(f["labels"][0][f["labels"][0] != -100].tolist(),
                             [VOCAB["<unk>"], VOCAB["<eos>"]])
            pads = ~f["attention_mask"].bool()
            self.assertTrue(pads.any())
            self.assertTrue((f["input_ids"][pads] == VOCAB["<unk>"]).all())
            self.assertTrue((f["labels"][pads] == -100).all())

    def test_invalid_limits_and_missing_eos(self):
        for pl, ml in [(0, 5), (3, 1)]:
            with self.assertRaises(ValueError):
                build_dpo_batch_features(ROWS, self.tok, pl, ml, CPU)
        self.tok.eos_token = None
        with self.assertRaises(ValueError):
            build_dpo_batch_features(ROWS, self.tok, 5, 12, CPU)

    def test_oracle_scores_margins_losses_and_gradients(self):
        kept = [0, 1, 3, 5]
        expected_grad = torch.autograd.grad(
            torch.stack([
                torch.logaddexp(torch.tensor(0.0), -0.1 * (
                    oracle_score(self.policy, ROWS[i], "chosen")
                    - oracle_score(self.policy, ROWS[i], "rejected") - self.ref_gap[i]
                )) for i in kept
            ]).mean(), self.policy.lm_head.weight,
        )[0]
        for side in ("left", "right"):
            batch = build_dpo_batch_features(ROWS, self.tok, 5, 12, CPU, padding_side=side)
            with torch.no_grad():
                for field in ("chosen", "rejected"):
                    features = batch[field]
                    for net in (self.policy, self.reference):
                        logits = net(input_ids=features["input_ids"],
                                     attention_mask=features["attention_mask"]).logits
                        actual = dpo.token_logps_from_logits(logits, features["labels"])
                        torch.testing.assert_close(actual, self.oracle[net, field], atol=ATOL, rtol=0)
            for runner in (dpo, static, ablation):
                with self.subTest(side=side, runner=runner.__name__):
                    stats = runner.compute_reference_and_policy_margins(self.policy, self.reference, batch)
                    for key, expected in (("delta_ref", self.ref_gap), ("delta_policy", self.policy_gap),
                                          ("margin_theta", self.margin)):
                        torch.testing.assert_close(stats[key], expected, atol=ATOL, rtol=0)
                    out = runner.compute_dpo_loss_from_batch(
                        self.policy, self.reference, batch, torch.tensor(kept), 0.1,
                    )
                    torch.testing.assert_close(out["losses"], self.loss[kept], atol=ATOL, rtol=0)
                    torch.testing.assert_close(out["loss"], self.loss[kept].mean(), atol=ATOL, rtol=0)
                    grad = torch.autograd.grad(out["loss"], self.policy.lm_head.weight)[0]
                    torch.testing.assert_close(grad, expected_grad, atol=ATOL, rtol=0)

    def test_training_dispatch_and_selected_ids(self):
        modes = [(dpo, mode, "small_margin") for mode in ("vanilla", "adapt", "fixedq", "rappo")]
        modes += [(static, "count_matched_static", "small_margin")]
        modes += [(ablation, "adapt", rule) for rule in ("small_margin", "large_margin", "dpo_loss", "random")]
        for runner, mode, rule in modes:
            for side in ("left", "right"):
                with self.subTest(runner=runner.__name__, mode=mode, rule=rule, side=side):
                    expected = kept_indices(mode, self.ref_gap.tolist(), self.margin.tolist(), rule)
                    collate = runner.build_dpo_batch_features
                    self.assertIs(collate.func if runner is ablation else collate, build_dpo_batch_features)
                    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
                        cfg = runner.RunConfig(dataset_name="helpsteer2", output_dir=tmp, seed=42,
                                               max_length=12, max_prompt_length=5, dpo_batch_size=6,
                                               dpo_grad_accum=1, dpo_beta=0.1, dpo_epochs=1,
                                               adapt_tau=0.5 if mode == "rappo" else 0.75,
                                               adapt_ema_beta=0.8, adapt_alpha=0.75, fixed_q=4,
                                               preference_padding_side=side)
                        if runner is ablation:
                            cfg.selection_rule = rule
                        if runner is static:
                            path = Path(tmp)/"schedule.json"
                            path.write_text(json.dumps([{"step": 1, "scheduled_q": 2}]))
                            cfg.count_match_schedule_path = str(path)

                        production_loss = runner.compute_dpo_loss_from_batch
                        def inspect_loss(**kwargs):
                            features = kwargs["batch_features"]
                            prompts = [f"<|user|>\n{ROWS[i]['prompt']}\n<|assistant|>\n" for i in expected]
                            self.assertEqual(features["prompts"], prompts)
                            if runner is ablation:
                                self.assertEqual(features["example_ids"], [ROWS[i]["example_id"] for i in expected])
                            actual = production_loss(**kwargs)["loss"]
                            torch.testing.assert_close(actual, self.loss[expected].mean(), atol=ATOL, rtol=0)
                            raise ReachedLoss

                        stack.enter_context(mock.patch.object(runner, "load_policy_and_reference_models",
                                                             return_value=(self.policy, self.reference)))
                        stack.enter_context(mock.patch.object(runner, "make_preference_dataloader",
                                                             return_value=[ROWS]))
                        stack.enter_context(mock.patch.object(runner, "compute_dpo_loss_from_batch",
                                                             side_effect=inspect_loss))
                        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                        with self.assertRaises(ReachedLoss):
                            runner.run_preference_training(cfg, self.tok, ROWS, "", tmp, mode=mode)
                        if runner is ablation:
                            with (Path(tmp)/"selection_rule_step_log.csv").open() as f:
                                entry = next(csv.DictReader(f))
                            self.assertEqual(int(entry["q_t"]), len(ROWS) - len(expected))
                            self.assertEqual(set(json.loads(entry["excluded_ids"])),
                                             {r["example_id"] for i,r in enumerate(ROWS) if i not in expected})

    def test_count_only_quota_and_retained_loss(self):
        for side in ("left", "right"):
            self.assertIs(paired.build_dpo_batch_features, build_dpo_batch_features)
            batch = paired.build_dpo_batch_features(ROWS, self.tok, 5, 12, CPU, padding_side=side)
            stats = dpo.compute_reference_and_policy_margins(self.policy, self.reference, batch)
            eligible = [i for i, v in enumerate(self.ref_gap.tolist()) if v <= 0.75]
            cap = min(len(eligible), len(ROWS)-1)
            adaptive_kept = kept_indices("adapt", self.ref_gap.tolist(), self.margin.tolist())
            count = min(len(ROWS) - len(adaptive_kept), cap)
            for arm, quota in (("adaptive", count), ("flat", min(1, cap))):
                schedule = {"capacity": cap, "ada_count": count, "flat_count": min(1, cap)}
                mask, candidates, dropped, _ = paired.select(
                    arm, stats["delta_ref"], stats["delta_policy"], 0.5, schedule,
                )
                expected_drop = sorted(eligible, key=lambda i: abs(self.margin[i]))[:quota]
                self.assertEqual(candidates.tolist(), eligible)
                self.assertEqual(dropped.tolist(), expected_drop)
                kept = [i for i in range(len(ROWS)) if i not in expected_drop]
                self.assertEqual(mask.nonzero().flatten().tolist(), kept)
                actual = paired.retained_loss(stats["margin_theta"], mask, len(kept), 0.1)
                torch.testing.assert_close(actual, self.loss[kept].mean(), atol=ATOL, rtol=0)

    def test_threshold_and_capacity_boundaries(self):
        cfg = dpo.RunConfig(dataset_name="helpsteer2", output_dir=".", adapt_tau=0.75,
                            adapt_alpha=0.75, adapt_ema_beta=0.8)
        for gaps, expected_q in [([1.0], 0), ([0.75], 1), ([0.75, 2.0, -1, 1], 2)]:
            chunk = {"delta_ref":torch.tensor(gaps), "margin_theta":torch.arange(len(gaps)).double()}
            selected = static.select_count_matched_static_full_batch_masks(cfg, [chunk], 4, CPU)
            self.assertEqual(selected["q_t"], expected_q)
            self.assertEqual((~selected["masks"][0]).nonzero().flatten().tolist(),
                             [i for i,v in enumerate(gaps) if v <= 0.75])
        ref = torch.tensor([0.75])
        mask, eligible, dropped, _ = paired.select("flat", ref, ref, 0.5,
                                                  {"capacity": 0, "flat_count": 0})
        self.assertEqual((mask.tolist(), eligible.tolist(), dropped.tolist()), ([True],[0],[]))

    def test_eager_float32_oracle(self):
        net = model(3, attention="eager", dtype=torch.float32)
        with torch.no_grad():
            for side in ("left", "right"):
                batch = build_dpo_batch_features(ROWS, self.tok, 5, 12, CPU, padding_side=side)
                for field in ("chosen", "rejected"):
                    f = batch[field]
                    logits = net(input_ids=f["input_ids"], attention_mask=f["attention_mask"]).logits
                    self.assertTrue(torch.isfinite(logits).all())
                    expected = torch.stack([oracle_score(net, row, field) for row in ROWS])
                    scores = dpo.token_logps_from_logits(logits, f["labels"])
                    torch.testing.assert_close(scores, expected, atol=ATOL, rtol=0)

    def test_bfloat16_scores_at_reference_replay_tolerance(self):
        nets = [model(seed, dtype=torch.bfloat16) for seed in (3, 27)]
        with torch.no_grad():
            for net in nets:
                for field in ("chosen", "rejected"):
                    expected = []
                    for row in ROWS:
                        ids, start = oracle_tokens(row, field)
                        logits = net(torch.tensor([ids])).logits[0, start-1:-1].double()
                        expected.append(-torch.nn.functional.cross_entropy(logits, torch.tensor(ids[start:])))
                    for side in ("left", "right"):
                        f = build_dpo_batch_features(ROWS, self.tok, 5, 12, CPU, padding_side=side)[field]
                        logits = net(input_ids=f["input_ids"], attention_mask=f["attention_mask"]).logits
                        actual = dpo.token_logps_from_logits(logits, f["labels"])
                        torch.testing.assert_close(actual.double(), torch.stack(expected), atol=0.05, rtol=0)

    def test_two_microbatches_and_ema_carry(self):
        cfg = dpo.RunConfig(dataset_name="helpsteer2", output_dir=".", adapt_tau=0.75,
                            adapt_alpha=0.75, adapt_ema_beta=0.8)
        # The third pair lies exactly on the gate. The fifth is the globally
        # smallest margin and is ineligible under the gated count rule.
        ref = torch.tensor([0.4, 1.5, 0.75, -0.5, 1.2, 0.0, 0.25, 0.99])
        margins = torch.tensor([0.6, 0.9, -0.5, 0.1, 0.01, -0.3, 0.2, 0.7])
        chunks = [{"delta_ref": x, "margin_theta": m}
                  for x,m in zip(ref.split([3, 5]), margins.split([3, 5]))]
        first = dpo.select_adapt_full_batch_masks(cfg, chunks, 0.5, CPU)
        self.assertEqual(first["global_candidate_count"], 5)
        self.assertAlmostEqual(first["eps_hat"], 0.525)
        self.assertEqual(first["q_t"], 3)
        self.assertEqual((~torch.cat(first["masks"])).nonzero().flatten().tolist(), [3, 5, 6])
        second = dpo.select_adapt_full_batch_masks(
            cfg, [{"delta_ref": torch.ones(4), "margin_theta": margins[:4]}], first["eps_hat"], CPU,
        )
        self.assertAlmostEqual(second["eps_hat"], 0.42)
        self.assertEqual((second["q_t"], second["global_kept"]), (0, 4))


if __name__ == "__main__":
    unittest.main()
