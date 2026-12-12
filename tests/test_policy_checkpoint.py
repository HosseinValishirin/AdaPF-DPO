"""Offline composition, identity and generation regression tests for preference policies."""

import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import torch
from peft import AutoPeftModelForCausalLM, LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from src.training import adapf_dpo_runner as dpo
from src.training import count_matched_control_runner as static
from src.training import selection_rule_ablation_runner as ablation
from src.training import count_only_runner as paired
from src.training import policy_checkpoint as ck
from src.training.policy_generation import write_responses
from test_preference_batch import CPU, ROWS, model, tokenizer


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base, self.sft = self.root / "tiny-llama", self.root / "sft"
        self.output = self.root / "output"
        self.tok = tokenizer()
        self.tok.padding_side = "left"
        self.tok.truncation_side = "left"
        model(3, dtype=torch.float32).save_pretrained(self.base, max_shard_size="20KB")
        self.tok.save_pretrained(self.base)
        self.cfg = dpo.RunConfig(dataset_name="helpsteer2", output_dir=str(self.root),
                                 base_model=str(self.base), pretrained_sft_dir=str(self.sft),
                                 dpo_lora_rank=2, lora_alpha=4, lora_dropout=0.05,
                                 max_length=16, max_prompt_length=7, max_new_tokens=8,
                                 top_k=6, seed=43, dpo_batch_size=6, dpo_grad_accum=1)

    def make_sft(self, as_adapter):
        base = AutoModelForCausalLM.from_pretrained(str(self.base))
        config = LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"],
                            task_type="CAUSAL_LM")
        policy = get_peft_model(base, config)
        self.set_delta(policy, 131)
        trained = policy if as_adapter else policy.merge_and_unload()
        trained.save_pretrained(self.sft, safe_serialization=True)

    @staticmethod
    def set_delta(policy, seed):
        rng = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, p in policy.named_parameters():
                if "lora_" in name:
                    p.copy_(0.2 * torch.randn(p.shape, generator=rng))

    def save(self):
        live, _ = dpo.load_policy_and_reference_models(self.cfg, str(self.sft), CPU)
        self.set_delta(live, 153)
        live.eval()
        ck.save_policy(live, self.tok, self.output, self.cfg)
        return live

    def restore(self, tok=None):
        return ck.load_policy(self.output, self.cfg, self.cfg.pretrained_sft_dir,
                              torch.float32, CPU, tokenizer=tok)

    @torch.no_grad()
    def scores(self, policy):
        batch = dpo.build_dpo_batch_features(ROWS, self.tok, 7, 16, CPU)
        return torch.cat([dpo.token_logps_from_logits(
            policy(input_ids=branch["input_ids"], attention_mask=branch["attention_mask"]).logits,
            branch["labels"]) for branch in (batch["chosen"], batch["rejected"])])

    def check_round_trip(self, as_adapter):
        self.make_sft(as_adapter)
        live = self.save()
        adapter = self.output / ck.BUNDLE / "adapter"
        self.assertIsNone(json.loads((adapter / "adapter_config.json").read_text())["base_model_name_or_path"])
        loaded, tok = self.restore(self.tok)
        self.assertEqual(ck.tokenizer_identity(tok), ck.tokenizer_identity(self.tok))
        self.assertIsInstance(loaded, PeftModel)
        self.assertEqual(loaded.active_adapters, ["default"])
        self.assertFalse(any(getattr(m, "merged", False) for m in loaded.modules()))
        self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
        before = self.scores(live)
        torch.testing.assert_close(before, self.scores(loaded), rtol=0, atol=0)
        # The saved adapter names no base, so a generic auto-loader cannot compose it.
        with self.assertRaises((OSError, ValueError, TypeError)):
            AutoPeftModelForCausalLM.from_pretrained(str(adapter))
        raw = AutoModelForCausalLM.from_pretrained(self.base)
        # Deliberately construct the erroneous composition independently of the public loader.
        wrong = PeftModel.from_pretrained(raw, adapter).eval()
        error = (before - self.scores(wrong)).abs().max().item()
        self.assertGreater(error, 1e-3)
        print(f"SFT form={'LoRA' if as_adapter else 'full'}, 12 scores: reload=0, raw-base max={error:.8f}")
        old = self.sft
        self.sft = self.root / "moved-sft"
        old.rename(self.sft)
        self.cfg.pretrained_sft_dir = str(self.sft)
        shutil.move(self.base, self.root / "relocated-base")
        self.cfg.base_model = str(self.root / "relocated-base")
        torch.testing.assert_close(before, self.scores(self.restore()[0]), rtol=0, atol=0)
        with self.assertRaises(FileExistsError):
            ck.save_policy(live, self.tok, self.output, self.cfg)

    def test_lora_sft_round_trip(self):
        self.check_round_trip(True)

    def test_full_sft_round_trip(self):
        self.check_round_trip(False)

    def test_generation_round_trip(self):
        self.make_sft(True)
        live = self.save()
        expected, actual = self.root / "live.jsonl", self.root / "reloaded.jsonl"
        with contextlib.redirect_stdout(io.StringIO()):
            write_responses(dpo, live, self.cfg, self.tok, ROWS, expected)
            torch.rand(53)
            dpo.generate_outputs(self.cfg, None, self.output, ROWS, actual)
        self.assertEqual(expected.read_bytes(), actual.read_bytes())
        self.assertEqual((self.root/"live_artifact_stats.json").read_bytes(),
                         (self.root/"reloaded_artifact_stats.json").read_bytes())
        self.assertTrue(any(json.loads(r)["generated_new_tokens"] for r in actual.read_text().splitlines()))
        # Sampling is active: another seed changes the output.
        other = self.root / "other-seed.jsonl"
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(self.cfg, "seed", 44):
            write_responses(dpo, live, self.cfg, self.tok, ROWS, other)
        self.assertNotEqual(expected.read_bytes(), other.read_bytes())

    def test_wrong_sources_and_incomplete_shard(self):
        self.make_sft(True)
        self.save()
        with self.assertRaisesRegex(ValueError, "base identity"):
            bad_base = self.root / "other-llama"
            model(8, dtype=torch.float32).save_pretrained(bad_base)
            with mock.patch.object(self.cfg, "base_model", str(bad_base)):
                self.restore()
        weight = self.sft / "adapter_model.safetensors"
        values = load_file(weight)
        for v in values.values():
            v.add_(0.1)
        save_file(values, weight)
        with self.assertRaisesRegex(ValueError, "sft identity"):
            self.restore()
        (next(self.base.glob("model-*.safetensors"))).unlink()
        with self.assertRaisesRegex(ValueError, "shard"):
            self.restore()

    def test_wrong_tokenizer_adapter_and_run(self):
        self.make_sft(False)
        self.save()
        with mock.patch.object(self.cfg, "seed", 999), self.assertRaisesRegex(ValueError, "training identity"):
            self.restore()
        other = tokenizer()
        other.add_tokens(["newword"])
        with self.assertRaisesRegex(ValueError, "tokenizer identity"):
            self.restore(other)
        token_cfg = self.output/ck.BUNDLE/"tokenizer/tokenizer_config.json"
        original = token_cfg.read_bytes()
        token_cfg.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "tokenizer file identity"):
            self.restore()
        token_cfg.write_bytes(original)
        weights = self.output/ck.BUNDLE/"adapter/adapter_model.safetensors"
        weights.write_bytes(weights.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "adapter file identity"):
            self.restore()
        weights.unlink()
        with self.assertRaisesRegex(ValueError, "adapter file identity"):
            self.restore()
        manifest = self.output/ck.BUNDLE/"manifest.json"
        manifest.write_bytes(manifest.read_bytes()[:-20])
        with self.assertRaisesRegex(ValueError, "invalid checkpoint metadata"):
            self.restore()

    def test_missing_and_unbundled_policy_are_rejected(self):
        for path in (self.output, self.base):
            with self.assertRaisesRegex(ValueError, "manifest"):
                dpo.generate_outputs(self.cfg, self.tok, path, [], self.root/"output.jsonl")
        self.make_sft(True)
        (self.sft/"is_lora_checkpoint.txt").touch()
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            dpo.load_policy_and_reference_models(self.cfg, str(self.sft), CPU)
        self.assertFalse((self.root/"output.jsonl").exists())

    def test_training_rejects_incompatible_sft(self):
        with self.assertRaisesRegex(ValueError, "raw base"):
            ck.source_identity(str(self.base), self.base, torch.float32)
        self.make_sft(True)
        path = self.sft/"adapter_config.json"
        config = json.loads(path.read_text())
        config["base_model_name_or_path"] = "different/model"
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "different pretrained base"):
            ck.source_identity(str(self.base), self.sft, torch.float32)
        # An explicitly unverified base is accepted, recorded and enforced on reload.
        sources = ck.source_identity(str(self.base), self.sft, torch.float32, allow_unverified_base=True)
        self.assertIs(sources["sft_base_verified"], False)
        with self.assertRaisesRegex(ValueError, "different pretrained base"):
            dpo.load_policy_and_reference_models(self.cfg, str(self.sft), CPU)
        self.cfg.sft_base_unverified = True
        live = self.save()
        manifest = json.loads((self.output/ck.BUNDLE/"manifest.json").read_text())
        self.assertIs(manifest["sources"]["sft_base_verified"], False)
        torch.testing.assert_close(self.scores(live), self.scores(self.restore()[0]), rtol=0, atol=0)

    def test_count_only_arms_and_reload_parity_gate(self):
        self.make_sft(True)
        for mode in ("adapt", "gated_flat"):
            self.cfg.pref_mode = mode
            self.output = self.root / mode
            live = self.save()
            fixture = dpo.build_dpo_batch_features(ROWS[:3], self.tok, 7, 16, CPU)
            before = paired.fixture_scores(dpo, live, fixture)
            args = (dpo, self.cfg, self.tok, self.output, torch.float32, CPU, fixture)
            with self.assertRaisesRegex(ValueError, "0.05"):
                paired.reload_and_generate(*args, before + 0.06, ROWS, self.output)
            self.assertFalse((self.output/"test_generations.jsonl").exists())
            with contextlib.redirect_stdout(io.StringIO()):
                paired.reload_and_generate(*args, before, ROWS, self.output)
                write_responses(dpo, live, self.cfg, self.tok, ROWS, self.root/"live.jsonl")
            receipt = json.loads((self.output/"reload_check.json").read_text())
            self.assertEqual((receipt["max_error"],receipt["tolerance"]), (0.0,0.05))
            self.assertEqual((self.output/"test_generations.jsonl").read_bytes(),
                             (self.root/"live.jsonl").read_bytes())

    def test_sft_receipt_and_codec(self):
        self.make_sft(False)
        ck.record_sft(self.sft, ck.base_identity(self.base), self.tok)
        live = self.save()
        bad_tok = tokenizer()
        bad_tok.add_tokens(["extra"])
        with self.assertRaisesRegex(ValueError, "SFT tokenizer"):
            ck.save_policy(live, bad_tok, self.root/"bad", self.cfg)
        with self.assertRaisesRegex(ValueError, "SFT provenance"):
            bad_base = self.root/"other"
            model(133, dtype=torch.float32).save_pretrained(bad_base)
            ck.source_identity(bad_base, self.sft, torch.float32)
        (self.sft/"sft_provenance.json").unlink()
        with self.assertRaisesRegex(ValueError, "provenance fields"):
            self.restore()

    def test_real_sft_export_records_initialization(self):
        from datasets import Dataset
        self.cfg.sft_lora_rank = 2
        self.cfg.sft_batch_size = len(ROWS)
        self.cfg.bf16 = False
        with contextlib.redirect_stdout(io.StringIO()):
            dpo.run_sft(self.cfg, self.tok, Dataset.from_list(ROWS), str(self.sft))
        receipt = json.loads((self.sft/"sft_provenance.json").read_text())
        self.assertEqual(receipt["base"], ck.base_identity(self.base))
        live = self.save()
        torch.testing.assert_close(self.scores(live), self.scores(self.restore()[0]), rtol=0, atol=0)

    def test_partial_save_is_invisible_and_retryable(self):
        self.make_sft(True)
        policy, _ = dpo.load_policy_and_reference_models(self.cfg, str(self.sft), CPU)
        with mock.patch.object(self.tok, "save_pretrained", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                ck.save_policy(policy, self.tok, self.output, self.cfg)
        self.assertEqual(list(self.output.iterdir()), [])
        ck.save_policy(policy, self.tok, self.output, self.cfg)
        self.restore()

    def test_eval_only_missing_checkpoint_never_trains(self):
        self.make_sft(True)
        self.cfg.eval_only = True
        with mock.patch.object(dpo, "parse_args", return_value=self.cfg), \
             mock.patch.object(dpo, "build_train_test") as split, \
             mock.patch.object(dpo, "run_sft") as train, self.assertRaisesRegex(ValueError, "manifest"):
            dpo.main()
        split.assert_not_called()
        train.assert_not_called()

    def test_public_training_saves_verified_adapters(self):
        self.make_sft(True)
        variants = [(dpo, mode, None) for mode in ("vanilla", "adapt", "fixedq", "rappo")]
        variants.append((static, "count_matched_static", None))
        variants += [(ablation, "adapt", rule) for rule in ("small_margin", "large_margin", "dpo_loss", "random")]
        for runner, mode, rule in variants:
            with self.subTest(mode=mode, rule=rule):
                dest = self.root / (rule or mode)
                cfg = runner.RunConfig(**vars(self.cfg))
                cfg.pref_mode = mode
                if rule:
                    cfg.selection_rule = rule
                if runner is static:
                    schedule = self.root / "schedule.json"
                    schedule.write_text(json.dumps([{"step":1,"scheduled_q":2}]))
                    cfg.count_match_schedule_path = str(schedule)
                observed = []
                expected_rows = self.root/"expected.jsonl"
                def capture(policy, *args, **kwargs):
                    observed.append(self.scores(policy.eval()))
                    write_responses(runner, policy, cfg, self.tok, ROWS[:2], expected_rows)
                    return ck.save_policy(policy, *args, **kwargs)
                with mock.patch.object(runner, "save_policy", side_effect=capture), \
                     contextlib.redirect_stdout(io.StringIO()):
                    runner.run_preference_training(cfg, self.tok, ROWS, str(self.sft), str(dest), mode)
                reloaded, _ = ck.load_policy(dest, cfg, self.sft, torch.float32, CPU)
                torch.testing.assert_close(observed[0], self.scores(reloaded), rtol=0, atol=0)
                output = dest/"responses.jsonl"
                with contextlib.redirect_stdout(io.StringIO()):
                    runner.generate_outputs(cfg, None, dest, ROWS[:2], output)
                self.assertEqual(expected_rows.read_bytes(), output.read_bytes())
        self.assertIs(paired.load_policy, ck.load_policy)
        self.assertIs(paired.save_policy, ck.save_policy)
