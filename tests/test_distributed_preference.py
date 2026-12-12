"""Compare replicated training updates to serial training and a per-pair oracle."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch
import torch.distributed as dist
from torch.nn import functional as F

from src.training import distributed_preference as parallel
from src.training import adapf_dpo_runner as main
from src.training import count_matched_control_runner as static
from src.training import selection_rule_ablation_runner as ablation
from test_preference_batch import tokenizer, VOCAB


class TablePolicy(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        self.table = torch.nn.Parameter(torch.randn(len(VOCAB), len(VOCAB),
                                                   dtype=torch.float64, generator=rng))
        self.unused = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(logits=self.table[input_ids])


def fixture():
    words = "abcdefghijklmnop"
    return [dict(example_id=i, prompt=words[i % 16] + (" a" if i >= 16 else ""),
                 chosen=words[(3*i) % 16] + " a", rejected=words[(3*i+1) % 16])
            for i in range(17)]


def oracle_gap(table, row):
    def mean_score(text):
        ids = [VOCAB["<|assistant|>"], *[VOCAB[w] for w in text.split()], VOCAB["<eos>"]]
        pred = table[ids[:-1]]
        return (pred[range(len(pred)), ids[1:]] - pred.logsumexp(dim=-1)).mean()
    return mean_score(row["chosen"]) - mean_score(row["rejected"])


class UpdatesComplete(Exception):
    pass


def run_worker(output):
    torch.set_num_threads(1)
    parallel.init_distributed()
    worker = parallel.rank()
    rows, tok = fixture(), tokenizer()
    prompt_ids = {f"<|user|>\n{r['prompt']}\n<|assistant|>\n": r["example_id"] for r in rows}
    methods = [(main, x, "") for x in ("vanilla", "adapt", "fixedq", "rappo")]
    methods += [(static, "count_matched_static", "")]
    methods += [(ablation, "adapt", x) for x in ("small_margin", "large_margin", "dpo_loss", "random")]
    comparisons = {}
    for runner, mode, rule in methods:
        with tempfile.TemporaryDirectory(dir=output) as work:
            config = runner.RunConfig(dataset_name="helpsteer2", output_dir=work, dpo_batch_size=4,
                                      dpo_grad_accum=2, dpo_epochs=1, max_prompt_length=8, max_length=15,
                                      adapt_tau=0.4, adapt_ema_beta=0.8, adapt_alpha=0.75, fixed_q=7)
            if rule:
                config.selection_rule = rule
            if runner is static:
                schedule = Path(work, "schedule.json")
                schedule.write_text(json.dumps([{"step": i+1, "scheduled_q": q} for i,q in enumerate([3,2,0])]))
                config.count_match_schedule_path = str(schedule)
            if mode == "vanilla":
                config.optimizer_profile = "adamw_constant_clipped"
                config.dpo_beta = 15.0
            policy, reference = TablePolicy(510 + worker), TablePolicy(710 + worker)
            reference.requires_grad_(False)
            records = []

            def observe(policy, reference, features, selection, beta, subset, loss_fn,
                        optimizer, scheduler, device, clip_norm=None):
                masks = selection["masks"]
                batch_ids = [prompt_ids[p] for batch in features for p in batch["prompts"]]
                local_kept = [prompt_ids[p] for batch,mask in zip(features, masks)
                              for p,keep in zip(batch["prompts"], mask.tolist()) if keep]
                shards = [(batch_ids, local_kept)]
                if parallel.world_size() > 1:
                    shards = [None] * parallel.world_size()
                    dist.all_gather_object(shards, (batch_ids, local_kept))
                ids = [i for batch,_ in shards for i in batch]
                kept = [i for _, kept_ids in shards for i in kept_ids]
                assert len(kept) == selection["global_kept"] == len(ids) - selection["q_t"]
                # Independent per-example forwards, followed by a single global mean.
                oracle = torch.nn.Parameter(policy.table.detach().clone())
                losses = [-F.logsigmoid(beta * (oracle_gap(oracle, rows[i]) -
                                                 oracle_gap(reference.table, rows[i]))) for i in kept]
                objective = torch.stack(losses).mean()
                objective.backward()
                if clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_([oracle], clip_norm)
                entry = dict(ids=ids, kept=kept, candidates=selection["global_candidate_count"],
                             q=selection["q_t"], ema=selection.get("eps_hat"))
                def before_step(opt, args, kwargs):
                    assert policy.unused.grad is None
                    torch.testing.assert_close(policy.table.grad, oracle.grad, atol=2e-12, rtol=0)
                    entry["gradient"] = policy.table.grad.detach().clone()
                hook = optimizer.register_step_pre_hook(before_step)
                try:
                    actual = parallel.retained_update(policy, reference, features, selection, beta,
                                                      subset, loss_fn, optimizer, scheduler, device, clip_norm)
                finally:
                    hook.remove()
                torch.testing.assert_close(actual, objective.item(), atol=2e-12, rtol=0)
                state = optimizer.state[policy.table]
                entry.update(loss=actual, weights=policy.table.detach().clone(),
                             first=state["exp_avg"].clone(), second=state["exp_avg_sq"].clone(),
                             step=state["step"].item(), local_kept=len(local_kept))
                records.append(entry)
                if len(records) == 3:
                    raise UpdatesComplete
                return actual

            with mock.patch.object(runner, "load_policy_and_reference_models", return_value=(policy,reference)), \
                 mock.patch.object(runner, "retained_update", side_effect=observe):
                try:
                    runner.run_preference_training(config, tok, rows, "", work, mode)
                except UpdatesComplete:
                    pass
            assert [len(r["ids"]) for r in records] == [8,8,1]
            assert sorted(i for r in records for i in r["ids"]) == list(range(len(rows)))
            comparisons[rule or mode] = records
    torch.save(comparisons, Path(output, f"worker-{worker}.pt"))
    if dist.is_initialized():
        dist.destroy_process_group()


class DistributedPreferenceTests(unittest.TestCase):
    def test_serial_and_two_process_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            def execute(size):
                path = Path(tmp, str(size))
                path.mkdir()
                env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]),
                           HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
                if sys.platform == "darwin":
                    env["GLOO_SOCKET_IFNAME"] = "lo0"
                cmd = [sys.executable]
                if size > 1:
                    cmd += ["-m", "torch.distributed.run", "--rdzv-backend=c10d", "--rdzv-endpoint=127.0.0.1:0",
                            "--local-addr=127.0.0.1", f"--nproc-per-node={size}"]
                cmd += [str(Path(__file__).resolve()), "--worker", str(path)]
                result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, timeout=180)
                self.assertEqual(result.returncode, 0, result.stdout[-8000:])
                return [torch.load(path / f"worker-{i}.pt", weights_only=True) for i in range(size)]

            oracle, = execute(1)
            replicas = execute(2)
            maxima = dict.fromkeys(["gradient", "weights", "first", "second", "loss"], 0.0)
            for name, updates in oracle.items():
                for i, baseline in enumerate(updates):
                    for replica in replicas:
                        actual = replica[name][i]
                        for key in ("ids","kept","q","candidates","ema","step"):
                            self.assertEqual(actual[key], baseline[key], (name,i,key))
                        for key in maxima:
                            torch.testing.assert_close(actual[key], baseline[key], atol=2e-12, rtol=0)
                            difference = abs(actual[key] - baseline[key])
                            maxima[key] = max(maxima[key], float(torch.as_tensor(difference).max()))
                    for key in ("weights", "gradient", "first", "second"):
                        self.assertTrue(torch.equal(replicas[0][name][i][key], replicas[1][name][i][key]))
            self.assertEqual(sorted(r["fixedq"][0]["local_kept"] for r in replicas), [0,1])
            self.assertTrue(0 < oracle["adapt"][0]["candidates"] < 8)
            self.assertNotEqual(oracle["small_margin"][0]["kept"], oracle["large_margin"][0]["kept"])
            print("Maximum serial versus replicated discrepancies:", maxima)

    def test_portable_launcher(self):
        launcher = Path(__file__).resolve().parents[1] / "scripts/train_preference.sh"
        base = dict(os.environ, PYTHON="/bin/echo", BASE_MODEL="model", OUTPUT_DIR="output",
                    SFT_DIR="reference", SEED="42", NPROC="1")
        def launch(method, dataset="helpsteer2", **options):
            return subprocess.run([str(launcher), dataset, method], env={**base, **options},
                                  capture_output=True, text=True, cwd=launcher.parents[1])
        for method in ("vanilla", "adapt", "rappo", "fixedq", "count_matched_static",
                       "small_margin", "large_margin", "dpo_loss", "random"):
            serial = launch(method)
            self.assertEqual(serial.returncode, 0, serial.stderr)
            args = serial.stdout.split()
            self.assertEqual(args[0], "-m")
            self.assertTrue(args[1].startswith("src.training."))
            self.assertEqual(args[args.index("--dpo_batch_size")+1], "32")
            self.assertEqual(args[args.index("--dpo_grad_accum")+1], "2")
            distributed = launch(method, NPROC="2")
            self.assertEqual(distributed.returncode, 0, distributed.stderr)
            argv = distributed.stdout.split()
            self.assertIn("--nproc-per-node=2", argv)
            self.assertEqual(argv[argv.index("--module")+1:], args[1:])
        single_sft = launch("sft").stdout.split()
        self.assertEqual(single_sft[single_sft.index("--sft_grad_accum")+1], "12")
        hh = launch("sft", dataset="anthropic_hh").stdout.split()
        self.assertEqual([hh[hh.index(k)+1] for k in ("--sft_batch_size", "--sft_grad_accum")], ["16","6"])
        self.assertNotEqual(launch("sft", NPROC="2").returncode, 0)
        self.assertNotEqual(launch("adapt", NPROC="3").returncode, 0)

    def test_launch_rejections(self):
        cfg = main.RunConfig(dataset_name="helpsteer2", output_dir=".")
        with mock.patch.dict(os.environ, {"WORLD_SIZE":"2"}, clear=True), self.assertRaises(ValueError):
            parallel.init_distributed()
        with mock.patch.dict(os.environ, {"OMPI_COMM_WORLD_SIZE":"2"}, clear=True), self.assertRaises(ValueError):
            parallel.require_single_process()
        with mock.patch.dict(os.environ, {"WORLD_SIZE":"4", "LOCAL_WORLD_SIZE":"2", "RANK":"0",
                                          "LOCAL_RANK":"0","MASTER_ADDR":"localhost","MASTER_PORT":"1"},
                             clear=True), self.assertRaises(ValueError):
            parallel.init_distributed()
        with mock.patch.dict(os.environ, {"SLURM_NTASKS":"8"}, clear=True):
            self.assertEqual(parallel.launch_layout(), (1,0))
        with mock.patch.dict(os.environ, {"SLURM_PROCID":"0", "SLURM_STEP_NUM_TASKS":"2"},
                             clear=True), self.assertRaises(ValueError):
            parallel.require_single_process()
        cfg.deepspeed_config = "optimizer.json"
        with self.assertRaises(ValueError):
            parallel.validate_batch_config(cfg)
        cfg.deepspeed_config = None
        with mock.patch.object(parallel, "world_size", return_value=3), \
             mock.patch.object(parallel, "launch_layout", return_value=(3,0)), self.assertRaises(ValueError):
            parallel.validate_batch_config(cfg)
        with self.assertRaisesRegex(ValueError, "no retained"):
            parallel.retained_update(None, None, [], {"global_kept":0}, None,None,None,None,None,None)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        run_worker(sys.argv[2])
    else:
        unittest.main()
