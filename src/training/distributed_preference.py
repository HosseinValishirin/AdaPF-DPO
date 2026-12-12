"""Single-node replicated preference training with logical-batch filtering."""

import os
from itertools import chain

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else int(os.environ.get("RANK", 0))


def launch_layout():
    size = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if size < 1 or not 0 <= local < size:
        raise ValueError("Invalid process count or local rank")
    if size > 1:
        required = ("RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
        if any(key not in os.environ for key in required):
            raise ValueError("Multi-process training requires a single-node torchrun launch")
    if int(os.environ.get("LOCAL_WORLD_SIZE", size)) != size or rank() != local:
        raise ValueError("Only single-node training is supported")
    # A scheduler allocation may reserve multiple tasks while starting just one launcher.
    step_tasks = 1
    if "SLURM_PROCID" in os.environ:
        step_tasks = int(os.environ.get("SLURM_STEP_NUM_TASKS", os.environ.get("SLURM_NTASKS", 1)))
    mpi_sizes = [int(os.environ.get(key, 1)) for key in
                 ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE")]
    if max(step_tasks, *mpi_sizes) > 1:
        raise ValueError("Start one launcher process per node using python or torchrun")
    if dist.is_initialized() and world_size() != size:
        raise ValueError("The initialized process group conflicts with the launch environment")
    return size, local


def init_distributed():
    size, local = launch_layout()
    cuda = torch.cuda.is_available()
    if cuda:
        if torch.cuda.device_count() < size:
            raise ValueError("Each training process needs its own visible CUDA device")
        torch.cuda.set_device(local)
    if size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl" if cuda else "gloo")
    if dist.is_initialized() and dist.get_backend() != ("nccl" if cuda else "gloo"):
        raise ValueError("CUDA replicas require NCCL and CPU replicas require Gloo")
    if cuda and size > 1:
        capabilities = [None] * size
        dist.all_gather_object(capabilities, torch.cuda.get_device_capability(local))
        if len(set(capabilities)) > 1:
            raise ValueError("CUDA replicas must have matching compute capabilities")


def require_single_process():
    if launch_layout()[0] != 1:
        raise ValueError("This training mode requires a single process")


def validate_batch_config(cfg):
    size, _ = launch_layout()
    if size != world_size():
        raise ValueError("Initialize the process group before preference training")
    if cfg.optimizer_profile not in ("adamw_warmup", "adamw_constant_clipped"):
        raise ValueError("Unsupported preference optimizer profile")
    if cfg.deepspeed_config is not None:
        raise ValueError("DeepSpeed is unsupported by the replicated preference trainer")
    if cfg.dpo_batch_size < 1 or cfg.dpo_batch_size % size or cfg.dpo_grad_accum < 1:
        raise ValueError("Global microbatch size must divide evenly over ranks and accumulation must be positive")
    if cfg.dpo_epochs <= 0:
        raise ValueError("Preference training requires a positive epoch count")
    if cfg.dpo_weight_decay is None:
        cfg.dpo_weight_decay = 1e-4 if cfg.optimizer_profile == "adamw_constant_clipped" else 0.01
    return cfg.dpo_batch_size // size


def make_preference_dataloader(train_ds, batch_size, shuffle=True, seed=0):
    """All ranks draw the same global rows, independently of model/dropout RNG."""
    if not len(train_ds):
        raise ValueError("Preference training requires at least one comparison")
    return DataLoader(train_ds, batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), collate_fn=list)


def logical_shards(loader, accumulation, local_microbatch, microbatches):
    """Concatenating rank slices recovers the original order, including partial updates."""
    stream = iter(loader)
    size, worker = world_size(), rank()
    while microbatches:
        rows = []
        count = min(accumulation, microbatches)
        for _ in range(count):
            try:
                batch = next(stream)
            except StopIteration:
                stream = iter(loader)
                batch = next(stream)
            rows.extend(batch)
        microbatches -= count
        width, extra = divmod(len(rows), size)
        start = worker * width + min(worker, extra)
        stop = start + width + int(worker < extra)
        chunks = [rows[i:min(i + local_microbatch, stop)]
                  for i in range(start, stop, local_microbatch)]
        yield chunks, rows[0]


@torch.no_grad()
def synchronize_replicas(*models, seed):
    if world_size() > 1:
        for model in models:
            for tensor in chain(model.parameters(), model.buffers()):
                dist.broadcast(tensor, src=0)
        if rank() != 0:
            torch.manual_seed(seed + rank())


def shared_indices(indices):
    """Use the root replica's ranking, including its resolution of exact ties."""
    if world_size() > 1:
        dist.broadcast(indices, src=0)
    return indices


def prepare_shard(chunks, exemplar, cfg, tokenizer, device, policy, reference,
                  mode, build_features, score):
    """An empty rank contributes typed, zero-length scores to the global selector."""
    features, statistics = [], []
    if mode != "vanilla":
        policy.eval()
    with torch.no_grad():
        for rows in chunks or [[exemplar]]:
            batch = build_features(batch=rows, tokenizer=tokenizer,
                                   max_prompt_length=cfg.max_prompt_length,
                                   max_length=cfg.max_length, device=device,
                                   padding_side=cfg.preference_padding_side)
            if chunks:
                features.append(batch)
            if mode != "vanilla":
                stats = score(policy_model=policy, ref_model=reference, batch_features=batch)
                if not chunks:
                    stats = {key: values[:0] for key, values in stats.items()}
                if "example_ids" in batch:
                    stats["example_ids"] = batch["example_ids"] if chunks else []
                statistics.append(stats)
    policy.train()
    return features, statistics


@torch.no_grad()
def sum_gradients(parameters):
    """Sum gradients once per update. Globally unused parameters keep grad=None."""
    if world_size() == 1:
        return
    parameters = [p for p in parameters if p.requires_grad]
    used = torch.tensor([p.grad is not None for p in parameters],
                        dtype=torch.int32, device=parameters[0].device)
    dist.all_reduce(used, op=dist.ReduceOp.MAX)
    for parameter, active in zip(parameters, used.tolist()):
        if active:
            grad = parameter.grad
            if grad is None:
                grad = torch.zeros_like(parameter)
            reduced = grad.float() if grad.dtype in (torch.float16, torch.bfloat16) else grad
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
            parameter.grad = reduced.to(parameter.dtype)


def keep_all(features, device):
    masks = [torch.ones(len(batch["chosen"]["input_ids"]), dtype=torch.bool, device=device)
             for batch in features]
    count = torch.tensor(sum(mask.numel() for mask in masks), device=device, dtype=torch.long)
    if world_size() > 1:
        dist.all_reduce(count)
    total = count.item()
    return dict(masks=masks, eps_raw=0.0, eps_hat=None, q_t=0, global_count=total,
                global_kept=total, global_candidate_count=0)


def retained_update(policy, reference, features, selection, beta, subset, loss_fn,
                    optimizer, scheduler, device, clip_norm=None):
    """Differentiate the global retained mean, then take one replicated AdamW step."""
    expected = selection["global_kept"]
    if expected < 1:
        raise ValueError("The selection leaves no retained comparisons for this update")
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    for batch, mask in zip(features, selection["masks"]):
        indices = mask.nonzero(as_tuple=True)[0]
        count = indices.numel()
        if count:
            kept = subset(batch, indices)
            loss = loss_fn(policy_model=policy, ref_model=reference, batch_features=kept,
                           kept_idx=torch.arange(count, device=device), dpo_beta=beta)["loss"]
            (loss * (count / expected)).backward()
            totals[0] += loss.detach().double() * count
            totals[1] += count
    if world_size() > 1:
        dist.all_reduce(totals)
    if totals[1].item() != expected:
        raise RuntimeError("Retained masks disagree with the global selection count")
    sum_gradients(policy.parameters())
    if clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(policy.parameters(), clip_norm)
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return totals[0].item() / expected
