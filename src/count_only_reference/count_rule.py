"""Shared selection logic for both count-only policy arms."""
import math
import torch

def aligned_features(cr, examples, tok, device):
    features = cr.build_dpo_batch_features(examples, tok, 256, 512, device)
    for kind in ("chosen", "rejected"):
        f = features[kind]
        aligned = torch.full_like(f["labels"], -100)
        for i, mask in enumerate(f["attention_mask"]):
            length = int(mask.sum())
            aligned[i, -length:] = f["labels"][i, :length]
        target = aligned != -100
        assert torch.equal(aligned[target], f["input_ids"][target])
        assert torch.all(f["attention_mask"][target] == 1)
        f["labels"] = aligned
    return features

def select(arm, ref_gap, policy_gap, previous_ema, schedule):
    """Both arms use exactly this gate and ranking. Counts vary by arm."""
    if not (torch.isfinite(ref_gap).all() and torch.isfinite(policy_gap).all()):
        raise ValueError("Nonfinite preference gap")
    eligible = torch.where(ref_gap <= 0.75)[0]
    n = len(ref_gap)
    cap = min(len(eligible), n - 1)
    if cap != int(schedule["capacity"]):
        raise ValueError("Reference capacity differs from replay")
    if arm == "adaptive":
        ema = 0.8 * previous_ema + (1 - 0.8) * (len(eligible) / n)
        count = min(math.floor(0.75 * ema * n), cap)
        if count != int(schedule["ada_count"]):
            raise ValueError("Online adaptive count differs from replay")
    elif arm == "flat":
        ema = None
        count = int(schedule["flat_count"])
    else:
        raise ValueError(arm)
    if not 0 <= count <= cap:
        raise ValueError("Infeasible quota")
    # Rank by absolute margin, using the default argsort tie behavior.
    order = torch.argsort((policy_gap - ref_gap).abs()[eligible], descending=False)
    dropped = eligible[order[:count]]
    keep = torch.ones(n, device=ref_gap.device, dtype=torch.bool)
    keep[dropped] = False
    assert int((~keep).sum()) == count
    return keep, eligible, dropped, ema
