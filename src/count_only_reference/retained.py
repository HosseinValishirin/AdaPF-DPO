"""The sum from a retained microbatch contributes to one logical-batch mean."""
from torch.nn import functional as F

def retained_loss(margin, keep, retained_in_update, beta):
    return -F.logsigmoid(beta * margin[keep]).sum() / retained_in_update
