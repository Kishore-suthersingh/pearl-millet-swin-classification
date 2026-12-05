"""Segmentation loss of Eq. (11): sum over decoder levels of lambda_l * (Dice + Focal + CE)."""
import torch
import torch.nn.functional as F


def dice_loss(logits, target, eps=1.0):
    probs = torch.softmax(logits.float(), 1)
    onehot = F.one_hot(target, probs.shape[1]).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * onehot).sum(dims)
    union = probs.sum(dims) + onehot.sum(dims)
    return 1 - ((2 * inter + eps) / (union + eps))[1:].mean()        # foreground classes only


def focal_loss(logits, target, gamma=2.0):
    logp = F.log_softmax(logits.float(), 1)
    logpt = logp.gather(1, target.unsqueeze(1)).squeeze(1)
    return (-(1 - logpt.exp()) ** gamma * logpt).mean()


def seg_loss(aux_logits, target, weights):
    total = 0.0
    for lam, lg in zip(weights, aux_logits):
        total = total + lam * (dice_loss(lg, target) + focal_loss(lg, target)
                               + F.cross_entropy(lg.float(), target))
    return total
