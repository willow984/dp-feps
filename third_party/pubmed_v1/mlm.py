"""Full-vocabulary MLM loss; one abstract is one clipped privacy record."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def record_logits(model, record, device=None):
    if device is None:
        device = next(model.parameters()).device
    ids = torch.tensor([record["input_ids"]], dtype=torch.long, device=device)
    attn = torch.tensor([record["attention_mask"]], dtype=torch.long, device=device)
    targets = torch.tensor(record["targets"], dtype=torch.long, device=device)
    positions = record["masked_positions"]
    if not positions or len(positions) != targets.numel():
        raise ValueError("Empty or mismatched targets")
    hidden = model.roberta(input_ids=ids, attention_mask=attn)[0]
    logits = model.lm_head(hidden[:, positions, :]).squeeze(0)
    if logits.ndim != 2 or logits.shape[0] != targets.numel():
        raise RuntimeError("Unexpected full-vocabulary output shape")
    return logits, targets


def mlm_record_loss(model, record, device=None):
    """Mean over this abstract's target tokens, before record-level clipping."""
    logits, targets = record_logits(model, record, device)
    return F.cross_entropy(logits, targets, reduction="mean")


@torch.no_grad()
def evaluate_mlm(model, records, device=None):
    """Report document mean and token-weighted loss separately; restore mode."""
    was_training = model.training
    model.eval()
    document_loss = token_loss = 0.0
    documents = tokens = correct = 0
    try:
        for record in records:
            logits, targets = record_logits(model, record, device)
            losses = F.cross_entropy(logits, targets, reduction="none").double()
            if not torch.isfinite(losses).all():
                raise RuntimeError("Nonfinite evaluation loss")
            document_loss += float(losses.mean())
            token_loss += float(losses.sum())
            tokens += targets.numel()
            correct += int((logits.argmax(-1) == targets).sum())
            documents += 1
    finally:
        model.train(was_training)
    if not documents or not tokens:
        raise ValueError("Empty MLM evaluation")
    return dict(document_mean_loss=document_loss / documents,
                token_weighted_loss=token_loss / tokens,
                token_accuracy=correct / tokens,
                documents=documents, masked_tokens=tokens, correct_tokens=correct)
