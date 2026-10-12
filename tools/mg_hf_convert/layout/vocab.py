from __future__ import annotations

import torch


def pad_vocab(embedding: torch.Tensor, pad_multiple: int, tp_size: int = 1) -> torch.Tensor:
    current_size = embedding.shape[0]
    effective_multiple = pad_multiple * tp_size
    remainder = current_size % effective_multiple
    if remainder == 0:
        return embedding.clone()

    target_size = current_size + (effective_multiple - remainder)
    hidden_dim = embedding.shape[1]
    pad_size = target_size - current_size
    padding = torch.zeros(pad_size, hidden_dim, dtype=embedding.dtype)
    return torch.cat([embedding, padding], dim=0)


def crop_vocab(embedding: torch.Tensor, original_size: int) -> torch.Tensor:
    current_size = embedding.shape[0]
    if current_size <= original_size:
        return embedding.clone()
    return embedding[:original_size, :].clone()


def verify_vocab_padding(embedding: torch.Tensor, original_size: int) -> bool:
    current_size = embedding.shape[0]
    if current_size <= original_size:
        return True
    padding_region = embedding[original_size:, :]
    return torch.all(padding_region == 0).item()


def compute_padded_vocab_size(vocab_size: int, make_divisible_by: int = 128) -> int:
    if make_divisible_by <= 0:
        return vocab_size
    remainder = vocab_size % make_divisible_by
    if remainder == 0:
        return vocab_size
    return vocab_size + (make_divisible_by - remainder)
