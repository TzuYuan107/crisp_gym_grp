"""Compatibility shim for GroundingDINO on transformers >= 5.

`groundingdino.models.GroundingDINO.bertwarper.BertModelWarper` copies
`get_extended_attention_mask`, `invert_attention_mask` and `get_head_mask` from a `BertModel`.
transformers 5 removed them (they used to live in `ModuleUtilsMixin`), so they are re-added here
before the model is built.

The implementations are ported from transformers v4.57 `modeling_utils.ModuleUtilsMixin`
(Apache-2.0). Differences from the original: the deprecated `device` warning is dropped and
`create_extended_attention_mask_for_decoder` is inlined. transformers 5 has no equivalent public
method (`masking_utils.create_bidirectional_mask` is config/backend driven and does not return
an additive float mask), so there is nothing to delegate to.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


def _create_extended_attention_mask_for_decoder(
    input_shape: Any, attention_mask: Tensor, device: Any = None
) -> Tensor:
    """Build a causal mask combined with the padding mask (decoder case)."""
    if device is None:
        device = attention_mask.device
    batch_size, seq_length = input_shape
    seq_ids = torch.arange(seq_length, device=device)
    causal_mask = seq_ids[None, None, :].repeat(batch_size, seq_length, 1) <= seq_ids[None, :, None]
    # In case past_key_values are used we need to add a prefix ones mask to the causal mask.
    causal_mask = causal_mask.to(attention_mask.dtype)
    if causal_mask.shape[1] < attention_mask.shape[1]:
        prefix_seq_len = attention_mask.shape[1] - causal_mask.shape[1]
        causal_mask = torch.cat(
            [
                torch.ones(
                    (batch_size, seq_length, prefix_seq_len),
                    device=device,
                    dtype=causal_mask.dtype,
                ),
                causal_mask,
            ],
            dim=-1,
        )
    return causal_mask[:, None, :, :] * attention_mask[:, None, None, :]


def _invert_attention_mask(self: Any, encoder_attention_mask: Tensor) -> Tensor:
    """Turn a 2D/3D 0-1 encoder attention mask into an additive mask (model dtype)."""
    if encoder_attention_mask.dim() == 3:
        extended = encoder_attention_mask[:, None, :, :]
    elif encoder_attention_mask.dim() == 2:
        extended = encoder_attention_mask[:, None, None, :]
    else:
        raise ValueError(f"Wrong shape for encoder_attention_mask: {encoder_attention_mask.shape}")
    extended = extended.to(dtype=self.dtype)  # fp16 compatibility
    return (1.0 - extended) * torch.finfo(self.dtype).min


def _get_extended_attention_mask(
    self: Any,
    attention_mask: Tensor,
    input_shape: Any,
    device: Any = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """Make a broadcastable additive attention mask (ignores masked and, for decoders, future)."""
    if dtype is None:
        dtype = self.dtype

    if attention_mask.dim() == 3:
        extended = attention_mask[:, None, :, :]
    elif attention_mask.dim() == 2:
        if self.config.is_decoder:
            extended = _create_extended_attention_mask_for_decoder(
                input_shape, attention_mask, device
            )
        else:
            extended = attention_mask[:, None, None, :]
    else:
        raise ValueError(
            f"Wrong shape for input_ids (shape {input_shape}) or "
            f"attention_mask (shape {attention_mask.shape})"
        )

    # 1.0 -> attend, 0.0 -> masked. Convert to 0.0 / dtype-min so it can be added to the scores.
    extended = extended.to(dtype=dtype)  # fp16 compatibility
    return (1.0 - extended) * torch.finfo(dtype).min


def _convert_head_mask_to_5d(self: Any, head_mask: Tensor, num_hidden_layers: int) -> Tensor:
    """Convert a head mask to `[num_hidden_layers x batch x num_heads x seq x seq]`."""
    if head_mask.dim() == 1:
        head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
        head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
    elif head_mask.dim() == 2:
        head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)  # per-layer head mask
    assert head_mask.dim() == 5, f"head_mask.dim != 5, instead {head_mask.dim()}"
    return head_mask.to(dtype=self.dtype)  # switch to float if needed + fp16 compatibility


def _get_head_mask(
    self: Any,
    head_mask: Tensor | None,
    num_hidden_layers: int,
    is_attention_chunked: bool = False,
) -> Any:
    """Prepare the head mask; returns `[None] * num_hidden_layers` if no mask is given."""
    if head_mask is not None:
        head_mask = _convert_head_mask_to_5d(self, head_mask, num_hidden_layers)
        if is_attention_chunked is True:
            head_mask = head_mask.unsqueeze(-1)
    else:
        head_mask = [None] * num_hidden_layers
    return head_mask


def patch_bert_for_groundingdino() -> None:
    """Re-add removed `BertModel` helper methods if missing (idempotent)."""
    from transformers import BertModel

    for name, fn in (
        ("get_extended_attention_mask", _get_extended_attention_mask),
        ("invert_attention_mask", _invert_attention_mask),
        ("get_head_mask", _get_head_mask),
    ):
        if not hasattr(BertModel, name):
            setattr(BertModel, name, fn)
