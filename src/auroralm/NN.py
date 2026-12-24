from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Literal, overload

import torch
import torch.nn as nn

from auroralm.config import AuroraLMConfig
from auroralm.experts import SparseMoE, SparseMoEOutput
from auroralm.feedforward import SwiGLU
from auroralm.rms_norm import RMSNorm
from auroralm.state_encoder import StateEncoder
from auroralm.transformer_block import TransformerBlock


class AuroraLM(nn.Module):
    """
    AuroraLM: a decoder-only transformer with Aurora's internal state
    wired into every block via adaptive layer norm.

    Architecture:
        tokens -> embedding -> [TransformerBlock] -> RMSNorm -> logits
                              ^
                              |
            aurora_state (171-dim) + regulators (11-dim, optional)
                              |
                         StateEncoder
                              |
                    state_latent (broadcast to all blocks)

    When aurora_state is None or config.state_size == 0, the model is
    exactly a vanilla transformer — the zero-init baseline property holds.
    """

    def __init__(self, config: AuroraLMConfig) -> None:
        super().__init__()

        self.config = config

        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size)

        # State encoder: compresses 171-dim source state + 11 regulators to block latents
        if config.state_size > 0:
            self.state_encoder: StateEncoder | None = StateEncoder(
                source_dim=config.source_state_dim,
                regulator_dim=config.regulator_dim,
                state_size=config.state_size,
                hidden_dim=config.state_hidden_dim,
                num_experts=config.num_experts,
                dropout=config.state_dropout,
            )
        else:
            self.state_encoder = None

        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_layers)]
        )

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.output = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @overload
    def forward(
        self,
        tokens: torch.Tensor,
        aurora_state: torch.Tensor | None = None,
        regulators: torch.Tensor | None = None,
        *,
        return_routing: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        tokens: torch.Tensor,
        aurora_state: torch.Tensor | None = None,
        regulators: torch.Tensor | None = None,
        *,
        return_routing: Literal[True],
    ) -> tuple[torch.Tensor, tuple[SparseMoEOutput, ...]]: ...

    def forward(
        self,
        tokens: torch.Tensor,
        aurora_state: torch.Tensor | None = None,
        regulators: torch.Tensor | None = None,
        *,
        return_routing: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[SparseMoEOutput, ...]]:
        """
        Args:
            tokens: (batch, seq) — token indices
            aurora_state: (batch, 171) or None — normalised Aurora emotional state
            regulators: (batch, 11) or None — separate scalar cognitive regulators

        Returns:
            logits: (batch, seq, vocab_size)
            When return_routing=True, also returns one SparseMoEOutput per
            MoE transformer block. Dense models return an empty tuple.
        """
        if regulators is not None and aurora_state is None:
            raise ValueError("regulators cannot be supplied when aurora_state is None.")
        if regulators is not None and self.state_encoder is None:
            raise ValueError(
                "regulators cannot be supplied when state conditioning is disabled."
            )
        if (
            regulators is not None
            and aurora_state is not None
            and (
                regulators.ndim != aurora_state.ndim
                or regulators.shape[:-1] != aurora_state.shape[:-1]
            )
        ):
            raise ValueError(
                "regulators leading dimensions must match aurora_state: expected "
                f"{tuple(aurora_state.shape[:-1])}, got {tuple(regulators.shape[:-1])}."
            )

        x = self.embedding(tokens)

        # Encode state once, broadcast latent to every block
        state_latent = None
        routing_prior = None
        if self.state_encoder is not None and aurora_state is not None:
            state_latent, routing_prior = self.state_encoder(
                aurora_state,
                regulators,
            )

        routing_outputs: list[SparseMoEOutput] = []
        for block in self.blocks:
            if return_routing:
                x, router_output = block(
                    x,
                    state_latent,
                    routing_prior,
                    return_router_output=True,
                )
                if router_output is not None:
                    routing_outputs.append(router_output)
            else:
                x = block(x, state_latent, routing_prior)

        x = self.norm(x)
        logits: torch.Tensor = self.output(x)

        if return_routing:
            return logits, tuple(routing_outputs)
        return logits

    def upcycle_from_dense_state_dict_(
        self,
        dense_state_dict: Mapping[str, torch.Tensor],
    ) -> AuroraLM:
        """Function-preserving sparse upcycling from a dense checkpoint state dict.

        Validates ``dense_state_dict`` strictly against the matched dense
        architecture (``num_experts=0``), copies all shared backbone and state
        conditioning weights, and clones each layer's dense ``SwiGLU`` into all
        ``num_experts`` while preserving this model's freshly seeded per-layer
        ``MoERouter`` and ``StateEncoder.routing_head`` weights.
        """
        if isinstance(self.config.num_experts, bool) or self.config.num_experts < 1:
            raise ValueError(
                "upcycle_from_dense_state_dict_ requires an MoE target model "
                "(config.num_experts >= 1)."
            )
        if not isinstance(dense_state_dict, Mapping):
            raise TypeError("dense_state_dict must be a state-dict mapping.")

        dense_config = replace(
            self.config,
            name=f"{self.config.name}_dense_source",
            num_experts=0,
            state_prior_scale=0.0,
        )
        cpu_rng_state = torch.get_rng_state()
        try:
            dense_model = AuroraLM(dense_config)
        finally:
            torch.set_rng_state(cpu_rng_state)

        dense_model.load_state_dict(dense_state_dict, strict=True)

        self.embedding.load_state_dict(dense_model.embedding.state_dict(), strict=True)
        self.norm.load_state_dict(dense_model.norm.state_dict(), strict=True)
        self.output.load_state_dict(dense_model.output.state_dict(), strict=True)

        if self.state_encoder is not None:
            if dense_model.state_encoder is None:
                raise RuntimeError("Dense source model is missing state_encoder.")
            self.state_encoder.trunk.load_state_dict(
                dense_model.state_encoder.trunk.state_dict(),
                strict=True,
            )
            self.state_encoder.state_head.load_state_dict(
                dense_model.state_encoder.state_head.state_dict(),
                strict=True,
            )

        for moe_block, dense_block in zip(self.blocks, dense_model.blocks):
            if not isinstance(moe_block, TransformerBlock) or not isinstance(
                dense_block, TransformerBlock
            ):
                raise RuntimeError("Unexpected block type during dense-to-MoE upcycle.")
            moe_block.attn_norm.load_state_dict(
                dense_block.attn_norm.state_dict(),
                strict=True,
            )
            moe_block.ffn_norm.load_state_dict(
                dense_block.ffn_norm.state_dict(),
                strict=True,
            )
            moe_block.attn.load_state_dict(
                dense_block.attn.state_dict(),
                strict=True,
            )
            if moe_block.attn_cond is not None:
                if dense_block.attn_cond is None:
                    raise RuntimeError("Dense source block is missing attn_cond.")
                moe_block.attn_cond.load_state_dict(
                    dense_block.attn_cond.state_dict(),
                    strict=True,
                )
            if moe_block.ffn_cond is not None:
                if dense_block.ffn_cond is None:
                    raise RuntimeError("Dense source block is missing ffn_cond.")
                moe_block.ffn_cond.load_state_dict(
                    dense_block.ffn_cond.state_dict(),
                    strict=True,
                )
            if not isinstance(moe_block.ffn, SparseMoE) or not isinstance(
                dense_block.ffn, SwiGLU
            ):
                raise RuntimeError(
                    "Expected SparseMoE target block and SwiGLU dense source block."
                )
            moe_block.ffn.copy_dense_weights_(dense_block.ffn)

        return self

    def count_parameters(self) -> tuple[int, int]:
        """Return total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable
