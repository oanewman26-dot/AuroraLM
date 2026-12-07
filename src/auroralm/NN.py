from __future__ import annotations

from typing import Literal, overload

import torch
import torch.nn as nn

from auroralm.config import AuroraLMConfig
from auroralm.experts import SparseMoEOutput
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

    def count_parameters(self) -> tuple[int, int]:
        """Return total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable
