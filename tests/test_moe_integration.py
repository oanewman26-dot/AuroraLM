import unittest
from dataclasses import replace

import torch

from auroralm.config import MOE_PILOT, PILOT, AuroraLMConfig
from auroralm.NN import AuroraLM
from auroralm.transformer_block import TransformerBlock


def tiny_config(*, num_experts):
    return AuroraLMConfig(
        name=f"moe_integration_{num_experts}",
        vocab_size=64,
        context_length=8,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=4,
        num_kv_heads=2,
        intermediate_size=24,
        state_size=4,
        state_hidden_dim=8,
        num_experts=num_experts,
        top_k_experts=2,
        expert_capacity_factor=0.5,
    )


class TestMoEIntegration(unittest.TestCase):
    def test_dense_model_keeps_logits_only_default_and_empty_telemetry(self):
        torch.manual_seed(30)
        config = tiny_config(num_experts=0)
        model = AuroraLM(config).eval()
        tokens = torch.randint(0, config.vocab_size, (2, 6))

        with torch.no_grad():
            default_logits = model(tokens)
            telemetry_logits, routing_outputs = model(
                tokens,
                return_routing=True,
            )

        self.assertTrue(torch.equal(default_logits, telemetry_logits))
        self.assertEqual(routing_outputs, ())

    def test_model_returns_per_layer_routing_telemetry_on_request(self):
        torch.manual_seed(31)
        config = tiny_config(num_experts=4)
        model = AuroraLM(config)
        tokens = torch.randint(0, config.vocab_size, (2, 6))
        state = torch.randn(2, config.source_state_dim)

        logits, routing_outputs = model(
            tokens,
            state,
            return_routing=True,
        )

        self.assertEqual(logits.shape, (2, 6, config.vocab_size))
        self.assertEqual(len(routing_outputs), config.num_layers)
        for output in routing_outputs:
            self.assertEqual(
                output.router.expert_indices.shape,
                (2, 6, config.top_k_experts),
            )
            self.assertEqual(output.dispatch.hidden_states.shape, (2, 6, 16))
            self.assertTrue(torch.all(output.dispatch.active_assignments.any(dim=-1)))

    def test_moe_preserves_zero_init_state_baseline(self):
        torch.manual_seed(32)
        config = tiny_config(num_experts=4)
        model = AuroraLM(config).eval()
        tokens = torch.randint(0, config.vocab_size, (2, 6))
        state = torch.randn(2, config.source_state_dim)

        with torch.no_grad():
            without_state = model(tokens, None)
            with_state = model(tokens, state)

        self.assertTrue(torch.equal(without_state, with_state))

    def test_moe_capacity_decisions_do_not_leak_future_tokens(self):
        torch.manual_seed(33)
        config = tiny_config(num_experts=4)
        model = AuroraLM(config).eval()
        tokens = torch.randint(0, config.vocab_size, (2, 8))
        state = torch.randn(2, config.source_state_dim)

        with torch.no_grad():
            full_logits = model(tokens, state)
            prefix_logits = model(tokens[:, :4], state)

        self.assertTrue(
            torch.allclose(
                full_logits[:, :4],
                prefix_logits,
                atol=1e-6,
            )
        )

    def test_cloned_experts_preserve_dense_transformer_block(self):
        torch.manual_seed(34)
        dense_config = tiny_config(num_experts=0)
        moe_config = tiny_config(num_experts=4)
        dense_block = TransformerBlock(dense_config).eval()
        moe_block = TransformerBlock(moe_config).eval()

        moe_block.attn_norm.load_state_dict(dense_block.attn_norm.state_dict())
        moe_block.ffn_norm.load_state_dict(dense_block.ffn_norm.state_dict())
        moe_block.attn.load_state_dict(dense_block.attn.state_dict())
        moe_block.attn_cond.load_state_dict(dense_block.attn_cond.state_dict())
        moe_block.ffn_cond.load_state_dict(dense_block.ffn_cond.state_dict())
        moe_block.ffn.copy_dense_weights_(dense_block.ffn)

        hidden = torch.randn(2, 6, dense_config.hidden_size)
        state_latent = torch.randn(2, dense_config.state_size)
        routing_prior = torch.randn(2, moe_config.num_experts)

        with torch.no_grad():
            dense_output = dense_block(hidden, state_latent)
            moe_output = moe_block(
                hidden,
                state_latent,
                routing_prior,
            )

        self.assertTrue(torch.allclose(dense_output, moe_output, atol=1e-6))

    def test_moe_parameter_estimate_matches_model(self):
        config = tiny_config(num_experts=4)
        model = AuroraLM(config)
        actual = sum(parameter.numel() for parameter in model.parameters())

        self.assertEqual(actual, config.estimated_params())

    def test_transformer_block_plumbs_and_validates_state_prior_scale(self):
        torch.manual_seed(35)
        zero_config = tiny_config(num_experts=4)
        scaled_config = replace(zero_config, state_prior_scale=0.35)
        zero_model = AuroraLM(zero_config).eval()
        scaled_model = AuroraLM(scaled_config).eval()

        for block in zero_model.blocks:
            self.assertEqual(block.ffn.router.state_prior_scale, 0.0)
        for block in scaled_model.blocks:
            self.assertEqual(block.ffn.router.state_prior_scale, 0.35)

        tokens = torch.randint(0, scaled_config.vocab_size, (2, 6))
        state = torch.ones(2, scaled_config.source_state_dim) * 0.5
        with torch.no_grad():
            _, zero_routing = zero_model(tokens, state, return_routing=True)
            _, scaled_routing = scaled_model(tokens, state, return_routing=True)

        for output in zero_routing:
            self.assertEqual(float(output.router.state_bias.abs().max()), 0.0)
        for output in scaled_routing:
            max_bias = float(output.router.state_bias.abs().max())
            self.assertGreater(max_bias, 0.0)
            self.assertLessEqual(max_bias, 0.35 + 1e-6)

        for bad_scale in (-0.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                TransformerBlock(replace(zero_config, state_prior_scale=bad_scale))

    def test_full_model_upcycle_from_dense_preserves_step_zero_logits(self):
        torch.manual_seed(36)
        dense_model = AuroraLM(PILOT).eval()
        # Give state_head and block AdaLN conditioners non-zero converged weights so
        # step-0 equivalence exercises the full conditioned path rather than zeros.
        with torch.no_grad():
            assert dense_model.state_encoder is not None
            dense_model.state_encoder.state_head.weight.normal_(mean=0.0, std=0.05)
            dense_model.state_encoder.state_head.bias.normal_(mean=0.0, std=0.02)
            for dense_block in dense_model.blocks:
                dense_block.attn_cond.mlp[-1].weight.normal_(mean=0.0, std=0.03)
                dense_block.attn_cond.mlp[-1].bias.normal_(mean=0.0, std=0.01)
                dense_block.ffn_cond.mlp[-1].weight.normal_(mean=0.0, std=0.03)
                dense_block.ffn_cond.mlp[-1].bias.normal_(mean=0.0, std=0.01)

        moe_config = replace(MOE_PILOT, state_prior_scale=0.15)
        moe_model = AuroraLM(moe_config).eval()
        assert moe_model.state_encoder is not None
        assert moe_model.state_encoder.routing_head is not None
        initial_routing_head = (
            moe_model.state_encoder.routing_head.weight.detach().clone()
        )
        initial_token_routers = [
            block.ffn.router.token_router.weight.detach().clone()
            for block in moe_model.blocks
        ]

        rng_before = torch.get_rng_state()
        returned = moe_model.upcycle_from_dense_state_dict_(dense_model.state_dict())
        rng_after = torch.get_rng_state()

        self.assertIs(returned, moe_model)
        self.assertTrue(torch.equal(rng_before, rng_after))
        self.assertTrue(
            torch.equal(
                initial_routing_head,
                moe_model.state_encoder.routing_head.weight,
            )
        )
        for expected_router, block in zip(initial_token_routers, moe_model.blocks):
            self.assertTrue(
                torch.equal(expected_router, block.ffn.router.token_router.weight)
            )

        tokens = torch.randint(0, PILOT.vocab_size, (2, 12))
        aurora_state = torch.rand(2, PILOT.source_state_dim)
        regulators = torch.rand(2, PILOT.regulator_dim)

        with torch.no_grad():
            dense_uncond = dense_model(tokens, None)
            moe_uncond = moe_model(tokens, None)
            dense_state_only = dense_model(tokens, aurora_state)
            moe_state_only = moe_model(tokens, aurora_state)
            dense_full = dense_model(tokens, aurora_state, regulators)
            moe_full, routing_outputs = moe_model(
                tokens,
                aurora_state,
                regulators,
                return_routing=True,
            )

        self.assertTrue(torch.allclose(dense_uncond, moe_uncond, atol=1e-6))
        self.assertTrue(torch.allclose(dense_state_only, moe_state_only, atol=1e-6))
        self.assertTrue(torch.allclose(dense_full, moe_full, atol=1e-6))
        self.assertEqual(len(routing_outputs), MOE_PILOT.num_layers)
        self.assertTrue(
            any(
                float(out.router.state_bias.abs().max()) > 0.0
                for out in routing_outputs
            )
        )

    def test_upcycle_from_dense_rejects_invalid_targets_and_corrupted_sources(self):
        dense_model = AuroraLM(tiny_config(num_experts=0))
        moe_model = AuroraLM(tiny_config(num_experts=4))

        with self.assertRaisesRegex(ValueError, "requires an MoE target model"):
            dense_model.upcycle_from_dense_state_dict_(dense_model.state_dict())

        with self.assertRaises(RuntimeError):
            moe_model.upcycle_from_dense_state_dict_(moe_model.state_dict())

        missing_key_state = dict(dense_model.state_dict())
        missing_key_state.pop("blocks.0.ffn.gate.weight")
        with self.assertRaises(RuntimeError):
            moe_model.upcycle_from_dense_state_dict_(missing_key_state)


if __name__ == "__main__":
    unittest.main()
