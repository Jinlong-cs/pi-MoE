import dataclasses
import math
from typing import Literal

import flax.nnx as nnx
import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class LARMoeConfig:
    stage: Literal["stage1", "stage2", "stage3"] = "stage2"
    num_experts: int = 16
    latent_dim: int = 128
    hidden_dim: int = 512
    expert_rank: int = 64
    temperature_init: float = 1.0
    residual_scale_init: float = 1.0
    stage1_latent_weight: float = 1.0
    stage1_reconstruction_weight: float = 1.0
    flow_weight: float = 1.0
    entropy_weight: float = 1.0e-3
    load_balance_weight: float = 1.0e-2
    distance_consistency_weight: float = 0.0
    residual_l2_weight: float = 1.0e-4


class LARMoe(nnx.Module):
    def __init__(
        self,
        *,
        prefix_width: int,
        action_width: int,
        action_dim: int,
        action_horizon: int,
        config: LARMoeConfig,
        rngs: nnx.Rngs,
    ):
        self.config = config
        self.action_dim = action_dim
        self.action_horizon = action_horizon

        self.student_in = nnx.Linear(prefix_width, config.hidden_dim, rngs=rngs)
        self.student_out = nnx.Linear(config.hidden_dim, config.latent_dim, rngs=rngs)

        self.teacher_prefix_in = nnx.Linear(prefix_width, config.hidden_dim, rngs=rngs)
        self.teacher_action_in = nnx.Linear(action_dim, config.hidden_dim, rngs=rngs)
        self.teacher_out = nnx.Linear(2 * config.hidden_dim, config.latent_dim, rngs=rngs)

        self.reconstruction_in = nnx.Linear(config.latent_dim, config.hidden_dim, rngs=rngs)
        self.reconstruction_out = nnx.Linear(config.hidden_dim, action_horizon * action_dim, rngs=rngs)

        self.router_in = nnx.Linear(config.latent_dim, config.hidden_dim, rngs=rngs)
        self.router_out = nnx.Linear(
            config.hidden_dim,
            config.num_experts,
            kernel_init=nnx.initializers.zeros_init(),
            bias_init=nnx.initializers.zeros_init(),
            rngs=rngs,
        )

        down_key, _ = jax.random.split(rngs.params())
        down_scale = 1.0 / math.sqrt(action_width)
        self.expert_down = nnx.Param(
            jax.random.normal(down_key, (config.num_experts, action_width, config.expert_rank)) * down_scale
        )
        # Zero-init keeps the hybrid MoE as an exact dense-pi0.5 residual at startup.
        self.expert_up = nnx.Param(jnp.zeros((config.num_experts, config.expert_rank, action_dim), dtype=jnp.float32))
        self.residual_scale = nnx.Param(jnp.full((config.num_experts,), config.residual_scale_init, dtype=jnp.float32))

        temp = max(config.temperature_init, 1.0e-4)
        self.temperature_unconstrained = nnx.Param(jnp.asarray(math.log(math.expm1(temp)), dtype=jnp.float32))

    def pool_prefix(self, prefix_out, prefix_mask):
        mask = prefix_mask.astype(prefix_out.dtype)[..., None]
        denom = jnp.maximum(jnp.sum(mask, axis=1), 1.0)
        return jnp.sum(prefix_out * mask, axis=1) / denom

    def student_latent(self, prefix_out, prefix_mask):
        x = self.pool_prefix(prefix_out, prefix_mask)
        x = nnx.swish(self.student_in(x))
        return self.student_out(x)

    def teacher_latent(self, prefix_out, prefix_mask, actions):
        prefix = nnx.swish(self.teacher_prefix_in(self.pool_prefix(prefix_out, prefix_mask)))
        action_summary = jnp.mean(nnx.swish(self.teacher_action_in(actions)), axis=1)
        return self.teacher_out(jnp.concatenate([prefix, action_summary], axis=-1))

    def reconstruct_actions(self, latent):
        x = nnx.swish(self.reconstruction_in(latent))
        actions = self.reconstruction_out(x)
        return actions.reshape((actions.shape[0], self.action_horizon, self.action_dim))

    def temperature(self):
        return jax.nn.softplus(self.temperature_unconstrained.value) + 1.0e-4

    def route_probs(self, latent, *, freeze_router: bool = False):
        if freeze_router:
            latent = jax.lax.stop_gradient(latent)
        x = nnx.swish(self.router_in(latent))
        logits = self.router_out(x) / self.temperature()
        if freeze_router:
            logits = jax.lax.stop_gradient(logits)
        return jax.nn.softmax(logits, axis=-1)

    def action_residual_delta(self, action_tokens, route_probs):
        dtype = action_tokens.dtype
        down = self.expert_down.value.astype(dtype)
        up = self.expert_up.value.astype(dtype)
        scales = self.residual_scale.value.astype(dtype)
        expert_hidden = jnp.einsum("btd,edr->bter", action_tokens, down)
        expert_hidden = jax.nn.silu(expert_hidden)
        expert_delta = jnp.einsum("bter,era->btea", expert_hidden, up)
        return jnp.einsum("be,btea,e->bta", route_probs.astype(dtype), expert_delta, scales)

    def apply_action_residual(self, action_tokens, base_prediction, route_probs):
        delta = self.action_residual_delta(action_tokens, route_probs)
        return base_prediction + delta.astype(base_prediction.dtype)

    def routing_metrics(self, route_probs):
        probs = route_probs.astype(jnp.float32)
        usage = jnp.mean(probs, axis=0)
        entropy = -jnp.sum(probs * jnp.log(jnp.maximum(probs, 1.0e-8)), axis=-1)
        metrics = {
            "lar_route_entropy": jnp.mean(entropy),
            "lar_route_max_prob": jnp.mean(jnp.max(probs, axis=-1)),
            "lar_load_balance_loss": self.config.num_experts * jnp.sum(jnp.square(usage)),
            "lar_active_experts": jnp.sum(usage > (0.25 / self.config.num_experts)),
            "lar_temperature": self.temperature(),
        }
        metrics.update({f"lar_expert_usage_{i:02d}": usage[i] for i in range(self.config.num_experts)})
        return metrics

    def stage1_loss_and_metrics(self, prefix_out, prefix_mask, actions):
        student = self.student_latent(prefix_out, prefix_mask)
        teacher = self.teacher_latent(prefix_out, prefix_mask, actions)
        reconstruction = self.reconstruct_actions(teacher)
        latent_loss = jnp.mean(jnp.square(student - jax.lax.stop_gradient(teacher)))
        reconstruction_loss = jnp.mean(jnp.square(reconstruction - actions))
        loss = (
            self.config.stage1_latent_weight * latent_loss
            + self.config.stage1_reconstruction_weight * reconstruction_loss
        )
        return loss, {
            "lar_latent_loss": latent_loss,
            "lar_reconstruction_loss": reconstruction_loss,
        }

    def policy_aux_loss_and_metrics(self, prefix_out, prefix_mask, actions, route_probs):
        metrics = self.routing_metrics(route_probs)
        entropy_loss = -metrics["lar_route_entropy"]
        load_balance_loss = metrics["lar_load_balance_loss"]
        student = self.student_latent(prefix_out, prefix_mask)
        teacher = self.teacher_latent(prefix_out, prefix_mask, actions)
        distance_loss = jnp.mean(jnp.square(student - jax.lax.stop_gradient(teacher)))
        aux_loss = (
            self.config.entropy_weight * entropy_loss
            + self.config.load_balance_weight * load_balance_loss
            + self.config.distance_consistency_weight * distance_loss
        )
        metrics["lar_entropy_loss"] = entropy_loss
        metrics["lar_distance_consistency_loss"] = distance_loss
        return aux_loss, metrics
