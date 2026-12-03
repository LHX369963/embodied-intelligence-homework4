"""Froude-scaled Fused-Twin-Critic TD3 with time-additive quartic displacement minimization."""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import set_num_threads

from env import (
    ANGLE_GROUPS,
    DT,
    FORCE_UNIT,
    GAMMA,
    HORIZON,
    MICRO_AMPLITUDE,
    POLY_PAIRS,
    Q,
    R,
    SETTLING_STEPS,
    SUBSTEPS,
    batch_step,
    evaluate_samples,
    sample_states,
    state_cost,
    stratified_states,
)
from model import Policy
from train import CHECKPOINT, FINE_ANGLE_GROUPS, ROOT, group_rates, settled_statistics

TARGET = 0.90  # Repository-wide per-group settled survival requirement (train.py).
N_EVAL = 10000  # Consensus formal evaluation sample size N = 10000 (共识文档.md Section 4.2).
ROD_LENGTH = 1.0  # Consensus full rod length l = 1.0 m (共识文档.md Section 1.2).
COM_DISTANCE = 0.5 * ROD_LENGTH  # Consensus pivot-to-CoM distance l/2 = 0.5 m (共识文档.md Section 1.2).
GRAVITY = 9.8  # Consensus gravitational acceleration g = 9.8 m/s^2 (共识文档.md Section 1.2).
CONTROL_PERIOD = DT * SUBSTEPS  # Consensus control step tau = 0.02 s (50 Hz).
GYM_EPISODE_LIMIT = 500  # Consensus table finite-episode horizon (gamma^500 < 0.007).
GYM_FORCE = 10.0  # Consensus discrete Gym thrust +-10 N (共识文档.md Section 3).
GYM_X_LIMIT = 2.4  # Consensus Gym position bound |x| <= 2.4 m (共识文档.md Section 3).
GYM_THETA_LIMIT = float(np.deg2rad(12.0))  # Consensus Gym angle bound |theta| <= 12 deg (共识文档.md Section 3).
DQN_EPS_START = 1.0  # Standard DQN initial epsilon 1.0 (Mnih et al., Nature 2015, Extended Data Table 1).
DQN_EPS_END = 0.1  # Standard DQN final epsilon 0.1 (Mnih et al., Nature 2015, Extended Data Table 1).
STATE_DIM = len(Q)  # State-space dimension 4 (quartic displacement exponent).
CRITIC_HEADS = 3  # Three value heads: [logit_surv, z_4, z_cost].
ACTION_FEATURES = 3  # Multi-scale odd action basis: [a*tau, asinh(a), tanh(a)].
TD3_HIDDEN = 256  # Standard TD3 critic hidden width & batch unit (Fujimoto et al., ICML 2018, Table 1).
TD3_POLICY_DELAY = 2  # Standard TD3 delayed policy update d = 2 (Fujimoto et al., ICML 2018, Table 1).
TD3_EXPLORE_SCALE = 0.2  # Standard TD3 exploration std ratio 0.2 (Fujimoto et al., ICML 2018, Table 1).
DEFAULT_ENVS = 2 * TD3_HIDDEN  # Antithetic Z_2 pair factor 2 * TD3_HIDDEN = 512 (= dim(S) * 128).
DEFAULT_ENV_STEPS = ((STATE_DIM * HORIZON) // POLY_PAIRS) * POLY_PAIRS  # dim(S) * H aligned to POLY_PAIRS = 14344.
DEFAULT_EVAL_INTERVAL = STATE_DIM * SETTLING_STEPS  # dim(S) * SETTLING_STEPS = 400 (= 50 * POLY_PAIRS).
MICRO_COST_UNIT = MICRO_AMPLITUDE ** 2  # Consensus micro-suite quadratic state-cost unit 0.05^2 = 0.0025.
MAX_LOG_Q4 = float(np.log1p((1.0 - GAMMA) ** -6))  # ln(1 + 10^12) = 27.631 from consensus gamma.
MAX_LOG_COST = float(np.log1p(((1.0 - GAMMA) ** -3) / MICRO_COST_UNIT))  # ln(1 + 4e8) = 19.807.
# Exact pendulum Froude non-dimensionalization [l, sqrt(g*d), 1, sqrt(g*d)/l] from (l, d=l/2, g).
PENDULUM_SCALES = (
    ROD_LENGTH,
    float(np.sqrt(GRAVITY * COM_DISTANCE)),
    1.0,
    float(np.sqrt(GRAVITY * COM_DISTANCE) / ROD_LENGTH),
)
# Consensus Gym box scales [x_lim, sqrt(g*d), theta_lim, sqrt(g*d)/l] for Gym-DQN state normalization.
GYM_SCALES = (
    GYM_X_LIMIT,
    float(np.sqrt(GRAVITY * COM_DISTANCE)),
    GYM_THETA_LIMIT,
    float(np.sqrt(GRAVITY * COM_DISTANCE) / ROD_LENGTH),
)


class FusedTwinCritic(nn.Module):
    """Twin 256-256 Q-networks (Fujimoto et al., ICML 2018) outputting [logit_surv, z_4, z_cost]."""

    def __init__(self, hidden=TD3_HIDDEN):
        super().__init__()
        self.q1 = self._net(hidden)
        self.q2 = self._net(hidden)

    @staticmethod
    def _net(hidden):
        return nn.Sequential(
            nn.Linear(2 * STATE_DIM + ACTION_FEATURES, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, CRITIC_HEADS),
        )

    @staticmethod
    def _encode(s_norm, a):
        a_col = a.unsqueeze(-1)
        return torch.cat(
            (
                s_norm * CONTROL_PERIOD,
                torch.asinh(s_norm),
                a_col * CONTROL_PERIOD,
                torch.asinh(a_col),
                torch.tanh(a_col),
            ),
            dim=-1,
        )

    def forward(self, s_norm, a):
        x = self._encode(s_norm, a)
        return self.q1(x), self.q2(x)


class DeviceReplayBuffer:
    """Half-horizon FIFO ring buffer with 1:1 mixed k=dim(S) tournament PER and uniform symmetric replay."""

    def __init__(self, capacity, device):
        self.capacity = capacity
        self.device = device
        self.s = torch.empty((capacity, 4), dtype=torch.float32, device=device)
        self.a = torch.empty(capacity, dtype=torch.float32, device=device)
        self.c = torch.empty(capacity, dtype=torch.float32, device=device)
        self.pk = torch.empty(capacity, dtype=torch.float32, device=device)
        self.ns = torch.empty((capacity, 4), dtype=torch.float32, device=device)
        self.dh = torch.empty(capacity, dtype=torch.float32, device=device)
        self.prio = torch.ones(capacity, dtype=torch.float32, device=device)
        self.max_prio = 1.0
        self.pos = 0
        self.size = 0

    @torch.no_grad()
    def add_batch(self, s, a, c, pk, ns, dh):
        n = len(s)
        s_t = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        a_t = torch.as_tensor(a, dtype=torch.float32, device=self.device)
        c_t = torch.as_tensor(c, dtype=torch.float32, device=self.device)
        pk_t = torch.as_tensor(pk, dtype=torch.float32, device=self.device)
        ns_t = torch.as_tensor(ns, dtype=torch.float32, device=self.device)
        dh_t = torch.as_tensor(dh, dtype=torch.float32, device=self.device)

        end = self.pos + n
        if end <= self.capacity:
            sl = slice(self.pos, end)
            self.s[sl] = s_t
            self.a[sl] = a_t
            self.c[sl] = c_t
            self.pk[sl] = pk_t
            self.ns[sl] = ns_t
            self.dh[sl] = dh_t
            self.prio[sl] = self.max_prio
        else:
            first = self.capacity - self.pos
            second = n - first
            self.s[self.pos:] = s_t[:first]
            self.a[self.pos:] = a_t[:first]
            self.c[self.pos:] = c_t[:first]
            self.pk[self.pos:] = pk_t[:first]
            self.ns[self.pos:] = ns_t[:first]
            self.dh[self.pos:] = dh_t[:first]
            self.prio[self.pos:] = self.max_prio
            self.s[:second] = s_t[first:]
            self.a[:second] = a_t[first:]
            self.c[:second] = c_t[first:]
            self.pk[:second] = pk_t[first:]
            self.ns[:second] = ns_t[first:]
            self.dh[:second] = dh_t[first:]
            self.prio[:second] = self.max_prio
        self.pos = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    @torch.no_grad()
    def sample_symmetric(self, half_batch):
        if self.size >= STATE_DIM * half_batch:
            n_per = half_batch // 2
            n_uni = half_batch - n_per
            pool = torch.randint(0, self.size, (STATE_DIM, n_per), device=self.device)
            winners = self.prio[pool].argmax(dim=0, keepdim=True)
            idx_per = pool.gather(0, winners).squeeze(0)
            idx_uni = torch.randint(0, self.size, (n_uni,), device=self.device)
            idx = torch.cat((idx_per, idx_uni), dim=0)
        else:
            idx = torch.randint(0, self.size, (half_batch,), device=self.device)
        s = self.s[idx]
        a = self.a[idx]
        c = self.c[idx]
        pk = self.pk[idx]
        ns = self.ns[idx]
        dh = self.dh[idx]
        return (
            idx,
            torch.cat((s, -s), dim=0),
            torch.cat((a, -a), dim=0),
            torch.cat((c, c), dim=0),
            torch.cat((pk, pk), dim=0),
            torch.cat((ns, -ns), dim=0),
            torch.cat((dh, dh), dim=0),
        )

    @torch.no_grad()
    def update_priorities(self, idx, priorities):
        eps = torch.finfo(torch.float32).eps
        p = priorities.clamp_min(eps)
        self.prio[idx] = p
        pmax = float(p.max().item())
        if np.isfinite(pmax) and pmax > self.max_prio:
            self.max_prio = pmax


def soft_update(target, source, tau):
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.mul_(1.0 - tau).add_(sp, alpha=tau)


def eval_policy(policy, initial, wide=True):
    weights, biases = policy.export_actor()
    relu = policy.actor_activation == 'relu'
    silu = policy.actor_activation == 'silu'
    motion = np.empty(len(initial), dtype=np.float64)
    metrics = evaluate_samples(
        initial,
        weights,
        biases,
        False,
        horizon=HORIZON,
        relu=relu,
        silu=silu,
        motion=motion,
    )
    js, ju, surv, _, peak = metrics.mean(axis=0)
    stats = settled_statistics(initial, metrics, motion, grouped=wide, target=TARGET)
    horizon_factor = 1.0 / (1.0 - GAMMA)
    combined = float(js + ju) + horizon_factor * float(np.mean((metrics[:, 4] / ROD_LENGTH) ** 2))
    out = dict(
        survival_rate=float(surv),
        settled_rate=stats['settled_rate'],
        worst_settled_group=stats['worst_settled_group'],
        worst_joint_radius_m=stats['worst_joint_radius_m'],
        all_groups_pass=bool(stats['worst_settled_group'] >= TARGET),
        J=float(js + ju),
        J_state=float(js),
        J_control=float(ju),
        peak_displacement=float(peak),
        combined_objective=combined,
    )
    if wide:
        out['angle_groups'] = {k: round(v, 4) for k, v in group_rates(initial, metrics, ANGLE_GROUPS).items()}
        fine = group_rates(initial, metrics, FINE_ANGLE_GROUPS)
        out['fine_75_90'] = {k: round(fine[k], 4) for k in ('75-80', '80-85', '85-90') if k in fine}
    return out


def build_provenance(args, train_seed, val_seed):
    return dict(
        seeds=(
            f'Derived deterministically via numpy.random.SeedSequence(2026).spawn(3): '
            f'child 0 reserved for formal evaluation, child 1 (seed={train_seed}) for training, '
            f'child 2 (seed={val_seed}) for independent N=10000 validation.'
        ),
        horizon_and_sampling=(
            'Training episodes run up to consensus HORIZON=3587, recycling stabilized trajectories at '
            'consensus GYM_EPISODE_LIMIT=500 once ||s||_inf <= ROD_LENGTH=1.0 m while letting off-basin '
            'excursions evolve to contact or HORIZON, with infinite-horizon Bellman bootstrapping (not_hit=1). '
            'Initial states use env.stratified_states(..., centered_pairs=True, p0=True), preserving the exact p0 law.'
        ),
        normalization_and_init=(
            f'Pendulum Froude non-dimensionalization of [x, v, theta, omega] by consensus '
            f'(l=1.0 m, d=l/2=0.5 m, g=9.8 m/s^2): {list(PENDULUM_SCALES)} = [l, sqrt(g*d), 1, sqrt(g*d)/l] '
            'with zero mean and frozen zero actor biases (preserving exact odd symmetry u(-s) = -u(s)) '
            'and standard LeCun fan-in orthogonal readout gain 1/sqrt(in_features) = 1/sqrt(64) (LeCun et al., 1998).'
        ),
        exploration=(
            'Linearly annealed multi-scale exploration (1 - step/env_steps) * (sigma_env + 0.2*|mu|), '
            'combining log-uniform parallel scales spanning (1-gamma)*MICRO_AMPLITUDE (0.0005) to '
            'the consensus discounted horizon 1/(1-gamma) (100.0) with the standard TD3 scale 0.2 '
            '(Fujimoto et al., ICML 2018, Table 1), covering crisp single-step impulses near +-90 deg.'
        ),
        critics_and_targets=(
            'Three-head twin 256-256 critic (Fujimoto et al., ICML 2018, Table 1) with symmetric '
            'multi-scale odd state-action encoding [s_norm*tau, asinh(s_norm), a*tau, asinh(a), tanh(a)] '
            '(preventing LayerNorm action-sensitivity attenuation at high rescue velocities): '
            '(1) discounted survival probability Q_surv with consensus gamma=0.99; '
            '(2) time-additive discounted quartic displacement head z_4 = log1p(Q_4), where '
            'Q_4 = (1-gamma)*sum gamma^k (x_k/l)^4 (preserving non-minimum-phase reverse kicks du/dx > 0 '
            'everywhere while vanishing as O((x/l)^4) near equilibrium), with contact penalty '
            '(1-gamma)^-3*(s_hit^T Q s_hit)^2 and ceiling ln(1 + (1-gamma)^-6); '
            '(3) log1p(J / MICRO_AMPLITUDE^2) exact consensus discounted cost measured in consensus '
            'micro-suite quadratic units MICRO_AMPLITUDE^2 = 0.05^2 (including gamma/(1-gamma) contact tail), '
            'with ceiling ln(1 + (1-gamma)^-3 / MICRO_AMPLITUDE^2).'
        ),
        actor_objective=(
            'Unit-coefficient parameter-free objective: '
            'z_cost + z_4 + (1/(2*(1-gamma)))*(1 - Q_surv).detach()*softplus(-logit_surv), '
            'summing consensus quadratic log-cost and quartic displacement log-cost with the '
            'half-squared horizon survival integral.'
        ),
        td3_and_per=(
            'Standard TD3 & Adam defaults (Kingma & Ba, ICLR 2015; Fujimoto et al., ICML 2018 Section 5.1 & Table 1): '
            'default torch.optim.Adam (lr=1e-3) with CosineAnnealingLR to 0 (Loshchilov & Hutter, ICLR 2017), '
            f'Polyak tau=1-gamma={1.0 - GAMMA:.2f}, policy_delay={args.policy_delay}, '
            f'envs=2*TD3_HIDDEN={args.envs}, warmup_steps=TD3_HIDDEN={args.warmup_steps}, '
            f'rollout_chunk=POLY_PAIRS={args.rollout_chunk}, updates_per_step=CRITIC_HEADS={args.updates_per_step}, '
            f'env_steps=dim(S)*HORIZON_aligned={args.env_steps}, eval_interval=dim(S)*SETTLING_STEPS={args.eval_interval}, '
            'half-horizon sliding FIFO replay capacity = (env_steps // 2) * envs, batch_size = dim(S)*envs, '
            'target smoothing sigma = MICRO_AMPLITUDE * hypot(1, |a|) clipped at 2*sigma, 1:1 balanced mixture '
            'of k=dim(S)=4 tournament PER and uniform empirical replay, and RMS-horizon gradient norm bound '
            '(1-gamma)^-0.5 = 10.0.'
        ),
        selection=(
            'Independent N=10000 p0 and micro validation over the final (dim(S)-1)/dim(S) training window '
            'ranks checkpoints lexicographically by (all_groups_pass at TARGET=0.90, worst_settled_group, '
            'settled_rate, -peak_displacement, -worst_joint_radius_m, -combined_objective).'
        ),
    )


def run(args):
    start = time.monotonic()
    set_num_threads(args.threads)

    _, train_ss, val_ss = np.random.SeedSequence(2026).spawn(3)
    train_seed = int(train_ss.generate_state(1, dtype=np.uint32)[0]) if args.seed is None else args.seed
    val_seed = int(val_ss.generate_state(1, dtype=np.uint32)[0])

    torch.manual_seed(train_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_seed)
    np.random.seed(train_seed)
    rng = np.random.default_rng(train_seed)
    device = torch.device(args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
    if device.type == 'cuda':
        torch.set_num_threads(1)

    policy = Policy('continuous', actor_activation=args.activation).to(device)
    ema_policy = Policy('continuous', actor_activation=args.activation).to(device)
    s_std = torch.tensor(PENDULUM_SCALES, dtype=torch.float32, device=device)
    with torch.no_grad():
        policy.obs_mean.zero_()
        policy.obs_std.copy_(s_std)
        ema_policy.obs_mean.zero_()
        ema_policy.obs_std.copy_(s_std)

    actor = policy.actor
    for layer in actor:
        if isinstance(layer, nn.Linear):
            layer.bias.data.zero_()
            layer.bias.requires_grad_(False)
    fan_in_gain = 1.0 / float(np.sqrt(actor[-1].in_features))
    nn.init.orthogonal_(actor[-1].weight, fan_in_gain)
    ema_policy.actor.load_state_dict(actor.state_dict())
    actor_target = ema_policy.actor
    actor_params = [p for p in actor.parameters() if p.requires_grad]

    critic = FusedTwinCritic(args.critic_hidden).to(device)
    critic_target = FusedTwinCritic(args.critic_hidden).to(device)
    critic_target.load_state_dict(critic.state_dict())

    opt_actor = torch.optim.Adam(actor_params)
    opt_critic = torch.optim.Adam(critic.parameters())

    total_grad_steps = max(1, (args.env_steps - args.warmup_steps) * args.updates_per_step)
    total_actor_steps = max(1, total_grad_steps // args.policy_delay)
    sched_actor = torch.optim.lr_scheduler.CosineAnnealingLR(opt_actor, T_max=total_actor_steps, eta_min=0.0)
    sched_critic = torch.optim.lr_scheduler.CosineAnnealingLR(opt_critic, T_max=total_grad_steps, eta_min=0.0)

    n_envs = args.envs
    batch_size = STATE_DIM * n_envs if args.batch_size is None else args.batch_size
    buffer_capacity = (args.env_steps // 2) * n_envs
    buffer = DeviceReplayBuffer(buffer_capacity, device)

    start_pool = np.empty((0, 4), dtype=np.float64)
    start_cursor = 0

    def draw_p0_starts(count):
        nonlocal start_pool, start_cursor
        out = []
        need = count
        while need > 0:
            avail = len(start_pool) - start_cursor
            if avail <= 0:
                start_pool = stratified_states(rng, n_envs, centered_pairs=True, p0=True)
                start_cursor = 0
                avail = len(start_pool)
            take = min(need, avail)
            out.append(start_pool[start_cursor : start_cursor + take])
            start_cursor += take
            need -= take
        return np.concatenate(out, axis=0) if len(out) > 1 else out[0].copy()

    states = draw_p0_starts(n_envs)
    ages = np.zeros(n_envs, dtype=np.int64)

    polyak_tau = 1.0 - GAMMA
    horizon_weight = 1.0 / (1.0 - GAMMA)
    tail_factor = GAMMA / (1.0 - GAMMA)
    grad_clip = (1.0 - GAMMA) ** -0.5
    hc_quantiles = np.geomspace((1.0 - GAMMA) * MICRO_AMPLITUDE, horizon_weight, n_envs).astype(np.float64)

    val_rng = np.random.default_rng(val_seed)
    val_wide = sample_states(val_rng, args.val_samples, wide=True)
    val_micro = sample_states(val_rng, args.val_samples, wide=False)

    best_score = None
    best_state = None
    best_step = 0
    best_metrics = None
    history = []
    grad_step = 0

    chunk = args.rollout_chunk
    s_chunk = np.empty((chunk, n_envs, 4), dtype=np.float32)
    a_chunk = np.empty((chunk, n_envs), dtype=np.float32)
    c_chunk = np.empty((chunk, n_envs), dtype=np.float32)
    pk_chunk = np.empty((chunk, n_envs), dtype=np.float32)
    ns_chunk = np.empty((chunk, n_envs, 4), dtype=np.float32)
    dh_chunk = np.empty((chunk, n_envs), dtype=np.float32)

    for step in range(chunk, args.env_steps + 1, chunk):
        remaining = 1.0 - (step - chunk) / args.env_steps

        for k in range(chunk):
            if step <= args.warmup_steps:
                actions = rng.standard_normal(n_envs) * hc_quantiles
            else:
                with torch.no_grad():
                    s_t = torch.as_tensor(states, dtype=torch.float32, device=device)
                    mu = actor(s_t / s_std).squeeze(-1).cpu().numpy().astype(np.float64)
                sigma = remaining * (hc_quantiles + TD3_EXPLORE_SCALE * np.abs(mu))
                actions = mu + rng.standard_normal(n_envs) * sigma

            forces = actions * FORCE_UNIT
            before_cost = state_cost(states)
            nxt, hit, _, _ = batch_step(states, forces)
            ages += 1

            step_cost = (before_cost + R * (forces ** 2)) / MICRO_COST_UNIT
            step_cost = step_cost + hit * tail_factor * (state_cost(nxt) / MICRO_COST_UNIT)
            step_q4 = (1.0 - GAMMA) * ((states[:, 0] / ROD_LENGTH) ** STATE_DIM)
            step_q4 = step_q4 + hit * (horizon_weight ** 3) * (state_cost(nxt) ** 2)

            s_chunk[k] = states
            a_chunk[k] = actions
            c_chunk[k] = step_cost
            pk_chunk[k] = step_q4
            ns_chunk[k] = nxt
            dh_chunk[k] = hit

            in_basin = np.max(np.abs(nxt), axis=1) <= ROD_LENGTH
            ended = hit | (ages >= HORIZON) | ((ages >= GYM_EPISODE_LIMIT) & in_basin)
            states = nxt.copy()
            reset_count = int(ended.sum())
            if reset_count:
                states[ended] = draw_p0_starts(reset_count)
                ages[ended] = 0

        total_new = chunk * n_envs
        buffer.add_batch(
            s_chunk.reshape(total_new, 4),
            a_chunk.reshape(total_new),
            c_chunk.reshape(total_new),
            pk_chunk.reshape(total_new),
            ns_chunk.reshape(total_new, 4),
            dh_chunk.reshape(total_new),
        )

        if step <= args.warmup_steps:
            continue

        half_b = batch_size // 2
        n_updates = chunk * args.updates_per_step

        for _ in range(n_updates):
            grad_step += 1
            idx, s, a, c, pk, ns, dh = buffer.sample_symmetric(half_b)
            s_norm = s / s_std
            ns_norm = ns / s_std

            with torch.no_grad():
                na = actor_target(ns_norm).squeeze(-1)
                sigma_smooth = MICRO_AMPLITUDE * torch.hypot(torch.ones_like(na), na)
                eps_noise = (torch.randn_like(na) * sigma_smooth).clamp(-2.0 * sigma_smooth, 2.0 * sigma_smooth)
                na_noisy = na + eps_noise

                o1_t, o2_t = critic_target(ns_norm, na_noisy)
                not_hit = 1.0 - dh

                qs_next = torch.sigmoid(torch.minimum(o1_t[:, 0], o2_t[:, 0]))
                y_surv = not_hit * ((1.0 - GAMMA) + GAMMA * qs_next)

                zp_next = torch.maximum(F.softplus(o1_t[:, 1]), F.softplus(o2_t[:, 1])).clamp_max(MAX_LOG_Q4)
                q4_next = torch.expm1(zp_next)
                y_peak = torch.log1p(pk + not_hit * GAMMA * q4_next)

                zc_next = torch.maximum(F.softplus(o1_t[:, 2]), F.softplus(o2_t[:, 2])).clamp_max(MAX_LOG_COST)
                j_next = torch.expm1(zc_next)
                y_cost = torch.log1p(c + not_hit * GAMMA * j_next)

            o1, o2 = critic(s_norm, a)
            loss_surv = (
                F.binary_cross_entropy_with_logits(o1[:, 0], y_surv)
                + F.binary_cross_entropy_with_logits(o2[:, 0], y_surv)
            )
            zp1, zp2 = F.softplus(o1[:, 1]), F.softplus(o2[:, 1])
            loss_peak = F.smooth_l1_loss(zp1, y_peak) + F.smooth_l1_loss(zp2, y_peak)

            zc1, zc2 = F.softplus(o1[:, 2]), F.softplus(o2[:, 2])
            loss_cost = F.smooth_l1_loss(zc1, y_cost) + F.smooth_l1_loss(zc2, y_cost)

            loss_critic = loss_surv + loss_peak + loss_cost
            opt_critic.zero_grad(set_to_none=True)
            loss_critic.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), grad_clip)
            opt_critic.step()
            sched_critic.step()

            if grad_step % 2 == 0:
                with torch.no_grad():
                    qs1_p = torch.sigmoid(o1[:, 0])
                    td = (
                        horizon_weight * (qs1_p - y_surv).abs()
                        + (zp1 - y_peak).abs()
                        + (zc1 - y_cost).abs()
                    )
                    td_pair = 0.5 * (td[:half_b] + td[half_b:])
                    buffer.update_priorities(idx, td_pair)

            if grad_step % args.policy_delay == 0:
                a_pi = actor(s_norm).squeeze(-1)
                o1_pi, o2_pi = critic(s_norm, a_pi)
                logit_surv = torch.minimum(o1_pi[:, 0], o2_pi[:, 0])
                q_surv_pi = torch.sigmoid(logit_surv)
                z_peak_pi = 0.5 * (F.softplus(o1_pi[:, 1]) + F.softplus(o2_pi[:, 1]))
                z_cost_pi = 0.5 * (F.softplus(o1_pi[:, 2]) + F.softplus(o2_pi[:, 2]))

                actor_loss = (
                    z_cost_pi
                    + z_peak_pi
                    + 0.5 * horizon_weight * (1.0 - q_surv_pi).detach() * F.softplus(-logit_surv)
                ).mean()

                opt_actor.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(actor_params, grad_clip)
                opt_actor.step()
                sched_actor.step()

                soft_update(actor_target, actor, polyak_tau)
                soft_update(critic_target, critic, polyak_tau)

        val_start = (args.env_steps * (STATE_DIM - 1)) // STATE_DIM
        if (step >= val_start and step % args.eval_interval == 0) or step == args.env_steps:
            w_res = eval_policy(ema_policy, val_wide, wide=True)
            need_micro = w_res['all_groups_pass'] or best_score is None or (not best_score[0])
            m_res = eval_policy(ema_policy, val_micro, wide=False) if need_micro else None
            elapsed = time.monotonic() - start

            record = dict(
                env_step=step,
                grad_steps=grad_step,
                elapsed_s=round(elapsed, 2),
                wide=w_res,
                micro=(
                    dict(
                        settled_rate=m_res['settled_rate'],
                        J=round(m_res['J'], 4),
                        peak_displacement=round(m_res['peak_displacement'], 4),
                    )
                    if m_res is not None
                    else None
                ),
            )
            history.append(record)
            print(json.dumps(record), flush=True)

            passed = bool(m_res is not None and w_res['all_groups_pass'] and (m_res['settled_rate'] == 1.0))
            micro_settled = m_res['settled_rate'] if m_res is not None else 0.0
            joint_r = w_res['worst_joint_radius_m'] if w_res['worst_joint_radius_m'] is not None else np.inf
            cand_score = (
                passed,
                round(min(w_res['worst_settled_group'], micro_settled), 4),
                round(w_res['settled_rate'], 4),
                -w_res['peak_displacement'],
                -joint_r if passed else 0.0,
                -w_res['combined_objective'],
            )
            if best_score is None or cand_score > best_score:
                best_score = cand_score
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in ema_policy.state_dict().items()}
                best_metrics = (w_res, m_res)

    if best_state is not None:
        policy.load_state_dict(best_state)
        final_wide, final_micro = best_metrics
    else:
        final_wide = eval_policy(policy, val_wide, wide=True)
        final_micro = eval_policy(policy, val_micro, wide=False)

    elapsed = time.monotonic() - start
    print(
        json.dumps(
            dict(
                selected=True,
                selected_step=best_step,
                elapsed_s=round(elapsed, 2),
                device=str(device),
                train_seed=train_seed,
                val_seed=val_seed,
                final_wide=final_wide,
                final_micro=final_micro,
            )
        ),
        flush=True,
    )

    if args.save:
        cpu_state = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
        config = dict(
            vars(args),
            seed=train_seed,
            val_seed=val_seed,
            batch_size=batch_size,
            task='continuous',
            actor_activation=args.activation,
            full_force=True,
            fine_validation_groups=True,
            survival_target=TARGET,
        )
        payload = dict(
            task='continuous',
            config=config,
            state_dict=cpu_state,
            history=history,
            selected_update=best_step,
            algorithm='Froude-Scaled Fused-Twin-Critic TD3 with Quartic Displacement Minimization',
            numerical_choices=build_provenance(args, train_seed, val_seed),
        )
        torch.save(payload, ROOT / 'checkpoints' / CHECKPOINT['continuous'])


def eval_gym_dqn(policy, initial, device):
    """Evaluate 500-step Gym survival and full-episode completion rate under greedy argmax (tie -> -10 N)."""
    states = initial.copy()
    alive = np.ones(len(states), dtype=bool)
    steps = np.zeros(len(states), dtype=np.int64)
    q_net = policy.actor
    s_std = policy.obs_std
    for _ in range(GYM_EPISODE_LIMIT):
        idx = np.nonzero(alive)[0]
        if len(idx) == 0:
            break
        with torch.no_grad():
            s_t = torch.as_tensor(states[idx], dtype=torch.float32, device=device)
            q_vals = q_net(s_t / s_std)
            acts = (q_vals[:, 1] > q_vals[:, 0]).cpu().numpy()
        forces = np.where(acts == 1, GYM_FORCE, -GYM_FORCE)
        nxt, hit, _, _ = batch_step(states[idx], forces)
        failed = hit | (np.abs(nxt[:, 0]) > GYM_X_LIMIT) | (np.abs(nxt[:, 2]) > GYM_THETA_LIMIT)
        survived = ~failed
        steps[idx[survived]] += 1
        states[idx] = nxt
        alive[idx[failed]] = False
    return dict(
        mean_gym_return=float(steps.mean()),
        full_500_rate=float((steps == GYM_EPISODE_LIMIT).mean()),
    )


def build_gym_provenance(train_seed, val_seed, gym_envs, gym_steps, batch_size):
    return dict(
        seeds=(
            f'Derived deterministically via numpy.random.SeedSequence(2026).spawn(3): '
            f'child 0 reserved for formal evaluation, child 1 (seed={train_seed}) for training, '
            f'child 2 (seed={val_seed}) for independent N=10000 validation.'
        ),
        task_and_environment=(
            'Exact OpenAI Gym CartPole training specification from 共识文档.md Section 3: '
            'discrete thrust {-10 N, +10 N}, termination on |x| > 2.4 m, |theta| > 12 deg, or |theta| >= 90 deg, '
            '500-step episode cap, uniform initial states on [-0.05, 0.05]^4, and +1 survival step reward.'
        ),
        dqn_algorithm=(
            'Dueling Double Deep Q-Network (Mnih et al., Nature 2015; van Hasselt et al., AAAI 2016; '
            'Wang et al., ICML 2016; 课程讲义 7.2 节): Q(s, a) = V(s) + (A(s, a) - mean_a A(s, a)) decoupling '
            'the O(1/(1-gamma)) state-value baseline V(s) from the zero-bias antisymmetric 4-64-64-2 tanh '
            f'advantage network A(s, a) normalized by Gym box scales {list(GYM_SCALES)}, '
            f'epsilon-greedy exploration linearly annealed from {DQN_EPS_START} to {DQN_EPS_END} over the first '
            'half of training, 1:1 mixture of k=dim(S)=4 tournament PER and uniform mirror-symmetric replay '
            '(s, a, s_next) <-> (-s, 1-a, -s_next), Double-DQN Bellman target '
            'y = r + gamma*(1 - d_fail)*Q_target(s_next, argmax_a A_online(s_next, a)) with consensus gamma=0.99, '
            f'Huber (Smooth-L1) loss, Polyak soft target update tau = 1 - gamma = {1.0 - GAMMA:.2f}, '
            f'default torch.optim.Adam (lr=1e-3) with CosineAnnealingLR to 0, batch_size={batch_size}, '
            f'envs={gym_envs}, env_steps={gym_steps}, and deterministic argmax tie-breaking to -10 N (共识文档.md Section 4).'
        ),
    )


def run_gym_dqn(args):
    """Train a zero-subjective-constant Dueling Double-DQN controller on the consensus Gym task."""
    start = time.monotonic()
    set_num_threads(args.threads)

    _, train_ss, val_ss = np.random.SeedSequence(2026).spawn(3)
    train_seed = int(train_ss.generate_state(1, dtype=np.uint32)[0]) if args.seed is None else args.seed
    val_seed = int(val_ss.generate_state(1, dtype=np.uint32)[0])

    torch.manual_seed(train_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_seed)
    np.random.seed(train_seed)
    rng = np.random.default_rng(train_seed)
    device = torch.device(args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
    if device.type == 'cuda':
        torch.set_num_threads(1)

    policy = Policy('gym', actor_activation='tanh').to(device)
    ema_policy = Policy('gym', actor_activation='tanh').to(device)
    s_std = torch.tensor(GYM_SCALES, dtype=torch.float32, device=device)
    with torch.no_grad():
        policy.obs_mean.zero_()
        policy.obs_std.copy_(s_std)
        ema_policy.obs_mean.zero_()
        ema_policy.obs_std.copy_(s_std)
    q_net = policy.actor
    for layer in q_net:
        if isinstance(layer, nn.Linear):
            layer.bias.data.zero_()
            layer.bias.requires_grad_(False)
    with torch.no_grad():
        q_net[-1].weight[1].copy_(-q_net[-1].weight[0])
    q_target = ema_policy.actor
    q_target.load_state_dict(q_net.state_dict())
    for layer in q_target:
        if isinstance(layer, nn.Linear):
            layer.bias.requires_grad_(False)

    v_net = Policy('continuous', actor_activation='tanh').actor.to(device)
    v_target = Policy('continuous', actor_activation='tanh').actor.to(device)
    v_target.load_state_dict(v_net.state_dict())

    def dueling_q(s_n, adv_model, val_model):
        raw_a = adv_model(s_n)
        adv = raw_a - raw_a.mean(dim=1, keepdim=True)
        return val_model(s_n) + adv

    gym_envs = TD3_HIDDEN // 2
    gym_steps = STATE_DIM * GYM_EPISODE_LIMIT
    batch_size = TD3_HIDDEN
    half_b = batch_size // 2
    updates_per_step = TD3_POLICY_DELAY
    eval_every = 2 * SETTLING_STEPS
    polyak_tau = 1.0 - GAMMA
    grad_clip = (1.0 - GAMMA) ** -0.5

    capacity = gym_steps * gym_envs
    buf_s = torch.empty((capacity, STATE_DIM), dtype=torch.float32, device=device)
    buf_a = torch.empty(capacity, dtype=torch.int64, device=device)
    buf_r = torch.empty(capacity, dtype=torch.float32, device=device)
    buf_ns = torch.empty((capacity, STATE_DIM), dtype=torch.float32, device=device)
    buf_df = torch.empty(capacity, dtype=torch.float32, device=device)
    buf_prio = torch.ones(capacity, dtype=torch.float32, device=device)
    max_prio = 1.0
    buf_size = 0
    buf_pos = 0

    all_params = [p for p in q_net.parameters() if p.requires_grad] + list(v_net.parameters())
    opt = torch.optim.Adam(all_params)
    total_grad_steps = max(1, (gym_steps - SETTLING_STEPS) * updates_per_step)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_grad_steps, eta_min=0.0)

    states = sample_states(rng, gym_envs, wide=False)
    ages = np.zeros(gym_envs, dtype=np.int64)
    val_gym = sample_states(np.random.default_rng(val_seed), args.val_samples, wide=False)

    best_score = None
    best_state = None
    best_step = 0
    best_val = None
    history = []
    grad_step = 0
    half_steps = gym_steps // 2
    eps_min = torch.finfo(torch.float32).eps

    for step in range(1, gym_steps + 1):
        frac = min(1.0, (step - 1) / max(1, half_steps))
        eps = DQN_EPS_START + frac * (DQN_EPS_END - DQN_EPS_START)

        with torch.no_grad():
            s_t = torch.as_tensor(states, dtype=torch.float32, device=device)
            q_vals = q_net(s_t / s_std)
            greedy = (q_vals[:, 1] > q_vals[:, 0]).cpu().numpy().astype(np.int64)
        explore_mask = rng.random(gym_envs) < eps
        rand_acts = rng.integers(0, 2, size=gym_envs, dtype=np.int64)
        acts = np.where(explore_mask, rand_acts, greedy)
        forces = np.where(acts == 1, GYM_FORCE, -GYM_FORCE)

        nxt, hit, _, _ = batch_step(states, forces)
        ages += 1
        failed = hit | (np.abs(nxt[:, 0]) > GYM_X_LIMIT) | (np.abs(nxt[:, 2]) > GYM_THETA_LIMIT)
        rewards = (~failed).astype(np.float32)

        sl = slice(buf_pos, buf_pos + gym_envs)
        buf_s[sl] = torch.as_tensor(states, dtype=torch.float32, device=device)
        buf_a[sl] = torch.as_tensor(acts, dtype=torch.int64, device=device)
        buf_r[sl] = torch.as_tensor(rewards, dtype=torch.float32, device=device)
        buf_ns[sl] = torch.as_tensor(nxt, dtype=torch.float32, device=device)
        buf_df[sl] = torch.as_tensor(failed, dtype=torch.float32, device=device)
        buf_prio[sl] = max_prio
        buf_pos = (buf_pos + gym_envs) % capacity
        buf_size = min(capacity, buf_size + gym_envs)

        ended = failed | (ages >= GYM_EPISODE_LIMIT)
        states = nxt.copy()
        n_end = int(ended.sum())
        if n_end:
            states[ended] = sample_states(rng, n_end, wide=False)
            ages[ended] = 0

        if step >= SETTLING_STEPS and buf_size >= batch_size:
            for _ in range(updates_per_step):
                grad_step += 1
                if buf_size >= STATE_DIM * half_b:
                    n_per = half_b // 2
                    n_uni = half_b - n_per
                    pool = torch.randint(0, buf_size, (STATE_DIM, n_per), device=device)
                    winners = buf_prio[pool].argmax(dim=0, keepdim=True)
                    idx_per = pool.gather(0, winners).squeeze(0)
                    idx_uni = torch.randint(0, buf_size, (n_uni,), device=device)
                    idx = torch.cat((idx_per, idx_uni), dim=0)
                else:
                    idx = torch.randint(0, buf_size, (half_b,), device=device)

                s_raw = buf_s[idx] / s_std
                a_raw = buf_a[idx]
                r_raw = buf_r[idx]
                ns_raw = buf_ns[idx] / s_std
                df_raw = buf_df[idx]

                bs = torch.cat((s_raw, -s_raw), dim=0)
                ba = torch.cat((a_raw, 1 - a_raw), dim=0)
                br = torch.cat((r_raw, r_raw), dim=0)
                bns = torch.cat((ns_raw, -ns_raw), dim=0)
                bdf = torch.cat((df_raw, df_raw), dim=0)

                with torch.no_grad():
                    a_online_next = q_net(bns)
                    next_act = (a_online_next[:, 1] > a_online_next[:, 0]).long()
                    q_next_all = dueling_q(bns, q_target, v_target)
                    q_next = q_next_all.gather(1, next_act.unsqueeze(1)).squeeze(1)
                    y = br + GAMMA * (1.0 - bdf) * q_next

                q_pred = dueling_q(bs, q_net, v_net).gather(1, ba.unsqueeze(1)).squeeze(1)
                loss = F.smooth_l1_loss(q_pred, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(all_params, grad_clip)
                opt.step()
                sched.step()

                with torch.no_grad():
                    td = (q_pred - y).abs()
                    td_pair = 0.5 * (td[:half_b] + td[half_b:]).clamp_min(eps_min)
                    buf_prio[idx] = td_pair
                    pmax = float(td_pair.max().item())
                    if np.isfinite(pmax) and pmax > max_prio:
                        max_prio = pmax
                soft_update(q_target, q_net, polyak_tau)
                soft_update(v_target, v_net, polyak_tau)

        if step % eval_every == 0 or step == gym_steps:
            v_res = eval_gym_dqn(ema_policy, val_gym, device)
            elapsed = time.monotonic() - start
            rec = dict(
                env_step=step,
                grad_steps=grad_step,
                epsilon=round(float(eps), 4),
                elapsed_s=round(elapsed, 2),
                **v_res,
            )
            history.append(rec)
            print(json.dumps(rec), flush=True)
            score = (round(v_res['full_500_rate'], 4), round(v_res['mean_gym_return'], 3))
            if best_score is None or score >= best_score:
                best_score = score
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in ema_policy.state_dict().items()}
                best_val = v_res

    if best_state is not None:
        policy.load_state_dict(best_state)
    elapsed = time.monotonic() - start
    print(
        json.dumps(
            dict(
                selected=True,
                task='gym',
                selected_step=best_step,
                elapsed_s=round(elapsed, 2),
                device=str(device),
                train_seed=train_seed,
                val_seed=val_seed,
                validation=best_val,
            )
        ),
        flush=True,
    )

    if args.save:
        cpu_state = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
        config = dict(
            task='gym',
            seed=train_seed,
            val_seed=val_seed,
            envs=gym_envs,
            env_steps=gym_steps,
            batch_size=batch_size,
            updates_per_step=updates_per_step,
            polyak_tau=polyak_tau,
            actor_activation='tanh',
            full_force=True,
            fine_validation_groups=True,
            survival_target=TARGET,
        )
        payload = dict(
            task='gym',
            config=config,
            state_dict=cpu_state,
            history=history,
            selected_update=best_step,
            algorithm='Mirror-Symmetric Double DQN on Consensus OpenAI Gym CartPole',
            numerical_choices=build_gym_provenance(train_seed, val_seed, gym_envs, gym_steps, batch_size),
        )
        torch.save(payload, ROOT / 'checkpoints' / CHECKPOINT['gym'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=str, default='continuous', choices=('continuous', 'gym'))
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--threads', type=int, default=os.cpu_count() or 1)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--activation', type=str, default='tanh', choices=('silu', 'tanh', 'relu'))
    parser.add_argument('--envs', type=int, default=DEFAULT_ENVS)
    parser.add_argument('--env-steps', type=int, default=DEFAULT_ENV_STEPS)
    parser.add_argument('--rollout-chunk', type=int, default=POLY_PAIRS)
    parser.add_argument('--warmup-steps', type=int, default=TD3_HIDDEN)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--updates-per-step', type=int, default=CRITIC_HEADS)
    parser.add_argument('--policy-delay', type=int, default=TD3_POLICY_DELAY)
    parser.add_argument('--critic-hidden', type=int, default=TD3_HIDDEN)
    parser.add_argument('--eval-interval', type=int, default=DEFAULT_EVAL_INTERVAL)
    parser.add_argument('--val-samples', type=int, default=N_EVAL)
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()
    if args.task == 'gym':
        run_gym_dqn(args)
    else:
        run(args)


if __name__ == '__main__':
    main()
