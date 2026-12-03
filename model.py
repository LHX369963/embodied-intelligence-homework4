"""PPO policies: categorical ±10 N and Gaussian forces with support on R."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal
from env import FORCE_UNIT, HORIZON, STD_OFFSET


def mlp(output, activation='tanh', inputs=4):
    activation_class = {'tanh': nn.Tanh, 'relu': nn.ReLU, 'silu': nn.SiLU}[activation]
    layers = nn.Sequential(nn.Linear(inputs, 64), activation_class(), nn.Linear(64, 64),
                           activation_class(), nn.Linear(64, output))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, np.sqrt(2))
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(layers[-1].weight, 0.01 if output <= 2 else 1.)
    return layers


class Policy(nn.Module):
    def __init__(self, task, actor_activation='tanh', state_dependent_std=False,
                 feature_noise=False, critic_outputs=1):
        super().__init__()
        self.task = task
        self.actor_activation = actor_activation
        self.state_dependent_std = state_dependent_std and task == 'continuous'
        self.feature_noise = feature_noise and task == 'continuous'
        self.register_buffer('obs_mean', torch.zeros(4))
        self.register_buffer('obs_std', torch.ones(4))
        self.register_buffer('obs_count', torch.zeros((), dtype=torch.float64))
        self.register_buffer('obs_m2', torch.zeros(4, dtype=torch.float64))
        self.actor = mlp(2 if task == 'gym' or self.state_dependent_std else 1, actor_activation)
        if self.state_dependent_std:
            with torch.no_grad():
                self.actor[-1].weight[1].zero_()
                self.actor[-1].bias[1].zero_()
        self.critic = mlp(critic_outputs, inputs=5 if task == 'continuous' else 4)
        nn.init.orthogonal_(self.critic[-1].weight, 1.)
        if task == 'continuous' and not self.state_dependent_std:
            self.log_std = nn.Parameter(torch.zeros(1))

    def normalize(self, states):
        return (states-self.obs_mean)/self.obs_std

    @torch.no_grad()
    def update_normalization(self, samples, preserve_function=True, replace=False):
        old_mean, old_std = self.obs_mean.clone(), self.obs_std.clone()
        values = torch.as_tensor(samples, dtype=torch.float64, device=self.obs_mean.device)
        count = len(values)
        mean = values.mean(0)
        m2 = ((values-mean)**2).sum(0)
        if replace:
            total = self.obs_count.new_tensor(count)
            updated_mean, updated_m2 = mean, m2
        else:
            total = self.obs_count+count
            delta = mean-self.obs_mean.double()
            updated_mean = self.obs_mean.double()+delta*(count/total)
            updated_m2 = self.obs_m2+m2+delta.square()*self.obs_count*count/total
        self.obs_mean.copy_(updated_mean)
        self.obs_std.copy_((updated_m2/total).sqrt().clamp_min(torch.finfo(self.obs_mean.dtype).eps))
        self.obs_m2.copy_(updated_m2)
        self.obs_count.copy_(total)
        if not preserve_function:
            return
        # Preserve raw-state functions when changing normalization coordinates.
        ratio = self.obs_std/old_std
        shift = (self.obs_mean-old_mean)/old_std
        networks = (self.actor, self.critic)
        if hasattr(self, 'cost_critic'):
            networks += (self.cost_critic,)
        for network in networks:
            first = network[0]
            previous = first.weight[:, :4].clone()
            first.weight[:, :4].mul_(ratio)
            first.bias.add_(previous@shift)

    def distribution(self, states, feature_perturbations=None):
        normalized = self.normalize(states)
        if self.feature_noise:
            features = normalized
            for layer in range(len(self.actor)-1):
                features = self.actor[layer](features)
            mean = self.actor[-1](features).squeeze(-1)
            if feature_perturbations is not None:
                mean = mean+(features*feature_perturbations).sum(dim=-1)
                return Normal(mean, torch.ones_like(mean))
            feature_scale = torch.linalg.vector_norm(features, dim=-1)/np.sqrt(features.shape[-1])
            scale = torch.hypot(torch.ones_like(mean), feature_scale)
            return Normal(mean, scale)
        output = self.actor(normalized)
        if self.task == 'gym':
            return Categorical(logits=output)
        if self.state_dependent_std:
            raw_scale = output[:, 1]+STD_OFFSET
            scale = torch.logaddexp(torch.zeros_like(raw_scale), raw_scale)
            scale = torch.hypot(torch.ones_like(scale), scale)
            return Normal(output[:, 0], scale)
        return Normal(output.squeeze(-1), self.log_std.exp().expand(len(states)))

    def value(self, states, ages=None, cost=False, protect_survival=False):
        states = self.normalize(states)
        if self.task == 'continuous':
            if ages is None:
                raise ValueError('Finite-horizon value estimation requires episode age')
            states = torch.cat((states, (1-ages/HORIZON).unsqueeze(-1)), dim=-1)
        critic = self.cost_critic if cost else self.critic
        value = critic(states)
        if protect_survival:
            value = torch.cat((value, self.critic(states)), dim=-1)
        return value.squeeze(-1)

    def force(self, action):
        return action if self.task == 'gym' else action * FORCE_UNIT

    def export_actor(self, include_scale=False):
        if not include_scale and hasattr(self, "compact_coefficients"):
            return (self.compact_coefficients.copy(),), (np.zeros(1),)
        weights, biases = [], []
        for layer in self.actor:
            if isinstance(layer, nn.Linear):
                weights.append(np.ascontiguousarray(layer.weight.detach().cpu().numpy(), dtype=np.float64).copy())
                biases.append(np.ascontiguousarray(layer.bias.detach().cpu().numpy(), dtype=np.float64).copy())
        mean = self.obs_mean.detach().cpu().numpy().astype(np.float64)
        std = self.obs_std.detach().cpu().numpy().astype(np.float64)
        weights[0] = weights[0]/std
        biases[0] = biases[0]-weights[0]@mean
        if self.state_dependent_std and not include_scale:
            weights[-1] = weights[-1][:1].copy()
            biases[-1] = biases[-1][:1].copy()
        return tuple(weights), tuple(biases)


class GatedPolicy(nn.Module):
    """Shared affine readout with learned gated linear units on all four inputs."""
    task = 'continuous'
    actor_activation = 'gated'

    def __init__(self, rows):
        super().__init__()
        self.register_buffer('coefficients', torch.as_tensor(rows, dtype=torch.float64).clone())

    @property
    def compact_coefficients(self):
        return self.coefficients.detach().cpu().numpy()

    def export_actor(self):
        return (self.compact_coefficients.copy(),), (np.zeros(1),)

    def distribution(self, states):
        rows = self.coefficients
        states = states.to(rows)
        width = states.shape[-1]
        features = states @ rows[1:, :width].T + rows[1:, width]
        gates = states @ rows[1:, width+2:2*width+2].T + rows[1:, -1]
        mean = states @ rows[0, :width] + rows[0, width]
        mean = mean + (features*torch.sigmoid(gates)) @ rows[1:, width+1]
        return Normal(mean, torch.ones_like(mean))

    def force(self, action):
        return action*FORCE_UNIT

class PolynomialPolicy(GatedPolicy):
    """One shared multivariate policy with the same basis for each input."""
    actor_activation = 'polynomial'

    def distribution(self, states):
        rows = self.coefficients
        states = states.to(rows)
        normalized = (states/rows[0, 1:1+states.shape[-1]]).clamp(-1., 1.)
        mean = rows[0, 0] + states @ rows[1:, 0]
        power = normalized.square()
        for k in range((rows.shape[1]-1)//2):
            mean = mean + (power*(rows[1:, 1+2*k]+normalized*rows[1:, 2+2*k])).sum(dim=-1)
            power = power.square()
        return Normal(mean, torch.ones_like(mean))

class ProjectedPolicy(GatedPolicy):
    """Affine readouts modulated by a learned projection of the complete state."""
    actor_activation = 'projected'

    def distribution(self, states):
        rows = self.coefficients
        states = states.to(rows)
        outputs = states @ rows[:3, :4].T + rows[:3, 4]
        raw = states/rows[4, :4]
        bounded = raw/torch.hypot(torch.ones_like(raw), raw) if rows[4, 4] else raw.clamp(-1., 1.)
        power = (bounded @ rows[3, :4] + rows[3, 4]).square()
        if rows.shape[0] == 6:
            second = (power-rows[5, 0])/rows[5, 1] if rows[5, 1] else torch.zeros_like(power)
            eighth = ((power.square().square()-rows[5, 2])/rows[5, 3]
                      if rows[5, 3] else torch.zeros_like(power))
            mean = outputs[..., 0]+second*outputs[..., 1]+eighth*outputs[..., 2]
        else:
            mean = outputs[..., 0]+power*(outputs[..., 1]+power*outputs[..., 2])
        return Normal(mean, torch.ones_like(mean))


class RationalPolicy(GatedPolicy):
    """Learned affine numerator and positive quadratic-polynomial denominator."""
    actor_activation = 'rational'

    @staticmethod
    def readout(states, rows):
        raw = states/rows[7, :4]
        if rows[3, 4] == 3:
            normalized = raw
        elif rows[3, 4] == 2:
            normalized = torch.asinh(raw)
        else:
            normalized = raw/torch.hypot(torch.ones_like(raw), raw) if rows[3, 4] else raw.clamp(-1., 1.)
        affine = states @ rows[:2, :4].T + rows[:2, 4]
        polynomial = normalized @ rows[2, :4]+rows[2, 4]
        polynomial = polynomial + ((normalized @ rows[3:7, :4])*normalized).sum(dim=-1)
        return affine[..., 0] + affine[..., 1]/(rows[7, 4].square()+polynomial.square())

    def distribution(self, states):
        rows = self.coefficients
        states = states.to(rows)
        mean = self.readout(states, rows[:8])
        if len(rows) >= 16:
            mean = mean + self.readout(states, rows[8:16])
        if len(rows) % 8:
            threshold, slope = rows[-1, :2]
            magnitude = mean.abs()
            outer = torch.minimum(magnitude, threshold) + slope*torch.relu(magnitude-threshold)
            mean = torch.where(magnitude <= threshold, mean, torch.copysign(outer, mean))
        return Normal(mean, torch.ones_like(mean))
