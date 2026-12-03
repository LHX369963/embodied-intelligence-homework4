"""Shared float64 cart-pole physics and the two training tasks in 共识文档.md."""
import numpy as np
from numba import njit, prange

GAMMA = 0.99
HORIZON = 3587
FORCE_UNIT = 10.78
DT = 0.001
SUBSTEPS = 20
Q = np.array([1.0, 0.0, 1.0, 0.0])
R = FORCE_UNIT ** -2
MICRO_AMPLITUDE = 0.05
SETTLING_STEPS = int(round(1./(1.-GAMMA)))
POLY_PAIRS = 64//(2*len(Q))  # Same 64 scalar feature budget as the original hidden width.
STD_OFFSET = np.log(np.expm1(1.))


def sample_states(rng, n, wide, uniform_angle=False):
    if not wide:
        return rng.uniform(-MICRO_AMPLITUDE, MICRO_AMPLITUDE, (n, 4))
    states = np.empty((n, 4), dtype=np.float64)
    states[:, 0] = rng.normal(0, 0.5, n)
    states[:, 1] = rng.normal(0, 0.5, n)
    angle_draw = rng.uniform(-1, 1, n)
    states[:, 2] = angle_draw * (np.pi/2) if uniform_angle else np.arcsin(angle_draw)
    states[:, 3] = rng.normal(0, 0.5, n)
    return states


def stratified_states(rng, n, centered_pairs=False, sobol=False, p0=False, paired_latin=False):
    from scipy.special import ndtri

    if paired_latin:
        if sobol:
            raise ValueError('Paired Latin sampling requires a Latin hypercube')
        centered_pairs = True
    if centered_pairs and n % 2:
        raise ValueError('Centered pairs require an even cohort size')
    draws = n//2 if centered_pairs else n
    if sobol:
        from scipy.stats import qmc
        if draws < 1 or draws & (draws-1):
            raise ValueError('Sobol batch size must be a power of two')
        if not p0 and draws < 2*SOBOL_BLOCK_SIZE:
            raise ValueError('Sobol comparisons require multiple independent scrambles')
        block_size = draws if p0 else SOBOL_BLOCK_SIZE
        blocks = [qmc.Sobol(d=4, scramble=True, seed=int(rng.integers(0, 2**32, dtype=np.uint64)))
                  .random_base2(block_size.bit_length()-1) for _ in range(draws//block_size)]
        probabilities = np.concatenate(blocks)
    else:
        probabilities = np.empty((draws, 4), dtype=np.float64)
        for column in range(probabilities.shape[1]):
            strata = rng.permutation(draws) + rng.random(draws)
            if paired_latin:
                # One member of each pair occupies a lower-half stratum, the other its mirror.
                lower = strata / n
                probabilities[:, column] = np.where(rng.integers(2, size=draws), lower, 1.-lower)
            else:
                probabilities[:, column] = strata / draws
    np.clip(probabilities, np.nextafter(0., 1.), np.nextafter(1., 0.), out=probabilities)
    states = .5*ndtri(probabilities)
    angle_limit = np.nextafter(np.pi/2, 0.)
    angle = np.arcsin(2*probabilities[:, 2]-1) if p0 else (probabilities[:, 2]-.5)*np.pi
    states[:, 2] = np.clip(angle, -angle_limit, angle_limit)
    if centered_pairs:
        states = rng.permutation(np.concatenate((states, -states)))
    return states


# Reuse the angle groups used throughout the reported diagnostics.
ANGLE_GROUPS = ((0, 10), (10, 20), (20, 30), (30, 45), (45, 60), (60, 75), (75, 90))


# Two equal-mass angle strata per signed group ensure at least one entire
# stratum falls in each group for every alignment. Round up to a digital net.
_SIGNED_GROUP_COUNT = 180//int(np.gcd.reduce([high-low for low, high in ANGLE_GROUPS]))
SOBOL_BLOCK_SIZE = 1 << (2*_SIGNED_GROUP_COUNT-1).bit_length()


@njit(inline='always')
def derivatives(v, theta, omega, u):
    # M(q) qdd = [u-bc*xd+mp*d*sin(theta)*thetad**2,
    #             mp*g*d*sin(theta)-bp*thetad].
    coupling = 0.05 * np.cos(theta)
    f = u - 0.10 * v + 0.05 * np.sin(theta) * omega * omega
    torque = 0.49 * np.sin(theta) - 0.005 * omega
    inertia = 0.1 / 3.0
    determinant = 1.1 * inertia - coupling * coupling
    return v, (inertia*f-coupling*torque)/determinant, omega, (1.1*torque-coupling*f)/determinant


@njit
def rhs(s, u):
    return np.array(derivatives(s[1], s[2], s[3], u))


@njit
def integrate(state, force, distance_output=None, motion_output=None):
    x, velocity, theta, omega = state
    peak = abs(x)
    distance = 0.
    if motion_output is not None:
        motion_output[0] = max(motion_output[0], abs(velocity), abs(theta), abs(omega))
    if abs(theta) >= np.pi/2:
        return np.array([x, 0., np.sign(theta)*np.pi/2, 0.]), True, peak, 0
    # x is not an input to the dynamics. Keep RK4 stages in scalars.
    for safe_substeps in range(SUBSTEPS):
        ax, av, at, aw = derivatives(velocity, theta, omega, force)
        bx, bv, bt, bw = derivatives(velocity + DT/2*av, theta + DT/2*at, omega + DT/2*aw, force)
        cx, cv, ct, cw = derivatives(velocity + DT/2*bv, theta + DT/2*bt, omega + DT/2*bw, force)
        dx, dv, dt, dw = derivatives(velocity + DT*cv, theta + DT*ct, omega + DT*cw, force)
        previous_x = x
        x += DT/6*(ax + 2*bx + 2*cx + dx)
        if distance_output is not None:
            distance += abs(x-previous_x)
        velocity += DT/6*(av + 2*bv + 2*cv + dv)
        theta += DT/6*(at + 2*bt + 2*ct + dt)
        omega += DT/6*(aw + 2*bw + 2*cw + dw)
        peak = max(peak, abs(x))
        if motion_output is not None:
            motion_output[0] = max(motion_output[0], abs(velocity), abs(theta), abs(omega))
        if abs(theta) >= np.pi/2:
            if distance_output is not None:
                distance_output[0] += distance
            return np.array([x, 0., np.sign(theta)*np.pi/2, 0.]), True, peak, safe_substeps
    if distance_output is not None:
        distance_output[0] += distance
    return np.array([x, velocity, theta, omega]), False, peak, SUBSTEPS


@njit(parallel=True)
def batch_step(states, forces):
    n = len(states)
    out = np.empty_like(states)
    hit = np.empty(n, dtype=np.bool_)
    peaks = np.empty(n)
    safe_substeps = np.empty(n, dtype=np.int64)
    for i in prange(n):
        out[i], hit[i], peaks[i], safe_substeps[i] = integrate(states[i], forces[i])
    return out, hit, peaks, safe_substeps


def state_cost(states):
    return states[:, 0]**2 + states[:, 2]**2


class TrainingEnv:
    def __init__(self, task, n=128, seed=2026, train_angle='cosine', stratified=False, centered_pairs=False):
        if task not in ('gym', 'continuous'):
            raise ValueError(task)
        if train_angle not in ('cosine', 'uniform'):
            raise ValueError(train_angle)
        self.uniform_angle = task == 'continuous' and train_angle == 'uniform'
        self.task, self.n = task, n
        self.rng = np.random.default_rng(seed)
        self.stratified = stratified and self.uniform_angle
        self.centered_pairs = centered_pairs
        self.initial_block = np.empty((0, 4), dtype=np.float64)
        self.initial_cursor = 0
        self.states = self.draw_initial(n)
        self.ages = np.zeros(n, dtype=np.int64)

    def draw_initial(self, count):
        if not self.stratified:
            return sample_states(self.rng, count, self.task == 'continuous', self.uniform_angle)
        start = self.initial_cursor
        stop = start + count
        if stop <= len(self.initial_block):
            self.initial_cursor = stop
            return self.initial_block[start:stop].copy()
        remaining = self.initial_block[start:]
        self.initial_block = stratified_states(self.rng, self.n, self.centered_pairs)
        self.initial_cursor = count-len(remaining)
        return np.concatenate((remaining, self.initial_block[:self.initial_cursor]))

    def step(self, actions):
        forces = np.where(actions == 0, -10., 10.) if self.task == 'gym' else actions
        before = state_cost(self.states)
        nxt, hit, _, safe_substeps = batch_step(self.states, forces)
        self.ages += 1
        if self.task == 'gym':
            terminal = hit | (np.abs(nxt[:, 0]) > 2.4) | (np.abs(nxt[:, 2]) > np.deg2rad(12))
            rewards = (~terminal).astype(np.float64)
            terminal |= self.ages >= 500
        else:
            terminal = hit
            rewards = -before - R*forces**2
            rewards -= hit * GAMMA/(1-GAMMA) * state_cost(nxt)
        # Continuous episodes use the consensus evaluation horizon.
        # The finite-horizon survival critic uses zero continuation at H.
        truncated = (self.ages >= HORIZON) & ~terminal if self.task == 'continuous' else np.zeros(self.n, dtype=bool)
        ended = terminal | truncated
        self.states = nxt.copy()
        count = int(ended.sum())
        if count:
            self.states[ended] = self.draw_initial(count)
            self.ages[ended] = 0
        return nxt, rewards, terminal, truncated, safe_substeps


@njit
def actor_features(s, weights, biases, relu, silu):
    h = s.copy()
    for layer in range(len(weights)-1):
        h = weights[layer] @ h + biases[layer]
        if silu:
            activated = np.empty_like(h)
            for j in range(len(h)):
                if h[j] >= 0:
                    activated[j] = h[j]/(1+np.exp(-h[j]))
                else:
                    exponential = np.exp(h[j])
                    activated[j] = h[j]*exponential/(1+exponential)
            h = activated
        else:
            h = np.maximum(h, 0.0) if relu else np.tanh(h)
    return h


@njit
def deterministic_action(s, weights, biases, discrete, relu=False, silu=False):
    if len(weights) == 1:
        return compact_force(s, weights[0])
    h = weights[-1] @ actor_features(s, weights, biases, relu, silu) + biases[-1]
    if discrete:
        return -10.0 if h[0] >= h[1] else 10.0
    return FORCE_UNIT*h[0]


@njit(inline='always')
def rational_force(s, rows):
    base, numerator, polynomial = rows[0, 4], rows[1, 4], rows[2, 4]
    normalized = np.empty(4)
    for j in range(4):
        raw = s[j]/rows[7, j]
        if rows[3, 4] == 3:
            normalized[j] = raw
        elif rows[3, 4] == 2:
            normalized[j] = np.arcsinh(raw)
        else:
            normalized[j] = raw/np.hypot(1., raw) if rows[3, 4] else min(1., max(-1., raw))
        base += rows[0, j]*s[j]
        numerator += rows[1, j]*s[j]
        polynomial += rows[2, j]*normalized[j]
    for i in range(4):
        for j in range(i, 4):
            polynomial += rows[3+i, j]*normalized[i]*normalized[j]
    return FORCE_UNIT*(base+numerator/(rows[7, 4]**2+polynomial**2))


@njit(inline='always')
def compact_force(s, rows):
    if rows.shape in ((8, 5), (9, 5), (16, 5), (17, 5)):
        force = rational_force(s, rows)
        if len(rows) >= 16:
            force += rational_force(s, rows[8:16])
        if len(rows) % 8:
            threshold, slope = FORCE_UNIT*rows[-1, 0], rows[-1, 1]
            magnitude = abs(force)
            force = np.copysign(min(magnitude, threshold) + slope*max(magnitude-threshold, 0.), force)
        return force
    if rows.shape == (5, 5) or rows.shape == (6, 5):
        base, quadratic, quartic, projection = rows[0, 4], rows[1, 4], rows[2, 4], rows[3, 4]
        for j in range(len(s)):
            base += rows[0, j]*s[j]
            quadratic += rows[1, j]*s[j]
            quartic += rows[2, j]*s[j]
            raw = s[j]/rows[4, j]
            bounded = raw/np.hypot(1., raw) if rows[4, 4] else min(1., max(-1., raw))
            projection += rows[3, j]*bounded
        power = projection*projection
        if rows.shape == (6, 5):
            fourth = power*power
            second_feature = (power-rows[5, 0])/rows[5, 1] if rows[5, 1] else 0.
            eighth_feature = (fourth*fourth-rows[5, 2])/rows[5, 3] if rows[5, 3] else 0.
            return FORCE_UNIT*(base+second_feature*quadratic+eighth_feature*quartic)
        return FORCE_UNIT*(base+power*(quadratic+power*quartic))
    if rows.shape == (1+len(s), 1+2*POLY_PAIRS):
        value = rows[0, 0]
        for j in range(len(s)):
            coordinate = min(1., max(-1., s[j]/rows[0, 1+j]))
            value += rows[1+j, 0]*s[j]
            power = coordinate*coordinate
            for k in range(POLY_PAIRS):
                value += (rows[1+j, 1+2*k]+rows[1+j, 2+2*k]*coordinate)*power
                power *= power
        return FORCE_UNIT*value
    value = rows[0, 4]
    for j in range(4):
        value += rows[0, j]*s[j]
    width = len(s)
    gated = rows.shape == (1+width, 2*width+3)
    if gated:
        for i in range(1, 1+width):
            feature, gate = rows[i, width], rows[i, 2*width+2]
            for j in range(width):
                feature += rows[i, j]*s[j]
                gate += rows[i, width+2+j]*s[j]
            if gate >= 0.:
                gate = 1./(1.+np.exp(-gate))
            else:
                exponential = np.exp(gate)
                gate = exponential/(1.+exponential)
            value += rows[i, width+1]*feature*gate
        return FORCE_UNIT*value
    deep = rows.shape[1] > len(s)+2
    width = (len(rows)-1)//(1+int(deep))
    hidden = np.empty(width if deep else 0)
    for i in range(1, 1+width):
        feature = rows[i, 4]
        for j in range(4):
            feature += rows[i, j]*s[j]
        feature = max(feature, 0.)
        value += rows[i, 5]*feature
        if deep:
            hidden[i-1] = feature
    if deep:
        for i in range(1+width, len(rows)):
            feature = rows[i, 4]
            for j in range(len(s)):
                feature += rows[i, j]*s[j] + rows[i, 6+j]*hidden[j]
            for j in range(len(s), width):
                feature += rows[i, 6+j]*hidden[j]
            value += rows[i, 5]*max(feature, 0.)
    return FORCE_UNIT*value


@njit(parallel=True)
def evaluate_compact(initial, population, mean_force_sq=None, travelled=None, motion=None):
    weights = (np.zeros((1, 4)), np.zeros((1, 1)), np.zeros((1, 1)))
    biases = (np.zeros(1), np.zeros(1), np.zeros(1))
    metrics = np.empty((len(population), len(initial), 5))
    for k in prange(len(initial)*len(population)):
        index = np.int64(k)
        # Give each worker a mix of policies with different episode lengths.
        j, i = index//len(population), index%len(population)
        force_output = None if mean_force_sq is None else mean_force_sq[i, j:j+1]
        distance_output = None if travelled is None else travelled[i, j:j+1]
        motion_output = None if motion is None else motion[i, j:j+1]
        metrics[i, j] = episode_metrics(initial[j], weights, biases, False, HORIZON, True,
                                        False, True, population[i], force_output, distance_output, motion_output)
    return metrics


@njit
def episode_metrics(initial, weights, biases, discrete, horizon, relu, silu,
                    substep_duration=False, compact=None, mean_force_sq=None, distance_output=None, motion_output=None):
    s = initial.copy()
    peak, discount = abs(s[0]), 1.0
    survived, steps = 1.0, float(horizon)
    js, ju = 0.0, 0.0
    force_sum, elapsed_substeps = 0., 0
    if distance_output is not None:
        distance_output[0] = 0.
    if motion_output is not None:
        motion_output[0] = 0.
    for k in range(horizon):
        u = (deterministic_action(s, weights, biases, discrete, relu, silu) if compact is None
             else compact_force(s, compact))
        js += discount*(s[0]**2 + s[2]**2)
        ju += discount*R*u*u
        late_motion = motion_output if k >= horizon-SETTLING_STEPS else None
        s, hit, step_peak, safe_substeps = integrate(s, u, distance_output, late_motion)
        if mean_force_sq is not None:
            applied_substeps = safe_substeps + int(hit)
            elapsed_substeps += applied_substeps
            force_sum += applied_substeps*u*u
        peak = max(peak, step_peak)
        if hit:
            js += discount*GAMMA/(1-GAMMA)*(s[0]**2+s[2]**2)
            survived, steps = 0.0, float(k)
            if substep_duration:
                steps += safe_substeps/SUBSTEPS
            break
        discount *= GAMMA
    if mean_force_sq is not None:
        mean_force_sq[0] = force_sum/max(1, elapsed_substeps)
    return js, ju, survived, steps, peak


@njit(parallel=True)
def evaluate_samples(initial, weights, biases, discrete, horizon=HORIZON, relu=False, silu=False,
                     substep_duration=False, mean_force_sq=None, travelled=None, motion=None):
    # Columns: Js, Ju, survived, survival steps, peak displacement.
    metrics = np.empty((len(initial), 5), dtype=np.float64)
    for i in prange(len(initial)):
        output = None if mean_force_sq is None else mean_force_sq[i:i+1]
        distance_output = None if travelled is None else travelled[i:i+1]
        motion_output = None if motion is None else motion[i:i+1]
        metrics[i] = episode_metrics(initial[i], weights, biases, discrete, horizon, relu, silu,
                                     substep_duration, None, output, distance_output, motion_output)
    return metrics


@njit(parallel=True)
def evaluate_population(initial, weights, biases, horizon=HORIZON, relu=False, silu=False,
                        substep_duration=False):
    policy_count, sample_count = len(weights[0]), len(initial)
    metrics = np.empty((policy_count, sample_count, 5), dtype=np.float64)
    for flat in prange(policy_count*sample_count):
        index = np.int64(flat)
        policy = index//sample_count
        sample = index%sample_count
        actor_weights = (weights[0][policy], weights[1][policy], weights[2][policy])
        actor_biases = (biases[0][policy], biases[1][policy], biases[2][policy])
        metrics[policy, sample] = episode_metrics(
            initial[sample], actor_weights, actor_biases, False, horizon, relu, silu, substep_duration)
    return metrics


@njit(parallel=True)
def full_rollouts(initial, weights, biases, noise, discount, relu, silu,
                  constrained, feature_noise, peak=False, protect_survival=False,
                  peak_aware_survival=False, episode_outcomes=None, feature_perturbations=None,
                  completion_first=False, log_survival_duration=False):
    episodes, horizon = noise.shape
    states = np.empty((episodes, horizon, 4), dtype=np.float64)
    actions = np.empty((episodes, horizon), dtype=np.float64)
    returns = np.empty((episodes, horizon), dtype=np.float64)
    costs = np.empty((episodes, horizon) if constrained or peak else (0, 0), dtype=np.float64)
    survival = np.empty((episodes, horizon) if protect_survival else (0, 0), dtype=np.float64)
    lengths = np.empty(episodes, dtype=np.int64)
    scale = (1-discount)/(1-discount**horizon)
    completion_bonus = episodes*discount**(1-horizon) if completion_first else 1.
    substep_unit = scale/SUBSTEPS
    max_utility = np.log1p(1./substep_unit)
    log_horizon = np.log1p(horizon*SUBSTEPS)
    inverse_rod_length = np.sqrt(Q[0])
    for i in prange(episodes):
        state = initial[i].copy()
        length = horizon
        complete = 1.
        duration = float(horizon)
        survival_prefix, survival_discount = 0., 1.
        running_peak = abs(state[0])
        for age in range(horizon):
            if feature_noise or biases[-1].size > 1:
                features = actor_features(state, weights, biases, relu, silu)
                readout = weights[-1] @ features + biases[-1]
                mean = readout[0]
                if feature_noise:
                    if feature_perturbations is None:
                        action_scale = np.hypot(1., np.sqrt((features**2).mean()))
                    else:
                        mean += features @ feature_perturbations[i]
                        action_scale = 1.
                else:
                    action_scale = np.hypot(1., np.logaddexp(0., readout[1]+STD_OFFSET))
            else:
                mean = deterministic_action(state, weights, biases, False, relu, silu)/FORCE_UNIT
                action_scale = 1.
            action = mean+action_scale*noise[i, age]
            states[i, age] = state
            actions[i, age] = action
            force = FORCE_UNIT*action
            next_state, hit, step_peak, safe_substeps = integrate(state, force)
            x, theta = state[0], state[2]
            state = next_state
            if not np.isfinite(action) or not np.isfinite(state).all():
                length = -1
                break
            returns[i, age] = scale*(safe_substeps/SUBSTEPS)
            if protect_survival:
                survival[i, age] = returns[i, age]
            if peak:
                next_peak = max(running_peak, step_peak)
                returns[i, age] = running_peak-next_peak
                running_peak = next_peak
            elif peak_aware_survival:
                running_peak = max(running_peak, step_peak)
                peak_weight = 1./(1.+inverse_rod_length*running_peak)
                returns[i, age] *= peak_weight
                if age+1 == horizon and not hit:
                    returns[i, age] += completion_bonus
            elif log_survival_duration:
                earlier_safe_substeps = age*SUBSTEPS
                # Undo the time discount so the increments sum to log(1 + safe substeps).
                returns[i, age] = np.log1p(safe_substeps/(1.+earlier_safe_substeps))/(survival_discount*log_horizon)
                survival_discount *= discount
            elif constrained:
                # Discounted increments telescope to the concave utility of the episode.
                increment = survival_discount*returns[i, age]/(1.+Q[0]*x*x)
                returns[i, age] = np.log1p(increment/(substep_unit+survival_prefix))/(survival_discount*max_utility)
                survival_prefix += increment
                survival_discount *= discount
            if episode_outcomes is not None:
                running_peak = max(running_peak, step_peak)
            if constrained or peak:
                costs[i, age] = -(x*x+theta*theta)-R*force**2
                if hit:
                    costs[i, age] -= GAMMA/(1-GAMMA)*(state[0]**2+state[2]**2)
            if hit:
                length = age+1
                complete = 0.
                duration = age+safe_substeps/SUBSTEPS
                break
        if episode_outcomes is not None and length > 0:
            episode_outcomes[i, 0] = complete
            episode_outcomes[i, 1] = duration
            episode_outcomes[i, 2] = running_peak
        cumulative, cumulative_cost, cumulative_survival = 0., 0., 0.
        for age in range(length-1, -1, -1):
            cumulative = returns[i, age]+(1. if peak else discount)*cumulative
            returns[i, age] = cumulative
            if constrained or peak:
                cumulative_cost = costs[i, age]+GAMMA*cumulative_cost
                costs[i, age] = cumulative_cost
            if protect_survival:
                cumulative_survival = survival[i, age]+discount*cumulative_survival
                survival[i, age] = cumulative_survival
        lengths[i] = length
    return states, actions, returns, lengths, costs, survival


def discounted_rollouts(initial, weights, biases, noise, discount, relu, silu):
    states, actions, returns, lengths, _, _ = full_rollouts(
        initial, weights, biases, noise, discount, relu, silu, False, False)
    return states, actions, returns, lengths
