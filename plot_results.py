"""Print shared evaluation metrics; optionally display or export report comparison figures."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parent
FONT_PATH = ROOT / 'assets' / 'Times_New_Roman+SimSun.ttf'


def _compute_dare_gain():
    from scipy.linalg import solve_discrete_are
    import env

    eps = 1e-7
    ad = np.column_stack(
        [
            (env.integrate(eps * np.eye(4)[j], 0.0)[0] - env.integrate(-eps * np.eye(4)[j], 0.0)[0]) / (2.0 * eps)
            for j in range(4)
        ]
    )
    bd = ((env.integrate(np.zeros(4), eps)[0] - env.integrate(np.zeros(4), -eps)[0]) / (2.0 * eps))[:, None]
    g = env.GAMMA
    p_mat = solve_discrete_are(np.sqrt(g) * ad, np.sqrt(g) * bd, np.diag(env.Q), np.array([[env.R]]))
    k_dare = (g * np.linalg.inv(np.array([[env.R]]) + g * bd.T @ p_mat @ bd) @ bd.T @ p_mat @ ad)[0]
    return -k_dare, p_mat


def _rollout_trace(initial_state, weights, biases, discrete, steps):
    import env

    s = initial_state.copy()
    traj = np.empty((steps + 1, 4), dtype=np.float64)
    forces = np.empty(steps, dtype=np.float64)
    traj[0] = s
    actual_len = steps
    for k in range(steps):
        u = env.deterministic_action(s, weights, biases, discrete, False, False)
        forces[k] = u
        s, hit, _, _ = env.integrate(s, u)
        traj[k + 1] = s
        if hit:
            actual_len = k + 1
            break
    return traj[: actual_len + 1], forces[:actual_len]


def save_report_assets(results):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import torch
    import env
    from train import FINE_ANGLE_GROUPS, group_rates, load_actor

    font_main = font_manager.FontProperties(fname=FONT_PATH, size=9.6)
    font_small = font_manager.FontProperties(fname=FONT_PATH, size=8.3)
    font_title = font_manager.FontProperties(fname=FONT_PATH, size=10.2)
    font_legend = font_manager.FontProperties(fname=FONT_PATH, size=8.4)

    plt.rcParams.update(
        {
            'lines.linewidth': 1.4,
            'axes.linewidth': 0.65,
            'xtick.major.width': 0.65,
            'ytick.major.width': 0.65,
        }
    )

    def style_ax(ax, small_x=False):
        xp = font_small if small_x else font_main
        for lbl in ax.get_xticklabels():
            lbl.set_fontproperties(xp)
        for lbl in ax.get_yticklabels():
            lbl.set_fontproperties(font_main)
        ax.spines[['top', 'right']].set_visible(False)

    def export_pair(fig, stem):
        pdf_path = ROOT / 'assets' / f'{stem}.pdf'
        svg_path = ROOT / 'assets' / f'{stem}.svg'
        png_path = ROOT / 'assets' / f'{stem}.png'
        fig.savefig(png_path, dpi=300, bbox_inches='tight', pad_inches=0.04)
        fig.savefig(pdf_path, bbox_inches='tight', pad_inches=0.04)
        plt.close(fig)
        subprocess.run(['pdftocairo', '-svg', str(pdf_path), str(svg_path)], check=True)
        pdf_path.unlink()

    gym_payload = torch.load(ROOT / 'checkpoints' / 'gym.pt', map_location='cpu', weights_only=False)
    cont_payload = torch.load(ROOT / 'checkpoints' / 'continuous.pt', map_location='cpu', weights_only=False)
    gym_pol, _ = load_actor(gym_payload)
    cont_pol, _ = load_actor(cont_payload)
    gw, gb = gym_pol.export_actor()
    cw, cb = cont_pol.export_actor()
    g_dare, _ = _compute_dare_gain()

    # 1. hyperplane_and_training: DQN curve and TD3 validation curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.35), layout='constrained')

    gh = results['methods']['gym']['history']
    g_steps = [r['env_step'] for r in gh]
    g_ret = [r['mean_gym_return'] for r in gh]
    g_full = [100.0 * r['full_500_rate'] for r in gh]
    ax1.plot(g_steps, g_ret, marker='o', markersize=4.2, color='#2b6cb0', label='平均存活步数（上限 500）')
    ax1_r = ax1.twinx()
    ax1_r.plot(g_steps, g_full, marker='s', markersize=3.8, linestyle='--', color='#e07a5f', label='500 步满步率 (%)')
    ax1.set_xlabel('Gym 环境交互步数（×128 并行）', fontproperties=font_main)
    ax1.set_ylabel('500 步验证平均回报', fontproperties=font_main, color='#2b6cb0')
    ax1_r.set_ylabel('满步完成率 (%)', fontproperties=font_main, color='#e07a5f')
    ax1.set_ylim(385, 508)
    ax1_r.set_ylim(40, 105)
    ax1.set_title('(a) 离散 DQN 验证收敛曲线', fontproperties=font_title)
    style_ax(ax1)
    for lbl in ax1_r.get_yticklabels():
        lbl.set_fontproperties(font_main)
    ax1_r.spines['top'].set_visible(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, prop=font_legend, loc='lower right', frameon=False)

    ch = results['methods']['continuous']['history']
    c_steps = [r['env_step'] / 1000.0 for r in ch]
    c_peak = [r['wide']['peak_displacement'] for r in ch]
    c_j = [r['wide']['J'] / 1000.0 for r in ch]
    ax2.plot(c_steps, c_peak, marker='o', markersize=4.2, color='#1b7f3b', label='宽域平均峰值位移 (m)')
    ax2_r = ax2.twinx()
    ax2_r.plot(c_steps, c_j, marker='^', markersize=4.0, linestyle='--', color='#3d5a80', label='宽域总代价 J ($\\times 10^3$)')
    ax2.set_xlabel('连续环境交互步数（$\\times 10^3$，512 并行）', fontproperties=font_main)
    ax2.set_ylabel('宽域平均峰值位移 (m)', fontproperties=font_main, color='#1b7f3b')
    ax2_r.set_ylabel('宽域折扣总代价 ($\\times 10^3$)', fontproperties=font_main, color='#3d5a80')
    ax2.set_ylim(1.58, 1.84)
    ax2_r.set_ylim(1.45, 2.15)
    ax2.set_title('(b) 连续 TD3 验证收敛曲线', fontproperties=font_title)
    style_ax(ax2)
    for lbl in ax2_r.get_yticklabels():
        lbl.set_fontproperties(font_main)
    ax2_r.spines['top'].set_visible(False)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, prop=font_legend, loc='upper right', frameon=False)

    export_pair(fig, 'hyperplane_and_training')

    # 2. matrix_convergence: nonlinear control law u(theta), fine-group survival, and joint radius profile
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 3.35), layout='constrained')

    thetas_deg = np.linspace(-89.2, 89.2, 361)
    thetas_rad = np.deg2rad(thetas_deg)
    u_gym = np.array([env.deterministic_action(np.array([0.0, 0.0, th, 0.0]), gw, gb, True) for th in thetas_rad])
    u_lqr = g_dare[2] * thetas_rad
    u_td3 = np.array([env.deterministic_action(np.array([0.0, 0.0, th, 0.0]), cw, cb, False) for th in thetas_rad])

    ax1.plot(thetas_deg, u_td3, color='#1b7f3b', label='连续 TD3')
    ax1.plot(thetas_deg, u_lqr, color='#3d5a80', linestyle='--', label='解析 LQR')
    ax1.plot(thetas_deg, u_gym, color='#e07a5f', linestyle='-.', label='离散 DQN (±10 N)')
    ax1.set_xlabel('初始摆角 θ (deg，其余状态为 0)', fontproperties=font_main)
    ax1.set_ylabel('控制推力 u (N)', fontproperties=font_main)
    ax1.set_yscale('symlog', linthresh=25.0)
    ax1.set_title('(a) 全角度推力响应曲线', fontproperties=font_title)
    style_ax(ax1)
    ax1.legend(prop=font_legend, loc='upper left', frameon=False)

    wide_init = env.sample_states(np.random.default_rng(2026), 10000, True, False)
    rows_lqr = np.zeros((2, 6), dtype=np.float64)
    rows_lqr[0, :4] = g_dare / env.FORCE_UNIT
    lqr_metrics = env.evaluate_compact(wide_init, rows_lqr[None])[0]
    lqr_fine = group_rates(wide_init, lqr_metrics, FINE_ANGLE_GROUPS)
    gym_fine = results['methods']['gym']['suites']['wide']['fine_angle_groups']
    td3_fine = results['methods']['continuous']['suites']['wide']['fine_angle_groups']

    bin_centers = [0.5 * (lo + hi) for lo, hi in FINE_ANGLE_GROUPS]
    bin_keys = [f'{lo}-{hi}' for lo, hi in FINE_ANGLE_GROUPS]
    ax2.plot(bin_centers, [100.0 * td3_fine[k] for k in bin_keys], marker='o', markersize=3.5, color='#1b7f3b', label='连续 TD3')
    ax2.plot(bin_centers, [100.0 * lqr_fine[k] for k in bin_keys], marker='^', markersize=3.5, linestyle='--', color='#3d5a80', label='解析 LQR')
    ax2.plot(bin_centers, [100.0 * gym_fine[k] for k in bin_keys], marker='s', markersize=3.5, linestyle='-.', color='#e07a5f', label='离散 DQN')
    ax2.axhline(90.0, color='#dc2626', linestyle=':', linewidth=1.0, label='90% 参考线')
    ax2.set_xlabel('无符号初始倾角区间中心 $|\\theta_0|$ (deg)', fontproperties=font_main)
    ax2.set_ylabel('3587 步存活率 (%)', fontproperties=font_main)
    ax2.set_ylim(-4, 106)
    ax2.set_title('(b) 宽域测试集各 5° 区间存活率对比', fontproperties=font_title)
    style_ax(ax2)
    ax2.legend(prop=font_legend, loc='center right', frameon=False)

    radii_map = results['methods']['continuous']['suites']['wide']['joint_radius_by_group_m']
    signed_bins = sorted(
        [(float(k.split('..')[0]), float(k.split('..')[1]), radii_map[k]) for k in radii_map],
        key=lambda t: t[0],
    )
    s_centers = [0.5 * (lo + hi) for lo, hi, _ in signed_bins]
    s_radii = [val for _, _, val in signed_bins]
    ax3.plot(s_centers, s_radii, marker='o', markersize=3.2, color='#1b7f3b', label='各区间 90% 联合峰值半径')
    ax3.axhline(1.6312, color='#2b6cb0', linestyle='--', linewidth=1.1, label='宽域均值 1.63 m')
    ax3.set_yscale('log')
    ax3.set_xlabel('有符号初始摆角 $\\theta_0$ (deg)', fontproperties=font_main)
    ax3.set_ylabel('区间 90% 分位峰值位移 (m，对数轴)', fontproperties=font_main)
    ax3.set_title('(c) 全 36 个有符号 5° 区间位移包络', fontproperties=font_title)
    style_ax(ax3)
    ax3.legend(prop=font_legend, loc='upper center', frameon=False)

    export_pair(fig, 'matrix_convergence')

    # 3. ood_response_and_basin: top row micro settling comparison; bottom row 83 deg & -87 deg full rescues
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 5.6), layout='constrained')

    s_micro = np.array([0.042, -0.035, 0.044, 0.038], dtype=np.float64)
    n_micro_steps = 400  # 8.0 seconds
    tr_gym, u_tr_gym = _rollout_trace(s_micro, gw, gb, True, n_micro_steps)
    tr_td3, u_tr_td3 = _rollout_trace(s_micro, cw, cb, False, n_micro_steps)
    t_g = np.arange(len(tr_gym)) * 0.02
    t_c = np.arange(len(tr_td3)) * 0.02

    axes[0, 0].plot(t_g, np.rad2deg(tr_gym[:, 2]), color='#e07a5f', alpha=0.9, label='离散 DQN')
    axes[0, 0].plot(t_c, np.rad2deg(tr_td3[:, 2]), color='#1b7f3b', label='连续 TD3')
    axes[0, 0].set_ylabel('摆角 θ (deg)', fontproperties=font_main)
    axes[0, 0].set_xlabel('时间 t (s)', fontproperties=font_main)
    axes[0, 0].set_title('(a) 微幅初态摆角变化', fontproperties=font_title)
    style_ax(axes[0, 0])
    axes[0, 0].legend(prop=font_legend, loc='upper right', frameon=False)

    axes[0, 1].plot(t_g, tr_gym[:, 0], color='#e07a5f', alpha=0.9, label='离散 DQN')
    axes[0, 1].plot(t_c, tr_td3[:, 0], color='#1b7f3b', label='连续 TD3')
    axes[0, 1].set_ylabel('小车位置 x (m)', fontproperties=font_main)
    axes[0, 1].set_xlabel('时间 t (s)', fontproperties=font_main)
    axes[0, 1].set_title('(b) 微幅初态小车位移', fontproperties=font_title)
    style_ax(axes[0, 1])
    axes[0, 1].legend(prop=font_legend, loc='upper right', frameon=False)

    axes[0, 2].step(t_g[:125], u_tr_gym[:125], where='post', color='#e07a5f', alpha=0.85, linewidth=1.0, label='离散 DQN (±10 N)')
    axes[0, 2].plot(t_c[:125], u_tr_td3[:125], color='#1b7f3b', linewidth=1.6, label='连续 TD3')
    axes[0, 2].set_ylim(-12.5, 15.5)
    axes[0, 2].set_ylabel('控制推力 u (N)', fontproperties=font_main)
    axes[0, 2].set_xlabel('时间 t (s)', fontproperties=font_main)
    axes[0, 2].set_title('(c) 微幅初态前 2.5 s 推力', fontproperties=font_title)
    style_ax(axes[0, 2])
    axes[0, 2].legend(prop=font_legend, loc='upper right', frameon=True, facecolor='white', framealpha=0.9, edgecolor='none')

    s_hi_pos = np.array([-0.35, -0.25, np.deg2rad(82.0), 0.20], dtype=np.float64)
    s_hi_neg = np.array([0.30, 0.20, np.deg2rad(-86.0), -0.15], dtype=np.float64)
    n_wide_steps = 1100  # 22.0 seconds
    tr_p, u_p = _rollout_trace(s_hi_pos, cw, cb, False, n_wide_steps)
    tr_n, u_n = _rollout_trace(s_hi_neg, cw, cb, False, n_wide_steps)
    tp = np.arange(len(tr_p)) * 0.02
    tn = np.arange(len(tr_n)) * 0.02

    axes[1, 0].plot(tp, np.rad2deg(tr_p[:, 2]), color='#2b6cb0', label='初态 +82.0°')
    axes[1, 0].plot(tn, np.rad2deg(tr_n[:, 2]), color='#1b7f3b', linestyle='--', label='初态 -86.0°')
    axes[1, 0].axhline(0.0, color='#94a3b8', linewidth=0.7, linestyle=':')
    axes[1, 0].set_ylabel('摆角 θ (deg)', fontproperties=font_main)
    axes[1, 0].set_xlabel('时间 t (s)', fontproperties=font_main)
    axes[1, 0].set_title('(d) 近水平大倾角扶正摆角轨迹', fontproperties=font_title)
    style_ax(axes[1, 0])
    axes[1, 0].legend(prop=font_legend, loc='upper right', frameon=False)

    axes[1, 1].plot(tp, tr_p[:, 0], color='#2b6cb0', label='初态 +82.0°')
    axes[1, 1].plot(tn, tr_n[:, 0], color='#1b7f3b', linestyle='--', label='初态 -86.0°')
    axes[1, 1].axhline(0.0, color='#94a3b8', linewidth=0.7, linestyle=':')
    axes[1, 1].set_ylabel('小车位置 x (m)', fontproperties=font_main)
    axes[1, 1].set_xlabel('时间 t (s)', fontproperties=font_main)
    axes[1, 1].set_title('(e) 近水平大倾角借道制动与回中', fontproperties=font_title)
    style_ax(axes[1, 1])
    axes[1, 1].legend(prop=font_legend, loc='upper right', frameon=False)

    axes[1, 2].plot(tp[:150], u_p[:150], color='#2b6cb0', label='初态 +82.0°（前 3 s）')
    axes[1, 2].plot(tn[:150], u_n[:150], color='#1b7f3b', linestyle='--', label='初态 -86.0°（前 3 s）')
    axes[1, 2].axhline(0.0, color='#94a3b8', linewidth=0.7, linestyle=':')
    axes[1, 2].set_ylabel('控制推力 u (N)', fontproperties=font_main)
    axes[1, 2].set_xlabel('时间 t (s)', fontproperties=font_main)
    axes[1, 2].set_title('(f) 首步脉冲捕获与快速衰减推力', fontproperties=font_title)
    style_ax(axes[1, 2])
    axes[1, 2].legend(prop=font_legend, loc='upper right', frameon=False)

    export_pair(fig, 'ood_response_and_basin')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--show', action='store_true')
    parser.add_argument('--save-assets', action='store_true')
    args = parser.parse_args()
    results = json.loads((ROOT / 'results.json').read_text())
    fields = ('J', 'J_state', 'J_control', 'survival_rate', 'survival_steps', 'peak_displacement')
    print('task / suite\t' + '\t'.join(fields))
    for task, method in results['methods'].items():
        for suite, values in method['suites'].items():
            print(f'{task} / {suite}\t' + '\t'.join(f'{values[key]:.6g}' for key in fields))
    if args.save_assets:
        save_report_assets(results)
    if args.show:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
        for ax, field in zip(axes.flat, fields):
            for offset, suite in ((-0.18, 'micro'), (0.18, 'wide')):
                tasks = list(results['methods'])
                ax.bar(
                    [i + offset for i in range(len(tasks))],
                    [results['methods'][task]['suites'][suite][field] for task in tasks],
                    width=0.36,
                    label=suite,
                )
            ax.set_xticks(range(len(tasks)), tasks)
            ax.set_title(field)
            ax.legend()
        plt.show()


if __name__ == '__main__':
    main()
