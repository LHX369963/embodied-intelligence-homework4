# 具身智能基础作业四：强化学习实现倒立摆控制

在统一的高精度含摩擦阻尼一级直线倒立摆仿真环境（1 kHz 四阶 Runge-Kutta 积分，50 Hz 零阶保持控制）中，实现并对比传统 OpenAI Gym 离散 Dueling Double DQN 与全角度无约束连续 TD3 控制器，并与平衡点解析 DARE-LQR 同台评测。

## 仓库结构

- `env.py`：1 kHz 四阶 Runge-Kutta 物理积分器、触地吸收态结算、初态采样与并行评测。
- `model.py`：共用的 `4 -> 64 -> 64` Tanh 多层感知机策略定义与权重导入导出。
- `fast_train.py`：离散 Dueling Double DQN 与连续 TD3 训练脚本（三路独立随机流隔离）。
- `train.py`：环境自检、平衡点解析 LQR 求解与固定种子 2026 万样本统一评测脚本。
- `plot_results.py`：训练收敛曲线、全角度控制律与时域响应绘图脚本。
- `checkpoints/gym.pt`：离散 DQN 模型权重。
- `checkpoints/continuous.pt`：连续 TD3 模型权重。

## 环境安装

```bash
pip install -r requirements.txt
```

## 快速复现

```bash
# 1. 运行物理积分、触地奖励与模型一致性自检
python3 train.py --check

# 2. 使用已保存权重运行固定种子 2026 万样本评测（生成 results.json 与 rollout_data.npz）
python3 train.py --evaluate

# 3. 从头重新训练离散 DQN 与连续 TD3 模型
python3 fast_train.py --task gym --save
python3 fast_train.py --task continuous --save

# 4. 生成结果图（输出至 assets/）
python3 plot_results.py --save-assets
```

## 主要测试结果（固定种子 2026，每集 10,000 局，上限 3,587 步）

| 测试集 | 控制方案 | 存活率 | 静定率 | 总代价 $J$ | 平均峰值位移 |
| --- | --- | ---: | ---: | ---: | ---: |
| 微幅集 $[-0.05, 0.05]^4$ | 离散 DQN | 79.67% | 0.00% | 87.52 | 5.716 m |
| 微幅集 $[-0.05, 0.05]^4$ | 解析 LQR | 100.00% | 100.00% | 0.21 | 0.056 m |
| 微幅集 $[-0.05, 0.05]^4$ | 连续 TD3 | 100.00% | 100.00% | 0.65 | 0.053 m |
| 宽域集 $p_0$ | 离散 DQN | 0.42% | 0.00% | 2511.78 | 17.975 m |
| 宽域集 $p_0$ | 解析 LQR | 75.69% | 75.69% | 881.40 | 1.895 m |
| 宽域集 $p_0$ | 连续 TD3 | 99.99% | 99.99% | 1553.46 | 1.631 m |
| 均匀角集 $(-90^\circ, 90^\circ)$ | 连续 TD3 | 98.97% | 98.97% | 26841.50 | 6.813 m |
