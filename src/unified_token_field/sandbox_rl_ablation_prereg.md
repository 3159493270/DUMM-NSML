# Shared-field RL ablation prereg (2026-12-24)

Question: previous shared-field REINFORCE smoke was negative; is it due to
parallel training, or does a single-env policy also fail? Use identical eval protocol.

## Arms
- shared: color/position alternate, 300 episodes per env.
- color_only: 300 color episodes.
- position_only: 300 position episodes.
- random: uniform action baseline (20 episodes per env, same eval env seeds).

## Fixed eval protocol
- Greedy eval; 20 episodes; eval env seeds: color=20260707, position=20260708.
- Random baseline uses the SAME env seeds/episode order.
- Report success rate, mean reward, mean steps, and action count distribution.
- Training: same REINFORCE+value baseline config as prereg; same init seed;
  no labels in training; only eval reads info["success"].

## Not claiming
This is still a small smoke; no L1/paper claim. Negative results preserved.
