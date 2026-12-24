# Ablation v2 prereg: fix ColorSandboxEnv terminal wrong pick (2026-12-24)

Reason: v1 ablation showed all policies collapsed; color_only learned to pick
immediately because wrong pick ended the episode. This is an environment
termination issue, not a model result.

## Change (only this)
- `ColorSandboxEnvV2`: correct pick -> success + done; wrong pick -> -0.25 but
  continue; empty pick -> -0.05 but continue. Old `ColorSandboxEnv` and v1
  negative results are preserved.
- Position env unchanged.

## Protocol
- Same fixed eval: 20 episodes greedy, seeds color=20260707, position=20260708.
- Same training: 300 episodes/env, REINFORCE+value, same seed/config.
- Arms: shared, color_only, position_only, random.
- Goal: see if color policy still collapses to pick-only; if not, compare with
  position and random. Still smoke; not L1/paper; negative preserved.
