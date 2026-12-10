# Settings: A3-t-noinv / A3-t-hunger, seed 0, 2026-12-04

## Run identity
- Run dirs: `20261205T025437Z_cleanup_suffix_A3-t-noinv_s0_start042_5e7_a1cbb42fc9ac`, `20261205T030736Z_cleanup_suffix_A3-t-hunger_s0_start042_5e7_a1cbb42fc9ac`
- Git commit: 3bf5c16 (branch phase0-setup), dirty (uncommitted: conditions.py, global_state.py, ippo_cnn_cleanup_suffix.py, clean_up.py, launch.py, diag_rollout.py, test_suffix.py)
- Upstream SocialJax commit: 67383704d5e54fb4d49a3dbc7f50afa92ccfa6db
- Entry: `scripts/launch.py --env cleanup_suffix --condition <C> --seed 0 --no-gif --tag start042_5e7 -- ENV_KWARGS.initial_dirt_fraction=0.42 TOTAL_TIMESTEPS=5e7`
- Config: `algorithms/IPPO/config/ippo_cnn_cleanup_suffix.yaml` (+ `ippo_base.yaml`, `reward/individual.yaml`)
- Hardware: RunPod RTX 4090; JAX 0.6.2 (GPU); Python 3.10.22
- Wall time: 778 s (noinv), 776 s (hunger)

## Environment (Cleanup)
- Env: clean_up
- Agents: 7
- Episode length: 1000 steps
- Outer steps: 1
- View: 7x7, egocentric, rotated to heading
- Obs: CNN, 7x7x19
- Map: upstream Cleanup map (unchanged)
- Start pollution: initial_dirt_fraction 0.42 (70 of 167 cells dirt, random placement per reset)
- Apple threshold (thresholdDepletion): 0.4
- thresholdRestoration: 0.0
- maxAppleGrowthRate: 0.05
- dirtSpawnProbability: 0.5
- delayStartOfDirtSpawning: 50 steps
- Rewards: individual (shared_rewards False), 7 per apple (1 x num_agents, upstream env code)
- Inequity aversion / SVO / interest / cf / smooth rewards: off
- Actions: 9 (turn left, turn right, 4 moves, stay, zap, clean)
- Clean beam: 4 cells (1 ahead, 2 ahead, ahead-left, ahead-right)
- Episodes: fixed length, all envs reset together

## Differences from upstream SocialJax
- obs_size 7 (upstream 11)
- initial_dirt_fraction 0.42 (upstream: map default, 0.47 pollution at reset)
- Rewards individual (upstream cleanup config: common)
- PARAMETER_SHARING False, one network per agent (upstream True)
- Per-agent action sampling keys (upstream: one key for all agents)
- Suffix network (SuffixActorCritic) instead of ActorCritic
- Observation channels 15-17 zeroed (apple counts hidden)
- Extra logging (collective return, pollution/apple/clean-shot bins, per-agent returns)
- `env.get_obs` read-only accessor (no behaviour change)
- SEED 0 (upstream 30); TOTAL_TIMESTEPS 5e7 (upstream 1e8); GIF off; wandb off

## Condition
- A3-t-noinv
  - Suffix (4): pollution, apples on map / apple cells, agents within 2 cells of river, time = 0
  - Hidden obs channels: 15 (others' "has eaten" flag), 16-17 (inventory / own apple count)
- A3-t-hunger
  - Suffix (7): the 4 above + own_recent / 10, group_recent / 50, clean_recent / 10
  - own_recent, group_recent: decaying sum of apples eaten, decay 1 - 1/50 per step
  - clean_recent: decaying sum of effective clean shots (all agents), decay 1 - 1/20 per step
  - Tracker reset at episode end
  - Hidden obs channels: 15-17

## Network (per agent)
- CNN: Conv 32 5x5, Conv 32 3x3, Conv 32 3x3, Dense 64
- Suffix concatenated after the CNN Dense 64
- Actor: Dense 64, Dense 9 (Categorical)
- Critic: Dense 64, Dense 1
- Activation: ReLU
- Init: orthogonal (sqrt 2 hidden, 0.01 actor out, 1.0 critic out), bias 0

## PPO
- Algorithm: IPPO (independent PPO)
- TOTAL_TIMESTEPS: 5e7
- NUM_ENVS: 256
- NUM_STEPS (rollout): 1000
- NUM_UPDATES: 195
- UPDATE_EPOCHS: 2
- NUM_MINIBATCHES: 500
- MINIBATCH_SIZE: 512
- LR: 5e-4, linear anneal to 0 (ANNEAL_LR True)
- Optimizer: Adam, eps 1e-5
- MAX_GRAD_NORM: 0.5
- GAMMA: 0.99
- GAE_LAMBDA: 0.95
- CLIP_EPS: 0.2
- ENT_COEF: 0.01
- VF_COEF: 0.5
- Advantage normalization: per minibatch
- Value clipping: yes (CLIP_EPS)
- REW_SHAPING_HORIZON / SHAPING_BEGIN: 2.5e6 / 1e6 (unused by this script)
- SEED: 0; NUM_SEEDS: 1
