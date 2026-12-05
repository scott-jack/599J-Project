from types import SimpleNamespace
"""Unit tests for the 599J global-state suffix (suffix/). Run: python -m pytest tests/test_suffix.py"""
import hashlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from algorithms.utils import load_params, save_params
import socialjax
from socialjax.environments.cleanup.clean_up import (
    Actions,
    Items,
    ROTATIONS,
    STEP_MOVE,
)
from suffix.conditions import apply_condition, check_condition, uses_suffix
from suffix.global_state import (
    SUFFIX_DIM,
    SUFFIX_NAMES,
    SUFFIX_NAMES_WITH_HISTORY,
    TIME_INDEX,
    cleanup_history_counts,
    make_cleanup_global_state,
    river_zone_mask,
)
from suffix.network import SuffixActorCritic


@pytest.fixture(scope="module")
def env():
    return socialjax.make("clean_up", num_agents=7, num_inner_steps=1000, obs_size=7, initial_dirt_fraction=0.3)


def test_shape_dtype_and_reset_values(env):
    gs_fn = make_cleanup_global_state(env)
    _, state = env.reset(jax.random.PRNGKey(0))
    gs = gs_fn(state)
    assert gs.shape == (SUFFIX_DIM,) and gs.dtype == jnp.float32
    # initial_dirt_fraction=0.3: round(0.3 * 167) = 50 dirt cells -> 50 / 167
    assert abs(float(gs[0]) - 50 / 167) < 1e-6
    assert float(gs[1]) == 0.0  # no apples at reset
    assert float(gs[TIME_INDEX]) == 0.0


def test_pollution_matches_env_formula(env):
    gs_fn = make_cleanup_global_state(env)
    _, state = env.reset(jax.random.PRNGKey(1))
    dirt = int(jnp.sum(state.potential_dirt_and_dirt_label == Items.dirt))
    denom = len(state.potential_dirt_and_dirt_locs) + len(env.RIVER)
    assert abs(float(gs_fn(state)[0]) - dirt / denom) < 1e-6


def test_jit_vmap_and_time_advances(env):
    gs_fn = jax.jit(jax.vmap(make_cleanup_global_state(env)))
    keys = jax.random.split(jax.random.PRNGKey(2), 3)
    _, states = jax.vmap(env.reset)(keys)
    acts = [jnp.full((3,), 6, dtype=jnp.int32) for _ in range(env.num_agents)]  # all "stay"
    _, states, _, _, _ = jax.vmap(env.step)(keys, states, acts)
    gs = gs_fn(states)
    assert gs.shape == (3, SUFFIX_DIM)
    np.testing.assert_allclose(np.asarray(gs[:, TIME_INDEX]), 1 / 1000, rtol=1e-6)
    assert np.all((np.asarray(gs) >= 0) & (np.asarray(gs) <= 1))


def test_apples_count(env):
    gs_fn = make_cleanup_global_state(env)
    _, state = env.reset(jax.random.PRNGKey(3))
    locs = np.asarray(env.POTENTIAL_APPLE)[:5]
    grid = state.grid.at[locs[:, 0], locs[:, 1]].set(Items.apple)
    gs = gs_fn(state.replace(grid=grid))
    assert abs(float(gs[1]) - 5 / len(env.POTENTIAL_APPLE)) < 1e-6


def test_river_zone(env):
    zone = river_zone_mask(env)
    river = np.asarray(env.RIVER)
    assert zone[river[:, 0], river[:, 1]].all()  # river cells are in the zone
    apples = np.asarray(env.POTENTIAL_APPLE)
    assert not zone[apples[:, 0], apples[:, 1]].all()  # most of the orchard is not
    gs_fn = make_cleanup_global_state(env)
    _, state = env.reset(jax.random.PRNGKey(4))
    on_river = jnp.tile(jnp.array([[river[0, 0], river[0, 1], 0]], dtype=state.agent_locs.dtype), (env.num_agents, 1))
    assert float(gs_fn(state.replace(agent_locs=on_river))[2]) == 1.0


def test_conditions():
    gs = jnp.array([[0.3, 0.2, 0.5, 0.7], [0.1, 0.0, 1.0, 0.25]])
    np.testing.assert_array_equal(apply_condition("A3", gs), gs)
    a1 = np.asarray(apply_condition("A1", gs))
    np.testing.assert_array_equal(a1[:, :TIME_INDEX], 0.0)
    np.testing.assert_array_equal(a1[:, TIME_INDEX], np.asarray(gs[:, TIME_INDEX]))
    assert not uses_suffix("A0") and uses_suffix("A1") and uses_suffix("A3")
    assert SUFFIX_DIM == 4
    with pytest.raises(ValueError, match="requires suffix_include_history=true"):
        check_condition("B")
    with pytest.raises(ValueError, match="requires suffix_include_history=true"):
        check_condition("A3B")
    with pytest.raises(NotImplementedError):
        check_condition("A2")


def test_history_condition_slot_masks():
    gs = jnp.array([0.11, 0.22, 0.33, 0.44, 0.55, 0.66], dtype=jnp.float32)
    assert len(SUFFIX_NAMES_WITH_HISTORY) == 6
    check_condition("A1", include_history=True)
    check_condition("A3", include_history=True)
    check_condition("B", include_history=True)
    check_condition("A3B", include_history=True)
    np.testing.assert_array_equal(
        apply_condition("A1", gs),
        jnp.array([0.0, 0.0, 0.0, 0.44, 0.0, 0.0]),
    )
    np.testing.assert_array_equal(
        apply_condition("A3", gs),
        jnp.array([0.11, 0.22, 0.33, 0.44, 0.0, 0.0]),
    )
    np.testing.assert_array_equal(
        apply_condition("B", gs),
        jnp.array([0.0, 0.0, 0.0, 0.44, 0.55, 0.66]),
    )
    np.testing.assert_array_equal(apply_condition("A3B", gs), gs)
    assert len(SUFFIX_NAMES) == 4


def test_suffix_network_uses_suffix(env):
    shape = env.observation_space()[0].shape
    net = SuffixActorCritic(env.action_space().n)
    img = jnp.zeros((2, *shape))
    params = net.init(jax.random.PRNGKey(0), (img, jnp.zeros((2, SUFFIX_DIM))))
    pi0, v0 = net.apply(params, (img, jnp.zeros((2, SUFFIX_DIM))))
    pi1, v1 = net.apply(params, (img, jnp.ones((2, SUFFIX_DIM))))
    assert v0.shape == (2,) and pi0.logits.shape == (2, env.action_space().n)
    assert not np.allclose(np.asarray(v0), np.asarray(v1))  # the suffix reaches the critic
    assert not np.allclose(np.asarray(pi0.logits), np.asarray(pi1.logits))  # and the actor


def test_flags_off_preserve_reset_and_suffix():
    default_env = socialjax.make(
        "clean_up", num_agents=7, num_inner_steps=1000, obs_size=7, initial_dirt_fraction=0.3
    )
    explicit_env = socialjax.make(
        "clean_up",
        num_agents=7,
        num_inner_steps=1000,
        obs_size=7,
        initial_dirt_fraction=0.3,
        randomize_start_pollution=False,
        start_pollution_max=0.3,
    )
    key = jax.random.PRNGKey(123)
    _, default_state = default_env.reset(key)
    _, explicit_state = explicit_env.reset(key)
    np.testing.assert_array_equal(default_state.grid, explicit_state.grid)
    np.testing.assert_array_equal(
        default_state.potential_dirt_and_dirt_label,
        explicit_state.potential_dirt_and_dirt_label,
    )
    default_gs = make_cleanup_global_state(default_env, include_spawn_rate=False)(default_state)
    explicit_gs = make_cleanup_global_state(explicit_env, include_spawn_rate=False)(explicit_state)
    np.testing.assert_array_equal(default_gs, explicit_gs)
    assert default_gs.shape == (SUFFIX_DIM,)


def test_randomized_start_under_jit_vmap():
    env = socialjax.make(
        "clean_up",
        num_agents=7,
        num_inner_steps=1000,
        obs_size=7,
        initial_dirt_fraction=None,
        randomize_start_pollution=True,
        start_pollution_max=0.3,
        jit=True,
    )
    gs_fn = jax.jit(jax.vmap(make_cleanup_global_state(env)))
    keys = jax.random.split(jax.random.PRNGKey(456), 16)
    _, states = jax.vmap(env.reset)(keys)
    gs = gs_fn(states)
    fractions = np.asarray(gs[:, 0])
    assert np.all(fractions >= 0.0)
    assert np.all(fractions <= 0.3 + 1e-6)
    assert len(np.unique(fractions)) > 1


def test_default_flags_match_prechange_fixed_action_signature():
    env = socialjax.make(
        "clean_up",
        num_agents=2,
        num_inner_steps=1000,
        obs_size=7,
        initial_dirt_fraction=0.3,
        shared_rewards=False,
        jit=True,
    )
    obs, state = env.reset(jax.random.PRNGKey(1729))
    digest = hashlib.sha256()

    def add(value):
        array = np.asarray(value)
        digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())

    for value in obs:
        add(value)
    add(make_cleanup_global_state(env)(state))
    for step in range(100):
        actions = [
            jnp.asarray((step + agent) % env.action_space().n, dtype=jnp.int32)
            for agent in range(env.num_agents)
        ]
        obs, state, reward, done, info = env.step(
            jax.random.PRNGKey(2000 + step),
            state,
            actions,
        )
        for value in obs:
            add(value)
        add(reward)
        for key in sorted(done):
            add(done[key])
        for key in sorted(info):
            add(info[key])
        for name in (
            "grid",
            "agent_locs",
            "agent_invs",
            "potential_dirt_and_dirt_label",
            "inner_t",
        ):
            add(getattr(state, name))
    assert digest.hexdigest() == "bde49d6a2303fa6e6d5195705fbe3acc3e64def0a6ef1fe7533b74aaec7a5718"


def test_remove_apple_counter_masks_all_inventory_channels():
    env = socialjax.make(
        "clean_up",
        num_agents=2,
        remove_apple_counter=True,
        initial_dirt_fraction=0.3,
    )
    _, state = env.reset(jax.random.PRNGKey(601))
    changed_inventory = state.agent_invs.at[0].set(
        jnp.array([8, 8], dtype=state.agent_invs.dtype)
    ).at[1].set(
        jnp.array([4, 4], dtype=state.agent_invs.dtype)
    )
    changed_state = state.replace(agent_invs=changed_inventory)
    actions = [jnp.asarray(Actions.stay), jnp.asarray(Actions.stay)]
    obs_original = env.step(jax.random.PRNGKey(602), state, actions)[0]
    obs_changed = env.step(jax.random.PRNGKey(602), changed_state, actions)[0]
    np.testing.assert_array_equal(obs_original, obs_changed)


def test_history_starts_rises_decays_and_is_per_agent():
    env = socialjax.make(
        "clean_up",
        num_agents=2,
        num_inner_steps=1000,
        obs_size=7,
        initial_dirt_fraction=0.3,
        suffix_include_history=True,
        history_window=50,
    )
    _, state = env.reset(jax.random.PRNGKey(710))
    own0, group0 = cleanup_history_counts(state, 50)
    np.testing.assert_array_equal(own0, jnp.zeros((2,), dtype=jnp.float32))
    assert float(group0) == 0.0
    global_state = make_cleanup_global_state(
        env,
        include_history=True,
        history_window=50,
        history_cap=10.0,
    )
    np.testing.assert_array_equal(global_state(state)[:, 4:], 0.0)

    locs = np.asarray(state.agent_locs)
    grid = np.asarray(state.grid)
    move_action = None
    target = None
    for action in (Actions.up, Actions.down, Actions.left, Actions.right):
        candidate = (
            locs[0]
            + np.asarray(ROTATIONS[action])
            + np.asarray(STEP_MOVE[action])
        )
        candidate[:2] = np.clip(
            candidate[:2],
            [0, 0],
            [env.GRID_SIZE_ROW - 1, env.GRID_SIZE_COL - 1],
        )
        if (
            grid[candidate[0], candidate[1]] == Items.empty
            and not np.array_equal(candidate[:2], locs[1, :2])
        ):
            move_action = action
            target = candidate
            break
    assert move_action is not None and target is not None

    state_with_apple = state.replace(
        grid=state.grid.at[target[0], target[1]].set(Items.apple)
    )
    _, after_eating, _, _, _ = env.step(
        jax.random.PRNGKey(711),
        state_with_apple,
        [jnp.asarray(move_action), jnp.asarray(Actions.stay)],
    )
    raw_own, raw_group = cleanup_history_counts(after_eating, 50)
    assert float(raw_own[0]) > float(raw_own[1])
    assert float(raw_group) == pytest.approx(float(jnp.mean(raw_own)))
    suffix = global_state(after_eating)
    assert suffix.shape == (2, 6)
    assert float(suffix[0, 4]) > float(suffix[1, 4])
    np.testing.assert_array_equal(suffix[:, 5], jnp.full((2,), suffix[0, 5]))

    _, after_decay, _, _, _ = env.step(
        jax.random.PRNGKey(712),
        after_eating,
        [jnp.asarray(Actions.stay), jnp.asarray(Actions.stay)],
    )
    decayed_own, _ = cleanup_history_counts(after_decay, 50)
    assert float(decayed_own[0]) < float(raw_own[0])


def test_dirt_spawn_scale_halves_rate_approximately():
    batch_size = 128
    n_steps = 120

    def mean_dirt_count(scale):
        env = socialjax.make(
            "clean_up",
            num_agents=2,
            num_inner_steps=1000,
            obs_size=7,
            initial_dirt_fraction=0.0,
            dirt_spawn_scale=scale,
        )
        reset_keys = jax.random.split(jax.random.PRNGKey(801), batch_size)
        _, states = jax.vmap(env.reset)(reset_keys)
        actions = [
            jnp.full((batch_size,), Actions.stay, dtype=jnp.int32)
            for _ in range(env.num_agents)
        ]

        def step(carry, _):
            states, key = carry
            key, step_key = jax.random.split(key)
            step_keys = jax.random.split(step_key, batch_size)
            _, states, _, _, _ = jax.vmap(env.step)(step_keys, states, actions)
            return (states, key), None

        (states, _), _ = jax.lax.scan(
            step,
            (states, jax.random.PRNGKey(802)),
            None,
            length=n_steps,
        )
        dirt_counts = jnp.sum(
            states.potential_dirt_and_dirt_label == Items.dirt,
            axis=-1,
        )
        return float(jnp.mean(dirt_counts))

    full_rate = mean_dirt_count(1.0)
    half_rate = mean_dirt_count(0.5)
    ratio = half_rate / full_rate
    print(f"dirt_spawn_scale_means: scale_1={full_rate:.3f} scale_0.5={half_rate:.3f} ratio={ratio:.3f}")
    assert 0.4 <= ratio <= 0.6


def test_random_policy_history_percentiles(capsys):
    num_rollouts = 32
    num_steps = 1000
    history_window = 50
    env = socialjax.make(
        "clean_up",
        num_agents=2,
        num_inner_steps=1000,
        obs_size=7,
        initial_dirt_fraction=None,
        randomize_start_pollution=True,
        start_pollution_max=0.15,
        suffix_include_history=True,
        history_window=history_window,
    )
    reset_keys = jax.random.split(jax.random.PRNGKey(900), num_rollouts)
    _, states = jax.vmap(env.reset)(reset_keys)

    def step(carry, _):
        states, key = carry
        key, action_key, env_key = jax.random.split(key, 3)
        action_keys = jax.random.split(action_key, env.num_agents)
        actions = [
            jax.random.randint(
                action_keys[agent],
                shape=(num_rollouts,),
                minval=0,
                maxval=env.action_space().n,
            )
            for agent in range(env.num_agents)
        ]
        step_keys = jax.random.split(env_key, num_rollouts)
        _, states, _, _, _ = jax.vmap(env.step)(step_keys, states, actions)
        own, group = jax.vmap(
            lambda state: cleanup_history_counts(state, history_window)
        )(states)
        return (states, key), (own, group)

    (_, _), (own_history, group_history) = jax.jit(
        lambda state: jax.lax.scan(
            step,
            (state, jax.random.PRNGKey(901)),
            None,
            length=num_steps,
        )
    )(states)
    own_values = np.asarray(own_history).reshape(-1)
    group_values = np.asarray(group_history).reshape(-1)
    for name, values in (("own_recent", own_values), ("group_recent", group_values)):
        p50, p90, p99, maximum = np.percentile(values, [50, 90, 99, 100])
        above_10 = np.mean(values > 10.0)
        print(
            f"random_policy_{name}: P50={p50:.6f} P90={p90:.6f} "
            f"P99={p99:.6f} max={maximum:.6f} fraction_above_10={above_10:.6f}"
        )
    captured = capsys.readouterr()
    print(captured.out, end="")
    assert np.isfinite(own_values).all() and np.isfinite(group_values).all()


def test_two_agent_history_rollout_and_checkpoint_save(tmp_path):
    env = socialjax.make(
        "clean_up",
        num_agents=2,
        num_inner_steps=1000,
        obs_size=7,
        initial_dirt_fraction=0.3,
        suffix_include_history=True,
        history_window=50,
        jit=True,
    )
    keys = jax.random.split(jax.random.PRNGKey(1001), 3)
    observations, states = jax.jit(jax.vmap(env.reset))(keys)
    assert observations.shape[1] == 2
    actions = [jnp.full((3,), Actions.stay, dtype=jnp.int32) for _ in range(2)]
    step_keys = jax.random.split(jax.random.PRNGKey(1002), 3)
    _, next_states, _, _, _ = jax.jit(jax.vmap(env.step))(step_keys, states, actions)
    assert next_states.own_apple_ema.shape == (3, 2)

    observation_shape = env.observation_space()[0].shape
    network = SuffixActorCritic(env.action_space().n)
    params = network.init(
        jax.random.PRNGKey(1003),
        (
            jnp.zeros((1, *observation_shape)),
            jnp.zeros((1, 6), dtype=jnp.float32),
        ),
    )
    checkpoint_dir = tmp_path / "checkpoints" / "individual"
    checkpoint_dir.mkdir(parents=True)
    for agent in range(2):
        path = checkpoint_dir / f"policy_{agent}.pkl"
        save_params(SimpleNamespace(params=params), str(path))
        loaded = load_params(str(path))
        for expected, actual in zip(
            jax.tree_util.tree_leaves(params),
            jax.tree_util.tree_leaves(loaded),
        ):
            np.testing.assert_array_equal(expected, actual)
