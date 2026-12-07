from enum import IntEnum
import math
from typing import Any, Optional, Tuple, Union, Dict
from functools import partial

import chex
import jax
import jax.numpy as jnp
import numpy as onp
from flax.struct import dataclass
import colorsys

from socialjax.environments.movement import resolve_movement, resolve_respawn
from socialjax.environments.multi_agent_env import MultiAgentEnv
from socialjax.environments import spaces


from socialjax.environments.cleanup.rendering import (
    downsample,
    fill_coords,
    highlight_img,
    point_in_circle,
    point_in_rect,
    point_in_triangle,
    rotate_fn,
)

NUM_TYPES = 4  # empty (0), red (1), blue, red coin, blue coin, wall, interact
NUM_COIN_TYPES = 1
INTERACT_THRESHOLD = 0


@dataclass
class State:
    agent_locs: jnp.ndarray
    agent_invs: jnp.ndarray
    inner_t: int
    outer_t: int
    grid: jnp.ndarray

    apples: jnp.ndarray
    freeze: jnp.ndarray
    reborn_locs: jnp.ndarray

    potential_dirt_and_dirt_locs: jnp.ndarray
    potential_dirt_and_dirt_label: jnp.ndarray
    smooth_rewards: jnp.ndarray
    # 599J: per-agent reputation EMA, float32[N, 2] = (clean hits, apples eaten),
    # and the permutation used to display it (identity unless reputation_shuffle).
    # Always tracked (zeroed at every reset); shown in obs only with reputation_channels.
    reputation: jnp.ndarray = None
    rep_perm: jnp.ndarray = None
    # 599J: per-episode rotation order for recommended cleaners (role_recommendation).
    role_perm: jnp.ndarray = None
    # 599J: orchestrator memory, built only from what the agents saw (union of their
    # views): last-seen item per map cell and the step it was last seen (-1e6 = never).
    seen_item: jnp.ndarray = None
    seen_t: jnp.ndarray = None


@chex.dataclass
class EnvParams:
    payoff_matrix: chex.ArrayDevice
    freeze_penalty: int

class Actions(IntEnum):
    turn_left = 0
    turn_right = 1
    left = 2
    right = 3
    up = 4
    down = 5
    stay = 6
    zap_forward = 7
    zap_clean = 8


class Items(IntEnum):
    empty = 0
    wall = 1
    interact = 2
    apple = 3
    spawn_point = 4
    inside_spawn_point = 5
    river = 6
    potential_dirt = 7
    dirt = 8
    clean_beam = 9


ROTATIONS = jnp.array(
    [
        [0, 0, 1],  # turn left
        [0, 0, -1],  # turn right
        [0, 0, 0],  # left
        [0, 0, 0],  # right
        [0, 0, 0],  # up
        [0, 0, 0],  # down
        [0, 0, 0],  # stay
        [0, 0, 0],  # zap
        [0, 0, 0],  # zap_clean
    ],
    dtype=jnp.int8,
)

STEP = jnp.array(
    [
        [1, 0, 0],  # up
        [0, 1, 0],  # right
        [-1, 0, 0],  # down
        [0, -1, 0],  # left
    ],
    dtype=jnp.int8,
)

STEP_MOVE = jnp.array(
    [
        [0, 0, 0],
        [0, 0, 0],
        [0, 1, 0],  
        [0, -1, 0],  
        [1, 0, 0],  
        [-1, 0, 0],  
        [0, 0, 0],
        [0, 0, 0],
    ],
    dtype=jnp.int8,
)

char_to_int = {
    'W': 1,
    ' ': 0,  # empty 0
    'A': 3,  # exist apple, not used in this environment
    'P': 4,  # spawn_point
    'Q': 5,  # spawn_point defence, not used in this environment
    'B': 6, # potential_apple
    'S': 7, # river
    'H': 8, # potential_dirt
    'F': 9, # actual_dirt
    '+': 0, # should be "sand", "shadow_e", "shadow_n"
    'f': 0, # should be "sand", "shadow_e", "shadow_n"
    ";": 0,
    ",": 0,
    "^": 0,
    "=": 0,
    ">": 0,
    "<": 0,
    "~": 7,
    "T": 6,
    

}

def ascii_map_to_matrix(map_ASCII, char_to_int):
    """
    Convert ASCII map to a JAX numpy matrix using the given character mapping.
    
    Args:
    map_ASCII (list): List of strings representing the ASCII map
    char_to_int (dict): Dictionary mapping characters to integer values
    
    Returns:
    jax.numpy.ndarray: 2D matrix representation of the ASCII map
    """
    # Determine matrix dimensions
    height = len(map_ASCII)
    width = max(len(row) for row in map_ASCII)
    
    # Create matrix filled with zeros
    matrix = jnp.zeros((height, width), dtype=jnp.int32)
    
    # Fill matrix with mapped values
    for i, row in enumerate(map_ASCII):
        for j, char in enumerate(row):
            matrix = matrix.at[i, j].set(char_to_int.get(char, 0))
    
    return matrix

def generate_agent_colors(num_agents):
    colors = []
    for i in range(num_agents):
        hue = i / num_agents
        rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.8)  # Saturation and Value set to 0.8
        colors.append(tuple(int(x * 255) for x in rgb))
    return colors

GREEN_COLOUR = (44.0, 160.0, 44.0)
RED_COLOUR = (214.0, 39.0, 40.0)
###################################################

class Clean_up(MultiAgentEnv):

    # used for caching
    tile_cache: Dict[Tuple[Any, ...], Any] = {}

    def __init__(
        self,
        num_inner_steps=1000,
        num_outer_steps=1,
        num_agents=7,
        shared_rewards=True,
        inequity_aversion=False,
        inequity_aversion_target_agents=None,
        inequity_aversion_alpha=5,
        inequity_aversion_beta=0.05,
        svo=False,
        svo_target_agents=None,
        svo_w=0.5,
        svo_ideal_angle_degrees=45,
        enable_smooth_rewards=False,
        interest=False,
        s_interest = 0.5,
        s_interest_schedule=None,
        s_interest_change_every=30000000,
        cf=False,
        cf_alpha=1,
        maxAppleGrowthRate=0.05, 
        thresholdDepletion=0.4,  # 0.4
        thresholdRestoration=0.0,
        dirtSpawnProbability=0.5,
        initial_dirt_fraction=None,  # 599J: None = map default (F cells). Else random dirt at reset, as a fraction of the dirtFraction denominator.
        initial_dirt_fraction_range=None,  # 599J: [lo, hi]. Start pollution drawn uniformly per reset (dirt-cell count). Exclusive with initial_dirt_fraction.
        identity_channels=False,  # 599J: append one obs plane per agent ID (agents become distinguishable).
        reputation_channels=False,  # 599J: append 2 obs planes: each visible agent's clean / eat EMA on its cell.
        reputation_shuffle=False,  # 599J: control. Reputations shown on a randomly permuted body (new permutation each episode).
        reputation_decay=0.99,  # 599J: EMA decay per step (about a 100-step memory).
        view_gating=False,  # 599J: information as reward. Visible window grows with the agent's own cleaning EMA.
        view_size_min=5,  # 599J: visible window (odd) at zero cleaning. Max = obs_size. Cells outside are zeroed.
        view_gating_tau=0.2,  # 599J: cleaning EMA (dirt cells per step) that earns the full window.
        view_gating_shuffle=False,  # 599J: control. Window set by another agent's cleaning EMA (rep_perm).
        role_recommendation=False,  # 599J: orchestrator names role_num_cleaners agents "clean now", rotating every role_shift_len steps.
        role_num_cleaners=2,
        role_shift_len=100,
        orchestrator_recent_steps=50,  # 599J: orchestrator treats cells seen in the last K steps as current.
        remove_apple_counter=False,  # 599J: hide every agent's apple count (picked-up + inventory channels), as on jack-xp
        inequity_aversion_smoothing=None,  # 599J: e.g. 0.975 = Hughes et al. 2018 IA on temporally smoothed rewards
        apple_pointer=False,  # 599J: orchestrator sends each agent the egocentric offset to the nearest recently seen apple.
        pointer_gating=False,  # 599J: send it only while the agent's own cleaning EMA >= pointer_tau.
        pointer_tau=0.1,
        pointer_shuffle=False,  # 599J: control. Access set by another agent's cleaning EMA (rep_perm).
        delayStartOfDirtSpawning=50, # 50
        jit=True,
        
        obs_size=11,
        cnn=True,

        map_ASCII = [
                'HFFFHFFHFHFHFHFHFHFHHFHFFFHF',
                'HFHFHFFHFHFHFHFHFHFHHFHFFFHF',
                'HFFHFFHHFHFHFHFHFHFHHFHFFFHF',
                'HFHFHFFHFHFHFHFHFHFHHFHFFFHF',
                'HFFFFFFHFHFHFHFHFHFHHFHFFFHF',
                '==============+~FHHHHHHf====',
                '   P    P      ===+~SSf     ',
                '     P     P   P  <~Sf  P   ',
                '             P   P<~S>      ',
                '   P    P         <~S>   P  ',
                '               P  <~S>P     ',
                '     P           P<~S>      ',
                '           P      <~S> P    ',
                '  P             P <~S>      ',
                '^T^T^T^T^T^T^T^T^T;~S,^T^T^T',
                'BBBBBBBBBBBBBBBBBBBssBBBBBBB',
                'BBBBBBBBBBBBBBBBBBBBBBBBBBBB',
                'BBBBBBBBBBBBBBBBBBBBBBBBBBBB',
                'BBBBBBBBBBBBBBBBBBBBBBBBBBBB',
            ]
    ):

        super().__init__(num_agents=num_agents)

        self.maxAppleGrowthRate = maxAppleGrowthRate
        self.thresholdDepletion = thresholdDepletion
        self.thresholdRestoration = thresholdRestoration
        self.dirtSpawnProbability = dirtSpawnProbability
        self.delayStartOfDirtSpawning = delayStartOfDirtSpawning
        self.shared_rewards = shared_rewards
        self.inequity_aversion = inequity_aversion
        self.inequity_aversion_target_agents = inequity_aversion_target_agents
        self.inequity_aversion_alpha = inequity_aversion_alpha
        self.inequity_aversion_beta = inequity_aversion_beta
        self.svo = svo
        self.svo_target_agents = svo_target_agents
        self.svo_w = svo_w
        self.svo_ideal_angle_degrees = svo_ideal_angle_degrees
        self.smooth_rewards = enable_smooth_rewards
        self.interest = interest
        self.s_interest = s_interest
        # Convert schedule to JAX array for JIT compatibility
        if s_interest_schedule is not None:
            self.s_interest_schedule = jnp.array(s_interest_schedule)
        else:
            self.s_interest_schedule = None
        self.s_interest_change_every = s_interest_change_every
        self.cnn = cnn
        self.num_inner_steps = num_inner_steps
        self.num_outer_steps = num_outer_steps
        if cf:
            # The cf branch of the step calls get_cf_rewards with cf_w,
            # cf_ideal_angle_degrees and cf_target_agents, none of which exist,
            # so it used to fail with an AttributeError on the first step.
            raise NotImplementedError(
                "Clean_up(cf=True) is not implemented: the step's counterfactual "
                "reward (get_cf_rewards) does not exist yet. get_cf_regret_from_state "
                "can still be called directly.")
        self.cf = cf
        self.cf_alpha = cf_alpha
        self.agents = list(range(num_agents))#, dtype=jnp.int16)
        self._agents = jnp.array(self.agents, dtype=jnp.int16) + len(Items)

        self.PLAYER_COLOURS = generate_agent_colors(num_agents)
        self.GRID_SIZE_ROW = len(map_ASCII)
        self.GRID_SIZE_COL = len(map_ASCII[0])
        self.OBS_SIZE = obs_size
        self.PADDING = self.OBS_SIZE - 1

        GRID = jnp.zeros(
            (self.GRID_SIZE_ROW + 2 * self.PADDING, self.GRID_SIZE_COL + 2 * self.PADDING),
            dtype=jnp.int16,
        )

        # First layer of padding is Wall
        GRID = GRID.at[self.PADDING - 1, :].set(5)
        GRID = GRID.at[self.GRID_SIZE_ROW + self.PADDING, :].set(5)
        GRID = GRID.at[:, self.PADDING - 1].set(5)
        self.GRID = GRID.at[:, self.GRID_SIZE_COL + self.PADDING].set(5)

        def find_positions(grid_array, letter):
            a_positions = jnp.array(jnp.where(grid_array == letter)).T
            return a_positions

        nums_map = ascii_map_to_matrix(map_ASCII, char_to_int)
        self.POTENTIAL_APPLE = find_positions(nums_map, char_to_int['B'])

        self.SPAWNS_PLAYER_IN = find_positions(nums_map, char_to_int['Q'])
        self.SPAWNS_PLAYERS = find_positions(nums_map, char_to_int['P'])
        assert len(self.SPAWNS_PLAYERS) >= num_agents, "need at least num_agents spawn cells for occupancy-aware respawn"
        self.SPAWNS_WALL = find_positions(nums_map, char_to_int['W'])
        self.RIVER = find_positions(nums_map, char_to_int['S'])
        self.POTENTIAL_DIRT = find_positions(nums_map, char_to_int['H'])
        self.DIRT = find_positions(nums_map, char_to_int['F'])
        # 599J addition. Same denominator as dirtFraction in step(): dirt-capable cells + river cells.
        self.initial_dirt_count = None
        if initial_dirt_fraction is not None:
            n_cells = len(self.POTENTIAL_DIRT) + len(self.DIRT)
            k = int(round(initial_dirt_fraction * (n_cells + len(self.RIVER))))
            assert 0 <= k <= n_cells, f"initial_dirt_fraction={initial_dirt_fraction} needs {k} dirt cells, only {n_cells} exist"
            self.initial_dirt_count = k
        # 599J: randomized start pollution, as an inclusive range of dirt-cell counts.
        self.initial_dirt_count_range = None
        if initial_dirt_fraction_range is not None:
            assert initial_dirt_fraction is None, "set initial_dirt_fraction or initial_dirt_fraction_range, not both"
            n_cells = len(self.POTENTIAL_DIRT) + len(self.DIRT)
            lo, hi = (int(round(f * (n_cells + len(self.RIVER)))) for f in initial_dirt_fraction_range)
            assert 0 <= lo <= hi <= n_cells, f"initial_dirt_fraction_range={initial_dirt_fraction_range} -> [{lo}, {hi}] dirt cells, only {n_cells} exist"
            self.initial_dirt_count_range = (lo, hi)
        # 599J: identity / reputation observation planes (all off by default).
        self.identity_channels = bool(identity_channels)
        self.reputation_channels = bool(reputation_channels)
        self.reputation_shuffle = bool(reputation_shuffle)
        assert not (self.reputation_shuffle and not self.reputation_channels), "reputation_shuffle needs reputation_channels"
        self.reputation_decay = float(reputation_decay)
        # 599J: view gating ("information as reward") and role recommendations.
        self.view_gating = bool(view_gating)
        self.view_size_min = int(view_size_min)
        self.view_gating_tau = float(view_gating_tau)
        self.view_gating_shuffle = bool(view_gating_shuffle)
        assert not (self.view_gating_shuffle and not self.view_gating), "view_gating_shuffle needs view_gating"
        if self.view_gating:
            assert self.view_size_min % 2 == 1 and obs_size % 2 == 1, "view sizes must be odd"
            assert 3 <= self.view_size_min < obs_size, f"view_gating needs obs_size ({obs_size}) > view_size_min ({self.view_size_min})"
        self.view_levels = (obs_size - self.view_size_min) // 2  # number of size steps above the minimum
        self.role_recommendation = bool(role_recommendation)
        self.role_num_cleaners = int(role_num_cleaners)
        self.role_shift_len = int(role_shift_len)
        assert 1 <= self.role_num_cleaners <= num_agents
        self.orchestrator_recent_steps = int(orchestrator_recent_steps)
        self.remove_apple_counter = bool(remove_apple_counter)  # 599J
        self.ia_smoothing = inequity_aversion_smoothing  # 599J
        assert self.ia_smoothing is None or inequity_aversion, "inequity_aversion_smoothing needs inequity_aversion=True"
        self.apple_pointer = bool(apple_pointer)
        self.pointer_gating = bool(pointer_gating)
        self.pointer_tau = float(pointer_tau)
        self.pointer_shuffle = bool(pointer_shuffle)
        assert not (self.pointer_gating and not self.apple_pointer), "pointer_gating needs apple_pointer"
        assert not (self.pointer_shuffle and not self.pointer_gating), "pointer_shuffle needs pointer_gating"
        self.pointer_scale = float(max(self.GRID_SIZE_ROW, self.GRID_SIZE_COL))
        self.n_extra_channels = (num_agents * self.identity_channels + 2 * self.reputation_channels
                                 + 1 * self.view_gating + 2 * self.role_recommendation + 4 * self.apple_pointer)


        
        
        # first attempt at func - needs improvement
        # inefficient due to double-checking collisions
        

        def to_dict(
                agent: int,
                obs: jnp.ndarray,
                agent_invs: jnp.ndarray,
                agent_pickups: jnp.ndarray,
                inv_to_show: jnp.ndarray
            ) -> dict:
            '''
            Function to produce observation/state dictionaries.
            
            Args:
                - agent: int, number identifying agent
                - obs: jnp.ndarray, the combined grid observations for each
                agent
                - agent_invs: jnp.ndarray of current agents' inventories
                - agent_pickups: boolean indicators of interaction
                - inv_to_show: jnp.ndarray inventory to show to other agents
                
            Returns:
                - dictionary of full state observation.
            '''
            idx = agent - len(Items)
            if self.remove_apple_counter:  # 599J
                agent_invs = jnp.zeros_like(agent_invs)
                agent_pickups = jnp.zeros_like(agent_pickups)
                inv_to_show = jnp.zeros_like(inv_to_show)
            state_dict = {
                "observation": obs,
                "inventory": {
                    "agent_inv": agent_invs,
                    "agent_pickups": agent_pickups,
                    "invs_to_show": jnp.delete(
                        inv_to_show,
                        idx,
                        assume_unique_indices=True
                    )
                }
            }

            return state_dict
        
        def combine_channels(
                grid: jnp.ndarray,
                agent: int,
                angles: jnp.ndarray,
                agent_pickups: jnp.ndarray,
                state: State,
            ):

            def move_and_collapse(
                    x: jnp.ndarray,
                    angle: jnp.ndarray,
                ) -> jnp.ndarray:

                # get agent's one-hot
                agent_element = jnp.array([jnp.int8(x[agent - 1])])

                # mask to check if any other agent exists there
                mask = x[len(Items)-1:] > 0

                # does an agent exist which is not the subject?
                other_agent = jnp.int8(
                    jnp.logical_and(
                        jnp.any(mask),
                        jnp.logical_not(
                            agent_element
                        )
                    )
                )

                # what is the class of the item in cell
                item_idx = jnp.where(
                    x,
                    size=1
                )[0]

                # check if agent is frozen and can observe inventories
                show_inv_bool = jnp.logical_and(
                        state.freeze[
                            agent-len(Items)
                        ].max(axis=-1) > 0,
                        item_idx >= len(Items) - 1
                )

                show_inv_idxs = jnp.where(
                    state.freeze[agent - len(Items)],
                    size=12, # since, in a setting where simultaneous interac-
                    fill_value=-1 # -tions can happen, only a max of 12 can
                )[0] # happen at once (zap logic), regardless of pop size

                inv_to_show = jnp.where(
                    jnp.logical_or(
                        jnp.logical_and(
                            show_inv_bool,
                            jnp.isin(item_idx-len(Items)+1, show_inv_idxs),
                        ),
                        agent_element
                    ),
                    state.agent_invs[item_idx - len(Items) + 1],
                    jnp.array([0, 0], dtype=jnp.int8)
                )[0]

                if self.remove_apple_counter:  # 599J: no apple counts in the observation
                    inv_to_show = jnp.zeros_like(inv_to_show)

                # check if agent is not the subject & is frozen & therefore
                # not possible to interact with
                frozen = jnp.where(
                    other_agent,
                    state.freeze[
                        item_idx-len(Items)+1
                    ].max(axis=-1) > 0,
                    0
                )

                # get pickup/inv info
                pick_up_idx = jnp.where(
                    jnp.any(mask),
                    jnp.nonzero(mask, size=1)[0],
                    jnp.int8(-1)
                )
                picked_up = jnp.where(
                    pick_up_idx > -1,
                    agent_pickups[pick_up_idx],
                    jnp.int8(0)
                )

                if self.remove_apple_counter:  # 599J
                    picked_up = jnp.zeros_like(picked_up)

                # build extension
                extension = jnp.concatenate(
                    [
                        agent_element,
                        other_agent,
                        angle,
                        picked_up,
                        inv_to_show,
                        frozen
                    ],
                    axis=-1
                )

                # build final feature vector
                final_vec = jnp.concatenate(
                    [x[:len(Items)-1], extension],
                    axis=-1
                )

                return final_vec

            new_grid = jax.vmap(
                jax.vmap(
                    move_and_collapse
                )
            )(grid, angles)
            return new_grid
        
        def check_relative_orientation(
                agent: int,
                agent_locs: jnp.ndarray,
                grid: jnp.ndarray
            ) -> jnp.ndarray:
            '''
            Check's relative orientations of all other agents in view of
            current agent.
            
            Args:
                - agent: int, an index indicating current agent number
                - agent_locs: jax ndarray of agent locations (x, y, direction)
                - grid: jax ndarray of current agent's obs grid
                
            Returns:
                - grid with 1) int -1 in places where no agent exists, or
                where the agent is the current agent, and 2) int in range
                0-3 in cells of opposing agents indicating relative
                orientation to current agent.
            '''
            # we decrement by num of Items when indexing as we incremented by
            # 5 in constructor call (due to 5 non-agent Items enum & locations
            # are indexed from 0)
            idx = agent - len(Items)
            agents = jnp.delete(
                self._agents,
                idx,
                assume_unique_indices=True
            )
            curr_agent_dir = agent_locs[idx, 2]

            def calc_relative_direction(cell):
                cell_agent = cell - len(Items)
                cell_direction = agent_locs[cell_agent, 2]
                return (cell_direction - curr_agent_dir) % 4

            angle = jnp.where(
                jnp.isin(grid, agents),
                jax.vmap(calc_relative_direction)(grid),
                -1
            )

            return angle
        
        def rotate_grid(agent_loc: jnp.ndarray, grid: jnp.ndarray) -> jnp.ndarray:
            '''
            Rotates agent's observation grid k * 90 degrees, depending on agent's
            orientation.

            Args:
                - agent_loc: jax ndarray of agent's x, y, direction
                - grid: jax ndarray of agent's obs grid

            Returns:
                - jnp.ndarray of new rotated grid.

            '''
            grid = jnp.where(
                agent_loc[2] == 1,
                jnp.rot90(grid, k=1, axes=(0, 1)),
                grid,
            )
            grid = jnp.where(
                agent_loc[2] == 2,
                jnp.rot90(grid, k=2, axes=(0, 1)),
                grid,
            )
            grid = jnp.where(
                agent_loc[2] == 3,
                jnp.rot90(grid, k=3, axes=(0, 1)),
                grid,
            )

            return grid

        def _get_obs_point(agent_loc: jnp.ndarray) -> jnp.ndarray:
            '''
            Obtain the position of top-left corner of obs map using
            agent's current location & orientation.

            Args: 
                - agent_loc: jnp.ndarray, agent x, y, direction.
            Returns:
                - x, y: ints of top-left corner of agent's obs map.
            '''
            
            x, y, direction = agent_loc

            x, y = x + self.PADDING, y + self.PADDING

            x = x - (self.OBS_SIZE // 2)
            y = y - (self.OBS_SIZE // 2)


            x = jnp.where(direction == 0, x + (self.OBS_SIZE//2)-1, x)
            y = jnp.where(direction == 0, y, y)

            x = jnp.where(direction == 1, x, x)
            y = jnp.where(direction == 1, y + (self.OBS_SIZE//2)-1, y)


            x = jnp.where(direction == 2, x - (self.OBS_SIZE//2)+1, x)
            y = jnp.where(direction == 2, y, y)


            x = jnp.where(direction == 3, x, x)
            y = jnp.where(direction == 3, y - (self.OBS_SIZE//2)+1, y)
            return x, y

        def _view_sizes(reputation, rep_perm):
            """599J: visible window size per agent, from the cleaning EMA (permuted for the control).
            Sizes go view_size_min, +2, ..., obs_size; the full window needs EMA >= view_gating_tau."""
            ema = reputation[rep_perm, 0] if self.view_gating_shuffle else reputation[:, 0]
            frac = jnp.clip(ema / self.view_gating_tau, 0.0, 1.0)
            k = jnp.floor(frac * self.view_levels + 1e-6)  # full window only at EMA >= tau
            return (self.view_size_min + 2 * k).astype(jnp.int32)

        def _roles(state):
            """599J: 1 for agents the orchestrator currently recommends to clean, else 0."""
            shift = state.inner_t // self.role_shift_len
            idx = state.role_perm[(shift * self.role_num_cleaners + jnp.arange(self.role_num_cleaners)) % num_agents]
            return jnp.zeros(num_agents, jnp.int32).at[idx].set(1)

        def _seen_mask(agent_locs):
            """599J: bool[R, C], map cells inside any agent's view window (what the agents report)."""
            x0, y0 = jax.vmap(_get_obs_point)(agent_locs)
            x0, y0 = x0 - self.PADDING, y0 - self.PADDING  # top-left corner in map coordinates
            rows = jnp.arange(self.GRID_SIZE_ROW)[None, :]
            cols = jnp.arange(self.GRID_SIZE_COL)[None, :]
            in_r = (rows >= x0[:, None]) & (rows < x0[:, None] + self.OBS_SIZE)  # [N, R]
            in_c = (cols >= y0[:, None]) & (cols < y0[:, None] + self.OBS_SIZE)  # [N, C]
            return jnp.any(in_r[:, :, None] & in_c[:, None, :], axis=0)

        def _update_memory(state):
            """599J: write what the agents see now into the orchestrator memory. Cells with an
            agent on them are skipped (the item underneath is hidden)."""
            seen = _seen_mask(state.agent_locs) & (state.grid < len(Items))
            return state.replace(
                seen_item=jnp.where(seen, state.grid, state.seen_item).astype(jnp.int16),
                seen_t=jnp.where(seen, state.inner_t, state.seen_t).astype(jnp.int32),
            )

        def _pointer_access(reputation, rep_perm):
            """599J: 1 where the orchestrator sends the apple pointer (own cleaning EMA >= tau,
            another agent's for the shuffle control). Computed for every condition (control)."""
            ema = reputation[rep_perm, 0] if self.pointer_shuffle else reputation[:, 0]
            return (ema >= self.pointer_tau).astype(jnp.float32)

        def _apple_pointer(state):
            """599J: [N, 4] = (access, has_target, rows, cols). (rows, cols) is the offset from the
            agent to the nearest apple seen in the last K steps (by any agent; Manhattan distance),
            in the agent's egocentric obs frame, / max(map rows, cols). Zero without access."""
            cells = jnp.asarray(self.POTENTIAL_APPLE)  # [A, 2]
            recent = state.seen_t[cells[:, 0], cells[:, 1]] >= state.inner_t - self.orchestrator_recent_steps
            valid = recent & (state.seen_item[cells[:, 0], cells[:, 1]] == Items.apple)  # [A]
            d = cells[None, :, :].astype(jnp.int32) - state.agent_locs[:, None, :2].astype(jnp.int32)  # [N, A, 2]
            dist = jnp.where(valid[None], jnp.abs(d).sum(-1), 10 ** 6)
            j = jnp.argmin(dist, axis=1)
            dr, dc = d[jnp.arange(num_agents), j, 0], d[jnp.arange(num_agents), j, 1]
            # Same rotation as rotate_grid (rot90 k = direction): a cell at offset (dr, dc) moves to
            # k=1: (-dc, dr), k=2: (-dr, -dc), k=3: (dc, -dr).
            direction = state.agent_locs[:, 2]
            er = jnp.select([direction == 0, direction == 1, direction == 2], [dr, -dc, -dr], dc)
            ec = jnp.select([direction == 0, direction == 1, direction == 2], [dc, dr, -dc], -dr)
            has = jnp.any(valid).astype(jnp.float32) * jnp.ones(num_agents)
            access = (_pointer_access(state.reputation, state.rep_perm) if self.pointer_gating
                      else jnp.ones(num_agents, jnp.float32))
            show = access * has
            return jnp.stack([access, show, show * er / self.pointer_scale, show * ec / self.pointer_scale], -1)

        def _get_obs(state: State) -> jnp.ndarray:
            '''
            Obtain the agent's observation of the grid.

            Args: 
                - state: State object containing env state.
            Returns:
                - jnp.ndarray of grid observation.
            '''
            # create state
            grid = jnp.pad(
                state.grid,
                ((self.PADDING, self.PADDING), (self.PADDING, self.PADDING)),
                constant_values=Items.wall,
            )

            # obtain all agent obs-points
            agent_start_idxs = jax.vmap(_get_obs_point)(state.agent_locs)

            dynamic_slice = partial(
                jax.lax.dynamic_slice,
                operand=grid,
                slice_sizes=(self.OBS_SIZE, self.OBS_SIZE)
            )

            # obtain agent obs grids
            grids = jax.vmap(dynamic_slice)(start_indices=agent_start_idxs)

            # rotate agent obs grids
            grids = jax.vmap(rotate_grid)(state.agent_locs, grids)

            angles = jax.vmap(
                check_relative_orientation,
                in_axes=(0, None, 0)
            )(
                self._agents,
                state.agent_locs,
                grids
            )

            angles = jax.nn.one_hot(angles, 4)

            # 599J: rotated egocentric item/agent-id grids, [N, O, O], kept for the
            # identity / reputation planes (computed before the one-hot below).
            id_src_grids = grids

            # one-hot (drop first channel as its empty blocks)
            grids = jax.nn.one_hot(
                grids - 1,
                num_agents + len(Items) - 1, # will be collapsed into a
                dtype=jnp.int8 # [Items, self, other, extra features] representation
            )

            # check agents that can interact
            inventory_sum = jnp.sum(state.agent_invs, axis=-1)
            agent_pickups = jnp.where(
                inventory_sum > INTERACT_THRESHOLD,
                True,
                False
            )

            # make index len(Item) always the current agent
            # and sum all others into an "other" agent
            grids = jax.vmap(
                combine_channels,
                in_axes=(0, 0, 0, None, None)
            )(
                grids,
                self._agents,
                angles,
                agent_pickups,
                state
            )

            # 599J: optional identity / reputation planes, appended after the stock channels.
            if self.identity_channels or self.reputation_channels:
                if self.reputation_channels:  # reputations are fractions: the obs must be float
                    grids = grids.astype(jnp.float32)
                # id_planes[a, i, j, n] = 1 where agent n stands in agent a's view (self included).
                id_planes = (id_src_grids[..., None] == self._agents).astype(grids.dtype)
                extra = []
                if self.identity_channels:
                    extra.append(id_planes)
                if self.reputation_channels:
                    rep_shown = state.reputation[state.rep_perm].astype(grids.dtype)  # [N, 2]
                    extra.append(jnp.einsum("aijn,nk->aijk", id_planes, rep_shown))
                if extra:
                    grids = jnp.concatenate([grids] + extra, axis=-1)

            # 599J: view gating. Zero every cell outside the agent's earned window and add a
            # "visible" plane. The earned window sits in the full window the same way a native
            # window of that size would: agent one cell from the near edge, centered sideways.
            # (Upstream quirk: the agent is 1 row from the top for directions 0/2 and from the
            # bottom for 1/3, so the agent's own cell is located from the self channel.)
            if self.view_gating:
                grids = grids.astype(jnp.float32)
                O = self.OBS_SIZE
                sizes = _view_sizes(state.reputation, state.rep_perm)  # [N]
                self_pos = jnp.argmax(grids[..., len(Items) - 1].reshape(num_agents, -1), axis=-1)
                sr, sc = self_pos // O, self_pos % O
                rows = jnp.arange(O)[None, :, None]
                cols = jnp.arange(O)[None, None, :]
                near_top = (sr < O // 2)[:, None, None]
                lo = jnp.where(near_top, sr[:, None, None] - 1, sr[:, None, None] - sizes[:, None, None] + 2)
                hi = jnp.where(near_top, sr[:, None, None] + sizes[:, None, None] - 2, sr[:, None, None] + 1)
                visible = ((rows >= lo) & (rows <= hi)
                           & (jnp.abs(cols - sc[:, None, None]) <= (sizes // 2)[:, None, None])).astype(jnp.float32)
                grids = jnp.concatenate([grids * visible[..., None], visible[..., None]], axis=-1)

            # 599J: role recommendation planes (private to each agent, not masked):
            # [recommended to clean now, progress through the current shift].
            if self.role_recommendation:
                grids = grids.astype(jnp.float32)
                roles = _roles(state).astype(jnp.float32)
                progress = (state.inner_t % self.role_shift_len) / self.role_shift_len
                shape = grids.shape[:-1]
                grids = jnp.concatenate([
                    grids,
                    jnp.broadcast_to(roles[:, None, None, None], shape + (1,)),
                    jnp.full(shape + (1,), progress, dtype=jnp.float32),
                ], axis=-1)

            # 599J: apple pointer planes (private, constant over the image): access, has_target,
            # egocentric row / col offset to the nearest recently seen apple.
            if self.apple_pointer:
                grids = grids.astype(jnp.float32)
                ptr = _apple_pointer(state)  # [N, 4]
                grids = jnp.concatenate(
                    [grids, jnp.broadcast_to(ptr[:, None, None, :], grids.shape[:-1] + (4,))], axis=-1)

            return grids

        def get_current_s_interest(timestep):
            """Calculate current s_interest based on timestep and schedule."""
            if self.s_interest_schedule is None:
                return self.s_interest

            # Calculate which phase we're in using JAX operations
            phase = timestep // self.s_interest_change_every
            phase_idx = phase % self.s_interest_schedule.shape[0]
            return self.s_interest_schedule[phase_idx]

        def _interact_fire_zapping(
            key: jnp.ndarray, state: State, actions: jnp.ndarray
        ) -> Tuple[jnp.ndarray, jnp.ndarray, State, jnp.ndarray]:
            '''
            Main interaction logic entry point.

            Args:
                - key: jax key for randomisation.
                - state: State env state object.
                - actions: jnp.ndarray of actions taken by agents.
            Returns:
                - (jnp.ndarray, State, jnp.ndarray) - Tuple where index 0 is
                the array of rewards obtained, index 2 is the new env State,
                and index 3 is the new freeze penalty matrix.
            '''
            # if interact
            zaps = jnp.isin(actions,
                jnp.array(
                    [
                        Actions.zap_forward,
                        # Actions.zap_ahead
                    ]
                )
            )

            interact_idx = jnp.int16(Items.interact)

            # remove old interacts
            state = state.replace(grid=jnp.where(
                state.grid == interact_idx, jnp.int16(Items.empty), state.grid
            ))

            state = state.replace(grid=jnp.where(
                state.grid == Items.clean_beam, jnp.int16(Items.empty), state.grid
            ))

            # calculate pickups
            # agent_pickups = state.agent_invs.sum(axis=-1) > -100

            one_step_targets = jax.vmap(
                lambda p: p + STEP[p[2]]
            )(state.agent_locs)

            # check 2 ahead
            two_step_targets = jax.vmap(
                lambda p: p + 2*STEP[p[2]]
            )(state.agent_locs)


            target_right = jax.vmap(
                lambda p: p + STEP[p[2]] + STEP[(p[2] + 1) % 4]
            )(state.agent_locs)

            right_oob_check = jax.vmap(
                lambda t: jnp.logical_or(
                    jnp.logical_or((t[0] > self.GRID_SIZE_ROW - 1).any(), (t[1] > self.GRID_SIZE_COL - 1).any()),
                    (t < 0).any(),
                )
            )(target_right)

            target_right = jnp.where(
                right_oob_check[:, None],
                one_step_targets,
                target_right
            )


            target_left = jax.vmap(
                lambda p: p + STEP[p[2]] + STEP[(p[2] - 1) % 4]
            )(state.agent_locs)

            left_oob_check = jax.vmap(
                lambda t: jnp.logical_or(
                    jnp.logical_or((t[0] > self.GRID_SIZE_ROW - 1).any(), (t[1] > self.GRID_SIZE_COL - 1).any()),
                    (t < 0).any(),
                )
            )(target_left)

            target_left = jnp.where(
                left_oob_check[:, None],
                one_step_targets,
                target_left
            )

            all_zaped_locs = jnp.concatenate((one_step_targets, two_step_targets, target_right, target_left), 0)
            # zaps_3d = jnp.stack([zaps, zaps, zaps], axis=-1)

            zaps_4_locs = jnp.concatenate((zaps, zaps, zaps, zaps), 0)


            # all_zaped_locs = jax.vmap(filter_zaped_locs)(all_zaped_locs)

            def zaped_gird(a, z):
                return jnp.where(z, state.grid[a[0], a[1]], -1)

            all_zaped_gird = jax.vmap(zaped_gird)(all_zaped_locs, zaps_4_locs)
            # jax.debug.print("all_zaped_gird {all_zaped_gird} 🤯", all_zaped_gird=all_zaped_gird)

            def check_reborn_player(a):
                return jnp.isin(a, all_zaped_gird)
            
            reborn_players = jax.vmap(check_reborn_player)(self._agents)

            aux_grid = jnp.copy(state.grid)

            o_items = jnp.where(
                        state.grid[
                            one_step_targets[:, 0],
                            one_step_targets[:, 1]
                        ],
                        state.grid[
                            one_step_targets[:, 0],
                            one_step_targets[:, 1]
                        ],
                        interact_idx
                    )

            t_items = jnp.where(
                        state.grid[
                            two_step_targets[:, 0],
                            two_step_targets[:, 1]
                        ],
                        state.grid[
                            two_step_targets[:, 0],
                            two_step_targets[:, 1]
                        ],
                        interact_idx
                    )

            r_items = jnp.where(
                        state.grid[
                            target_right[:, 0],
                            target_right[:, 1]
                        ],
                        state.grid[
                            target_right[:, 0],
                            target_right[:, 1]
                        ],
                        interact_idx
                    )

            l_items = jnp.where(
                        state.grid[
                            target_left[:, 0],
                            target_left[:, 1]
                        ],
                        state.grid[
                            target_left[:, 0],
                            target_left[:, 1]
                        ],
                        interact_idx
                    )

            qualified_to_zap = zaps.squeeze()
            # jax.debug.print("qualified_to_zap {qualified_to_zap} 🤯", qualified_to_zap=qualified_to_zap)
            # update grid
            def update_grid(a_i, t, i, grid):
                return grid.at[t[:, 0], t[:, 1]].set(
                    jax.vmap(jnp.where)(
                        a_i,
                        i,
                        aux_grid[t[:, 0], t[:, 1]]
                    )
                )
            # def update_grid(a_i, t, i, grid):
            #     return grid.at[t[:, 0], t[:, 1]].set(2)


            # jax.debug.print("one_step_targets {one_step_targets} 🤯", one_step_targets=one_step_targets)
            aux_grid = update_grid(qualified_to_zap, one_step_targets, o_items, aux_grid)
            aux_grid = update_grid(qualified_to_zap, two_step_targets, t_items, aux_grid)
            aux_grid = update_grid(qualified_to_zap, target_right, r_items, aux_grid)
            aux_grid = update_grid(qualified_to_zap, target_left, l_items, aux_grid)

            # jax.debug.print("aux_grid {aux_grid} 🤯", aux_grid=aux_grid)
            state = state.replace(
                grid=jnp.where(
                    jnp.any(zaps),
                    aux_grid,
                    state.grid
                )
            )
            return reborn_players, state
        
        def _interact_fire_cleaning(
            key: jnp.ndarray, state: State, actions: jnp.ndarray
        ) -> Tuple[jnp.ndarray, jnp.ndarray, State, jnp.ndarray]:
            '''
            Main interaction logic entry point.

            Args:
                - key: jax key for randomisation.
                - state: State env state object.
                - actions: jnp.ndarray of actions taken by agents.
            Returns:
                - (jnp.ndarray, State, jnp.ndarray) - Tuple where index 0 is
                the array of rewards obtained, index 2 is the new env State,
                and index 3 is the new freeze penalty matrix.
            '''
            # if interact
            zaps = jnp.isin(actions,
                jnp.array(
                    [
                        Actions.zap_clean,
                    ]
                )
            )

            interact_idx = jnp.int16(Items.clean_beam)

            # remove old interacts

            state = state.replace(grid=jnp.where(
                state.grid == interact_idx, jnp.int16(Items.empty), state.grid
            ))


            one_step_targets = jax.vmap(
                lambda p: p + STEP[p[2]]
            )(state.agent_locs)

            two_step_targets = jax.vmap(
                lambda p: p + 2*STEP[p[2]]
            )(state.agent_locs)

            target_right = jax.vmap(
                lambda p: p + STEP[p[2]] + STEP[(p[2] + 1) % 4]
            )(state.agent_locs)

            right_oob_check = jax.vmap(
                lambda t: jnp.logical_or(
                    jnp.logical_or((t[0] > self.GRID_SIZE_ROW - 1).any(), (t[1] > self.GRID_SIZE_COL - 1).any()),
                    (t < 0).any(),
                )
            )(target_right)

            target_right = jnp.where(
                right_oob_check[:, None],
                one_step_targets,
                target_right
            )

            target_left = jax.vmap(
                lambda p: p + STEP[p[2]] + STEP[(p[2] - 1) % 4]
            )(state.agent_locs)

            left_oob_check = jax.vmap(
                lambda t: jnp.logical_or(
                    jnp.logical_or((t[0] > self.GRID_SIZE_ROW - 1).any(), (t[1] > self.GRID_SIZE_COL - 1).any()),
                    (t < 0).any(),
                )
            )(target_left)

            target_left = jnp.where(
                left_oob_check[:, None],
                one_step_targets,
                target_left
            )


            all_zaped_locs = jnp.concatenate((one_step_targets, two_step_targets, target_right, target_left), 0)
            # zaps_3d = jnp.stack([zaps, zaps, zaps], axis=-1)

            zaps_4_locs_judge = jnp.concatenate((zaps, zaps, zaps, zaps), 0)

            # 599J: dirt cells each agent's beam cleans this step (before cleaning).
            # Left/right targets fall back to the one-step target at the map edge;
            # count such a duplicate only once.
            def _is_dirt(t):
                return state.grid[t[:, 0], t[:, 1]] == Items.dirt
            new_right = jnp.any(target_right != one_step_targets, axis=-1)
            new_left = jnp.any(target_left != one_step_targets, axis=-1)
            clean_hits = (
                _is_dirt(one_step_targets).astype(jnp.int32)
                + _is_dirt(two_step_targets)
                + (_is_dirt(target_right) & new_right)
                + (_is_dirt(target_left) & new_left)
            ) * zaps.reshape(-1)


            # all_zaped_locs = jax.vmap(filter_zaped_locs)(all_zaped_locs)

            potential_dirt_all_zap = jnp.repeat(jnp.array(Items.potential_dirt), len(all_zaped_locs))
            # make clean gird
            def clean_gird(a, judge):
                return state.grid.at[a[:, 0], a[:, 1]].set(
                    jax.vmap(jnp.where)(
                        ((judge == True) & (state.grid[a[:, 0], a[:, 1]] == Items.dirt)),
                        potential_dirt_all_zap,
                        state.grid[a[:, 0], a[:, 1]]
                    )
                )
            
            
            grid_clean = clean_gird(all_zaped_locs, zaps_4_locs_judge.squeeze())
            state = state.replace(grid=grid_clean)

            # refresh label

            def renew_dirt_label(locs, labels):
                return jnp.where((grid_clean[locs[0], locs[1]] == Items.dirt) | (grid_clean[locs[0], locs[1]] == Items.potential_dirt), grid_clean[locs[0], locs[1]], labels)


            renew_label = jax.vmap(renew_dirt_label)(state.potential_dirt_and_dirt_locs, state.potential_dirt_and_dirt_label)


            state = state.replace(
                potential_dirt_and_dirt_label=renew_label
            )

            
            aux_grid = jnp.copy(state.grid)

            o_items = jnp.where(
                        state.grid[
                            one_step_targets[:, 0],
                            one_step_targets[:, 1]
                        ],
                        state.grid[
                            one_step_targets[:, 0],
                            one_step_targets[:, 1]
                        ],
                        interact_idx
                    )

            t_items = jnp.where(
                        state.grid[
                            two_step_targets[:, 0],
                            two_step_targets[:, 1]
                        ],
                        state.grid[
                            two_step_targets[:, 0],
                            two_step_targets[:, 1]
                        ],
                        interact_idx
                    )

            r_items = jnp.where(
                        state.grid[
                            target_right[:, 0],
                            target_right[:, 1]
                        ],
                        state.grid[
                            target_right[:, 0],
                            target_right[:, 1]
                        ],
                        interact_idx
                    )

            l_items = jnp.where(
                        state.grid[
                            target_left[:, 0],
                            target_left[:, 1]
                        ],
                        state.grid[
                            target_left[:, 0],
                            target_left[:, 1]
                        ],
                        interact_idx
                    )

            qualified_to_zap = zaps.squeeze()


            # update grid
            def update_grid(a_i, t, i, grid):
                return grid.at[t[:, 0], t[:, 1]].set(
                    jax.vmap(jnp.where)(
                        a_i,
                        i,
                        aux_grid[t[:, 0], t[:, 1]]
                    )
                )



            aux_grid = update_grid(qualified_to_zap, one_step_targets, o_items, aux_grid)
            aux_grid = update_grid(qualified_to_zap, two_step_targets, t_items, aux_grid)
            aux_grid = update_grid(qualified_to_zap, target_right, r_items, aux_grid)
            aux_grid = update_grid(qualified_to_zap, target_left, l_items, aux_grid)


            state = state.replace(
                grid=jnp.where(
                    jnp.any(zaps),
                    aux_grid,
                    state.grid
                )
            )
            return state, clean_hits  # 599J: also per-agent clean hits


        def _step(
            key: chex.PRNGKey,
            state: State,
            actions: jnp.ndarray,
            timestep: int = 0
        ):
            """Step the environment."""

            # Separate keys for apple regrowth, picking the dirt cell and the
            # dirt spawn draw: drawing all three from the same key made them
            # share random numbers.
            key, apple_key, dirt_cell_key, dirt_spawn_key = jax.random.split(key, 4)

            # regrowth of apply
            grid_apple = state.grid
            dirtCount = jnp.sum(state.potential_dirt_and_dirt_label == Items.dirt)
            dirtFraction = dirtCount / (len(state.potential_dirt_and_dirt_locs) + len(self.RIVER))
            depletion = self.thresholdDepletion
            restoration = self.thresholdRestoration
            interpolation = (dirtFraction - depletion) / (restoration - depletion)

            interpolation = jnp.clip(interpolation, -jnp.inf, 1.0)
            probability = self.maxAppleGrowthRate * interpolation
            def regrow_apple(apple_locs, p):
                new_apple = jnp.where((((grid_apple[apple_locs[0], apple_locs[1]] == Items.empty) & (p < probability)) 
                                       | ((grid_apple[apple_locs[0], apple_locs[1]] == Items.apple))),  
                                      Items.apple, Items.empty)
                return new_apple
            prob = jax.random.uniform(apple_key, shape=(len(self.POTENTIAL_APPLE),))
            new_apple = jax.vmap(regrow_apple)(self.POTENTIAL_APPLE, prob)

            new_apple_grid = grid_apple.at[self.POTENTIAL_APPLE[:, 0], self.POTENTIAL_APPLE[:, 1]].set(new_apple)
            state = state.replace(grid=new_apple_grid)

            # DirtSpawning update the grid and potential_dirt_and_dirt_label
            grid_dirt = state.grid

            noise = jax.random.uniform(dirt_cell_key, shape=(len(state.potential_dirt_and_dirt_label),)) * 1e-4
            label_with_noise = state.potential_dirt_and_dirt_label + noise

            label_with_noise_rank = jnp.sort(label_with_noise)
            unstable_indices = jnp.argsort(label_with_noise)

            unstable_sorted_locs = state.potential_dirt_and_dirt_locs[unstable_indices]
            
            p = jax.random.uniform(dirt_spawn_key, shape=(1,))
            one_piece_dirt = jnp.where(((grid_dirt[unstable_sorted_locs[0, 0], unstable_sorted_locs[0, 1]] == Items.potential_dirt) 
                                       & (p < self.dirtSpawnProbability) & (state.inner_t>self.delayStartOfDirtSpawning)),  
                        Items.dirt, label_with_noise_rank[0])

            label_with_noise_rank_new = label_with_noise_rank.at[0].set(one_piece_dirt[0]) 

            label_rank_new = jnp.round(label_with_noise_rank_new).astype(jnp.int16)
            

            state = state.replace(potential_dirt_and_dirt_label=label_rank_new)
            state = state.replace(potential_dirt_and_dirt_locs=unstable_sorted_locs)
            actions = jnp.array(actions)

            new_grid = state.grid.at[
                state.agent_locs[:, 0],
                state.agent_locs[:, 1]
            ].set(
                jnp.int16(Items.empty)
            )

            new_grid = new_grid.at[state.potential_dirt_and_dirt_locs[:, 0], state.potential_dirt_and_dirt_locs[:, 1]].set(state.potential_dirt_and_dirt_label)
            
            new_grid = new_grid.at[self.RIVER[:, 0], self.RIVER[:, 1]].set(Items.river)



            x, y = state.reborn_locs[:, 0], state.reborn_locs[:, 1]
            new_grid = new_grid.at[x, y].set(self._agents)
            state = state.replace(grid=new_grid)
            state = state.replace(agent_locs=state.reborn_locs)

            key, subkey = jax.random.split(key)
            all_new_locs = jax.vmap(lambda p, a: jnp.int16(p + ROTATIONS[a]) % jnp.array([self.GRID_SIZE_ROW + 1, self.GRID_SIZE_COL + 1, 4], dtype=jnp.int16))(p=state.agent_locs, a=actions).squeeze()

            agent_move = (actions == Actions.up) | (actions == Actions.down) | (actions == Actions.right) | (actions == Actions.left)
            all_new_locs = jax.vmap(lambda m, n, p: jnp.where(m, n + STEP_MOVE[p], n))(m=agent_move, n=all_new_locs, p=actions)
            
            all_new_locs = jax.vmap(
                jnp.clip,
                in_axes=(0, None, None)
            )(
                all_new_locs,
                jnp.array([0, 0, 0], dtype=jnp.int16),
                jnp.array(
                    [self.GRID_SIZE_ROW - 1, self.GRID_SIZE_COL - 1, 3],
                    dtype=jnp.int16
                ),
            ).squeeze()

            # Resolve agent-agent movement conflicts via the shared
            # resolver: same-target conflicts (non-mover priority, else
            # random winner), swaps blocked, trains allowed, cascades
            # reverted to a fixed point. Final (row, col) unique.
            key, move_key = jax.random.split(key)
            new_locs = resolve_movement(move_key, state.agent_locs, all_new_locs)

            # get apples
            def coin_matcher(p: jnp.ndarray) -> jnp.ndarray:
                c_matches = jnp.array([
                    state.grid[p[0], p[1]] == Items.apple
                    ])
                return c_matches
            
            apple_matches = jax.vmap(coin_matcher)(p=new_locs)

            # # individual rewards
            # rewards = jnp.zeros((self.num_agents, 1))
            # rewards = jnp.where(apple_matches, 1, rewards)

            # # single reward or sum reward

            # rewards_sum_all_agents = jnp.zeros((self.num_agents, 1))
            # rewards_sum = jnp.sum(rewards)
            # rewards_sum_all_agents += rewards_sum
            # rewards = rewards_sum_all_agents

            new_invs = state.agent_invs + apple_matches

            state = state.replace(
                agent_invs=new_invs
            )

            # update grid
            old_grid = state.grid

            new_grid = old_grid.at[
                state.agent_locs[:, 0],
                state.agent_locs[:, 1]
            ].set(
                jnp.int16(Items.empty)
            )

            new_grid = new_grid.at[state.potential_dirt_and_dirt_locs[:, 0], state.potential_dirt_and_dirt_locs[:, 1]].set(state.potential_dirt_and_dirt_label)

            new_grid = new_grid.at[self.RIVER[:, 0], self.RIVER[:, 1]].set(Items.river)
            x, y = new_locs[:, 0], new_locs[:, 1]
            new_grid = new_grid.at[x, y].set(self._agents)
            state = state.replace(grid=new_grid)

            # update agent locations
            state = state.replace(agent_locs=new_locs)

            reborn_players, state = _interact_fire_zapping(key, state, actions)

            state, clean_hits = _interact_fire_cleaning(key, state, actions)

            # 599J: reputation EMA (clean hits, apples eaten). rep_seen is what the
            # agents saw when they chose this step's actions (used for zap targeting).
            rep_seen = state.reputation
            eaten = apple_matches.reshape(-1).astype(jnp.float32)
            rep_obs = jnp.stack([clean_hits.astype(jnp.float32), eaten], axis=-1)
            new_rep = jnp.clip(self.reputation_decay * rep_seen + (1 - self.reputation_decay) * rep_obs, 0.0, 1.0)
            state = state.replace(reputation=new_rep)
            zapped = reborn_players.reshape(-1).astype(jnp.int32)
            rep_c = rep_seen[:, 0]
            rep_med = jnp.median(rep_c)
            extra_info = {
                "zap_action": (actions.reshape(-1) == Actions.zap_forward).astype(jnp.int32),
                "zapped": zapped,
                # zap hits on agents below / above the median true cleaning EMA (ties excluded);
                # indiscriminate zapping gives low / (low + high) ~ 0.5.
                "zapped_low_rep": zapped * (rep_c < rep_med),
                "zapped_high_rep": zapped * (rep_c > rep_med),
                "clean_hits": clean_hits.astype(jnp.int32),
                "apples_eaten": eaten,
                "rep_clean": rep_c,
                # view gating / role recommendation (computed for every condition; without the
                # option on they are what the agent *would* get, a built-in control)
                "view_size": _view_sizes(rep_seen, state.rep_perm).astype(jnp.float32),
                "assigned": _roles(state),
                "clean_hits_assigned": clean_hits.astype(jnp.int32) * _roles(state),
                # apple-pointer access the agent would have (own EMA >= pointer_tau), any condition
                "pointer_access": _pointer_access(new_rep, state.rep_perm),
            }

            # Occupancy-aware respawn: reborn agents are placed on spawn
            # cells not occupied by any survivor, so no overlap is possible.
            key, respawn_key = jax.random.split(key)
            new_re_locs = resolve_respawn(
                respawn_key, new_locs, reborn_players.astype(bool), self.SPAWNS_PLAYERS
            )
            state = state.replace(reborn_locs=new_re_locs)

            if self.shared_rewards:
                rewards = jnp.zeros((self.num_agents, 1))
                original_rewards = jnp.where(apple_matches, 1, rewards)

                rewards_sum_all_agents = jnp.zeros((self.num_agents, 1))
                rewards_sum = jnp.sum(original_rewards)
                rewards_sum_all_agents += rewards_sum
                rewards = rewards_sum_all_agents
                info = {
                    "original_rewards": original_rewards.squeeze(),
                    "shaped_rewards": rewards.squeeze(),
                }
            elif self.inequity_aversion and self.ia_smoothing is not None:
                # 599J: Hughes et al. 2018 inequity aversion. e_i(t) = lambda * e_i(t-1) + r_i(t) (smoothed
                # reward); u_i = r_i - alpha/(N-1) sum_j max(e_j - e_i, 0) - beta/(N-1) sum_j max(e_i - e_j, 0).
                # r_i = N per apple, the same unit as the individual reward.
                original_rewards = jnp.where(apple_matches, 1, jnp.zeros((self.num_agents, 1))) * self.num_agents
                e = self.ia_smoothing * state.smooth_rewards + original_rewards  # [N, 1]
                diff = e.T - e  # [i, j] = e_j - e_i
                off = 1 - jnp.eye(self.num_agents)
                n_others = self.num_agents - 1
                disadv = (jnp.maximum(diff, 0) * off).sum(1, keepdims=True)
                adv = (jnp.maximum(-diff, 0) * off).sum(1, keepdims=True)
                rewards = original_rewards - (self.inequity_aversion_alpha * disadv
                                              + self.inequity_aversion_beta * adv) / n_others
                state = state.replace(smooth_rewards=e)
                info = {
                    "original_rewards": original_rewards.squeeze(),
                    "shaped_rewards": rewards.squeeze(),
                }
            elif self.inequity_aversion:
                rewards = jnp.zeros((self.num_agents, 1))
                original_rewards = jnp.where(apple_matches, 1, rewards) * self.num_agents
                if self.smooth_rewards:
                    should_smooth = (state.inner_t % 1) == 0
                    new_smooth_rewards = 0.99 * 0.01* state.smooth_rewards + original_rewards
                    rewards, disadvantageous, advantageous = self.get_inequity_aversion_rewards_immediate(new_smooth_rewards, state.inner_t, self.inequity_aversion_target_agents, self.inequity_aversion_alpha, self.inequity_aversion_beta)
                    state = state.replace(smooth_rewards=new_smooth_rewards)
                    info = {
                    "original_rewards": original_rewards.squeeze(),
                    "smooth_rewards": state.smooth_rewards.squeeze(),
                    "shaped_rewards": rewards.squeeze(),
                }
                else:
                    rewards, disadvantageous, advantageous = self.get_inequity_aversion_rewards_immediate(original_rewards, state.inner_t, self.inequity_aversion_target_agents, self.inequity_aversion_alpha, self.inequity_aversion_beta)
                    info = {
                    "original_rewards": original_rewards.squeeze(),
                    "shaped_rewards": rewards.squeeze(),
                }
            elif self.svo:
                rewards = jnp.zeros((self.num_agents, 1))
                original_rewards = jnp.where(apple_matches, 1, rewards) * self.num_agents
                rewards, theta = self.get_svo_rewards(original_rewards, self.svo_w, self.svo_ideal_angle_degrees, self.svo_target_agents)
                info = {
                    "original_rewards": original_rewards.squeeze(),
                    "svo_theta": theta.squeeze(),
                    "shaped_rewards": rewards.squeeze(),
                }
            elif self.interest:
                rewards = jnp.zeros((self.num_agents, 1))
                original_rewards = jnp.where(apple_matches, 1, rewards) * self.num_agents
                original_flat = original_rewards.squeeze()

                # Calculate current s_interest based on timestep
                current_s_interest = get_current_s_interest(timestep)

                # Each agent gets s * their_reward + (1-s)/(n-1) * sum_of_others
                total_reward = jnp.sum(original_flat)
                others_reward = total_reward - original_flat  # sum of all other agents' rewards

                rewards = (current_s_interest * original_flat +
                        (1 - current_s_interest) / (self.num_agents - 1) * others_reward).reshape(-1, 1)

                info = {
                    "original_rewards": original_rewards.squeeze(),
                    "shaped_rewards": rewards.squeeze(),
                    "s_interest": current_s_interest,
                }
            elif self.cf:
                rewards = jnp.zeros((self.num_agents, 1))
                original_rewards = jnp.where(apple_matches, 1, rewards) * self.num_agents
                rewards, theta = self.get_cf_rewards(original_rewards, self.cf_w, self.cf_ideal_angle_degrees, self.cf_target_agents)
                info = {
                    "original_rewards": original_rewards.squeeze(),
                    "cf_theta": theta.squeeze(),
                    "shaped_rewards": rewards.squeeze(),
                }
            else:
                rewards = jnp.zeros((self.num_agents, 1))
                rewards = jnp.where(apple_matches, 1, rewards) * self.num_agents
                info = {
                    "original_rewards": rewards.squeeze(),
                    "shaped_rewards": rewards.squeeze(),
                }
            
            info["clean_action_info"] = jnp.where(actions == Actions.zap_clean, 1, 0).squeeze()
            info["cleaned_water"] = jnp.array([len(state.potential_dirt_and_dirt_label) - dirtCount] * self.num_agents).squeeze()
            info["waste_cleared"] = jnp.array([len(state.potential_dirt_and_dirt_label) - dirtCount] * self.num_agents).squeeze()
            info.update(extra_info)  # 599J: per-agent zap / clean / reputation counters

            state_nxt = State(
                agent_locs=state.agent_locs,
                agent_invs=state.agent_invs,
                inner_t=state.inner_t + 1,
                outer_t=state.outer_t,
                grid=state.grid,
                apples=state.apples,
                freeze=state.freeze,
                reborn_locs=state.reborn_locs,
                potential_dirt_and_dirt_locs=state.potential_dirt_and_dirt_locs,
                potential_dirt_and_dirt_label=state.potential_dirt_and_dirt_label,
                smooth_rewards=state.smooth_rewards,
                reputation=state.reputation,
                rep_perm=state.rep_perm,
                role_perm=state.role_perm,
                seen_item=state.seen_item,
                seen_t=state.seen_t,
            )

            # now calculate if done for inner or outer episode
            inner_t = state_nxt.inner_t
            outer_t = state_nxt.outer_t
            reset_inner = inner_t == num_inner_steps

            # if inner episode is done, return start state for next game
            state_re = _reset_state(key)

            state_re = state_re.replace(outer_t=outer_t + 1)
            state = jax.tree.map(
                lambda x, y: jnp.where(reset_inner, x, y),
                state_re,
                state_nxt,
            )
            outer_t = state.outer_t
            reset_outer = outer_t == num_outer_steps
            done = {f'{a}': reset_outer for a in self.agents}
            # done = [reset_outer for _ in self.agents]
            done["__all__"] = reset_outer

            state = _update_memory(state)  # 599J: after the reset choice, before the obs
            obs = _get_obs(state)
            rewards = jnp.where(
                reset_inner,
                jnp.zeros_like(rewards, dtype=jnp.int16),
                rewards
            )

            # mean_inv = state.agent_invs.mean(axis=0)
            return (
                obs,
                state,
                rewards.squeeze(),
                done,
                info,
            )

        def _reset_state(
            key: jnp.ndarray
        ) -> State:
            # One key per draw: reusing one subkey tied the two shuffles and
            # the starting directions together.
            key, inside_key, pos_key, dir_key = jax.random.split(key, 4)

            # Find the free spaces in the grid
            grid = jnp.zeros((self.GRID_SIZE_ROW, self.GRID_SIZE_COL), jnp.int16)


            inside_players_pos = jax.random.permutation(inside_key, self.SPAWNS_PLAYER_IN)
            player_positions = jnp.concatenate((inside_players_pos, self.SPAWNS_PLAYERS))
            agent_pos = jax.random.permutation(pos_key, player_positions)[:num_agents]
            wall_pos = self.SPAWNS_WALL
            apple_pos = self.POTENTIAL_APPLE

            river = self.RIVER
            potential_dirt = self.POTENTIAL_DIRT
            dirt = self.DIRT

            potential_dirt_label = jnp.zeros((len(potential_dirt)), dtype=jnp.int16) +Items.potential_dirt
            dirt_label = jnp.zeros((len(dirt)), dtype=jnp.int16) + Items.dirt

            potential_dirt_and_dirt = jnp.concatenate((potential_dirt, dirt))
            potential_dirt_and_dirt_label = jnp.concatenate((potential_dirt_label, dirt_label))
            if self.initial_dirt_count is not None:
                # 599J: exactly initial_dirt_count random cells start as dirt.
                n_cells = len(potential_dirt_and_dirt)
                labels = jnp.where(jnp.arange(n_cells) < self.initial_dirt_count, Items.dirt, Items.potential_dirt).astype(jnp.int16)
                # fold_in leaves the upstream key stream unchanged.
                potential_dirt_and_dirt_label = jax.random.permutation(jax.random.fold_in(key, 599), labels)
            elif self.initial_dirt_count_range is not None:
                # 599J: randomized start pollution, a uniform dirt-cell count in [lo, hi].
                n_cells = len(potential_dirt_and_dirt)
                lo, hi = self.initial_dirt_count_range
                k = jax.random.randint(jax.random.fold_in(key, 601), (), lo, hi + 1)
                labels = jnp.where(jnp.arange(n_cells) < k, Items.dirt, Items.potential_dirt).astype(jnp.int16)
                potential_dirt_and_dirt_label = jax.random.permutation(jax.random.fold_in(key, 599), labels)


            # set wall
            grid = grid.at[
                wall_pos[:, 0],
                wall_pos[:, 1]
            ].set(jnp.int16(Items.wall))

            # set dirt
            grid = grid.at[dirt[:, 0],
                           dirt[:, 1]
                           ].set(jnp.int16(Items.dirt))
            
            # set river
            grid = grid.at[river[:, 0],
                            river[:, 1]
                            ].set(jnp.int16(Items.river))
            
            # set potential dirt
            grid = grid.at[potential_dirt[:, 0],
                            potential_dirt[:, 1]
                            ].set(jnp.int16(Items.potential_dirt))

            if self.initial_dirt_count is not None or self.initial_dirt_count_range is not None:
                # 599J: draw the random start dirt on the grid too, so the first
                # observation matches the labels (step() syncs them from step 1 on).
                grid = grid.at[potential_dirt_and_dirt[:, 0], potential_dirt_and_dirt[:, 1]].set(potential_dirt_and_dirt_label)


            player_dir = jax.random.randint(
                dir_key, shape=(
                    num_agents,
                    ), minval=0, maxval=4, dtype=jnp.int8
            )

            agent_locs = jnp.array(
                [agent_pos[:, 0], agent_pos[:, 1], player_dir],
                dtype=jnp.int16
            ).T

            grid = grid.at[
                agent_locs[:, 0],
                agent_locs[:, 1]
            ].set(jnp.int16(self._agents))

            freeze = jnp.array(
                [[-1]*num_agents]*num_agents,
            dtype=jnp.int16
            )

            return State(
                agent_locs=agent_locs,
                agent_invs=jnp.array([(0,0)]*num_agents, dtype=jnp.int8),
                inner_t=0,
                outer_t=0,
                grid=grid,
                apples=apple_pos,

                freeze=freeze,
                reborn_locs=agent_locs,
                potential_dirt_and_dirt_locs=potential_dirt_and_dirt,
                potential_dirt_and_dirt_label=potential_dirt_and_dirt_label,
                smooth_rewards=jnp.zeros((self.num_agents, 1)),
                reputation=jnp.zeros((num_agents, 2), dtype=jnp.float32),
                # fold_in leaves the upstream key stream unchanged.
                rep_perm=(jax.random.permutation(jax.random.fold_in(key, 600), num_agents)
                          if (self.reputation_shuffle or self.view_gating_shuffle or self.pointer_shuffle)
                          else jnp.arange(num_agents)).astype(jnp.int32),
                role_perm=jax.random.permutation(jax.random.fold_in(key, 602), num_agents).astype(jnp.int32),
                seen_item=jnp.zeros((self.GRID_SIZE_ROW, self.GRID_SIZE_COL), jnp.int16),
                seen_t=jnp.full((self.GRID_SIZE_ROW, self.GRID_SIZE_COL), -10 ** 6, jnp.int32),
            )

        def reset(
            key: jnp.ndarray
        ) -> Tuple[jnp.ndarray, State]:
            state = _update_memory(_reset_state(key))
            obs = _get_obs(state)
            return obs, state
        
        ################################################################################
        # if you want to test whether it can run on gpu, activate following code
        # overwrite Gymnax as it makes single-agent assumptions
        if jit:
            self.step_env = jax.jit(_step)
            self.reset = jax.jit(reset)
            self.get_obs_point = jax.jit(_get_obs_point)
        else:
            # if you want to see values whilst debugging, don't jit
            self.step_env = _step
            self.reset = reset
            self.get_obs_point = _get_obs_point
        ################################################################################

    @property
    def name(self) -> str:
        """Environment name."""
        return "MGinTheGrid"

    @property
    def num_actions(self) -> int:
        """Number of actions possible in environment."""
        return len(Actions)

    def action_space(
        self, agent_id: Union[int, None] = None
    ) -> spaces.Discrete:
        """Action space of the environment."""
        return spaces.Discrete(len(Actions))

    def observation_space(self) -> spaces.Dict:
        """Observation space of the environment."""
        _shape_obs = (
            (self.OBS_SIZE, self.OBS_SIZE, (len(Items)-1) + 10 + self.n_extra_channels)  # 599J: + identity/reputation planes
            if self.cnn
            else (self.OBS_SIZE**2 * ((len(Items)-1) + 10 + self.n_extra_channels),)
        )

        return spaces.Box(
                low=0, high=1E9, shape=_shape_obs, dtype=jnp.uint8
            ), _shape_obs
    
    def state_space(self) -> spaces.Dict:
        """State space of the environment."""
        _shape = (
            (self.GRID_SIZE_ROW, self.GRID_SIZE_COL, NUM_TYPES + 4)
            if self.cnn
            else (self.GRID_SIZE_ROW* self.GRID_SIZE_COL * (NUM_TYPES + 4),)
        )
        return spaces.Box(low=0, high=1, shape=_shape, dtype=jnp.uint8)
    
    def render_tile(
        self,
        obj: int,
        agent_dir: Union[int, None] = None,
        agent_hat: bool = False,
        highlight: bool = False,
        tile_size: int = 32,
        subdivs: int = 3,
    ) -> onp.ndarray:
        """
        Render a tile and cache the result
        """

        # Hash map lookup key for the cache
        key: tuple[Any, ...] = (agent_dir, agent_hat, highlight, tile_size)
        if obj:
            key = (obj, 0, 0, 0) + key if obj else key

        if key in self.tile_cache:
            return self.tile_cache[key]

        img = onp.full(
                shape=(tile_size * subdivs, tile_size * subdivs, 3),
                fill_value=(190, 170, 120),
                dtype=onp.uint8,
            )

    # class Items(IntEnum):

        if obj in self._agents:
            # Draw the agent
            agent_color = self.PLAYER_COLOURS[obj-len(Items)]
        elif obj == Items.apple:
            # Draw the red coin as GREEN COOPERATE
            fill_coords(
                img, point_in_circle(0.5, 0.5, 0.31), (214.0, 39.0, 40.0)
            )
        
        # elif obj == Items.blue_coin:
        #     # Draw the blue coin as DEFECT/ RED COIN
        #     fill_coords(
        #         img, point_in_circle(0.5, 0.5, 0.31), (214.0, 39.0, 40.0)
        #     )

        elif obj == Items.river:
            fill_coords(img, point_in_rect(0, 1, 0, 1), (40.0, 80.0, 214.0))
        elif obj == Items.potential_dirt:
            fill_coords(img, point_in_rect(0, 1, 0, 1), (40.0, 80.0, 214.0))
        elif obj == Items.dirt:
            fill_coords(img, point_in_rect(0, 1, 0, 1), (40.0, 80.0, 80.0))


        elif obj == Items.wall:
            fill_coords(img, point_in_rect(0, 1, 0, 1), (127.0, 127.0, 127.0))

        elif obj == Items.interact:
            fill_coords(img, point_in_rect(0, 1, 0, 1), (188.0, 189.0, 34.0))

        elif obj == Items.clean_beam:
            fill_coords(img, point_in_rect(0, 1, 0, 1), (170, 220, 255))

        elif obj == 99:
            fill_coords(img, point_in_rect(0, 1, 0, 1), (44.0, 160.0, 44.0))

        elif obj == 100:
            fill_coords(img, point_in_rect(0, 1, 0, 1), (214.0, 39.0, 40.0))

        elif obj == 101:
            # white square
            fill_coords(img, point_in_rect(0, 1, 0, 1), (255.0, 255.0, 255.0))

        # Overlay the agent on top
        if agent_dir is not None:
            if agent_hat:
                tri_fn = point_in_triangle(
                    (0.12, 0.19),
                    (0.87, 0.50),
                    (0.12, 0.81),
                    0.3,
                )

                # Rotate the agent based on its direction
                tri_fn = rotate_fn(
                    tri_fn,
                    cx=0.5,
                    cy=0.5,
                    theta=0.5 * math.pi * (1 - agent_dir),
                )
                fill_coords(img, tri_fn, (255.0, 255.0, 255.0))

            tri_fn = point_in_triangle(
                (0.12, 0.19),
                (0.87, 0.50),
                (0.12, 0.81),
                0.0,
            )

            # Rotate the agent based on its direction
            tri_fn = rotate_fn(
                tri_fn, cx=0.5, cy=0.5, theta=0.5 * math.pi * (1 - agent_dir)
            )
            fill_coords(img, tri_fn, agent_color)

        # # Highlight the cell if needed
        if highlight:
            highlight_img(img)

        # Downsample the image to perform supersampling/anti-aliasing
        img = downsample(img, subdivs)

        # Cache the rendered tile
        self.tile_cache[key] = img
        return img

    def render(
        self,
        state: State,
    ) -> onp.ndarray:
        """
        Render this grid at a given scale
        :param r: target renderer object
        :param tile_size: tile size in pixels
        """
        tile_size = 32
        highlight_mask = onp.zeros_like(onp.array(self.GRID))

        # Compute the total grid size
        width_px = self.GRID.shape[1] * tile_size
        height_px = self.GRID.shape[0] * tile_size

        img = onp.zeros(shape=(height_px, width_px, 3), dtype=onp.uint8)

        grid = onp.array(state.grid)
        # print(onp.argwhere(grid == Items.clean_beam))
        grid = onp.pad(
            grid, ((self.PADDING, self.PADDING), (self.PADDING, self.PADDING)), constant_values=Items.wall
        )
        for a in range(self.num_agents):
            startx, starty = self.get_obs_point(
                state.agent_locs[a]
            )
            highlight_mask[
                startx : startx + self.OBS_SIZE, starty : starty + self.OBS_SIZE
            ] = True

        # Render the grid
        for j in range(0, grid.shape[1]):
            for i in range(0, grid.shape[0]):
                cell = grid[i, j]
                if cell == 0:
                    cell = None
                agent_here = []
                for a in self._agents:
                    agent_here.append(cell == a)
                # if cell in [1,2]:
                #     print(f'coordinates: {i},{j}')
                #     print(cell)

                agent_dir = None
                for a in range(self.num_agents):
                    agent_dir = (
                        state.agent_locs[a,2].item()
                        if agent_here[a]
                        else agent_dir
                    )
                
                agent_hat = False
                # for a in range(self.num_agents):
                #     agent_hat = (
                #         bool(state.agent_invs[a].sum() > INTERACT_THRESHOLD)
                #         if agent_here[a]
                #         else agent_hat
                #     )

                tile_img = self.render_tile(
                    cell,
                    agent_dir=agent_dir,
                    agent_hat=agent_hat,
                    highlight=highlight_mask[i, j],
                    tile_size=tile_size,
                )

                ymin = i * tile_size
                ymax = (i + 1) * tile_size
                xmin = j * tile_size
                xmax = (j + 1) * tile_size
                img[ymin:ymax, xmin:xmax, :] = tile_img
        
        img = onp.rot90(
            img[
                (self.PADDING - 1) * tile_size : -(self.PADDING - 1) * tile_size,
                (self.PADDING - 1) * tile_size : -(self.PADDING - 1) * tile_size,
                :,
            ],
            2,
        )
        # time = self.render_time(state, img.shape[1])
        # img = onp.concatenate((img, time), axis=0)
        return img



    def render_time(self, state, width_px) -> onp.array:
        inner_t = state.inner_t
        outer_t = state.outer_t
        tile_height = 32
        img = onp.zeros(shape=(2 * tile_height, width_px, 3), dtype=onp.uint8)
        tile_width = width_px // (self.num_inner_steps)
        j = 0
        for i in range(0, inner_t):
            ymin = j * tile_height
            ymax = (j + 1) * tile_height
            xmin = i * tile_width
            xmax = (i + 1) * tile_width
            img[ymin:ymax, xmin:xmax, :] = onp.int8(255)
        tile_width = width_px // (self.num_outer_steps)
        j = 1
        for i in range(0, outer_t):
            ymin = j * tile_height
            ymax = (j + 1) * tile_height
            xmin = i * tile_width
            xmax = (i + 1) * tile_width
            img[ymin:ymax, xmin:xmax, :] = onp.int8(255)
        return img
    
    def get_inequity_aversion_rewards_immediate(self, array, inner_t, target_agents=None, alpha=5, beta=0.05):
        """
        Calculate inequity aversion rewards using immediate rewards, based on equation (3) in the paper
        
        Args:
            array: shape: [num_agents, 1] immediate rewards r_i^t for each agent
            target_agents: list of agent indices to apply inequity aversion
            alpha: inequity aversion coefficient (when other agents' rewards are greater than self)
            beta: inequity aversion coefficient (when self's rewards are greater than others)
        Returns:
            subjective_rewards: adjusted subjective rewards u_i^t after inequity aversion
        """
        # Ensure correct input shape
        assert array.shape == (self.num_agents, 1), f"Expected shape ({self.num_agents}, 1), got {array.shape}"
        
        # Calculate inequality using immediate rewards
        r_i = array  # [num_agents, 1]
        r_j = jnp.transpose(array)  # [1, num_agents]
        
        # Calculate inequality
        disadvantageous = jnp.maximum(r_j - r_i, 0)  # when other agents' rewards are higher
        advantageous = jnp.maximum(r_i - r_j, 0)     # when self's rewards are higher
        
        # Create mask to exclude self-comparison
        mask = 1 - jnp.eye(self.num_agents)
        disadvantageous = disadvantageous * mask
        advantageous = advantageous * mask
        
        # Calculate inequality penalty
        n_others = self.num_agents - 1
        inequity_penalty = (alpha * jnp.sum(disadvantageous, axis=1, keepdims=True) +
                           beta * jnp.sum(advantageous, axis=1, keepdims=True)) / n_others

        # Calculate subjective rewards u_i^t = r_i^t - inequality penalty
        subjective_rewards = array - inequity_penalty

        subjective_rewards = jnp.where(jnp.all(array == 0), -(alpha + beta) * n_others, subjective_rewards)
        
        # Apply inequity aversion only to target agents if specified
        if target_agents is not None:
            target_agents_array = jnp.array(target_agents)
            agent_mask = jnp.zeros(self.num_agents, dtype=bool)
            agent_mask = agent_mask.at[target_agents_array].set(True)
            agent_mask = agent_mask.reshape(-1, 1)  # [num_agents, 1]
            return jnp.where(agent_mask, subjective_rewards, array),jnp.sum(disadvantageous, axis=1, keepdims=True),jnp.sum(advantageous, axis=1, keepdims=True)
        else:
            return subjective_rewards,jnp.sum(disadvantageous, axis=1, keepdims=True),jnp.sum(advantageous, axis=1, keepdims=True)

    def get_svo_rewards(self, array, w=0.5, ideal_angle_degrees=45, target_agents=None):
        """
        Reward shaping function based on Social Value Orientation (SVO)
        
        Args:
            array: shape: [num_agents, 1] immediate rewards r_i for each agent
            w: SVO weight to balance self-reward and social value (0 <= w <= 1)
               w=0 means completely selfish, w=1 means completely altruistic
            ideal_angle_degrees: ideal angle in degrees
               - 45 degrees means complete equality
               - 0 degrees means completely selfish
               - 90 degrees means completely altruistic
            target_agents: list of agent indices to apply SVO
        
        Returns:
            shaped_rewards: rewards adjusted by SVO
            theta: reward angle in radians
        """
        # Ensure correct input shape
        assert array.shape == (self.num_agents, 1), f"Expected shape ({self.num_agents}, 1), got {array.shape}"
        
        # Convert ideal angle from degrees to radians
        ideal_angle = (ideal_angle_degrees * jnp.pi) / 180.0
        
        # Calculate group average reward r_j (excluding self)
        mask = 1 - jnp.eye(self.num_agents)  # [num_agents, num_agents]
        # Modified: use matrix multiplication to calculate other agents' rewards
        others_rewards = jnp.matmul(mask, array)  # [num_agents, 1]
        mean_others = others_rewards / (self.num_agents - 1)  # divide by number of other agents
        
        # Calculate reward angle θ(R) = arctan(r_j / r_i)
        r_i = array  # [num_agents, 1]
        r_j = mean_others  # [num_agents, 1]
        theta = jnp.arctan2(r_j, r_i)
        
        # Calculate social value oriented utility
        # U(r_i, r_j) = r_i - w * |θ(R) - ideal_angle|
        angle_deviation = jnp.abs(theta - ideal_angle)
        svo_utility = r_i - self.num_agents * w * angle_deviation

        # Apply SVO only to target agents if specified
        if target_agents is not None:
            target_agents_array = jnp.array(target_agents)
            agent_mask = jnp.zeros(self.num_agents, dtype=bool)
            agent_mask = agent_mask.at[target_agents_array].set(True)
            agent_mask = agent_mask.reshape(-1, 1)  # [num_agents, 1]
            return jnp.where(agent_mask, svo_utility, array), theta
        else:
            return svo_utility, theta

    def get_standardized_svo_rewards(self, array, w=0.5, ideal_angle_degrees=45, target_agents=None):
        """
        Reward shaping function based on Social Value Orientation (SVO)
        """
        # Ensure correct input shape
        assert array.shape == (self.num_agents, 1), f"Expected shape ({self.num_agents}, 1), got {array.shape}"
        
        # Convert ideal angle from degrees to radians
        ideal_angle = (ideal_angle_degrees * jnp.pi) / 180.0
        
        # Calculate group average reward r_j (excluding self)
        mask = 1 - jnp.eye(self.num_agents)
        others_rewards = jnp.matmul(mask, array)
        mean_others = others_rewards / (self.num_agents - 1)
        
        # Calculate reward angle θ(R) = arctan(r_j / r_i)
        r_i = array
        r_j = mean_others
        theta = jnp.arctan2(r_j, r_i)
        
        # Convert angle to [0, 2π] range
        theta = (theta + 2 * jnp.pi) % (2 * jnp.pi)
        
        # Calculate angle deviation and normalize to [0, 1] range
        angle_deviation = jnp.abs(theta - ideal_angle)
        angle_deviation = jnp.minimum(angle_deviation, 2 * jnp.pi - angle_deviation)  # take minimum deviation
        normalized_deviation = angle_deviation / jnp.pi  # normalize to [0, 1]
        
        # Use multiplicative form of penalty instead of subtraction
        svo_utility = r_i * (1 - w * normalized_deviation)
        
        # Apply SVO only to target agents if specified
        if target_agents is not None:
            target_agents_array = jnp.array(target_agents)
            agent_mask = jnp.zeros(self.num_agents, dtype=bool)
            agent_mask = agent_mask.at[target_agents_array].set(True)
            agent_mask = agent_mask.reshape(-1, 1)
            return jnp.where(agent_mask, svo_utility, array), theta
        else:
            return svo_utility, theta

    def get_cf_regret(self, cf_rewards, actions):
        """
        计算每个智能体的cf regret（反事实遗憾）。
        Args:
            cf_rewards: jnp.ndarray, 形状为[num_agents, num_actions]，每个智能体每个动作的反事实奖励
            actions: jnp.ndarray, 形状为[num_agents]，每个智能体的实际动作
        Returns:
            cf_regret: jnp.ndarray, 形状为[num_agents]，每个智能体的cf regret
        """
        # 1. 对每个智能体，找到最大反事实奖励
        max_cf_reward = jnp.max(cf_rewards, axis=1)  # [num_agents]
        # 2. 取实际动作下的反事实奖励
        actual_cf_reward = cf_rewards[jnp.arange(self.num_agents), actions]  # [num_agents]
        # 3. 计算cf regret
        cf_regret = max_cf_reward - actual_cf_reward
        return cf_regret

    def get_cf_regret_from_state(self, key, state, actions):
        """
        计算每个智能体的cf regret（反事实遗憾），通过枚举每个agent的所有可能动作，其他agent动作不变，调用环境获得奖励。
        Args:
            key: jax.random.PRNGKey
            state: 当前环境状态
            actions: jnp.ndarray, 形状为[num_agents]，每个智能体的实际动作
        Returns:
            cf_regret: jnp.ndarray, 形状为[num_agents]，每个智能体的cf regret
        """
        num_agents = self.num_agents
        num_actions = self.num_actions

        def agent_cf_rewards(agent_id):
            def single_action_cf(a_cf):
                # 构造反事实动作
                cf_actions = actions.at[agent_id].set(a_cf)
                # 调用环境获得奖励
                _, _, rewards, _, _ = self.step_env(key, state, cf_actions)
                return rewards[agent_id]
            # 对该agent所有动作枚举
            return jax.vmap(single_action_cf)(jnp.arange(num_actions))  # [num_actions]

        # 对所有agent批量计算cf_rewards
        cf_rewards = jax.vmap(agent_cf_rewards)(jnp.arange(num_agents))  # [num_agents, num_actions]
        # 计算cf regret
        cf_regret = self.get_cf_regret(cf_rewards, actions)
        return cf_regret

    def get_simple_cf_regret(self, rewards):
        """
        近似cf regret，只基于当前reward array。
        Args:
            rewards: jnp.ndarray, 形状为[num_agents, 1]
        Returns:
            regret: jnp.ndarray, 形状为[num_agents]
        """
        max_reward = jnp.max(rewards)  # 全体agent中最大即时奖励
        regret = max_reward - rewards.squeeze()
        return regret

