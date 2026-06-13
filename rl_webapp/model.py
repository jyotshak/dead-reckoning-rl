# model.py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from env_lstm import (
    GridEnv as LSTMGridEnv,
    AnchoredMap as LSTMAnchoredMap,
    ObservationEncoderV2 as LSTMObservationEncoderV2,
)
from agent_lstm import ActorCriticLSTM, init_lstm_state

# ── Constants ─────────────────────────────────────────────────
EMPTY    = 0
OBSTACLE = 1
FOOD     = 2
UNIT     = 3
WALL     = 4
UNSEEN   = -1

GRID_SIZE   = 30
EGO_SIZE    = 60
N_ACTIONS   = 4
OBS_DIM     = 5535

# ── Colours for frontend (cell type → RGB) ────────────────────
CELL_COLORS = {
    UNSEEN   : [26,  26,  46 ],   # dark
    EMPTY    : [232, 232, 216],   # off-white
    OBSTACLE : [74,  74,  106],   # muted purple
    FOOD     : [244, 162, 97 ],   # orange
    UNIT     : [42,  157, 143],   # teal
    WALL     : [201, 24,  74 ],   # red
}

# ── Neural network ──────────────
class SpatialEncoder(nn.Module):
    def __init__(self, height, width, out_dim=64):
        super().__init__()
        # Use deep version for all inputs
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.project = nn.Linear(64 * 4 * 4, out_dim)

    def forward(self, x):
        return F.relu(self.project(self.net(x)))


class ActorCritic(nn.Module):
    PATCH_DIM      = 121
    FOOD_IDX       = 121
    EGO_START      = 122
    ANC_START      = 3722
    FOOD_MEM_START = 4622
    CONF_IDX       = 5522
    CORNER_START   = 5523
    FOOD_DIR_START = 5527
    N_ACTIONS      = 4

    def __init__(self, hidden_dim=256):
        super().__init__()
        self.patch_enc    = SpatialEncoder(11, 11, out_dim=64)
        self.ego_enc      = SpatialEncoder(60, 60, out_dim=64)
        self.anc_enc      = SpatialEncoder(30, 30, out_dim=64)
        self.food_mem_enc = SpatialEncoder(30, 30, out_dim=64)
        self.food_enc     = nn.Sequential(nn.Linear(1,  16), nn.ReLU())
        self.conf_enc     = nn.Sequential(nn.Linear(1,   8), nn.ReLU())
        self.corner_enc   = nn.Sequential(nn.Linear(4,   8), nn.ReLU())
        self.food_dir_enc = nn.Sequential(nn.Linear(8, 16), nn.ReLU())
        self.trunk = nn.Sequential(
            nn.Linear(304, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128,  64), nn.ReLU(),
        )
        self.actor  = nn.Linear(64, self.N_ACTIONS)
        self.critic = nn.Linear(64, 1)

    def _parse_obs(self, obs):
        patch    = obs[:, :self.PATCH_DIM].view(-1, 1, 11, 11)
        food     = obs[:, self.FOOD_IDX        : self.FOOD_IDX+1]
        ego      = obs[:, self.EGO_START       : self.ANC_START].view(-1, 1, 60, 60)
        anc      = obs[:, self.ANC_START       : self.FOOD_MEM_START].view(-1, 1, 30, 30)
        food_mem = obs[:, self.FOOD_MEM_START  : self.CONF_IDX].view(-1, 1, 30, 30)
        conf     = obs[:, self.CONF_IDX        : self.CONF_IDX+1]
        corner   = obs[:, self.CORNER_START    : self.CORNER_START+4]
        food_dir = obs[:, self.FOOD_DIR_START  : self.FOOD_DIR_START+8]
        return patch, food, ego, anc, food_mem, conf, corner, food_dir

    def forward(self, obs):
        patch, food, ego, anc, food_mem, conf, corner, food_dir = \
            self._parse_obs(obs)
        combined = torch.cat([
            self.patch_enc(patch),
            self.ego_enc(ego),
            self.anc_enc(anc),
            self.food_mem_enc(food_mem),
            self.food_enc(food),
            self.conf_enc(conf),
            self.corner_enc(corner),
            self.food_dir_enc(food_dir),
        ], dim=1)
        features = self.trunk(combined)
        dist     = Categorical(logits=self.actor(features))
        value    = self.critic(features)
        return dist, value

    def act(self, obs):
        dist, value = self.forward(obs)
        action      = dist.sample()
        return action, dist.log_prob(action), value


# ── Grid Environment without training logic ───────
class GridEnv:
    def __init__(self, seed=123):
        self.size             = GRID_SIZE
        self.initial_food     = 25
        self.visibility_radius = 5
        self.n_food           = 40
        self.food_range       = (2, 10)
        self.rng              = np.random.default_rng(seed)
        self.obstacle_map     = self._generate_obstacles()
        self.grid             = None
        self.food_values      = {}
        self.unit_pos         = None
        self.food_count       = 0
        self.turn             = 0
        self.generation       = 0
        self.done             = False
        self._visited         = {}
        self._corners_hit_this_life = set()
        self.encoder          = None
        self.reset()

    def _generate_obstacles(self):
        obs = np.zeros((self.size, self.size), dtype=np.int8)
        n_target = int(self.size * self.size * 0.15)
        placed = 0
        while placed < n_target:
            r = self.rng.integers(1, self.size - 1)
            c = self.rng.integers(1, self.size - 1)
            length = self.rng.integers(3, 12)
            for _ in range(length):
                if obs[r, c] == 0:
                    obs[r, c] = OBSTACLE
                    placed += 1
                    if placed >= n_target:
                        break
                dr, dc = self.rng.choice([-1, 0, 1], size=2)
                r = int(np.clip(r + dr, 1, self.size - 2))
                c = int(np.clip(c + dc, 1, self.size - 2))
        obs[0, :]  = WALL
        obs[-1, :] = WALL
        obs[:, 0]  = WALL
        obs[:, -1] = WALL
        for i in range(1, self.size - 1):
            obs[1, i]           = EMPTY
            obs[self.size-2, i] = EMPTY
            obs[i, 1]           = EMPTY
            obs[i, self.size-2] = EMPTY
        return obs

    def _free_cells(self):
        return [
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if self.grid[r, c] == EMPTY
        ]

    def _place_food(self, n=1):
        free = self._free_cells()
        if not free:
            return
        chosen = self.rng.choice(
            len(free), size=min(n, len(free)), replace=False
        )
        for idx in chosen:
            r, c = free[idx]
            self.grid[r, c] = FOOD
            self.food_values[(r, c)] = int(
                self.rng.integers(*self.food_range)
            )

    def reset(self):
        self.grid = self.obstacle_map.copy()
        self.food_values.clear()
        self.food_count = self.initial_food
        self.turn       = 0
        self.done       = False
        self._visited   = {}
        self._corners_hit_this_life = set()
        self._place_food(self.n_food)
        self._spawn_unit()
        return self._get_obs()

    def _spawn_unit(self):
        free = self._free_cells()
        idx  = self.rng.integers(len(free))
        self.unit_pos = tuple(free[idx])
        self.grid[self.unit_pos] = UNIT

    def _is_at_corner(self):
        return self.unit_pos in {
            (1, 1), (1, self.size-2),
            (self.size-2, 1), (self.size-2, self.size-2)
        }

    def step(self, action):
        MOVES = [(-1,0),(0,1),(1,0),(0,-1)]
        dr, dc = MOVES[action]
        r, c   = self.unit_pos
        nr, nc = r + dr, c + dc
        reward = 0.0
        info   = {}

        if (0 <= nr < self.size and
            0 <= nc < self.size and
            self.grid[nr, nc] != OBSTACLE and
            self.grid[nr, nc] != WALL):
            self.grid[r, c] = EMPTY
            self.unit_pos   = (nr, nc)
            cell            = self.grid[nr, nc]
            if cell == FOOD:
                val = self.food_values.pop((nr, nc))
                self.food_count += val
                reward += val
                info["ate_food"] = val
                self._place_food(1)
            self.grid[nr, nc] = UNIT
        else:
            reward -= 0.5
            info["bumped"] = True

        ur, uc   = self.unit_pos
        adjacent = [(ur-1,uc),(ur+1,uc),(ur,uc-1),(ur,uc+1)]
        wall_neighbors = sum(
            1 for rr, cc in adjacent
            if 0 <= rr < self.size
            and 0 <= cc < self.size
            and self.grid[rr, cc] in (WALL, OBSTACLE)
        )
        if wall_neighbors >= 3 and not self._is_at_corner():
            reward -= 0.2

        visit_count = self._visited.get(self.unit_pos, 0)
        self._visited[self.unit_pos] = visit_count + 1
        if visit_count == 0:
            reward += 0.2
        elif visit_count == 1:
            reward -= 0.1
        elif visit_count == 2:
            reward -= 0.3
        else:
            reward -= 0.5

        if self._is_at_corner():
            is_new = self.unit_pos not in self._corners_hit_this_life
            self._corners_hit_this_life.add(self.unit_pos)
            if self.encoder is not None and \
               hasattr(self.encoder, 'on_corner_reached'):
                coverage_before = self.encoder.anchored_map.coverage()
                self.encoder.on_corner_reached()
                coverage_after  = self.encoder.anchored_map.coverage()
                new_coverage    = coverage_after - coverage_before
                if new_coverage > 0.02:
                    corner_bonus = 8.0 + 40.0 * new_coverage
                elif is_new:
                    corner_bonus = 3.0
                else:
                    corner_bonus = 0.5
            else:
                corner_bonus = 3.0
            reward += corner_bonus
            info["at_corner"] = True

        if "bumped" not in info:
            self.food_count -= 1
        self.turn += 1

        if self.encoder is not None and \
           hasattr(self.encoder, 'anchored_map'):
            self.encoder.anchored_map.decay_food_memory(decay=0.995)

        if self.food_count <= 0:
            reward   -= 3.0
            self.done = True
            self.generation += 1
            info["starved"] = True

        return self._get_obs(), reward, self.done, info

    def _get_obs(self):
        return {
            "unit_pos"   : self.unit_pos,
            "food_count" : self.food_count,
            "grid"       : self.grid.copy(),
        }


# ── Anchored Map ──────────────────────────────────────────────
class AnchoredMap:
    def __init__(self, grid_size=30):
        self.grid_size   = grid_size
        self.map         = np.full((grid_size, grid_size),
                                   UNSEEN, dtype=np.float32)
        self.food_memory = np.zeros((grid_size, grid_size),
                                    dtype=np.float32)
        self.is_populated = False

    def update_from_ego(self, ego_map, corner_pos,
                        unit_spawn, ego_center=30):
        spawn_r, spawn_c = unit_spawn
        er_idx, ec_idx   = np.where(ego_map != UNSEEN)
        if len(er_idx) == 0:
            return
        gr = spawn_r + (er_idx - ego_center)
        gc = spawn_c + (ec_idx - ego_center)
        valid    = (gr >= 0) & (gr < self.grid_size) & \
                   (gc >= 0) & (gc < self.grid_size)
        gr, gc   = gr[valid], gc[valid]
        new_vals = ego_map[er_idx[valid], ec_idx[valid]]
        structural = np.isin(new_vals, [OBSTACLE, EMPTY, WALL])
        self.map[gr[structural], gc[structural]] = \
            new_vals[structural]
        unseen_struct = (self.map[gr, gc] == UNSEEN) & structural
        self.map[gr[unseen_struct], gc[unseen_struct]] = \
            new_vals[unseen_struct]
        food_mask = new_vals == FOOD
        if food_mask.any():
            self.food_memory[gr[food_mask], gc[food_mask]] = 1.0
        self.is_populated = True

    def decay_food_memory(self, decay=0.995):
        self.food_memory *= decay

    def coverage(self):
        seen = np.sum(self.map != UNSEEN)
        return float(seen) / (self.grid_size * self.grid_size)


# ── Observation Encoder ───────────────────────────────────────
class ObservationEncoder:
    PATCH_SIZE = 11
    EGO_SIZE   = 60
    FOOD_MAX   = 50.0

    def __init__(self, env):
        self.env        = env
        self.radius     = (self.PATCH_SIZE - 1) // 2
        self.ego_map    = np.full((self.EGO_SIZE, self.EGO_SIZE),
                                   UNSEEN, dtype=np.float32)
        self._anchor_r, self._anchor_c = env.unit_pos
        self.ego_center = self.EGO_SIZE // 2
        self._visited   = set()
        self.has_anchored = False

    def reset(self, carry_ego_map=False):
        if not carry_ego_map:
            self.ego_map[:] = UNSEEN
        self._anchor_r, self._anchor_c = self.env.unit_pos
        self._visited.clear()
        self.has_anchored = False

    def _grid_to_ego(self, gr, gc):
        er = self.ego_center + (gr - self._anchor_r)
        ec = self.ego_center + (gc - self._anchor_c)
        return er, ec

    def _compute_visible_cells(self):
        ur, uc  = self.env.unit_pos
        radius  = self.radius
        dr      = np.arange(-radius, radius + 1)
        dc      = np.arange(-radius, radius + 1)
        DR, DC  = np.meshgrid(dr, dc)
        DR, DC  = DR.flatten(), DC.flatten()
        in_circle = (DR**2 + DC**2) <= radius**2
        DR, DC  = DR[in_circle], DC[in_circle]
        TR      = ur + DR
        TC      = uc + DC
        valid   = (TR >= 0) & (TR < self.env.size) & \
                  (TC >= 0) & (TC < self.env.size)
        DR, DC, TR, TC = DR[valid], DC[valid], TR[valid], TC[valid]
        visible = set()
        visible.add((ur, uc))
        for i in range(len(TR)):
            dr_i, dc_i = DR[i], DC[i]
            tr, tc     = TR[i], TC[i]
            steps      = max(abs(dr_i), abs(dc_i))
            blocked    = False
            for j in range(1, steps):
                ray_r = round(ur + dr_i * j / steps)
                ray_c = round(uc + dc_i * j / steps)
                cell  = self.env.grid[ray_r, ray_c]
                if cell == OBSTACLE or cell == WALL:
                    blocked = True
                    break
            if not blocked:
                visible.add((tr, tc))
        return visible

    def _build_local_patch(self, visible):
        ur, uc = self.env.unit_pos
        patch  = np.full((self.PATCH_SIZE, self.PATCH_SIZE),
                          UNSEEN, dtype=np.float32)
        for dr in range(-self.radius, self.radius + 1):
            for dc in range(-self.radius, self.radius + 1):
                pr = dr + self.radius
                pc = dc + self.radius
                gr = ur + dr
                gc = uc + dc
                if not (0 <= gr < self.env.size and
                        0 <= gc < self.env.size):
                    patch[pr, pc] = WALL
                    continue
                if (gr, gc) in visible:
                    patch[pr, pc] = float(self.env.grid[gr, gc])
        return patch

    def _update_ego_map(self, visible):
        for (gr, gc) in visible:
            er, ec = self._grid_to_ego(gr, gc)
            if 0 <= er < self.EGO_SIZE and \
               0 <= ec < self.EGO_SIZE:
                self.ego_map[er, ec] = float(self.env.grid[gr, gc])

    def anchored_map_coverage(self):
        total = self.EGO_SIZE * self.EGO_SIZE
        seen  = np.sum(self.ego_map != UNSEEN)
        return float(seen) / total


class ObservationEncoderV2(ObservationEncoder):
    def __init__(self, env, anchored_map):
        super().__init__(env)
        self.anchored_map  = anchored_map
        self.localizer     = Localizer(anchored_map,
                                       env.visibility_radius)
        self.estimated_pos = None
        self.confidence    = 0.0
        self._localize_counter = 0
        self._localize_every   = 10

    def reset(self, carry_ego_map=False):
        super().reset(carry_ego_map=carry_ego_map)
        self.estimated_pos = None
        self.confidence    = 0.0
        self._localize_counter = 0

    def _try_localize(self, visible_patch):
        if self.confidence >= 0.95:
            return
        if not self.anchored_map.is_populated:
            return
        pos, conf = self.localizer.localize(visible_patch)
        if conf > self.confidence:
            self.estimated_pos = pos
            self.confidence    = conf

    def on_corner_reached(self):
        corner_pos = self.env.unit_pos
        self.anchored_map.update_from_ego(
            self.ego_map,
            corner_pos,
            (self._anchor_r, self._anchor_c),
            self.ego_center,
        )
        self._update_food_memory_from_ego()
        self.has_anchored  = True
        self.confidence    = 1.0
        self.estimated_pos = corner_pos

    def _update_food_memory_from_ego(self):
        spawn_r, spawn_c = self._anchor_r, self._anchor_c
        er_idx, ec_idx   = np.where(self.ego_map == FOOD)
        if len(er_idx) == 0:
            return
        gr = spawn_r + (er_idx - self.ego_center)
        gc = spawn_c + (ec_idx - self.ego_center)
        valid = (gr >= 0) & (gr < self.env.size) & \
                (gc >= 0) & (gc < self.env.size)
        self.anchored_map.food_memory[gr[valid], gc[valid]] = 1.0

    def _food_direction_features(self, visible):
        ur, uc   = self.env.unit_pos
        features = np.zeros(8, dtype=np.float32)  # ← was 12

        # ── [0-3] Nearest visible food ───────────────────────────
        visible_food = [
            (r, c) for (r, c) in visible
            if self.env.grid[r, c] == FOOD
        ]
        if visible_food:
            closest = min(visible_food,
                        key=lambda p: abs(p[0]-ur)+abs(p[1]-uc))
            dr = closest[0] - ur
            dc = closest[1] - uc
            if abs(dr) >= abs(dc):
                features[0] = 1.0 if dr < 0 else 0.0
                features[2] = 1.0 if dr > 0 else 0.0
            else:
                features[1] = 1.0 if dc > 0 else 0.0
                features[3] = 1.0 if dc < 0 else 0.0

        # ── [4-7] Nearest remembered food ────────────────────────
        if self.confidence > 0.5 and \
        self.estimated_pos is not None:
            est_r, est_c = self.estimated_pos
            food_mem     = self.anchored_map.food_memory
            strong_mem   = np.argwhere(food_mem > 0.3)
            if len(strong_mem) > 0:
                dists     = np.abs(strong_mem[:,0] - est_r) + \
                            np.abs(strong_mem[:,1] - est_c)
                strengths = food_mem[strong_mem[:,0], strong_mem[:,1]]
                scores    = strengths / (dists + 1)
                best_idx  = np.argmax(scores)
                fr, fc    = strong_mem[best_idx]
                dr        = fr - est_r
                dc        = fc - est_c
                if abs(dr) >= abs(dc):
                    features[4] = 1.0 if dr < 0 else 0.0
                    features[6] = 1.0 if dr > 0 else 0.0
                else:
                    features[5] = 1.0 if dc > 0 else 0.0
                    features[7] = 1.0 if dc < 0 else 0.0

        return features   # 8 values, no corner direction block

    def encode(self):
        visible = self._compute_visible_cells()
        self._update_ego_map(visible)
        patch      = self._build_local_patch(visible)
        food_scalar = np.array(
            [np.clip(self.env.food_count, 0, self.FOOD_MAX) /
             self.FOOD_MAX],
            dtype=np.float32,
        )
        self._localize_counter += 1
        if self._localize_counter % self._localize_every == 0:
            self._try_localize(patch)

        patch_norm    = patch                      / 4.0
        ego_norm      = self.ego_map               / 4.0
        anchored_norm = self.anchored_map.map      / 4.0
        food_mem_norm = self.anchored_map.food_memory
        conf_scalar   = np.array([self.confidence],
                                  dtype=np.float32)
        ur, uc        = self.env.unit_pos
        corners       = [(1,1),(1,28),(28,1),(28,28)]
        corner_dists  = np.array([
            (abs(ur-cr)+abs(uc-cc)) / (2*self.env.size)
            for cr, cc in corners
        ], dtype=np.float32)
        food_dirs     = self._food_direction_features(visible)

        return np.concatenate([
            patch_norm.flatten(),
            food_scalar,
            ego_norm.flatten(),
            anchored_norm.flatten(),
            food_mem_norm.flatten(),
            conf_scalar,
            corner_dists,
            food_dirs,
        ])


# ── Localizer ─────────────────────────────────────────────────
class Localizer:
    def __init__(self, anchored_map, visibility_radius=5):
        self.anchored   = anchored_map
        self.radius     = visibility_radius
        self.patch_size = 2 * visibility_radius + 1

    def _extract_obstacle_pattern(self, patch):
        pattern = np.zeros_like(patch)
        pattern[patch == OBSTACLE] = 1
        pattern[patch == WALL]     = 1
        pattern[patch == UNSEEN]   = -1
        return pattern

    def _extract_anchored_patch(self, center_r, center_c):
        patch = np.full((self.patch_size, self.patch_size),
                         UNSEEN, dtype=np.float32)
        for dr in range(-self.radius, self.radius + 1):
            for dc in range(-self.radius, self.radius + 1):
                pr = dr + self.radius
                pc = dc + self.radius
                gr = center_r + dr
                gc = center_c + dc
                if 0 <= gr < self.anchored.grid_size and \
                   0 <= gc < self.anchored.grid_size:
                    patch[pr, pc] = self.anchored.map[gr, gc]
                else:
                    patch[pr, pc] = WALL
        return patch

    def _match_score(self, obs_pattern, anchored_pattern):
        obs_known      = obs_pattern      != -1
        anchored_known = anchored_pattern != UNSEEN
        both_known     = obs_known & anchored_known
        n_comparable   = both_known.sum()
        if n_comparable < 4:
            return 0.0
        obs_struct      = (obs_pattern == 1)
        anchored_struct = (anchored_pattern == 1) | \
                          (anchored_pattern == OBSTACLE) | \
                          (anchored_pattern == WALL)
        matches = (obs_struct == anchored_struct) & both_known
        return float(matches.sum()) / float(n_comparable)

    def localize(self, current_patch):
        if not self.anchored.is_populated:
            return None, 0.0
        if self.anchored.coverage() < 0.05:
            return None, 0.0
        obs_pattern = self._extract_obstacle_pattern(current_patch)
        best_score  = 0.0
        best_pos    = None
        for r in range(self.radius,
                       self.anchored.grid_size - self.radius):
            for c in range(self.radius,
                           self.anchored.grid_size - self.radius):
                region = self.anchored.map[
                    r-self.radius : r+self.radius+1,
                    c-self.radius : c+self.radius+1
                ]
                if np.sum(region != UNSEEN) < 4:
                    continue
                anc_patch   = self._extract_anchored_patch(r, c)
                anc_pattern = self._extract_obstacle_pattern(
                    anc_patch
                )
                score = self._match_score(obs_pattern, anc_pattern)
                if score > best_score:
                    best_score = score
                    best_pos   = (r, c)
        confidence = best_score if best_score >= 0.6 \
                     else best_score * 0.5
        return best_pos, confidence


# ── Shared render helper ───────────────────────────────────────
def render_state(env, encoder, anchored_map, reward, done, info):
    """Convert env/encoder/anchored_map state to a JSON-serializable dict."""
    # Main grid as color array
    grid_colors = []
    for r in range(env.size):
        row = []
        for c in range(env.size):
            cell = int(env.grid[r, c])
            row.append(CELL_COLORS.get(cell, [0,0,0]))
        grid_colors.append(row)

    # Food values overlay
    food_overlay = {}
    for (r, c), val in env.food_values.items():
        food_overlay[f"{r},{c}"] = val

    # Ego map as color array
    ego_colors = []
    for r in range(EGO_SIZE):
        row = []
        for c in range(EGO_SIZE):
            cell = int(encoder.ego_map[r, c])
            row.append(CELL_COLORS.get(cell, [26,26,46]))
        ego_colors.append(row)

    # Anchored map as color array
    anc_colors = []
    for r in range(GRID_SIZE):
        row = []
        for c in range(GRID_SIZE):
            cell = int(anchored_map.map[r, c])
            # Blend food memory into color
            mem  = float(anchored_map.food_memory[r, c])
            if mem > 0.1 and cell == EMPTY:
                # Tint empty cells with food memory
                intensity = int(mem * 200)
                row.append([intensity, 162, 50])
            else:
                row.append(CELL_COLORS.get(cell, [26,26,46]))
        anc_colors.append(row)

    return {
        "grid"         : grid_colors,
        "food_overlay" : food_overlay,
        "ego"          : ego_colors,
        "anchored"     : anc_colors,
        "unit_pos"     : list(env.unit_pos),
        "food_count"   : env.food_count,
        "generation"   : env.generation,
        "turn"         : env.turn,
        "coverage"     : round(anchored_map.coverage() * 100, 1),
        "confidence"   : round(encoder.confidence, 2),
        "estimated_pos": list(encoder.estimated_pos)
                         if encoder.estimated_pos
                         else None,
        "reward"       : round(reward, 2),
        "done"         : done,
        "info"         : info,
    }


# ── Game State (data for web session) ─────────
class GameState:
    def __init__(self, model_path="v2_multigrid_2.4M.pt",
                 prerun_path="prerun_state.npy",
                 seed=123):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        # Load model
        self.model = ActorCritic().to(self.device)
        ckpt       = torch.load(model_path,
                                map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        # Load prerun anchored map
        prerun            = np.load(prerun_path,
                                    allow_pickle=True).item()
        self.anchored_map = AnchoredMap(grid_size=GRID_SIZE)
        self.anchored_map.map         = prerun["anchored_map"]
        self.anchored_map.food_memory = prerun["food_memory"]
        self.anchored_map.is_populated = True

        # Setup env and encoder
        self.env     = GridEnv(seed=seed)
        self.encoder = ObservationEncoderV2(
            self.env, self.anchored_map
        )
        self._last_pos    = None
        self._stuck_count = 0
        self.env.encoder = self.encoder
        self.obs         = self.encoder.encode()

    def step(self):
        obs_t = torch.tensor(
            self.obs, dtype=torch.float32
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action, _, _ = self.model.act(obs_t)
        action = action.item()

        # If stuck, try to unstuck
        if self.env.unit_pos == self._last_pos:
            self._stuck_count += 1
        else:
            self._stuck_count = 0
        self._last_pos = self.env.unit_pos

        if self._stuck_count >= 2:
            # Force a random action to escape
            action = int(np.random.randint(4))
            self._stuck_count = 0

        _, reward, done, info = self.env.step(action)
        self.obs = self.encoder.encode()

        if done:
            self.env.reset()
            self.encoder.reset(
                carry_ego_map=self.encoder.has_anchored
            )
            self.obs         = self.encoder.encode()
            self._last_pos   = None
            self._stuck_count = 0

        return self._get_render_data(reward, done, info)

    def reset(self):
        self.env.reset()
        self.encoder.reset(carry_ego_map=False)
        self.obs = self.encoder.encode()
        return self._get_render_data(0, False, {})

    def _get_render_data(self, reward, done, info):
        """Convert current state to JSON-serializable dict."""
        return render_state(self.env, self.encoder, self.anchored_map, reward, done, info)


# ── Game State for the recurrent (LSTM) model ──────────────────
class GameStateLSTM:
    """
    Like GameState, but for the recurrent ActorCriticLSTM model.

    No prerun is used: the anchored map starts empty/unpopulated and is
    populated live via corner-localization (the model reliably reaches a
    corner within its lifetime, adding ~50% anchored-map coverage at once).
    LSTM hidden state is persisted across steps and reset on episode end.
    """

    def __init__(self, model_path="lstm_multigrid_full.pt", seed=123):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        # Load model
        self.model = ActorCriticLSTM().to(self.device)
        ckpt       = torch.load(model_path,
                                map_location=self.device,
                                weights_only=False)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        # No prerun — anchored map starts empty
        self.anchored_map = LSTMAnchoredMap(grid_size=GRID_SIZE)

        # Setup env and encoder
        self.env     = LSTMGridEnv(seed=seed)
        self.encoder = LSTMObservationEncoderV2(self.env, self.anchored_map)
        self.env.encoder = self.encoder
        self.env.reset()
        self.encoder.reset()
        self.obs = self.encoder.encode()

        self.lstm_state = init_lstm_state(1, self.device)
        self.done_t     = torch.zeros(1, device=self.device)

    def step(self):
        obs_t = torch.tensor(
            self.obs, dtype=torch.float32
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action, _, _, self.lstm_state = self.model.act(
                obs_t, self.lstm_state, self.done_t
            )
        action = action.item()

        _, reward, done, info = self.env.step(action)
        self.obs    = self.encoder.encode()
        self.done_t = torch.tensor([1.0 if done else 0.0],
                                    dtype=torch.float32, device=self.device)

        if done:
            self.env.reset()
            self.encoder.reset()
            self.obs = self.encoder.encode()

        return self._get_render_data(reward, done, info)

    def reset(self):
        self.env.reset()
        self.encoder.reset()
        self.obs        = self.encoder.encode()
        self.lstm_state = init_lstm_state(1, self.device)
        self.done_t     = torch.zeros(1, device=self.device)
        return self._get_render_data(0, False, {})

    def _get_render_data(self, reward, done, info):
        return render_state(self.env, self.encoder, self.anchored_map, reward, done, info)