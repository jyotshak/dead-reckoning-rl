# agent_lstm.py — Recurrent (LSTM) actor-critic for the OBS_DIM=5535 observation.
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from env_lstm import N_ACTIONS, OBS_DIM


class SpatialEncoder(nn.Module):
    """Small CNN: (batch, 1, H, W) -> (batch, out_dim)."""
    def __init__(self, height, width, out_dim=64):
        super().__init__()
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


class ActorCriticLSTM(nn.Module):
    """
    Observation vector layout (5535 floats):
        [   0 :  121] local patch    11x11
        [ 121 :  122] food scalar     1
        [ 122 : 3722] ego map        60x60
        [3722 : 4622] anchored map   30x30
        [4622 : 5522] food memory    30x30
        [5522 : 5523] confidence      1
        [5523 : 5527] corner dists    4
        [5527 : 5535] food dirs       8

    Per-channel encoders -> concat (304d) -> pre_lstm MLP (128d)
    -> LSTM(128,128) -> actor/critic heads.
    """
    PATCH_DIM      = 121
    PATCH_SIZE     = 11
    PATCH_CENTER   = 5
    NEIGHBOR_OFFSETS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # must match env.MOVES order
    FOOD_IDX       = 121
    EGO_START      = 122
    ANC_START      = 3722
    FOOD_MEM_START = 4622
    CONF_IDX       = 5522
    CORNER_START   = 5523
    FOOD_DIR_START = 5527
    N_ACTIONS      = N_ACTIONS
    HIDDEN_DIM     = 128

    def __init__(self):
        super().__init__()
        self.patch_enc    = SpatialEncoder(11, 11, out_dim=64)
        self.ego_enc      = SpatialEncoder(60, 60, out_dim=64)
        self.anc_enc      = SpatialEncoder(30, 30, out_dim=64)
        self.food_mem_enc = SpatialEncoder(30, 30, out_dim=64)
        self.food_enc     = nn.Sequential(nn.Linear(1,  16), nn.ReLU())
        self.conf_enc     = nn.Sequential(nn.Linear(1,   8), nn.ReLU())
        self.corner_enc   = nn.Sequential(nn.Linear(4,   8), nn.ReLU())
        self.food_dir_enc = nn.Sequential(nn.Linear(8, 16), nn.ReLU())

        # 64+64+64+64+16+8+8+16 = 304 input
        self.pre_lstm = nn.Sequential(
            nn.Linear(304, 256), nn.ReLU(),
            nn.Linear(256, self.HIDDEN_DIM), nn.ReLU(),
        )
        self.lstm   = nn.LSTM(self.HIDDEN_DIM, self.HIDDEN_DIM)
        self.actor  = nn.Linear(self.HIDDEN_DIM, self.N_ACTIONS)
        self.critic = nn.Linear(self.HIDDEN_DIM, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param, gain=1.0)
            elif "bias" in name:
                nn.init.constant_(param, 0.0)
        nn.init.orthogonal_(self.actor.weight,  gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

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

    def action_mask(self, obs):
        """
        obs: (N, OBS_DIM) -> (N, N_ACTIONS) bool, True = move is not a wall/obstacle
        bump. Derived from the local patch, whose 4 immediate-neighbor cells are
        always visible (radius-1 cells can never be ray-blocked). If all 4 are
        blocked (spawned in an enclosed pocket), nothing is masked — env.step
        will end that life regardless of the action chosen.
        """
        patch = obs[:, :self.PATCH_DIM].view(-1, self.PATCH_SIZE, self.PATCH_SIZE)
        c = self.PATCH_CENTER
        mask = torch.empty(obs.shape[0], self.N_ACTIONS, dtype=torch.bool, device=obs.device)
        for a, (dr, dc) in enumerate(self.NEIGHBOR_OFFSETS):
            val = patch[:, c + dr, c + dc]
            mask[:, a] = (val != 0.25) & (val != 1.0)  # not OBSTACLE (1/4), not WALL (4/4)
        all_blocked = ~mask.any(dim=-1, keepdim=True)
        return mask | all_blocked

    def get_features(self, obs):
        """obs: (N, OBS_DIM) -> (N, HIDDEN_DIM), pre-LSTM feature vector."""
        patch, food, ego, anc, food_mem, conf, corner, food_dir = self._parse_obs(obs)
        combined = torch.cat([
            self.patch_enc(patch),
            self.ego_enc(ego),
            self.anc_enc(anc),
            self.food_mem_enc(food_mem),
            self.food_enc(food),
            self.conf_enc(conf),
            self.corner_enc(corner),
            self.food_dir_enc(food_dir),
        ], dim=1)   # 64+64+64+64+16+8+8+16 = 304
        return self.pre_lstm(combined)

    def get_states(self, features, lstm_state, done):
        """
        features: (n_steps * num_envs, HIDDEN_DIM)
        lstm_state: (h, c), each (1, num_envs, HIDDEN_DIM)
        done: (n_steps, num_envs) — 1.0 where the *previous* step ended an episode

        Resets the LSTM hidden state to zero at episode boundaries before
        processing each timestep, then runs the LSTM one timestep at a time.
        """
        batch_size = lstm_state[0].shape[1]
        features = features.reshape((-1, batch_size, self.HIDDEN_DIM))
        done = done.reshape((-1, batch_size))

        new_hidden = []
        for f, d in zip(features, done):
            h, lstm_state = self.lstm(
                f.unsqueeze(0),
                (
                    (1.0 - d).view(1, -1, 1) * lstm_state[0],
                    (1.0 - d).view(1, -1, 1) * lstm_state[1],
                ),
            )
            new_hidden.append(h)
        new_hidden = torch.flatten(torch.cat(new_hidden), 0, 1)
        return new_hidden, lstm_state

    def act(self, obs, lstm_state, done):
        """Single-timestep action sampling for rollout collection."""
        features = self.get_features(obs)
        hidden, lstm_state = self.get_states(features, lstm_state, done)
        logits = self.actor(hidden).masked_fill(~self.action_mask(obs), float("-inf"))
        dist   = Categorical(logits=logits)
        action = dist.sample()
        value  = self.critic(hidden)
        return action, dist.log_prob(action), value, lstm_state

    def evaluate(self, obs, actions, lstm_state, done):
        """Full-sequence replay for the PPO update (BPTT)."""
        features = self.get_features(obs)
        hidden, lstm_state = self.get_states(features, lstm_state, done)
        logits = self.actor(hidden).masked_fill(~self.action_mask(obs), float("-inf"))
        dist      = Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy   = dist.entropy()
        value     = self.critic(hidden)
        return log_probs, value, entropy, lstm_state

    def get_value(self, obs, lstm_state, done):
        features = self.get_features(obs)
        hidden, lstm_state = self.get_states(features, lstm_state, done)
        return self.critic(hidden), lstm_state


def init_lstm_state(num_envs, device):
    return (
        torch.zeros(1, num_envs, ActorCriticLSTM.HIDDEN_DIM, device=device),
        torch.zeros(1, num_envs, ActorCriticLSTM.HIDDEN_DIM, device=device),
    )
