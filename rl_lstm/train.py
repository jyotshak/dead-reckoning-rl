# train.py — Vectorized recurrent PPO over the 4 grid-seed environments.
import csv
import os
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from env import GRID_SEEDS, OBS_DIM, ENT_COEF_DEFAULT, make_env_set, make_single_env
from agent import ActorCriticLSTM, init_lstm_state


@dataclass
class PPOConfig:
    # Rollout
    n_steps       : int   = 128     # steps collected per env, per update
    num_envs      : int   = 4       # one per grid seed
    n_epochs      : int   = 4       # full-sequence replay passes per update

    # PPO
    clip_eps      : float = 0.2
    gamma         : float = 0.99
    gae_lambda    : float = 0.95
    vf_coef       : float = 0.5
    ent_coef      : float = ENT_COEF_DEFAULT
    max_grad_norm : float = 0.5

    # Optimiser
    lr            : float = 3e-4

    # Training
    total_steps   : int   = 2_400_000

    # Grid-rotation curriculum (per env slot, checked at episode boundaries)
    grid_coverage_threshold  : float = 0.90    # anchored-map coverage fraction
    grid_post_coverage_steps : int   = 10_000  # steps to keep training after hitting it
    grid_step_cap            : int   = 30_000  # absolute cap regardless of coverage
    grid_seed_start          : int   = 1000    # rotation pool, above the eval GRID_SEEDS


class RecurrentRolloutBuffer:
    """Stores one rollout of shape (n_steps, num_envs, ...)."""

    def __init__(self, n_steps, num_envs, obs_dim=OBS_DIM):
        self.n_steps  = n_steps
        self.num_envs = num_envs
        self.obs_dim  = obs_dim
        self.reset()

    def reset(self):
        self.obs       = np.zeros((self.n_steps, self.num_envs, self.obs_dim), dtype=np.float32)
        self.actions   = np.zeros((self.n_steps, self.num_envs), dtype=np.int64)
        self.rewards   = np.zeros((self.n_steps, self.num_envs), dtype=np.float32)
        self.log_probs = np.zeros((self.n_steps, self.num_envs), dtype=np.float32)
        self.values    = np.zeros((self.n_steps, self.num_envs), dtype=np.float32)
        self.dones     = np.zeros((self.n_steps, self.num_envs), dtype=np.float32)

    def compute_advantages(self, last_values, last_dones, gamma, gae_lambda):
        advantages = np.zeros((self.n_steps, self.num_envs), dtype=np.float32)
        last_gae   = np.zeros(self.num_envs, dtype=np.float32)

        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                next_nonterminal = 1.0 - last_dones
                next_value       = last_values
            else:
                next_nonterminal = 1.0 - self.dones[t + 1]
                next_value       = self.values[t + 1]

            delta    = (self.rewards[t]
                        + gamma * next_value * next_nonterminal
                        - self.values[t])
            last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
            advantages[t] = last_gae

        returns = advantages + self.values
        return advantages, returns


def ppo_update(model, optimiser, buffer, last_values, last_dones, initial_lstm_state, cfg, device):
    advantages, returns = buffer.compute_advantages(
        last_values, last_dones, cfg.gamma, cfg.gae_lambda
    )
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    obs_t     = torch.tensor(buffer.obs.reshape(-1, buffer.obs_dim), dtype=torch.float32, device=device)
    actions_t = torch.tensor(buffer.actions.reshape(-1), dtype=torch.long, device=device)
    old_lp_t  = torch.tensor(buffer.log_probs.reshape(-1), dtype=torch.float32, device=device)
    dones_t   = torch.tensor(buffer.dones, dtype=torch.float32, device=device)
    adv_t     = torch.tensor(advantages.reshape(-1), dtype=torch.float32, device=device)
    ret_t     = torch.tensor(returns.reshape(-1), dtype=torch.float32, device=device)

    total_policy_loss = 0.0
    total_value_loss  = 0.0
    total_entropy     = 0.0

    for _ in range(cfg.n_epochs):
        lstm_state = (initial_lstm_state[0].clone(), initial_lstm_state[1].clone())
        new_log_probs, values, entropy, _ = model.evaluate(obs_t, actions_t, lstm_state, dones_t)
        values = values.squeeze(-1)

        ratio       = torch.exp(new_log_probs - old_lp_t)
        clipped     = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps)
        policy_loss = -torch.min(ratio * adv_t, clipped * adv_t).mean()

        value_loss   = F.mse_loss(values, ret_t)
        entropy_loss = -entropy.mean()

        loss = (policy_loss
                + cfg.vf_coef  * value_loss
                + cfg.ent_coef * entropy_loss)

        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        optimiser.step()

        total_policy_loss += policy_loss.item()
        total_value_loss  += value_loss.item()
        total_entropy     += entropy.mean().item()

    n = cfg.n_epochs
    return {
        "policy_loss" : total_policy_loss / n,
        "value_loss"  : total_value_loss  / n,
        "entropy"     : total_entropy     / n,
    }


def train(envs, encoders, model, cfg, device, log_csv=None, checkpoint_path=None, checkpoint_every=50):
    optimiser = optim.Adam(model.parameters(), lr=cfg.lr)
    buffer    = RecurrentRolloutBuffer(cfg.n_steps, cfg.num_envs)

    next_obs   = np.stack([enc.encode() for enc in encoders], axis=0)
    next_done  = torch.zeros(cfg.num_envs, device=device)
    lstm_state = init_lstm_state(cfg.num_envs, device)

    ep_reward = np.zeros(cfg.num_envs, dtype=np.float64)
    ep_length = np.zeros(cfg.num_envs, dtype=np.int64)
    ep_food   = np.zeros(cfg.num_envs, dtype=np.float64)

    ep_rewards, ep_lengths, ep_food_eaten, update_logs = [], [], [], []
    recent_rewards = deque(maxlen=20)
    recent_lengths = deque(maxlen=20)
    episode     = 0
    global_step = 0

    # Grid-rotation curriculum state
    grid_steps      = np.zeros(cfg.num_envs, dtype=np.int64)
    coverage_hit_at = [None] * cfg.num_envs
    next_seed       = cfg.grid_seed_start
    total_rotations = 0

    if log_csv is not None and not os.path.exists(log_csv):
        with open(log_csv, "w", newline="") as f:
            csv.writer(f).writerow(
                ["global_step", "episode", "mean_reward_20", "mean_length_20",
                 "policy_loss", "value_loss", "entropy", "rotations"]
            )

    print(f"Training on {device} | {cfg.num_envs} grids (initial seeds {GRID_SEEDS}) | "
          f"total steps: {cfg.total_steps:,}")
    print(f"Grid rotation: coverage>={cfg.grid_coverage_threshold*100:.0f}% "
          f"+ {cfg.grid_post_coverage_steps:,} steps, or {cfg.grid_step_cap:,}-step cap "
          f"(new seeds from {cfg.grid_seed_start})")
    print(f"{'Episode':>8} {'Steps':>10} {'MeanR(20)':>10} {'MeanLen(20)':>11} "
          f"{'PLoss':>8} {'VLoss':>8} {'Entropy':>8}")
    print("-" * 70)

    while global_step < cfg.total_steps:
        initial_lstm_state = (lstm_state[0].clone(), lstm_state[1].clone())

        for step in range(cfg.n_steps):
            buffer.obs[step]   = next_obs
            buffer.dones[step] = next_done.cpu().numpy()

            obs_t = torch.tensor(next_obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                action, log_prob, value, lstm_state = model.act(obs_t, lstm_state, next_done)

            buffer.actions[step]   = action.cpu().numpy()
            buffer.log_probs[step] = log_prob.cpu().numpy()
            buffer.values[step]    = value.squeeze(-1).cpu().numpy()

            rewards  = np.zeros(cfg.num_envs, dtype=np.float32)
            dones    = np.zeros(cfg.num_envs, dtype=np.float32)
            obs_next = np.zeros_like(next_obs)

            for i in range(cfg.num_envs):
                _, reward, done, info = envs[i].step(int(action[i].item()))
                rewards[i]   = reward
                ep_reward[i] += reward
                ep_length[i] += 1
                ep_food[i]   += info.get("ate_food", 0)
                grid_steps[i] += 1

                if done:
                    dones[i] = 1.0
                    ep_rewards.append(ep_reward[i])
                    ep_lengths.append(ep_length[i])
                    ep_food_eaten.append(ep_food[i])
                    recent_rewards.append(ep_reward[i])
                    recent_lengths.append(ep_length[i])
                    episode += 1
                    ep_reward[i] = 0.0
                    ep_length[i] = 0
                    ep_food[i]   = 0.0

                    coverage = encoders[i].anchored_map.coverage()
                    if coverage_hit_at[i] is None and coverage >= cfg.grid_coverage_threshold:
                        coverage_hit_at[i] = grid_steps[i]

                    rotate = (grid_steps[i] >= cfg.grid_step_cap) or (
                        coverage_hit_at[i] is not None
                        and grid_steps[i] - coverage_hit_at[i] >= cfg.grid_post_coverage_steps
                    )

                    if rotate:
                        old_seed = envs[i].seed
                        print(f"  [rotate env {i}] seed {old_seed} -> {next_seed} | "
                              f"steps_on_grid={grid_steps[i]} | coverage={coverage*100:.1f}%")
                        envs[i], encoders[i], _ = make_single_env(next_seed)
                        next_seed       += 1
                        total_rotations += 1
                        grid_steps[i]      = 0
                        coverage_hit_at[i] = None
                    else:
                        envs[i].reset()
                        encoders[i].reset()

                obs_next[i] = encoders[i].encode()

            buffer.rewards[step] = rewards
            next_obs  = obs_next
            next_done = torch.tensor(dones, dtype=torch.float32, device=device)
            global_step += cfg.num_envs

        with torch.no_grad():
            obs_t = torch.tensor(next_obs, dtype=torch.float32, device=device)
            next_value, _ = model.get_value(obs_t, lstm_state, next_done)
            next_value = next_value.squeeze(-1).cpu().numpy()

        logs = ppo_update(
            model, optimiser, buffer, next_value, next_done.cpu().numpy(),
            initial_lstm_state, cfg, device,
        )
        update_logs.append(logs)

        mean_r   = np.mean(recent_rewards) if recent_rewards else 0.0
        mean_len = np.mean(recent_lengths) if recent_lengths else 0.0
        print(
            f"{episode:>8} {global_step:>10,} {mean_r:>10.2f} {mean_len:>11.1f} "
            f"{logs['policy_loss']:>8.4f} {logs['value_loss']:>8.4f} {logs['entropy']:>8.4f}"
        )

        if log_csv is not None:
            with open(log_csv, "a", newline="") as f:
                csv.writer(f).writerow([
                    global_step, episode, mean_r, mean_len,
                    logs["policy_loss"], logs["value_loss"], logs["entropy"],
                    total_rotations,
                ])

        if checkpoint_path is not None and len(update_logs) % checkpoint_every == 0:
            save_checkpoint(checkpoint_path, model, optimiser, global_step, episode, ep_rewards, ep_lengths, cfg)

    print("\nTraining complete.")
    return {
        "ep_rewards"    : ep_rewards,
        "ep_lengths"    : ep_lengths,
        "ep_food_eaten" : ep_food_eaten,
        "update_logs"   : update_logs,
        "optimiser"     : optimiser,
    }


def save_checkpoint(path, model, optimiser, global_step, episode, ep_rewards, ep_lengths, cfg):
    torch.save({
        "model_state"     : model.state_dict(),
        "optimizer_state" : optimiser.state_dict(),
        "global_step"     : global_step,
        "episode"         : episode,
        "ep_rewards"      : ep_rewards,
        "ep_lengths"      : ep_lengths,
        "grid_seeds"      : GRID_SEEDS,
        "cfg"             : vars(cfg),
    }, path)
    print(f"Saved checkpoint to {path} (step {global_step:,})")


def load_checkpoint(path, model, optimiser=None, device=None):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    if optimiser is not None and "optimizer_state" in checkpoint:
        optimiser.load_state_dict(checkpoint["optimizer_state"])
    print(f"Loaded {path} — step {checkpoint['global_step']:,}")
    return checkpoint


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=2_400_000)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--ent-coef", type=float, default=ENT_COEF_DEFAULT)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--resume", type=str, default=None, help="checkpoint to resume from")
    parser.add_argument("--save-path", type=str, default="lstm_multigrid.pt")
    parser.add_argument("--log-csv", type=str, default="train_log.csv")
    parser.add_argument("--checkpoint-every", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = PPOConfig()
    cfg.total_steps = args.total_steps
    cfg.n_steps     = args.n_steps
    cfg.ent_coef    = args.ent_coef
    cfg.lr          = args.lr

    envs, encoders, anchored_maps = make_env_set(GRID_SEEDS)
    model = ActorCriticLSTM().to(device)
    optimiser = optim.Adam(model.parameters(), lr=cfg.lr)

    if args.resume is not None:
        load_checkpoint(args.resume, model, optimiser, device=device)

    start = time.time()
    logs = train(
        envs, encoders, model, cfg, device,
        log_csv=args.log_csv,
        checkpoint_path=args.save_path,
        checkpoint_every=args.checkpoint_every,
    )
    elapsed = time.time() - start
    print(f"Elapsed: {elapsed/60:.1f} min")

    save_checkpoint(args.save_path, model, logs["optimiser"], cfg.total_steps,
                     len(logs["ep_rewards"]), logs["ep_rewards"], logs["ep_lengths"], cfg)
