"""
Curiosity-driven Exploration by Self-supervised Prediction (ICM)
Pathak et al., ICML 2017 — Minimal, readable PyTorch implementation with PPO.

This script supports both pixel (Atari-like) and low-dimensional (e.g., CartPole) observations.
It implements:
  • Feature encoder φ(s)
  • Inverse dynamics model g(φ(s_t), φ(s_{t+1})) → â_t
  • Forward dynamics model f(φ(s_t), a_t) → φ̂(s_{t+1})
  • Intrinsic reward r_i,t = η * 0.5 * || φ̂(s_{t+1}) − φ(s_{t+1}) ||_2^2
  • PPO actor-critic that optimizes r_t = r_e,t * ext_coef + r_i,t * int_coef

Usage examples (install deps first):
  pip install torch gymnasium[atari] autorom opencv-python numpy
  AutoROM --accept-license  # downloads Atari ROMs into ale-py

CartPole (demonstration of API; intrinsic reward only):
  python icm_ppo.py --env CartPole-v1 --total-steps 200000 --int-coef 1.0 --ext-coef 0.0 --mlp

Atari (e.g., MontezumaRevenge; requires ROMs):
  python icm_ppo.py --env ALE/MontezumaRevenge-v5 --total-steps 5000000 --frame-stack 4 --cnn

Note: For Atari, set --cnn and ensure the atari extras are installed.
"""
from __future__ import annotations
import argparse
import math
import os
from dataclasses import dataclass
from typing import Tuple, Optional
from datetime import datetime
import numpy as np

import gymnasium as gym
from gymnasium.wrappers import TimeLimit
# RecordVideo import that works across Gymnasium versions
try:
    from gymnasium.wrappers.record_video import RecordVideo
except Exception:
    try:
        from gymnasium.wrappers import RecordVideo  # older re-export
    except Exception:
        RecordVideo = None  # will guard at runtime
# --- Ensure ALE Atari namespace is registered (fix for some env setups) ---
try:
    import ale_py  # type: ignore
    if hasattr(gym, "register_envs"):
        gym.register_envs(ale_py)  # explicitly register ALE/* envs if not auto-registered
except Exception:
    pass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical

# ---------------------------- Checkpoint utils ---------------------------- #

def save_checkpoint(path: str, ac: nn.Module, icm: nn.Module,
                    ppo_opt: torch.optim.Optimizer, icm_opt: torch.optim.Optimizer,
                    step: int, args):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "step": step,
        "ac_state": ac.state_dict(),
        "icm_state": icm.state_dict(),
        "ppo_opt_state": ppo_opt.state_dict(),
        "icm_opt_state": icm_opt.state_dict(),
        "args": vars(args),
    }
    torch.save(payload, path)
    # maintain a moving pointer
    latest = os.path.join(os.path.dirname(path), "latest.pt")
    torch.save(payload, latest)


def load_checkpoint(path: str, ac: nn.Module, icm: nn.Module,
                    ppo_opt: torch.optim.Optimizer, icm_opt: torch.optim.Optimizer,
                    map_location: str = "cpu") -> int:
    ckpt = torch.load(path, map_location=map_location)
    ac.load_state_dict(ckpt["ac_state"])
    icm.load_state_dict(ckpt["icm_state"])
    try:
        ppo_opt.load_state_dict(ckpt["ppo_opt_state"]) 
        icm_opt.load_state_dict(ckpt["icm_opt_state"]) 
    except Exception:
        pass
    return int(ckpt.get("step", 0))

# Nudge exploration briefly (entropy + η schedules)
def linear_schedule(start, end, t, T):
    # t in [0, T]
    alpha = max(0.0, min(1.0, 1 - t / float(T)))
    return end + (start - end) * alpha


class RunningStd:
    def __init__(self, eps=1e-4):
        import numpy as np
        self.var = np.array(1.0, dtype=np.float64)
        self.count = eps

    def update(self, x):
        
        x = np.asarray(x, dtype=np.float64)
        batch_var = x.var()
        batch_count = x.size
        # merge variances
        tot_count = self.count + batch_count
        self.var = (self.var * self.count + batch_var * batch_count) / tot_count
        self.count = tot_count

    @property
    def std(self):
        import numpy as np
        return float(np.sqrt(self.var + 1e-8))


# ---- Minimal, version-proof frame stack wrapper ----
from collections import deque
class SimpleFrameStack(gym.ObservationWrapper):
    """Stacks the last `num_stack` frames.
    Handles 2D grayscale by adding a channel dim, so images are (H,W,C).
    """
    def __init__(self, env, num_stack: int):
        super().__init__(env)
        self.num_stack = num_stack
        self.frames = deque(maxlen=num_stack)
        old = self.observation_space
        shape = old.shape
        from gymnasium.spaces import Box
        if len(shape) == 3:           # (H, W, C)
            H, W, C = shape
            new_shape = (H, W, C * num_stack)
            low = np.repeat(old.low, num_stack, axis=-1) if isinstance(old, Box) else 0
            high = np.repeat(old.high, num_stack, axis=-1) if isinstance(old, Box) else 255
            dtype = old.dtype if isinstance(old, Box) else np.uint8
            self.observation_space = Box(low=0, high=255, shape=new_shape, dtype=dtype)
        elif len(shape) == 2:         # (H, W) → add channel dim 1
            H, W = shape
            new_shape = (H, W, 1 * num_stack)
            self.observation_space = Box(low=0, high=255, shape=new_shape, dtype=np.uint8)
        elif len(shape) == 1:         # vector features
            new_shape = (shape[0] * num_stack,)
            self.observation_space = Box(low=-np.inf, high=np.inf, shape=new_shape, dtype=old.dtype)
        else:
            self.observation_space = old

    def _ensure_3d(self, obs):
        if obs.ndim == 2:
            return obs[..., None]  # (H,W,1)
        return obs

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        obs = self._ensure_3d(obs)
        for _ in range(self.num_stack):
            self.frames.append(obs)
        return self._get_obs(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs = self._ensure_3d(obs)
        self.frames.append(obs)
        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self):
        import numpy as np
        return np.concatenate(list(self.frames), axis=-1)

# ---------------------------- Utilities ---------------------------- #

def ortho_init(layer: nn.Module, gain: float = 1.0):
    if isinstance(layer, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(layer.weight, gain)
        if layer.bias is not None:
            nn.init.constant_(layer.bias, 0)


def layer_init(m: nn.Module, std: float = math.sqrt(2), bias_const: float = 0.0):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, std)
        nn.init.constant_(m.bias, bias_const)
    return m


# ---------------------------- Networks ---------------------------- #

class CNNEncoder(nn.Module):
    """Simple Nature-DQN style encoder producing φ(s).
    Input obs expected in [0,1] float with shape (C,H,W) where C=frame_stack.
    """
    def __init__(self, in_channels: int, feat_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
            nn.Flatten(),
        )
        # compute conv output size lazily
        self._feat_dim = feat_dim
        self.fc = nn.Linear(3136, feat_dim)  # 64*7*7 for 84x84 input
        ortho_init(self.fc, gain=math.sqrt(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        x = F.relu(self.fc(x))
        return x


class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, feat_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(in_dim, 256)), nn.ReLU(),
            layer_init(nn.Linear(256, 256)), nn.ReLU(),
            layer_init(nn.Linear(256, feat_dim)), nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class InverseModel(nn.Module):
    def __init__(self, feat_dim: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(2 * feat_dim, 256)), nn.ReLU(),
            layer_init(nn.Linear(256, n_actions), std=0.01),
        )

    def forward(self, phi_s: torch.Tensor, phi_ns: torch.Tensor) -> torch.Tensor:
        x = torch.cat([phi_s, phi_ns], dim=1)
        logits = self.net(x)
        return logits


class ForwardModel(nn.Module):
    def __init__(self, feat_dim: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(feat_dim + n_actions, 256)), nn.ReLU(),
            layer_init(nn.Linear(256, feat_dim), std=0.01),
        )

    def forward(self, phi_s: torch.Tensor, a_onehot: torch.Tensor) -> torch.Tensor:
        x = torch.cat([phi_s, a_onehot], dim=1)
        return self.net(x)


class ICM(nn.Module):
    def __init__(self, encoder: nn.Module, feat_dim: int, n_actions: int, beta: float = 0.2):
        """
        beta ∈ [0,1]: trade-off weight between inverse and forward loss.
        As in the paper, curiosity reward uses forward loss only.
        """
        super().__init__()
        self.encoder = encoder
        self.inv = InverseModel(feat_dim, n_actions)
        self.fwd = ForwardModel(feat_dim, n_actions)
        self.n_actions = n_actions
        self.beta = beta
        self.feat_dim = feat_dim

    def forward(self, s: torch.Tensor, ns: torch.Tensor, a: torch.Tensor):
        with torch.no_grad():
            pass

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def losses_and_intrinsic(self, s: torch.Tensor, ns: torch.Tensor, a: torch.Tensor, eta: float = 1.0):
        # φ(s), φ(s')
        phi_s = self.encoder(s)
        phi_ns = self.encoder(ns)
        # Inverse loss
        inv_logits = self.inv(phi_s, phi_ns)
        inv_loss = F.cross_entropy(inv_logits, a)
        # Forward loss
        a_onehot = F.one_hot(a, num_classes=self.n_actions).float()
        phi_ns_pred = self.fwd(phi_s.detach(), a_onehot)
        fwd_loss = 0.5 * F.mse_loss(phi_ns_pred, phi_ns.detach())
        # Intrinsic reward: per-sample forward error (no reduction)
        with torch.no_grad():
            int_rew = eta * 0.5 * ((phi_ns_pred - phi_ns) ** 2).sum(dim=1)
        # Combined ICM loss
        loss = (1 - self.beta) * inv_loss + self.beta * fwd_loss
        return loss, inv_loss.detach(), fwd_loss.detach(), int_rew


class ActorCritic(nn.Module):
    def __init__(self, encoder: nn.Module, feat_dim: int, n_actions: int, mlp_policy: bool, obs_dim: Optional[int] = None):
        super().__init__()
        self.encoder = encoder
        if mlp_policy:
            in_dim = feat_dim
            self.policy = nn.Sequential(
                layer_init(nn.Linear(in_dim, 256)), nn.ReLU(),
                layer_init(nn.Linear(256, n_actions), std=0.01),
            )
            self.value = nn.Sequential(
                layer_init(nn.Linear(in_dim, 256)), nn.ReLU(),
                layer_init(nn.Linear(256, 1), std=1.0),
            )
        else:
            # For CNN features
            in_dim = feat_dim
            self.policy = nn.Sequential(
                layer_init(nn.Linear(in_dim, 512)), nn.ReLU(),
                layer_init(nn.Linear(512, n_actions), std=0.01),
            )
            self.value = nn.Sequential(
                layer_init(nn.Linear(in_dim, 512)), nn.ReLU(),
                layer_init(nn.Linear(512, 1), std=1.0),
            )

    def get_phi(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def get_action_and_value(self, obs: torch.Tensor, action: Optional[torch.Tensor] = None):
        phi = self.get_phi(obs)
        logits = self.policy(phi)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        logprob = probs.log_prob(action)
        entropy = probs.entropy()
        value = self.value(phi).squeeze(-1)
        return action, logprob, entropy, value


# ---------------------------- Rollout Storage ---------------------------- #

@dataclass
class RolloutConfig:
    num_steps: int
    num_envs: int
    gamma: float
    gae_lambda: float


class RolloutBuffer:
    def __init__(self, cfg: RolloutConfig, obs_shape, device):
        self.cfg = cfg
        self.device = device
        self.obs = torch.zeros((cfg.num_steps, cfg.num_envs) + obs_shape, dtype=torch.float32, device=device)
        self.actions = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.long, device=device)
        self.logprobs = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
        self.dones = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
        self.values = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
        self.int_rewards = torch.zeros((cfg.num_steps, cfg.num_envs), dtype=torch.float32, device=device)
        self.next_idx = 0

    def add(self, obs, action, logprob, reward, done, value, int_reward):
        i = self.next_idx
        self.obs[i].copy_(obs)
        self.actions[i].copy_(action)
        self.logprobs[i].copy_(logprob)
        self.rewards[i].copy_(reward)
        self.dones[i].copy_(done)
        self.values[i].copy_(value)
        self.int_rewards[i].copy_(int_reward)
        self.next_idx += 1

    def compute_advantages(self, last_value: torch.Tensor, gamma: float, lam: float, use_int: bool, int_coef: float, ext_coef: float):
        T, N = self.cfg.num_steps, self.cfg.num_envs
        adv = torch.zeros((T, N), device=self.device)
        lastgaelam = torch.zeros(N, device=self.device)
        # Combine rewards
        R = ext_coef * self.rewards + (int_coef if use_int else 0.0) * self.int_rewards
        for t in reversed(range(T)):
            nextnonterminal = 1.0 - self.dones[t]
            nextvalues = last_value if t == T - 1 else self.values[t + 1]
            delta = R[t] + gamma * nextvalues * nextnonterminal - self.values[t]
            lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
            adv[t] = lastgaelam
        returns = adv + self.values
        # Normalize advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return adv, returns


# ---------------------------- Env helpers ---------------------------- #

def make_env(env_id: str, seed: int, idx: int, frame_stack: int, cnn: bool):
    def thunk():
        # Ensure ALE namespace in subprocess
        try:
            import ale_py  # type: ignore
            if hasattr(gym, "register_envs"):
                gym.register_envs(ale_py)
        except Exception:
            pass

        # Use minimal action set, disable sticky actions, and disable base frameskip
        env = gym.make(
            env_id,
            frameskip=1,
            full_action_space=False,
            repeat_action_probability=0.0,
        )
        env.reset(seed=seed + idx)

        if cnn:
            # Canonical Atari preproc (handles grayscale + downsample + frame-skip=4)
            from gymnasium.wrappers import AtariPreprocessing
            env = AtariPreprocessing(
                env,
                grayscale_obs=True,
                scale_obs=False,
                frame_skip=4,               # skip handled here
                terminal_on_life_loss=True,
            )
            env = SimpleFrameStack(env, frame_stack)
            env = TimeLimit(env, max_episode_steps=4500)  # ~5 mins at 60Hz with skip=4
        return env
    return thunk


def make_eval_env(env_id: str, seed: int, frame_stack: int, video_dir: str, name_prefix: str = "eval"):
    # Ensure ALE namespace
    try:
        import ale_py  # type: ignore
        if hasattr(gym, "register_envs"):
            gym.register_envs(ale_py)
    except Exception:
        pass

    # Disable base frameskip; use minimal action set; disable sticky actions
    env = gym.make(
        env_id,
        render_mode="rgb_array",
        frameskip=1,
        full_action_space=False,
        repeat_action_probability=0.0,
    )

    # RecordVideo first (captures RGB frames)
    if RecordVideo is None:
        raise RuntimeError("RecordVideo wrapper not found. Install gymnasium[other] or `pip install moviepy imageio imageio-ffmpeg`.")
    os.makedirs(video_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    env = RecordVideo(env, video_folder=video_dir, name_prefix=f"{name_prefix}-{stamp}", episode_trigger=lambda e: True)

    # Same preprocessing as training
    from gymnasium.wrappers import AtariPreprocessing
    env = AtariPreprocessing(
        env,
        grayscale_obs=True,
        scale_obs=False,
        frame_skip=4,
        terminal_on_life_loss=False,
    )
    env = SimpleFrameStack(env, frame_stack)
    env.reset(seed=seed)
    env = TimeLimit(env, max_episode_steps=4500)  # ~5 mins at 60Hz with skip=4
    return env


# ---------------------------- Training Loop ---------------------------- #

def train(args):
    print(f'args.save_interval: {args.save_interval}')
    print(f'args.num_envs: {args.num_envs}')

    # Prefer Apple Silicon GPU (MPS) if available, then CUDA, else CPU
    if not args.cpu and torch.backends.mps.is_available():
        device = torch.device("mps")
    elif not args.cpu and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Vectorized envs
    venv = gym.vector.AsyncVectorEnv([
        make_env(args.env, args.seed, i, args.frame_stack, args.cnn) for i in range(args.num_envs)
    ])
    obs, _ = venv.reset(seed=args.seed)

    # Observation shaping
    if args.cnn:
        # Vector Atari obs typically (N, H, W) after grayscale or (N, H, W, C) after stacking
        if obs.ndim == 3:
            # (N, H, W) → treat as single-channel
            obs_shape = (1, obs.shape[1], obs.shape[2])
        elif obs.ndim == 4:
            # If last axis looks like channels, map to (C,H,W); else assume already (N,C,H,W)
            if obs.shape[-1] in (1, 3, args.frame_stack):
                obs_shape = (obs.shape[-1], obs.shape[1], obs.shape[2])
            else:
                obs_shape = (obs.shape[1], obs.shape[2], obs.shape[3])
        else:
            raise ValueError(f"Unexpected obs shape: {obs.shape}")
    else:
        obs_shape = (obs.shape[1],)

    n_actions = venv.single_action_space.n

    # Build encoders (share encoder between ICM and policy as in paper)
    if args.cnn:
        encoder = CNNEncoder(in_channels=obs_shape[0], feat_dim=args.feat_dim)
        policy_encoder = encoder  # shared
    else:
        encoder = MLPEncoder(in_dim=obs_shape[0], feat_dim=args.feat_dim)
        policy_encoder = encoder  # shared

    icm = ICM(encoder, feat_dim=args.feat_dim, n_actions=n_actions, beta=args.beta).to(device)
    ac = ActorCritic(policy_encoder, feat_dim=args.feat_dim, n_actions=n_actions, mlp_policy=not args.cnn, obs_dim=None).to(device)

    # Optimizers
    icm_opt = torch.optim.Adam(list(icm.parameters()), lr=args.icm_lr)
    ppo_opt = torch.optim.Adam([p for n, p in ac.named_parameters() if 'encoder' not in n], lr=args.ppo_lr)

    # ---- Auto-resume from latest checkpoint if present ----
    start_step = 0
    latest_path = os.path.join(args.save_dir, "latest.pt")
    if os.path.exists(latest_path):
        try:
            start_step = load_checkpoint(latest_path, ac, icm, ppo_opt, icm_opt, map_location=str(device))
            print(f"Resumed from {latest_path} @ step={start_step}")
        except Exception as e:
            print(f"[warn] Failed to resume from {latest_path}: {e}")

    # Rollout buffer
    rb = RolloutBuffer(RolloutConfig(args.n_steps, args.num_envs, args.gamma, args.gae_lambda), obs_shape, device)
    int_rstd = RunningStd()
    # Main loop
    global_step = 0
    if 'start_step' in locals() and start_step > 0:
        global_step = start_step
    obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
    if args.cnn:
        if obs_t.ndim == 3:
            obs_t = obs_t.unsqueeze(1)  # (N,1,H,W)
        obs_t = obs_t / 255.0 if obs_t.max() > 1.0 else obs_t
        # Vector Atari obs typically come as (N, H, W, C=frame_stack)
        if obs_t.ndim == 4 and obs_t.shape[-1] in (1, 3, args.frame_stack):
            obs_t = obs_t.permute(0, 3, 1, 2)

    while global_step < args.total_steps:
        # Collect rollout
        for step in range(args.n_steps):
            with torch.no_grad():
                action, logprob, entropy, value = ac.get_action_and_value(obs_t)
            next_obs, ext_reward, terminated, truncated, infos = venv.step(action.cpu().numpy())
            done = np.logical_or(terminated, truncated)
            done_t = torch.tensor(done, dtype=torch.float32, device=device)

            # intrinsic reward via ICM
            with torch.no_grad():
                # prepare next obs tensor
                next_obs_t = torch.tensor(next_obs, dtype=torch.float32, device=device)
                if args.cnn:
                    if next_obs_t.ndim == 3:
                        next_obs_t = next_obs_t.unsqueeze(1)
                    next_obs_t = next_obs_t / 255.0 if next_obs_t.max() > 1.0 else next_obs_t
                    if next_obs_t.ndim == 4 and next_obs_t.shape[-1] in (1, 3, args.frame_stack):
                        next_obs_t = next_obs_t.permute(0, 3, 1, 2)

            # ICM forward pass (no grad for rollout storage)
            with torch.no_grad():
                a_t = action
                _, _, _, int_rew = icm.losses_and_intrinsic(obs_t, next_obs_t, a_t, eta=args.eta)
                # Update the internal reward with std
                int_rew_np = int_rew.detach().cpu().numpy()
                int_rstd.update(int_rew_np)
                norm_int = int_rew_np / max(int_rstd.std, 1e-8)   # std-only, no mean-centering
                norm_int = np.clip(norm_int, 0.0, 10.0)        # Make curiosity signal steady (clip after std-only norm)
                norm_int_t = torch.tensor(norm_int, device=device, dtype=torch.float32)
            # store
            rb.add(
                obs=obs_t,
                action=action,
                logprob=logprob,
                reward=torch.tensor(ext_reward, dtype=torch.float32, device=device),
                done=done_t,
                value=value,
                int_reward=norm_int_t,
            )

            obs_t = next_obs_t
            global_step += args.num_envs

        # Compute advantages
        with torch.no_grad():
            _, _, _, next_value = ac.get_action_and_value(obs_t)
        adv, returns = rb.compute_advantages(next_value, args.gamma, args.gae_lambda, use_int=True, int_coef=args.int_coef, ext_coef=args.ext_coef)

        # Flatten rollout
        T, N = args.n_steps, args.num_envs
        b_obs = rb.obs.view(T * N, *obs_shape)
        b_actions = rb.actions.view(T * N)
        b_logprobs = rb.logprobs.view(T * N)
        b_adv = adv.view(T * N)
        b_returns = returns.view(T * N)
        b_values = rb.values.view(T * N)
        b_next_obs = torch.roll(rb.obs, shifts=-1, dims=0).view(T * N, *obs_shape)

        T = args.total_steps
        cur_entropy = linear_schedule(0.02, 0.005, global_step, T)   # start high, end lower
        cur_eta     = linear_schedule(0.10, 0.05,  global_step, T)   # keep curiosity visible

        # Train ICM
        icm_opt.zero_grad()
        icm_loss, inv_loss, fwd_loss, _ = icm.losses_and_intrinsic(b_obs, b_next_obs, b_actions, eta=args.eta)
        icm_loss.backward()
        nn.utils.clip_grad_norm_(icm.parameters(), args.max_grad_norm)
        icm_opt.step()

        # Train PPO (multiple epochs)
        for _ in range(args.update_epochs):
            # Recompute logprobs and values
            _, new_logprob, entropy, new_value = ac.get_action_and_value(b_obs, b_actions)
            ratio = (new_logprob - b_logprobs).exp()
            surr1 = ratio * b_adv
            surr2 = torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef) * b_adv
            # policy_loss = -torch.min(surr1, surr2).mean() - args.entropy_coef * entropy.mean()
            policy_loss = -torch.min(surr1, surr2).mean() - cur_entropy * entropy.mean()
            value_loss = 0.5 * F.mse_loss(new_value, b_returns)

            ppo_opt.zero_grad()
            (policy_loss + args.vf_coef * value_loss).backward()
            nn.utils.clip_grad_norm_(ac.parameters(), args.max_grad_norm)
            ppo_opt.step()

        # Logging (minimal)
        if (global_step // args.num_envs) % (args.log_interval) == 0:
            with torch.no_grad():
                avg_ext = rb.rewards.mean().item()
                avg_int = rb.int_rewards.mean().item()
                sample = rb.obs[:8, :8].reshape(-1, *rb.obs.shape[2:]).to(device)
                sample_next = torch.roll(rb.obs, shifts=-1, dims=0)[:8, :8].reshape(-1, *rb.obs.shape[2:]).to(device)
                sample_act = rb.actions[:8, :8].reshape(-1).to(device)
                _, _, fwd_loss_dbg, _ = icm.losses_and_intrinsic(sample, sample_next, sample_act, eta=1.0)
            # print(f"steps={global_step} icm_loss={icm_loss.item():.4f} inv={inv_loss.item():.4f} fwd={fwd_loss.item():.4f} avg_ext={avg_ext:.3f} avg_int={avg_int:.3f}")
            print(f"steps={global_step} icm_loss={icm_loss.item():.4f} inv={inv_loss.item():.4f} fwd={fwd_loss.item():.4f} avg_ext={avg_ext:.3f} avg_int={avg_int:.3f} raw_fwd_dbg={float(fwd_loss_dbg):.4f}")

        # periodic checkpoint
        if args.save_interval and (global_step // args.num_envs) and (global_step % args.save_interval == 0):
            ckpt_path = os.path.join(args.save_dir, f"step_{global_step}.pt")
            print(f"Saving to {ckpt_path}")
            save_checkpoint(ckpt_path, ac, icm, ppo_opt, icm_opt, global_step, args)
            print(f"[ckpt] saved {ckpt_path}")
        rb.next_idx = 0  # reset buffer pointer

    # Final checkpoint
    final_path = os.path.join(args.save_dir, f"final_step_{global_step}.pt")
    save_checkpoint(final_path, ac, icm, ppo_opt, icm_opt, global_step, args)
    print(f"Saved final checkpoint to {final_path}")

    venv.close()


def evaluate(args):
    """Load latest checkpoint and record eval episodes to mp4 in --video-dir."""
    if not args.cpu and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    elif not args.cpu and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    latest_path = os.path.join(args.save_dir, "latest.pt")
    if not os.path.exists(latest_path):
        raise FileNotFoundError(f"No checkpoint found at {latest_path}. Train first to create it.")
    ckpt = torch.load(latest_path, map_location=str(device))

    saved = ckpt.get("args", {}) or {}
    feat_dim = int(saved.get("feat_dim", args.feat_dim))
    use_cnn = bool(saved.get("cnn", args.cnn))
    frame_stack = int(saved.get("frame_stack", args.frame_stack))
    beta = float(saved.get("beta", args.beta))

    # Build eval env with video
    # env = make_eval_env(args.env, args.seed, args.frame_stack, args.video_dir, name_prefix="eval")
    env = make_eval_env(args.env, args.seed, frame_stack, args.video_dir, name_prefix="eval")
    

    obs, info = env.reset()

    # Build models matching training shapes
    if use_cnn:
        if obs.ndim == 2:
            obs_shape = (1, obs.shape[0], obs.shape[1])
        elif obs.ndim == 3:
            obs_shape = (obs.shape[2], obs.shape[0], obs.shape[1])
        else:
            raise ValueError(f"Unexpected obs shape at eval: {obs.shape}")
    else:
        obs_shape = (obs.shape[-1],)

    # n_actions = gym.make(args.env).single_action_space.n
    n_actions = env.action_space.n

    # Build encoders and models
    if use_cnn:
        encoder = CNNEncoder(in_channels=obs_shape[0], feat_dim=feat_dim)
        policy_encoder = encoder
    else:
        encoder = MLPEncoder(in_dim=obs_shape[0], feat_dim=feat_dim)
        policy_encoder = encoder
    icm = ICM(encoder, feat_dim=feat_dim, n_actions=n_actions, beta=beta).to(device)
    ac = ActorCritic(policy_encoder, feat_dim=feat_dim, n_actions=n_actions, mlp_policy=(not use_cnn), obs_dim=None).to(device)


    icm_opt = torch.optim.Adam(list(icm.parameters()), lr=args.icm_lr)
    ppo_opt = torch.optim.Adam([p for n, p in ac.named_parameters() if 'encoder' not in n], lr=args.ppo_lr)
    try:
        ac.load_state_dict(ckpt["ac_state"])
        icm.load_state_dict(ckpt["icm_state"])
    except RuntimeError as e:
        print(f"[warn] strict load failed: {e}\nTrying partial (strict=False)")
        ac.load_state_dict(ckpt["ac_state"], strict=False)
        icm.load_state_dict(ckpt["icm_state"], strict=False)
    print(f"Loaded checkpoint {latest_path} @ step={int(ckpt.get('step',0))} (feat_dim={feat_dim}, cnn={use_cnn}, frame_stack={frame_stack})")

    # Greedy rollout(s)
    episodes = args.eval_episodes
    try:
        for ep in range(episodes):
            obs, info = env.reset()
            done = False
            ep_reward = 0.0
            steps = 0
            while not done and steps < args.eval_max_steps:
                obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
                if args.cnn:
                    if obs_t.ndim == 3:
                        obs_t = obs_t.permute(2, 0, 1)
                    obs_t = obs_t.unsqueeze(0) / 255.0
                else:
                    obs_t = obs_t.unsqueeze(0)
                with torch.no_grad():
                    phi = ac.get_phi(obs_t)
                    logits = ac.policy(phi)
                    if args.eval_stochastic or True:  # default to stochastic for now
                        action = torch.distributions.Categorical(logits=logits).sample().item()
                    else:
                        action = torch.argmax(logits, dim=-1).item()
                    # action = torch.argmax(logits, dim=-1)
                obs, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                ep_reward += float(reward)
                steps += 1
                # (Optional) peek at action distribution every ~100 steps
                if steps % 100 == 0:
                    ps = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                    topk = ps.argsort()[-3:][::-1]
                    print(f"[eval] step {steps} top-3 actions: {list(zip(topk, ps[topk]))}")
                
            print(f"[eval] episode {ep+1}/{episodes} steps={steps} reward={ep_reward:.1f}")
    finally:
        env.close()

def train_or_evaluate(args):
    if args.eval_only:
        evaluate(args)
    else:
        train(args)



# ---------------------------- Main ---------------------------- #

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", type=str, default="CartPole-v1")
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--n-steps", type=int, default=128)
    p.add_argument("--total-steps", type=int, default=200_000)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--ppo-lr", type=float, default=2.5e-4)

    # ICM
    p.add_argument("--feat-dim", type=int, default=256)
    p.add_argument("--beta", type=float, default=0.2, help="ICM loss forward weight (paper uses 0.2)")
    p.add_argument("--eta", type=float, default=0.01, help="Intrinsic reward scaling η")
    p.add_argument("--int-coef", type=float, default=1.0)
    p.add_argument("--ext-coef", type=float, default=0.0)
    p.add_argument("--icm-lr", type=float, default=1e-3)

    # Obs/enc
    p.add_argument("--cnn", action="store_true", help="Use CNN encoder (84x84 grayscale, frame stacking)")
    p.add_argument("--mlp", action="store_true", help="Use MLP encoder for low-dim obs")
    p.add_argument("--frame-stack", type=int, default=4)

    # Misc
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--log-interval", type=int, default=20)
    # Saving
    p.add_argument("--save-dir", type=str, default="checkpoints")
    p.add_argument("--save-interval", type=int, default=200_000, help="Autosave every N env steps (0 to disable)")
    # Eval / video
    p.add_argument("--eval-only", action="store_true", help="Run evaluation only (no training)")
    p.add_argument("--eval-episodes", type=int, default=1)
    p.add_argument("--video-dir", type=str, default="runs")
    p.add_argument("--eval-stochastic", action="store_true", help="Sample actions during eval instead of greedy argmax")
    p.add_argument("--eval-max-steps", type=int, default=18000, help="Max steps per eval episode (≈5 min with skip=4)")

    args = p.parse_args()
    if not (args.cnn ^ args.mlp):
        # default to MLP if obs is low-dim
        args.mlp = True
    train_or_evaluate(args)
