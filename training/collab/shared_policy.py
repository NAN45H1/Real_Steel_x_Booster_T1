"""One PPO policy for both robots: presents a collab_env.py env (N scenes, robots A and B) to rsl_rl as 2N agents.

Agent i < N is robot A of scene i, agent N + i is robot B of scene i. Observations come from the policy_a/policy_b and
critic_a/critic_b groups; actions (2N, 23) are split back into the two robots' action terms. Both robots of a scene
share its team reward and its episode end (the box task is cooperative: one robot falling ends it for both).
"""
from __future__ import annotations

import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict


class SharedPolicyEnv(VecEnv):
    def __init__(self, env, clip_actions: float | None = None):
        self.env = env
        u = env.unwrapped
        self.n = u.num_envs
        total = u.action_manager.total_action_dim
        if total % 2:
            raise ValueError("expected two robots with equal action sizes, got %d actions in total" % total)
        self.num_envs = 2 * self.n
        self.num_actions = total // 2
        self.max_episode_length = u.max_episode_length
        self.device = u.device
        self.cfg = u.cfg
        self.clip_actions = clip_actions

    @property
    def unwrapped(self):
        return self.env.unwrapped

    @property
    def episode_length_buf(self) -> torch.Tensor:
        buf = self.unwrapped.episode_length_buf
        return torch.cat([buf, buf])

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor):
        self.unwrapped.episode_length_buf = value[: self.n]   # one episode clock per scene

    def stack(self, obs: dict[str, torch.Tensor]) -> TensorDict:
        return TensorDict({"policy": torch.cat([obs["policy_a"], obs["policy_b"]]),
                           "critic": torch.cat([obs["critic_a"], obs["critic_b"]])}, batch_size=[self.num_envs])

    def get_observations(self) -> TensorDict:
        return self.stack(self.unwrapped.observation_manager.compute())

    def reset(self) -> tuple[TensorDict, dict]:
        obs, extras = self.env.reset()
        return self.stack(obs), extras

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        obs, rew, terminated, truncated, extras = self.env.step(torch.cat([actions[: self.n], actions[self.n:]], dim=1))
        dones = (terminated | truncated).to(dtype=torch.long)
        if not self.unwrapped.cfg.is_finite_horizon:
            extras["time_outs"] = torch.cat([truncated, truncated])
        return self.stack(obs), torch.cat([rew, rew]), torch.cat([dones, dones]), extras

    def close(self):
        return self.env.close()
