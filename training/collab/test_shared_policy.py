"""Tests for shared_policy.py against a fake two-robot env (needs torch, tensordict, rsl_rl; no Isaac Lab):

    python -m unittest training/collab/test_shared_policy.py
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared_policy import SharedPolicyEnv  # noqa: E402

N, ACT, OBS = 3, 23, 5


class FakeEnv:
    def __init__(self):
        self.num_envs = N
        self.action_manager = SimpleNamespace(total_action_dim=2 * ACT)
        self.max_episode_length = 500
        self.device = "cpu"
        self.cfg = SimpleNamespace(is_finite_horizon=False)
        self.episode_length_buf = torch.zeros(N, dtype=torch.long)
        self.observation_manager = SimpleNamespace(compute=self.obs)
        self.last_action = None

    @property
    def unwrapped(self):
        return self

    def obs(self):
        return {g: torch.full((N, OBS), float(k)) for k, g in enumerate(["policy_a", "policy_b", "critic_a", "critic_b"])}

    def reset(self):
        return self.obs(), {}

    def step(self, action):
        self.last_action = action
        rew = torch.arange(N, dtype=torch.float32)
        terminated = torch.tensor([True, False, False])
        truncated = torch.tensor([False, False, True])
        return self.obs(), rew, terminated, truncated, {"log": {}}


class SharedPolicy(unittest.TestCase):
    def setUp(self):
        self.fake = FakeEnv()
        self.env = SharedPolicyEnv(self.fake)

    def test_agents_are_robot_a_then_robot_b(self):
        obs = self.env.get_observations()
        self.assertEqual(self.env.num_envs, 2 * N)
        self.assertEqual(self.env.num_actions, ACT)
        self.assertTrue((obs["policy"][:N] == 0).all() and (obs["policy"][N:] == 1).all())
        self.assertTrue((obs["critic"][:N] == 2).all() and (obs["critic"][N:] == 3).all())

    def test_actions_split_back_per_robot(self):
        actions = torch.cat([torch.zeros(N, ACT), torch.ones(N, ACT)])
        self.env.step(actions)
        self.assertEqual(tuple(self.fake.last_action.shape), (N, 2 * ACT))
        self.assertTrue((self.fake.last_action[:, :ACT] == 0).all() and (self.fake.last_action[:, ACT:] == 1).all())

    def test_both_robots_share_reward_and_episode_end(self):
        _, rew, dones, extras = self.env.step(torch.zeros(2 * N, ACT))
        self.assertTrue(torch.equal(rew[:N], rew[N:]))
        self.assertEqual(dones.tolist(), [1, 0, 1, 1, 0, 1])
        self.assertEqual(extras["time_outs"].tolist(), [False, False, True, False, False, True])

    def test_episode_clock_is_per_scene(self):
        self.env.episode_length_buf = torch.arange(2 * N)
        self.assertEqual(self.fake.episode_length_buf.tolist(), [0, 1, 2])
        self.assertEqual(self.env.episode_length_buf.tolist(), [0, 1, 2, 0, 1, 2])

    def test_odd_action_size_stops(self):
        self.fake.action_manager.total_action_dim = 45
        with self.assertRaises(ValueError):
            SharedPolicyEnv(self.fake)


if __name__ == "__main__":
    unittest.main()
