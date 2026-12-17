import random
import numpy as np
import torch
from agents.dqn import ReplayBuffer, QNetwork, double_dqn_target
from agents.ppo import gae_advantages, ActorCritic
from agents import ppo
from agents.ppo_reset_fix import train


def test_replay_copies_and_samples():
    buffer = ReplayBuffer(3)
    obs = np.ones(6, dtype=np.float32)
    buffer.add(obs, 2, 1.0, obs * 2, False)
    obs[:] = 9
    assert buffer.sample(1, random.Random(1))[0][0, 0].item() == 1


def test_target_and_double_dqn_terminal():
    online, target = QNetwork(), QNetwork()
    target.load_state_dict(online.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(online.parameters(), target.parameters()))
    values = double_dqn_target(online, target, torch.zeros(2, 6),
                               torch.tensor([1.0, 2.0]), torch.ones(2), 0.99)
    assert values.tolist() == [1.0, 2.0]


def test_gae_stops_at_done_and_actor_shapes():
    a, r = gae_advantages(np.array([[1.0], [2.0]], np.float32),
                           np.zeros((2, 1), np.float32),
                           np.array([[1.0], [1.0]], np.float32), np.zeros(1))
    assert a[:, 0].tolist() == [1.0, 2.0]
    policy, value = ActorCritic()(torch.zeros(2, 6))
    assert policy.probs.shape == (2, 4) and value.shape == (2,)


def test_ppo_can_leave_reset_steps_out_of_the_update(monkeypatch):
    seen = []
    forward = ActorCritic.forward

    def record(self, obs):
        if torch.is_grad_enabled():
            seen.append(len(obs))
        return forward(self, obs)

    monkeypatch.setattr(ActorCritic, "forward", record)
    # One rollout of 128 steps in 4 environments crosses the 80-step horizon once each.
    train(0, steps=512, drop_reset_steps=True)
    assert sum(seen) == 4 * (512 - 4)
    seen.clear()
    train(0, steps=512, drop_reset_steps=False)
    assert sum(seen) == 4 * 512


def test_reset_fix_module_matches_the_frozen_trainer_when_keeping_every_row():
    kept, _ = train(1, steps=512, drop_reset_steps=False)
    frozen, _ = ppo.train(1, steps=512)
    for name, value in frozen.state_dict().items():
        assert torch.equal(value, kept.state_dict()[name]), name
