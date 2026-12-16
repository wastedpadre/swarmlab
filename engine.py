"""Batched, differentiable cooperative flight in a two-dimensional toy world."""

import math

import torch
from torch import nn


RADIUS = 0.1
STEPS = 32
STROKES = 4


def _flight_weights(t):
    """Weights for position, velocity, drift and four steering commands at time t."""
    edges = torch.arange(STROKES + 1, device=t.device) / STROKES
    ramps = (t - edges).clamp_min(0).square()
    steering = 2.4 * (ramps[..., :-1] - ramps[..., 1:])
    return torch.cat((torch.ones_like(t), t, t.square(), steering), dim=-1)


class Engine:
    """One neural controller shared across all members of a cooperating swarm.

    Each member observes its own initial position and velocity plus the mean
    velocity broadcast by the team. The latter generates a common drift.
    A single forward pass plans the four consecutive steering commands for
    each agent. Episodes are processed in parallel on the selected device.
    """

    def __init__(self, agents=5, device="cpu", seed=42, batch_size=1024, qwen=None):
        if not 2 <= agents <= 8 or batch_size < 1:
            raise ValueError("Use 2–8 agents and a positive batch size")
        self.agents = agents
        self.device = torch.device(device)
        self.seed = seed
        self.batch_size = batch_size
        self.updates = 0
        self.evaluations = 0
        self._rng = torch.Generator(device=self.device)
        self._angles = torch.arange(agents, device=self.device) * (math.tau / agents)
        time = torch.linspace(0, 1, STEPS + 1, device=self.device)[:, None]
        self._weights = _flight_weights(time)

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            if qwen is not None:
                from qwen_policy import FlightLoRA
                self.policy = FlightLoRA(qwen)
            else:
                self.policy = self._controller()
        self.policy.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(), lr=0.001 if qwen is not None else 0.00015, betas=(0.8, 0.999),
            fused=self.device.type == "cuda",
        )

    @staticmethod
    def _controller():
        return nn.Sequential(
            nn.Linear(6, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 2 * STROKES),
            nn.Tanh(),
        )

    def _flight(self, count, index):
        # Even-numbered batches train. Odd batches are held out for evaluation.
        # Numbering batches also allows resumption without saving GPU RNG state.
        self._rng.manual_seed((self.seed * 1_000_003 + index) % (2**63))
        random = torch.rand(
            (5, count, self.agents), generator=self._rng, device=self.device
        )
        angle = self._angles + random[0, :, :1] * math.tau + (random[1] - 0.5) * 0.35
        radial = torch.stack((angle.cos(), angle.sin()), dim=-1)
        tangent = torch.stack((-radial[..., 1], radial[..., 0]), dim=-1)
        start = radial * (0.8 + 0.2 * random[2, ..., None])
        spin = random[3, ..., None] - 0.5
        velocity = tangent * (spin + spin.sign() * 0.4)
        velocity = velocity - radial * (0.3 + 0.25 * random[4, ..., None])
        shared = velocity.mean(dim=1, keepdim=True)
        drift = 0.35 * shared
        observation = torch.cat((start, velocity, shared.expand_as(start)), dim=-1)
        steering = self.policy(observation).reshape(count, self.agents, STROKES, 2)

        # Position from the exact integral of initial velocity, collective drift
        # and acceleration over each interval. One matrix multiply covers all ticks.
        initial = torch.stack((start, velocity, drift.expand_as(start)), dim=-1)
        inputs = torch.cat((initial, steering.transpose(-2, -1)), dim=-1)
        return nn.functional.linear(inputs, self._weights).transpose(-2, -1)

    def train_step(self):
        """Train on one batch. Metrics describe the flights used for this update."""
        paths = self._flight(self.batch_size, 2 * self.updates)
        # Backpropagate through the free-flight endpoint (before docking).
        # Penalizing the worst miss keeps the team focused on its last arrival.
        misses = paths[..., -1, :].square().sum(dim=-1)
        loss = misses.mean() + 0.25 * misses.amax(dim=1).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        return self._metrics(paths, replay=False)

    @torch.inference_mode()
    def evaluate(self, episodes=256):
        """Test a frozen policy on fresh episodes without advancing training RNG."""
        if episodes < 1:
            raise ValueError("Evaluation needs at least one episode")
        paths = self._flight(episodes, 2 * self.evaluations + 1)
        self.evaluations += 1
        return self._metrics(paths, replay=True)

    @staticmethod
    @torch.no_grad()
    def _metrics(paths, replay):
        distances = torch.linalg.vector_norm(paths, dim=-1)
        closest = distances.amin(dim=-1)
        arrived = closest <= RADIUS
        access = arrived.all(dim=1)
        start = distances[..., 0]
        progress = ((start - closest) / (start - RADIUS)).clamp(0, 1)
        rewards = 0.75 * progress + 0.25 * access[:, None]
        summary = torch.cat((
            access.float().mean().view(1),
            rewards.mean().view(1),
            arrived.float().mean(dim=0),
            rewards.mean(dim=0),
        )).tolist()
        count = paths.shape[1]
        stats = {
            "success": summary[0],
            "reward": summary[1],
            "agents": [
                {"success": summary[2 + i], "reward": summary[2 + count + i]}
                for i in range(count)
            ],
        }
        if replay:
            # Replay the first successful trial, or trial one if none succeeded.
            index = access.int().argmax().item()
            frames = paths[index].tolist()
            reached = arrived[index].tolist()
            hits = (distances[index] <= RADIUS).int().argmax(dim=-1).tolist()
            for path, docked, tick in zip(frames, reached, hits):
                if docked:
                    path[tick + 1:] = [path[tick]] * (STEPS - tick)
            stats.update(trial=index + 1, paths=frames, arrived=reached)
        return stats

    def state_dict(self):
        data = {
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
            "evaluations": self.evaluations,
            "seed": self.seed,
            "agents": self.agents,
            "batch_size": self.batch_size,
        }
        if hasattr(self.policy, "base_digest"):
            data.update(base_digest=self.policy.base_digest, model=self.policy.model)
        return data

    @classmethod
    def from_checkpoint(cls, data, device="cpu"):
        policy = data["policy"]
        engine = cls(agents=data["agents"], device=device, batch_size=data["batch_size"],
                     qwen=policy if "lora_a" in policy else None)
        engine.load_state_dict(data)
        return engine

    def load_state_dict(self, data):
        if data["agents"] != self.agents or data["batch_size"] != self.batch_size:
            raise ValueError("Checkpoint has a different agent count or batch size")
        self.policy.load_state_dict(data["policy"])
        # AdamW uses device-local step counters only when fused. Select the
        # implementation before loading so checkpoints also work across devices.
        optimizer = data["optimizer"]
        group = dict(optimizer["param_groups"][0], fused=self.device.type == "cuda")
        self.optimizer.load_state_dict(dict(optimizer, param_groups=[group]))
        self.updates = data["updates"]
        self.evaluations = data["evaluations"]
        self.seed = data["seed"]
