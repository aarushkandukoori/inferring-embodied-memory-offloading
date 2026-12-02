'''Phase 2 agents: planned LSTM+PPO training (stub) and SCRIPTED placeholder agents.

Reference implementation of a research PROPOSAL. Recurrent PPO training is NOT
implemented yet (it would need a deep-learning dependency);
train_recurrent_ppo raises NotImplementedError and documents the plan.

ScriptedCostSensitiveAgent is a hand-written placeholder that picks its storage
strategy with the toy model's own softmax rule. It exists only so the analysis
pipeline (strategy readout, inverse fit) can run end-to-end on SYNTHETIC
rollouts. Recovering its costs is a plumbing check, not evidence that the
inverse method works on learned agents.
'''
from __future__ import annotations

import math
import random

from src.envs.memory_gaze_env import EnvConfig, MemoryGazeEnv
from src.toy_model.analytic import ToyParams, optimal_sigma_d_sq, p_embodied

# Planned training grid (Phase 2). Placeholder values, not tuned.
KAPPA_GRID = [0.05, 0.25, 1.0]
GAZE_COST_GRID = [0.1, 0.5, 1.0]
SEEDS = [0, 1, 2]


def train_recurrent_ppo(env_config: EnvConfig, seed: int) -> None:
    '''PLANNED: train an LSTM policy (< 1e5 params) with PPO on MemoryGazeEnv.

    Plan: penalise the hidden-state norm by env_config.internal_memory_penalty
    (or inject noise), sweep KAPPA_GRID x GAZE_COST_GRID x SEEDS, and save
    rollouts including hidden states for analysis.strategy_readout.
    '''
    raise NotImplementedError(
        'Recurrent PPO training is part of the proposal Phase 2 and is not implemented. '
        'Use ScriptedCostSensitiveAgent for pipeline checks on synthetic rollouts.'
    )


class ScriptedCostSensitiveAgent:
    '''Placeholder agent that obeys the toy model by construction (NOT a learned agent).'''

    def __init__(self, params: ToyParams, n_positions: float, seed: int = 0):
        self.p = params
        self.n = n_positions
        self.rng = random.Random(seed)
        self.strategy = 'internal'
        self.estimate = 0.0

    def begin_episode(self, goal: float, delay: int) -> None:
        self.estimate = goal + self.rng.gauss(0.0, math.sqrt(self.p.sigma0_sq))
        self.strategy = 'embodied' if self.rng.random() < p_embodied(delay, self.p) else 'internal'

    def hidden_state(self) -> list[float]:
        '''Stand-in for a recurrent state: encodes the goal only under internal storage.'''
        if self.strategy == 'internal':
            a = 2.0 * math.pi * self.estimate / self.n
            return [math.cos(a), math.sin(a), self.rng.gauss(0.0, 0.1)]
        return [self.rng.gauss(0.0, 0.1) for _ in range(3)]

    def act(self, obs: dict) -> dict:
        if obs['report_due']:
            if self.strategy == 'embodied':
                return {'report': obs['gaze'] + self.rng.gauss(0.0, math.sqrt(self.p.sigma_p_sq))}
            return {'report': self.estimate}
        if obs['goal_visible']:
            return {'gaze': self.estimate if self.strategy == 'embodied' else obs['gaze']}
        if self.strategy == 'embodied':
            return {'gaze': None}  # hold posture on the remembered location
        self.estimate += self.rng.gauss(0.0, math.sqrt(optimal_sigma_d_sq(self.p.kappa)))
        return {'gaze': obs['distractor'] if obs['distractor'] is not None else obs['gaze']}


def rollout(env: MemoryGazeEnv, agent: ScriptedCostSensitiveAgent, seed: int) -> dict:
    '''Run one SYNTHETIC episode; record gaze, hidden states and the report error.'''
    obs = env.reset(seed=seed)
    agent.begin_episode(env.goal, env.cfg.delay)
    gazes, hiddens, total = [], [], 0.0
    while True:
        action = agent.act(obs)
        obs, r, done, info = env.step(action)
        total += r
        if done:
            break
        if obs['t'] >= env.cfg.cue_steps:
            gazes.append(obs['gaze'])
            hiddens.append(agent.hidden_state())
    return {
        'delay': env.cfg.delay,
        'goal': env.goal,
        'gaze_during_delay': gazes,
        'hidden_during_delay': hiddens,
        'report_error': info['report_error'],
        'return': total,
        'agent_strategy_label': agent.strategy,  # ground truth, NOT used by the inverse fit
        'n_positions': env.cfg.n_positions,
        'synthetic': True,
    }


def collect_rollouts(params: ToyParams, delays: list[int], n_per_delay: int, seed: int = 0) -> list[dict]:
    '''SYNTHETIC rollouts of the scripted agent across delays.'''
    out = []
    for d in delays:
        env = MemoryGazeEnv(EnvConfig(delay=d, gaze_hold_cost=params.c_e), seed=seed)
        agent = ScriptedCostSensitiveAgent(params, env.cfg.n_positions, seed=seed * 7919 + d)
        for i in range(n_per_delay):
            out.append(rollout(env, agent, seed=seed * 100003 + d * 1009 + i))
    return out
