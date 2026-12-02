'''Small SYNTHETIC POMDP: remember a briefly shown goal while a movable gaze is
also wanted for competing cues (Phase 2 environment sketch).

Reference implementation of a research PROPOSAL. Positions live on a ring of
length n_positions (continuous). Timeline per episode:
  * cue_steps steps with the goal visible,
  * delay steps with the goal hidden; a distractor may appear each step and
    pays distractor_reward if the gaze lands within 1 unit of it
    (the opportunity cost of an occupied effector),
  * one final step where the agent must submit a report.
Holding the gaze still during the delay costs gaze_hold_cost per step (c_e).
internal_memory_penalty (kappa stand-in) is NOT applied by the env; a trainer
would add it as a penalty on the recurrent state's activity norm.
'''
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class EnvConfig:
    n_positions: float = 100.0
    cue_steps: int = 1
    delay: int = 6
    gaze_hold_cost: float = 0.05
    internal_memory_penalty: float = 0.0
    distractor_prob: float = 0.3
    distractor_reward: float = 0.2
    report_scale: float = 1.0


def circ_diff(a: float, b: float, n: float) -> float:
    '''Signed difference a - b wrapped to [-n/2, n/2).'''
    return (a - b + n / 2.0) % n - n / 2.0


class MemoryGazeEnv:
    '''Gym-like env (reset/step) without external dependencies. SYNTHETIC only.'''

    def __init__(self, config: EnvConfig | None = None, seed: int = 0):
        self.cfg = config or EnvConfig()
        self.rng = random.Random(seed)
        self.t = 0
        self.goal = 0.0
        self.gaze = 0.0
        self.distractor: float | None = None

    @property
    def total_steps(self) -> int:
        return self.cfg.cue_steps + self.cfg.delay + 1

    def _obs(self) -> dict:
        visible = self.t < self.cfg.cue_steps
        return {
            't': self.t,
            'gaze': self.gaze,
            'goal_visible': visible,
            'goal': self.goal if visible else None,
            'distractor': self.distractor,
            'report_due': self.t == self.total_steps - 1,
            'synthetic': True,
        }

    def reset(self, seed: int | None = None) -> dict:
        if seed is not None:
            self.rng = random.Random(seed)
        self.t = 0
        self.goal = self.rng.uniform(0.0, self.cfg.n_positions)
        self.gaze = self.rng.uniform(0.0, self.cfg.n_positions)
        self.distractor = None
        return self._obs()

    def step(self, action: dict) -> tuple[dict, float, bool, dict]:
        '''action = {'gaze': new gaze position or None (hold), 'report': float on last step}.'''
        n = self.cfg.n_positions
        if self.t == self.total_steps - 1:
            if action.get('report') is None:
                raise ValueError('a report is required on the final step')
            err = circ_diff(float(action['report']), self.goal, n)
            reward = -self.cfg.report_scale * err ** 2
            return self._obs(), reward, True, {'report_error': err, 'goal': self.goal}

        reward = 0.0
        new_gaze = action.get('gaze')
        in_delay = self.t >= self.cfg.cue_steps
        if new_gaze is None:
            if in_delay:
                reward -= self.cfg.gaze_hold_cost
        else:
            self.gaze = float(new_gaze) % n
        if self.distractor is not None and abs(circ_diff(self.gaze, self.distractor, n)) < 1.0:
            reward += self.cfg.distractor_reward
        self.t += 1
        in_delay_next = self.cfg.cue_steps <= self.t < self.total_steps - 1
        show = in_delay_next and self.rng.random() < self.cfg.distractor_prob
        self.distractor = self.rng.uniform(0.0, n) if show else None
        return self._obs(), reward, False, {'goal': self.goal}
