"""Check the real Halo episode lifecycle against an independent local replay."""

import logging

from data import EVAL_SEEDS, evaluation
from sim.env import FootballEnv

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, task_prompt
from halo.environments.registry import build_environment, register_environment


class PocketEnvironment(EnvironmentBase):
    DEFAULT_MAX_TURNS = 7

    def _reset_single(self, prompt, context=None):
        env = FootballEnv(context["play"])
        if task_prompt(prompt) != env.reset():
            raise ValueError("opening differs from supplied play")
        return self._init_trajectory(
            prompt, context, extra_info={"actions": [], "grade": 0.0, "play": context["play"]}
        )

    def _step_single(self, trajectory, action, context=None):
        info = trajectory.info
        info["actions"].append(action)
        env = FootballEnv(info["play"])
        for text in info["actions"]:
            obs, _, done, _ = env.step(text)
        if not done:
            trajectory.add_message(Message.user(obs))
        info["grade"] = env.reward
        return StepOutcome(trajectory=trajectory, reward=0.0, done=done, truncated=False, info={})

    def _grade_episode(self, trajectory, context=None):
        return EpisodeGrade(trajectory.info["grade"])


def main():
    logging.basicConfig(level=logging.INFO)
    register_environment("pocket_read", lambda config: PocketEnvironment(**config))
    adapter = build_environment("pocket_read", {"max_turns": 7})
    n = 0
    outcomes = set()
    try:
        for seed in EVAL_SEEDS:
            for left, right in evaluation(seed):
                for play in [left, right]:
                    local = FootballEnv(play)
                    prompt = local.reset()
                    ids, steps = adapter.reset([prompt], [{"play": play}])
                    step = steps[0]
                    while not local.done:
                        if step.observation[-1]["content"] != prompt:
                            raise ValueError("observation mismatch")
                        view = local.view()
                        action = (
                            "INVALID"
                            if n % 7 == 0
                            else ("WAIT" if view["can_wait"] and n % 3 else view["legal_actions"][-1])
                        )
                        prompt, _, done, info = local.step(action)
                        step = adapter.step(ids, [action])[0]
                        if done != step.done or step.truncated or step.reward != 0.0:
                            raise ValueError("transition mismatch")
                    if abs(step.trajectory.total_reward - local.reward) > 1e-8:
                        raise ValueError("reward mismatch")
                    outcomes.add(info["outcome"])
                    adapter.cleanup(ids)
                    n += 1
    finally:
        adapter.close()
    if outcomes != {"throw", "sack", "invalid"}:
        raise ValueError(f"missing controls: {outcomes}")
    logging.info("Halo environment verified on %d episodes", n)


if __name__ == "__main__":
    main()
