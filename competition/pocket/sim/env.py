"""Single-play environment with automatic throw power."""

from . import decision


class FootballEnv:
    def __init__(self, params):
        self.params = params
        self.mode = params["mode"]
        self.letter_to_id = {v: k for k, v in params["letters"].items()}
        self.reset()

    def reset(self):
        self.done = False
        self.reward = 0.0
        self.info = {}
        self.turns = 0
        return decision.reset(self)

    def step(self, text):
        if self.done:
            raise RuntimeError("episode already done")
        self.turns += 1
        return decision.step(self, text)

    def view(self):
        if self.done:
            return {"done": True, "legal_actions": []}
        return decision.observe(self.params, self.sim)
