"""Check that training and generation share each decision prefix."""

import unittest
from pathlib import Path

import yaml
from jinja2 import Template
from pressure import drills
from receiver_data import HOLD

ROOT = Path(__file__).parent


class TemplateTests(unittest.TestCase):
    def test_decision_prefixes(self):
        config = yaml.safe_load((ROOT / "fit.yaml").read_text())
        template = Template((ROOT / "play.jinja").read_text())
        messages = next(drills())["messages"]
        for i in range(1, len(messages), 2):
            prefix = template.render(messages=messages[:i], add_generation_prompt=True)
            full = template.render(messages=messages[: i + 1], add_generation_prompt=False)
            self.assertIn(config["assistant_message_template"], prefix)
            self.assertEqual(full, prefix + messages[i]["content"] + config["eos_token"])

    def test_confirmation_seeds(self):
        script = (ROOT / "confirm.sh").read_text()
        for seed in HOLD:
            self.assertIn(f"--seed {seed}", script)
        self.assertIn("--unassisted", script)
