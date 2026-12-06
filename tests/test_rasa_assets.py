"""Lightweight structural checks that do not require Rasa to be installed."""

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class RasaAssetTests(unittest.TestCase):
    def test_standard_rasa_project_files_exist(self):
        for relative_path in (
            "config.yml",
            "domain.yml",
            "endpoints.yml",
            "credentials.yml",
            "data/nlu.yml",
            "data/rules.yml",
            "data/stories.yml",
            "actions/actions.py",
        ):
            self.assertTrue((ROOT / relative_path).is_file(), relative_path)

    def test_nlu_contains_role_based_savings_entities(self):
        nlu = (ROOT / "data/nlu.yml").read_text(encoding="utf-8")
        self.assertIn('"role":"target"', nlu)
        self.assertIn('"role":"current"', nlu)
        self.assertIn('"role":"monthly"', nlu)
        self.assertNotIn("{{", nlu)
        self.assertNotIn("expense_category", nlu)

    def test_domain_registers_all_custom_actions(self):
        action_source = (ROOT / "actions/actions.py").read_text(encoding="utf-8")
        domain = (ROOT / "domain.yml").read_text(encoding="utf-8")
        action_names = set(re.findall(r'return "(action_[a-z_]+)"', action_source))
        self.assertGreaterEqual(len(action_names), 5)
        for action_name in action_names:
            self.assertIn(f"- {action_name}", domain)

    def test_yaml_files_do_not_use_tabs(self):
        for path in [
            ROOT / "config.yml",
            ROOT / "domain.yml",
            ROOT / "endpoints.yml",
            ROOT / "credentials.yml",
            *sorted((ROOT / "data").glob("*.yml")),
        ]:
            self.assertNotIn("\t", path.read_text(encoding="utf-8"), str(path))


if __name__ == "__main__":
    unittest.main()
