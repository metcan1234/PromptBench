"""Unit tests for runner module."""

import json
import pytest
from pathlib import Path
from src.config import TASKS_PATH


class TestTaskData:
    """Validate task data structure."""

    def test_tasks_file_exists(self):
        """Tasks JSON file must exist."""
        path = Path(TASKS_PATH)
        assert path.exists(), f"Tasks file not found: {TASKS_PATH}"

    def test_tasks_are_valid_json(self):
        """Tasks file must be valid JSON."""
        with open(TASKS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert isinstance(data, list)

    def test_all_tasks_have_required_keys(self):
        """Each task must have 'name' and 'test_cases' keys."""
        with open(TASKS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for task in data:
            assert "name" in task, f"Task missing 'name': {task}"
            assert "test_cases" in task, f"Task {task.get('name')} missing 'test_cases'"

    def test_all_test_cases_have_required_keys(self):
        """Each test case must have 'input' and 'expected' keys."""
        with open(TASKS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for task in data:
            for i, tc in enumerate(task["test_cases"], 1):
                assert "input" in tc, f"{task['name']} test {i} missing 'input'"
                assert "expected" in tc, f"{task['name']} test {i} missing 'expected'"

    def test_no_empty_test_cases(self):
        """No test case should have empty input or expected."""
        with open(TASKS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for task in data:
            for i, tc in enumerate(task["test_cases"], 1):
                assert tc["input"].strip(), f"{task['name']} test {i} has empty input"
                assert tc["expected"].strip(), f"{task['name']} test {i} has empty expected"

    def test_at_least_two_tasks(self):
        """Must have at least 2 tasks defined."""
        with open(TASKS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert len(data) >= 2

    def test_each_task_at_least_3_cases(self):
        """Each task must have at least 3 test cases."""
        with open(TASKS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for task in data:
            assert len(task["test_cases"]) >= 3, (
                f"{task['name']} has only {len(task['test_cases'])} test cases"
            )


class TestPromptTemplates:
    """Validate prompt template substitution."""

    def test_placeholder_substitution(self):
        """{input} placeholder should be replaceable."""
        template = "Özetle: {input}"
        test_input = "Deneme metni"
        result = template.replace("{input}", test_input)
        assert result == "Özetle: Deneme metni"
        assert "{input}" not in result

    def test_multiple_placeholders(self):
        """Multiple {input} placeholders should all be replaced."""
        template = "{input} | {input}"
        result = template.replace("{input}", "test")
        assert result == "test | test"