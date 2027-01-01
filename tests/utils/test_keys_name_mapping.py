"""One spelling rule for key names, one name to variable table.

The settings file is read by two readers (``APIKeyManager`` and the settings
helpers in ``audify.utils.constants``), and what they read is exported to the
environment for the client library. These tests pin the three things that
disagreed: the spelling of a name, the variable each name is exported under,
and that the table saying so exists only once.

Every value below is a fake written by the test; no key material reaches the
suite, and the settings file each test reads is its own.
"""

import ast
import os
import re
from pathlib import Path

import pytest

from audify.utils import api_keys, constants
from audify.utils.api_config import CommercialAPIConfig
from audify.utils.api_keys import APIKeyManager

AUDIFY_PACKAGE = Path(api_keys.__file__).parents[1]

# The variables a commercial LLM client reads a key from, named here rather
# than imported, so the test does not agree with the code by construction.
LLM_KEY_VARIABLES = (
    "DEEPSEEK_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
)

# A name of the shape a client library reads a key from.
_API_KEY_VARIABLE = re.compile(r"^[A-Z][A-Z0-9_]*_API_KEY$")

# Literals of that shape that are not part of the LLM key mapping: a TTS
# setting read from the settings file, and the book metadata lookup variable.
_UNRELATED_LITERALS = {
    ("utils/constants.py", "OPENAI_API_KEY"),
    ("library/catalogue.py", "GOOGLE_BOOKS_API_KEY"),
}

DEEPSEEK_VALUE = "fake-deepseek-value-0001"
ANTHROPIC_VALUE = "fake-anthropic-value-0002"
OPENAI_VALUE = "fake-openai-value-0003"
GEMINI_VALUE = "fake-gemini-value-0004"
MODEL_VALUE = "fake-model-value-0005"


@pytest.fixture
def keys_file(tmp_path, monkeypatch):
    """Write a settings file and make it the one audify reads."""

    def write(text: str) -> Path:
        path = tmp_path / ".keys"
        path.write_text(text)
        monkeypatch.setenv(constants.KEYS_FILE_VARIABLE, str(path))
        for variable in LLM_KEY_VARIABLES:
            monkeypatch.delenv(variable, raising=False)
        return path

    return write


def variables_now_set() -> set[str]:
    return {name for name in LLM_KEY_VARIABLES if os.getenv(name)}


class TestOneSpellingRule:
    """A name written in lower case reaches every consumer."""

    def test_the_key_manager_finds_a_lower_case_name(self, keys_file):
        keys_file(f"deepseek={DEEPSEEK_VALUE}\n")

        assert APIKeyManager().get_key("deepseek") == DEEPSEEK_VALUE
        assert APIKeyManager().get_key("DEEPSEEK") == DEEPSEEK_VALUE

    def test_the_settings_reader_finds_a_lower_case_name(self, keys_file):
        keys_file(f"deepseek={DEEPSEEK_VALUE}\n")

        assert constants.keys_config()["DEEPSEEK"] == DEEPSEEK_VALUE

    def test_lower_case_names_are_exported_to_the_environment(self, keys_file):
        """Every name in the file is exported, not only the run's own model."""
        keys_file(
            f"gemini={GEMINI_VALUE}\n"
            f"anthropic={ANTHROPIC_VALUE}\n"
            f"openai={OPENAI_VALUE}\n"
        )

        CommercialAPIConfig(model="deepseek-chat", api_key=MODEL_VALUE)

        assert os.getenv("GEMINI_API_KEY") == GEMINI_VALUE
        assert os.getenv("ANTHROPIC_API_KEY") == ANTHROPIC_VALUE
        assert os.getenv("OPENAI_API_KEY") == OPENAI_VALUE

    def test_a_mixed_case_name_reaches_the_model_that_needs_it(self, keys_file):
        keys_file(f"DeepSeek={DEEPSEEK_VALUE}\n")

        config = CommercialAPIConfig(model="deepseek-chat")

        assert config.api_key == DEEPSEEK_VALUE

    def test_the_loader_logs_no_key_material(self, keys_file, caplog):
        keys_file(f"deepseek={DEEPSEEK_VALUE}\n")

        with caplog.at_level("DEBUG"):
            APIKeyManager()
            CommercialAPIConfig(model="deepseek-chat")

        logged = "\n".join(record.getMessage() for record in caplog.records)
        assert DEEPSEEK_VALUE not in logged


class TestOneNameToVariableTable:
    """Each model family sets exactly the variables its client reads."""

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("deepseek-chat", {"DEEPSEEK_API_KEY"}),
            ("deepseek-reasoner", {"DEEPSEEK_API_KEY"}),
            ("claude", {"ANTHROPIC_API_KEY"}),
            ("claude-3-sonnet", {"ANTHROPIC_API_KEY"}),
            ("gpt-4", {"OPENAI_API_KEY"}),
            ("gpt-4o", {"OPENAI_API_KEY"}),
            ("gemini", {"GEMINI_API_KEY"}),
            ("gemini-pro", {"GEMINI_API_KEY"}),
        ],
    )
    def test_the_complete_set_of_variables_for_a_model(
        self, keys_file, model, expected
    ):
        keys_file("")

        CommercialAPIConfig(model=model, api_key=MODEL_VALUE)

        assert variables_now_set() == expected

    @pytest.mark.parametrize("keys_name", ["GOOGLE", "GEMINI"])
    def test_a_gemini_key_is_exported_under_one_name(self, keys_file, keys_name):
        """Either name in the settings file used to set two variables."""
        keys_file(f"{keys_name}={GEMINI_VALUE}\n")

        config = CommercialAPIConfig(model="gemini-pro")

        assert config.api_key == GEMINI_VALUE
        assert variables_now_set() == {"GEMINI_API_KEY"}
        assert os.getenv("GEMINI_API_KEY") == GEMINI_VALUE

    @pytest.mark.parametrize(
        ("keys_name", "variable"),
        [
            ("DEEPSEEK", "DEEPSEEK_API_KEY"),
            ("ANTHROPIC", "ANTHROPIC_API_KEY"),
            ("CLAUDE", "ANTHROPIC_API_KEY"),
            ("OPENAI", "OPENAI_API_KEY"),
            ("GOOGLE", "GEMINI_API_KEY"),
            ("GEMINI", "GEMINI_API_KEY"),
        ],
    )
    def test_every_supported_name_reaches_its_variable(
        self, keys_file, keys_name, variable
    ):
        """A name in the file is exported even when the run uses another model."""
        keys_file(f"{keys_name}={MODEL_VALUE}\n")

        CommercialAPIConfig(model="deepseek-chat")

        assert os.getenv(variable) == MODEL_VALUE


def _assignment_span(tree: ast.Module, name: str) -> range:
    """The lines a module level assignment to *name* spans."""
    for node in tree.body:
        targets = getattr(node, "targets", None) or [getattr(node, "target", None)]
        for target in targets:
            if isinstance(target, ast.Name) and target.id == name:
                return range(node.lineno, (node.end_lineno or node.lineno) + 1)
    raise AssertionError(f"{name} is not assigned at module level in {tree}")


def test_there_is_no_second_name_to_variable_mapping():
    """Every API key variable named in the package is named in the one table.

    Two mappings are how GOOGLE_API_KEY and GEMINI_API_KEY came to be written
    by two code paths that disagreed.
    """
    table_source = Path(api_keys.__file__)
    table_span = _assignment_span(
        ast.parse(table_source.read_text()), "KEYS_NAME_TO_ENV_VAR"
    )

    strays = []
    for module in sorted(AUDIFY_PACKAGE.rglob("*.py")):
        relative = module.relative_to(AUDIFY_PACKAGE).as_posix()
        for node in ast.walk(ast.parse(module.read_text())):
            if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                continue
            if not _API_KEY_VARIABLE.match(node.value):
                continue
            if (relative, node.value) in _UNRELATED_LITERALS:
                continue
            if module == table_source and node.lineno in table_span:
                continue
            strays.append(f"{relative}:{node.lineno} {node.value}")

    assert strays == []
