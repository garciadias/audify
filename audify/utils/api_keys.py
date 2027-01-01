"""
API Key Management Module

This module handles reading and managing API keys from a .keys file in the project root.
The .keys file should follow the format:
API_NAME=api_key_here
"""

import logging
import os
from pathlib import Path
from typing import Dict, Optional

from audify.utils import constants

logger = logging.getLogger(__name__)

# One mapping from a name in the settings file to the variable the client
# library reads that key from. Two mappings are how a Gemini key came to be
# written as both GOOGLE_API_KEY and GEMINI_API_KEY by code paths that
# disagreed; litellm reads either for a gemini model
# (litellm/llms/gemini/common_utils.py), so Audify writes the provider's own
# name, once.
KEYS_NAME_TO_ENV_VAR: Dict[str, str] = {
    "DEEPSEEK": "DEEPSEEK_API_KEY",
    "DEEPSEEK_API_KEY": "DEEPSEEK_API_KEY",
    "ANTHROPIC": "ANTHROPIC_API_KEY",
    "ANTHROPIC_API_KEY": "ANTHROPIC_API_KEY",
    "CLAUDE": "ANTHROPIC_API_KEY",
    "OPENAI": "OPENAI_API_KEY",
    "OPENAI_API_KEY": "OPENAI_API_KEY",
    "GEMINI": "GEMINI_API_KEY",
    "GEMINI_API_KEY": "GEMINI_API_KEY",
    "GOOGLE": "GEMINI_API_KEY",
    "GOOGLE_API_KEY": "GEMINI_API_KEY",
}

# The settings file names a model's key may be written under, in the order
# they are tried, found by the fragment that names the family in a model id.
_MODEL_FAMILY_KEYS_NAMES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("deepseek", ("DEEPSEEK",)),
    ("claude", ("ANTHROPIC", "CLAUDE")),
    ("gpt", ("OPENAI",)),
    ("openai", ("OPENAI",)),
    ("gemini", ("GOOGLE", "GEMINI")),
)

# A key's last characters are shown in diagnostics only when at least this
# many more characters stay hidden, so a short key is never logged whole.
_HINT_CHARS = 4
_MIN_HIDDEN_CHARS = 8


def keys_names_for_model(model: str) -> tuple[str, ...]:
    """The settings file names to look *model*'s key up under."""
    lowered = model.lower()
    for fragment, names in _MODEL_FAMILY_KEYS_NAMES:
        if fragment in lowered:
            return names
    return ()


def env_var_for_model(model: str) -> Optional[str]:
    """The variable *model*'s client reads its key from, if Audify knows it."""
    names = keys_names_for_model(model)
    return KEYS_NAME_TO_ENV_VAR[names[0]] if names else None


def load_api_keys_to_env() -> None:
    """Export each key in the settings file under the variable its client reads.

    A variable already exported wins, so a shell can override the file. Only
    the key's variable is written; nothing here logs a value.
    """
    from_file = constants.keys_config()
    for keys_name, env_var in KEYS_NAME_TO_ENV_VAR.items():
        value = from_file.get(keys_name)
        if value and not os.getenv(env_var):
            os.environ[env_var] = value


def key_hint(key: str) -> str:
    """Describe *key* for a log line without revealing it.

    Real provider keys are long, so "ending ...03a1" is enough to tell two
    apart. A key too short to keep most of it hidden is reported as
    "redacted" instead.
    """
    if len(key) < _HINT_CHARS + _MIN_HIDDEN_CHARS:
        return "redacted"
    return f"ending ...{key[-_HINT_CHARS:]}"


class APIKeyManager:
    """Manages API keys for commercial API services."""

    def __init__(self, keys_file: Optional[str | Path] = None):
        """
        Initialize API key manager.

        Args:
            keys_file: Path to the .keys file. If None, uses the file the rest
                of audify reads (``AUDIFY_KEYS_FILE``, else the one next to the
                package), so there is one keys file per run and not two.
        """
        if keys_file is None:
            keys_file = constants.keys_file()

        self.keys_file = Path(keys_file)
        self._keys: Dict[str, str] = {}
        self._warned: set[str] = set()
        self._load_keys()

    def _load_keys(self) -> None:
        """Load API keys from the .keys file."""
        if not self.keys_file.exists():
            logger.warning(f"API keys file not found: {self.keys_file}")
            logger.info(
                "Create a .keys file in the project root with format: "
                "API_NAME=api_key"
            )
            return

        try:
            self._keys = constants.read_keys_file(self.keys_file)
            logger.info(f"Loaded {len(self._keys)} API keys from {self.keys_file}")
        except OSError as e:
            logger.error(f"Error loading API keys from {self.keys_file}: {e}")

    def get_key(self, api_name: str) -> Optional[str]:
        """
        Get API key for a specific service.

        Args:
            api_name: Name of the API service (case-insensitive)

        Returns:
            API key if found, None otherwise
        """
        # Try environment variable first
        env_var = f"{api_name.upper()}_API_KEY"
        env_key = os.getenv(env_var)
        if env_key:
            file_key = self._keys.get(api_name.upper()) or self._keys.get(env_var)
            if file_key and file_key != env_key and env_var not in self._warned:
                self._warned.add(env_var)
                logger.warning(
                    f"{env_var} from the environment ({key_hint(env_key)}) "
                    f"overrides a different key in {self.keys_file} "
                    f"({key_hint(file_key)})."
                )
            return env_key

        # Fall back to .keys file
        return self._keys.get(api_name.upper())


# The manager for the settings file in force. AUDIFY_KEYS_FILE can be set
# after audify is imported (a test suite does), so the manager is rebuilt when
# the file it read is no longer the one named.
_key_manager: Optional[APIKeyManager] = None


def get_key_manager() -> APIKeyManager:
    """Get or create the key manager for the settings file in force."""
    global _key_manager
    wanted = constants.keys_file()
    if _key_manager is None or _key_manager.keys_file != wanted:
        _key_manager = APIKeyManager(wanted)
    return _key_manager


def get_api_key(api_name: str) -> Optional[str]:
    """
    Convenience function to get an API key.

    Args:
        api_name: Name of the API service

    Returns:
        API key if found, None otherwise
    """
    return get_key_manager().get_key(api_name)
