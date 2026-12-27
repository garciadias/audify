"""
Shared file and path utilities for common file operations.

This module provides utilities for path validation, directory creation,
and other file operations that are repeated across modules.
"""

import re


class PathManager:
    """Utility class for common path and file operations."""

    @staticmethod
    def clean_file_name(file_name: str) -> str:
        """
        Clean a file_name by removing or replacing invalid characters.

        Args:
            file_name: Original file_name

        Returns:
            Cleaned file_name safe for filesystem use
        """
        # Replace spaces with underscores
        cleaned = file_name.lower().replace(" ", "_")

        # Replace multiple underscores with single underscore
        cleaned = re.sub(r"_+", "_", cleaned)

        # Remove leading and trailing underscores
        cleaned = cleaned.strip("_")

        # Replace accented characters with simple equivalents
        replacements = {
            "àáâãäå": "a",
            "èéêë": "e",
            "ìíîï": "i",
            "òóôõö": "o",
            "ùúûü": "u",
            "ñ": "n",
            "ç": "c",
        }

        for accented, simple in replacements.items():
            for char in accented:
                cleaned = cleaned.replace(char, simple)

        # Remove special characters, keep only alphanumeric and underscores
        cleaned = re.sub(r"[^a-z0-9_]", "", cleaned)

        # Remove leading and trailing underscores again
        cleaned = cleaned.strip("_")

        return cleaned
