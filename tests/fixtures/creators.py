"""Builders for creators under test.

An :class:`~audify.audiobook_creator.AudiobookCreator` built with
``object.__new__`` skips its constructor, so every test had to declare its own
subset of attributes and the constructor contract went untested: adding a
required attribute broke nothing, removing one broke nothing either. That is
also what pushed ``getattr(self, "x", default)`` into production, where a real
run with an unset attribute narrates with a default instead of failing.

:func:`make_creator` calls the real constructor instead. Construction is cheap
and offline: the reader is a real reader over a tiny document under the test's
own temporary directory, the LLM client is a double installed at the module
boundary before the constructor can use it, and the TTS configuration stays
lazy exactly as in production.
"""

import inspect
import tempfile
from pathlib import Path
from typing import Any, Optional, Union
from unittest.mock import MagicMock, Mock, patch

from audify.audiobook_creator import AudiobookCreator
from tests.fixtures.books import Chapter, make_epub

# Which keywords go to the constructor; everything else is set on the finished
# object, which is how a test says "this run had already got that far".
_INIT_KEYWORDS = frozenset(
    inspect.signature(AudiobookCreator.__init__).parameters
) - {"self", "path"}

DEFAULT_CHAPTER = Chapter(
    title="One",
    content="<h1>One</h1><p>A sentence of chapter text.</p>",
    file_name="one.xhtml",
)


def stub_creator(work_folder: Optional[Union[str, Path]] = None) -> Mock:
    """A stand-in for the creator an entry point drives.

    The CLI moves the run's log into the folder the creator named as soon as
    the creator exists, so a stand-in needs a real directory there: a bare
    ``Mock`` answers that attribute with another mock, which is not a path.
    """
    creator = Mock()
    if work_folder is None:
        work_folder = tempfile.mkdtemp(prefix="audify-stub-work-")
    folder = Path(work_folder)
    folder.mkdir(parents=True, exist_ok=True)
    creator.audiobook_path = folder
    return creator


def tiny_epub(tmp_path: Union[str, Path], **kwargs: Any) -> Path:
    """The one chapter EPUB a creator is built over when no source is given."""
    kwargs.setdefault("title", "Test Book")
    kwargs.setdefault("language", "en")
    kwargs.setdefault("authors", ["Test Author"])
    kwargs.setdefault("chapters", [DEFAULT_CHAPTER])
    return make_epub(Path(tmp_path) / "source.epub", **kwargs)


def make_creator(
    tmp_path: Union[str, Path],
    *,
    cls: type = AudiobookCreator,
    source: Optional[Union[str, Path]] = None,
    llm_client: Any = None,
    tts_config: Any = None,
    **overrides: Any,
) -> Any:
    """Build *cls* through its real constructor.

    Args:
        tmp_path: the test's temporary directory; the source document, the
            output tree and the temporary directory all live under it.
        cls: AudiobookCreator or one of its subclasses.
        source: an existing EPUB or PDF. Defaults to :func:`tiny_epub`.
        llm_client: the double that replaces LLMClient for the whole
            construction, so no run reaches a real endpoint. Defaults to a
            MagicMock.
        tts_config: pre-resolve the TTS configuration the provider would be
            asked for, instead of letting the first synthesis build it.
        **overrides: constructor keywords go to the constructor; every other
            name is set on the finished creator as an attribute, and must be
            one the creator already has, so a misspelled keyword is refused
            instead of becoming a stray attribute.

    The constructor leaves the library root unset unless a test asks for one,
    because a run that publishes also enriches its metadata from the public
    catalogues. Tests that want the enrichment path set ``library_root``
    themselves and control the catalogue lookup.

    Raises:
        TypeError: an override is neither a constructor keyword nor an
            attribute the finished creator has, so the test would have
            configured nothing.
    """
    tmp_path = Path(tmp_path)
    kwargs: dict[str, Any] = {
        "output_dir": tmp_path / "output",
        "confirm": False,
    }
    attributes: dict[str, Any] = {}
    for name, value in overrides.items():
        if name in _INIT_KEYWORDS:
            kwargs[name] = value
        else:
            attributes[name] = value

    path = Path(source) if source is not None else tiny_epub(tmp_path)
    with patch(
        "audify.audiobook_creator.LLMClient",
        return_value=MagicMock() if llm_client is None else llm_client,
    ):
        creator = cls(path=path, **kwargs)

    if tts_config is not None:
        creator._tts_config = tts_config
    for name, value in attributes.items():
        if not hasattr(creator, name):
            raise TypeError(
                f"{cls.__name__} has no attribute {name!r}: it is neither a "
                "constructor keyword nor state the creator sets up itself"
            )
        setattr(creator, name, value)
    return creator
