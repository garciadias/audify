"""Tests for the Item identity factory."""

from audify.library.identity import ItemIdentity, item_identity
from audify.library.metadata import BookMetadata
from audify.library.rendition import apply_rendition, translation_target


def _rendition(task: str, translate_to: str | None = None):
    return apply_rendition(
        BookMetadata(title="The Book", authors=["Ann Author"], language="en"),
        task=task,
        requires_llm=True,
        translate_to=translate_to,
    )


def test_identity_records_the_rendition_kind_never_the_task_name():
    """A Book rendition is always recorded as "book", whichever task made it."""
    for task in ("audiobook", "direct"):
        identity = item_identity("v1:abc", _rendition(task))
        assert identity == ItemIdentity("v1:abc", "book", None)


def test_a_derived_work_is_its_own_kind():
    identity = item_identity("v1:abc", _rendition("podcast"))
    assert identity == ItemIdentity("v1:abc", "podcast", None)


def test_identity_and_folder_agree_on_the_translation_target():
    translated = _rendition("audiobook", translate_to="pt")
    identity = item_identity("v1:abc", translated)
    assert identity is not None
    assert identity.language == "pt"
    assert translated.folder_title.endswith("[pt]")

    # The run read and spoke the same language, so translation_target gave
    # the rendition None and both read that one answer.
    same = _rendition("audiobook", translate_to=translation_target("en", "en"))
    identity = item_identity("v1:abc", same)
    assert identity is not None
    assert identity.language is None
    assert not same.folder_title.endswith("[en]")


def test_without_a_book_key_there_is_no_identity():
    assert item_identity(None, _rendition("audiobook")) is None
    assert item_identity("", _rendition("audiobook")) is None


def test_a_manifest_without_a_kind_is_read_as_a_book_rendition():
    """Audify always writes the kind; a manifest without one predates it."""
    assert ItemIdentity.from_json({"book_key": "v1:abc"}) == ItemIdentity(
        "v1:abc", "book", None
    )
    assert ItemIdentity.from_json(ItemIdentity("v1:abc", "podcast").to_json()) == (
        ItemIdentity("v1:abc", "podcast", None)
    )
