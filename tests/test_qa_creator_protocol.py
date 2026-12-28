"""The QA graph's creator interface is declared, not just described.

``audify/qa/creator.py`` declares :class:`QaCreator`, the members the graph
and its nodes read or set on the creator without a default. These tests keep
the declaration and the nodes in step in both directions: a node that starts
reading an undeclared member fails, and a member nobody reads any more fails
too, so the Protocol cannot quietly grow stale.

mypy does the rest: ``audify/qa/state.py`` types the state's ``creator``
field as the Protocol, so every node body is checked against it, and the two
entry points that call ``run_graph`` are checked for satisfying it.
"""

from pathlib import Path

from typing_extensions import get_protocol_members

from audify import qa as qa_package
from audify.audiobook_creator import DirectoryAudiobookCreator
from audify.qa.creator import QaCreator
from tests.fixtures.creator_access import creator_uses
from tests.fixtures.creators import make_creator


def _qa_modules() -> list[Path]:
    """Every module of the QA package, the Protocol's own module aside."""
    qa_root = Path(qa_package.__file__).parent
    modules = sorted(
        path for path in qa_root.rglob("*.py") if path.name != "creator.py"
    )
    # Guard against a vacuous pass if the package ever moves.
    assert len(modules) > 5, f"no QA modules found under {qa_root}"
    return modules


def _required_members() -> dict[str, list[str]]:
    """Member the nodes read without a default, to where they read it."""
    qa_root = Path(qa_package.__file__).parent
    required: dict[str, list[str]] = {}
    for module in _qa_modules():
        source = module.read_text(encoding="utf-8")
        for use in creator_uses(source):
            if use.has_default or use.attribute.startswith("__"):
                continue
            where = f"{module.relative_to(qa_root)}:{use.lineno}"
            required.setdefault(use.attribute, []).append(where)
    return required


def test_the_protocol_declares_what_the_nodes_require():
    """Every member read without a default is declared, and nothing else.

    A node reading an undeclared member is the regression this catches: the
    graph would then only work with a creator that happens to have it, which
    is the state the Protocol replaced.
    """
    declared = set(get_protocol_members(QaCreator))
    required = _required_members()

    undeclared = {
        name: places for name, places in required.items() if name not in declared
    }
    assert not undeclared, (
        "QA modules read creator members the Protocol does not declare; "
        "add them to audify/qa/creator.py or read them through getattr with "
        f"a default: {undeclared}"
    )

    unread = declared - set(required)
    assert not unread, (
        "audify/qa/creator.py declares members no QA module reads any more; "
        f"delete them: {sorted(unread)}"
    )


def test_the_interface_is_the_eighteen_members_the_graph_drives():
    """Pin the size of the creator surface the graph depends on.

    Not a value in itself; it is here so that widening the interface is a
    deliberate edit to this number rather than a side effect of a node
    reaching for one more attribute.
    """
    assert len(get_protocol_members(QaCreator)) == 18


def test_a_real_creator_satisfies_the_interface(tmp_path):
    """``AudiobookCreator`` is what the two entry points pass to the graph."""
    creator: QaCreator = make_creator(tmp_path)
    assert isinstance(creator, QaCreator)


def test_the_directory_creator_is_not_driven_by_the_graph():
    """``DirectoryAudiobookCreator`` deliberately does not satisfy it.

    A directory run has no single reader, no chapter selection and no per
    chapter script generation; it builds one creator per file and narrates
    through its own path. The interface is not widened to fit it, so this
    records which members it lacks rather than asking it to grow them.
    """
    missing = sorted(
        name
        for name in get_protocol_members(QaCreator)
        if not hasattr(DirectoryAudiobookCreator, name)
    )
    assert "reader" in missing
    assert "generate_audiobook_script" in missing


def test_a_real_creator_has_every_declared_member(tmp_path):
    """Name the missing member, rather than only that the whole check failed.

    ``isinstance`` above answers yes or no; this reports which member a
    rename or a deletion took away, which is what the next reader needs.
    """
    creator = make_creator(tmp_path)
    missing = sorted(
        name for name in get_protocol_members(QaCreator) if not hasattr(creator, name)
    )
    assert not missing, (
        f"AudiobookCreator is missing {missing}, so the QA graph cannot "
        "drive it; promote the member or stop reading it in the nodes"
    )
