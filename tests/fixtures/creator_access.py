"""Scan source for what the QA graph uses on the creator.

Two tests read the same thing out of ``audify/qa/``: that no node reaches for
a creator private (``tests/test_qa_graph.py``) and that every member a node
reads without a default is declared in the Protocol
(``tests/test_qa_creator_protocol.py``). Both need the same walk, so it lives
here once.
"""

import ast
from typing import NamedTuple


class CreatorUse(NamedTuple):
    """One place the source touches the creator.

    Fields:
        lineno: line in the scanned source.
        attribute: the member name.
        has_default: the member was read through ``getattr`` with a default,
            so a creator without it still runs. Those are the optional part
            of the interface.
    """

    lineno: int
    attribute: str
    has_default: bool


def is_private_name(name: str) -> bool:
    """True for an underscore name that is creator state, so not a dunder.

    ``creator.__dict__`` is Python's own protocol, not the creator's
    internals, and the QA nodes read it deliberately.
    """
    return name.startswith("_") and not (
        name.startswith("__") and name.endswith("__")
    )


def creator_uses(source: str) -> list[CreatorUse]:
    """Every creator member *source* reads or sets, in line order.

    Covers the shapes the nodes use: a direct ``creator.thing``, an alias
    bound from ``state["creator"]`` under any name, and
    ``getattr(creator, "thing")`` with or without a default.
    """
    tree = ast.parse(source)

    def is_state_creator(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and node.slice.value == "creator"
        )

    aliases = {"creator"}

    def is_creator(node: ast.AST) -> bool:
        return is_state_creator(node) or (
            isinstance(node, ast.Name) and node.id in aliases
        )

    # Aliases can chain (``c = state["creator"]``, then ``d = c``), so grow
    # the set until it stops changing instead of assuming source order.
    while True:
        before = set(aliases)
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            value: ast.expr | None = None
            if isinstance(node, ast.Assign):
                targets, value = list(node.targets), node.value
            elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
                targets, value = [node.target], node.value
            if value is not None and is_creator(value):
                aliases.update(t.id for t in targets if isinstance(t, ast.Name))
        if aliases == before:
            break

    uses: list[CreatorUse] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if is_creator(node.value):
                uses.append(CreatorUse(node.lineno, node.attr, False))
        elif isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Name)
                and func.id == "getattr"
                and len(node.args) >= 2
                and is_creator(node.args[0])
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            ):
                uses.append(
                    CreatorUse(
                        node.lineno, node.args[1].value, len(node.args) >= 3
                    )
                )
    return sorted(uses)
