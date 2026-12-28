"""A translation unit is assembled from its functions, in one place."""

from __future__ import annotations

from tilefoundry import codegen


def _linkable_function(name: str) -> codegen.LinkableFunction:
    return codegen.LinkableFunction(
        name=name,
        declaration=f"void {name}(int);",
        definition=f"void {name}(int x) {{ {name}_body(x); }}",
    )


def test_unit_orders_declarations_before_definitions() -> None:
    unit = codegen.LinkableModule(
        target="cuda",
        language="cu",
        preamble="#include <one.h>",
        functions=(_linkable_function("first"), _linkable_function("second")),
    )
    written = [
        unit.source.index(text)
        for text in (
            "#include <one.h>",
            "void first(int);",
            "void second(int);",
            "first_body",
            "second_body",
        )
    ]
    assert written == sorted(written)
