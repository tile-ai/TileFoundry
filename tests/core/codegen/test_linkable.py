"""A linkable module contributes its complete source to the project."""

from types import SimpleNamespace

from tilefoundry import codegen


def test_module_links_source() -> None:
    source = "#include <one.h>\n"
    module = codegen.LinkableModule(target="cpu", language="cpp", preamble=source)
    written = {}
    project = SimpleNamespace(sources=written, add_source=written.__setitem__)
    module.link(project)
    assert written == {"cpu_0.cpp": source}
