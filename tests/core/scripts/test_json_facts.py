"""Select JSON subtrees using RFC 6901 coordinates, without application-specific keys."""

import json

import pytest

from tests.common import json_facts


@pytest.mark.parametrize(
    "document,pointer,expected",
    [
        ({"foo": ["bar", "baz"]}, "/foo/0", "bar"),
        ({"foo": ["bar", "baz"]}, "/foo", '$ length = 2\n$[0] = "bar"\n$[1] = "baz"\n'),
        ({"": 0}, "/", "$ = 0\n"),
        ({"a/b": 1}, "/a~1b", "$ = 1\n"),
        ({"m~n": 8}, "/m~0n", "$ = 8\n"),
        ({"~1": "literal"}, "/~01", "literal"),
        (7, "", "$ = 7\n"),
        ({"a": {"x": True}}, "/a", '$ keys = ["x"]\n$.x = true\n'),
        ({"a": "line one\nline two\n"}, "/a", "line one\nline two\n"),
    ],
)
def test_json_pointer(tmp_path, document, pointer, expected):
    path = tmp_path / "document.json"
    path.write_text(json.dumps(document))
    assert json_facts(str(path), key=pointer) == expected


@pytest.mark.parametrize(
    "document,pointer,error",
    [
        ({"source": "text"}, "source", ValueError),
        ({"a": 1}, "/missing", KeyError),
        ({"a": 1}, "/a~2", ValueError),
        ({"a": 1}, "/a~", ValueError),
        ([1], "/1", IndexError),
        ([1], "/01", KeyError),
        ([1], "/-1", KeyError),
        ([1], "/-", KeyError),
        (1, "/a", TypeError),
    ],
)
def test_json_pointer_errors(tmp_path, document, pointer, error):
    path = tmp_path / "document.json"
    path.write_text(json.dumps(document))
    with pytest.raises(error):
        json_facts(str(path), key=pointer)
