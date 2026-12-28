"""The public target registry treats a provider class reload as idempotent."""

import pytest

from tilefoundry import target


def _provider_target(module_name: str, provider_name: str, registered_name: str):
    return type(
        provider_name,
        (target.Target,),
        {
            "__module__": module_name,
            "__qualname__": provider_name,
            "name": registered_name,
        },
    )


def test_target_reload_registration_idempotent() -> None:
    registered_name = "tests.core.target.reload"
    first = _provider_target("tests.providers.reload", "ReloadTarget", registered_name)
    second = _provider_target("tests.providers.reload", "ReloadTarget", registered_name)

    assert target.register(first) is first
    assert target.register(second) is second
    assert target.registered()[registered_name] is first
    assert isinstance(second(), target.Target)
    assert {"cpu"} <= target.registered().keys()
    with pytest.raises(TypeError):
        target.registered()["tests.core.target.mutation"] = target.Target
