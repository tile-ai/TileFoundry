"""Small report projections used by analysis unit tests."""


def _footprint_bytes(memory: dict, name: str) -> int:
    return memory["footprint"]["buffers"][name]["gmem"]["logical"]


def _working_set_bytes(memory: dict) -> int:
    return sum(
        level["logical"]
        for levels in memory["footprint"]["buffers"].values()
        for level in levels.values()
    )


def _reuse_conclusions(memory: dict) -> list[dict]:
    fields = ("buffer", "time", "space", "holds_bytes", "reuse_bytes", "fits")
    return [{field: row[field] for field in fields} for row in memory["reuse_windows"]]
