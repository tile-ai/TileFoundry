"""The viewer's detail payload names instance-call inputs."""

from pathlib import Path

from tilefoundry import cli
from tilefoundry.inspection import viewer


def test_instance_calls_name_index_and_argument_ports():
    source = Path(__file__).with_name("viewer_regions.py")
    module = cli.load_authored_ir(f"{source}:InstanceCalls")
    builder = viewer.Builder(module, collapsed=set())
    builder.build()

    details = {
        ref.kind: viewer.format_detail(visual_id, builder.index.get(visual_id))
        for visual_id, ref in builder.index.entries.items()
        if ref.kind in {"child", "layers.*"}
    }

    assert {name: [param["name"] for param in detail["params"]] for name, detail in details.items()} == {
        "child": ["x"],
        "layers.*": ["index", "x"],
    }
