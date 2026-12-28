"""Schedule facts agree with the canonical text for this target."""

from pathlib import Path


def test_facts_match_golden(tf, tmp_path):
    out = tmp_path / "facts.txt"
    result = tf("schedule", "facts", "--target", "apple.m2_pro.gpu", str(out))
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")
    assert out.read_text() == (Path(__file__).with_name("Inputs") / "metal.facts.txt").read_text()
