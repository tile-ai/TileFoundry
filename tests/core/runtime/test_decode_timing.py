"""Decode timings measured around sampled generation steps."""

from tilefoundry.orchestrator.causal_lm import generation


def test_decode_times_sampled_steps(monkeypatch):
    """The warm sample and detokenization sit outside the reported interval."""
    events = []
    timestamps = iter((10.0, 13.5))

    class Tokenizer:
        def encode(self, _prompt):
            return [7]

        def decode(self, ids):
            events.append("decode")
            return str(list(ids))

    class Model:
        def init_caches(self, device=None):
            return ()

        def prepare_inputs_for_generation(self, input_ids, step, caches, device=None):
            return input_ids[step], caches

        def forward(self, *_args):
            return object(), ()

        def append_cache(self, caches, fresh):
            return caches

    def sample(_logits):
        events.append("sample")
        return 1

    def clock():
        events.append("clock")
        return next(timestamps)

    monkeypatch.setattr(generation, "perf_counter", clock)
    decoded = generation.decode(
        Model(), Tokenizer(), "prompt", max_new=1, sampler=sample, device="cpu"
    )

    assert events == ["sample", "clock", "sample", "clock", "decode"]
    assert decoded.seconds == 3.5
    assert decoded.tokens == 1
    assert decoded.prompt_steps == 1
