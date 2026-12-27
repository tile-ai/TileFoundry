"""Bound FileCheck exclusions before positive matches and through the full input tail."""


from filecheck import finput, matcher, options, parser


def check(arguments, text):
    """Run the pinned matcher without including positive matches in CHECK-NOT ranges."""
    class Matcher(matcher.Matcher):
        def _pre_check(self, op):
            self._first_positive = None
            super()._pre_check(op)

        def capture_results(self, match, capture, op):
            if self._first_positive is None:
                self._first_positive = match.start()
            super().capture_results(match, capture, op)

        def _post_check(self, op):
            self._bound_positive = op.name in {"CHECK", "NEXT", "SAME", "COUNT"}
            if op.name == "NOT":
                return
            if op.prefix == "SYNTH" and op.name == "NOP":
                self.file.range.start = len(self.file.content)
            try:
                super()._post_check(op)
            finally:
                self._bound_positive = False

        def check_not(self, op, search_range):
            if getattr(self, "_bound_positive", False) and self._first_positive is not None:
                search_range = finput.InputRange(search_range.start, self._first_positive)
            super().check_not(op, search_range)

    opts = options.parse_argv_options(["filecheck", *arguments])
    input_ = finput.FInput.from_opts(opts) if opts.input_file != "-" else finput.FInput("<pipe>", text)
    return Matcher(opts, input_, parser.Parser.from_opts(opts)).run()
