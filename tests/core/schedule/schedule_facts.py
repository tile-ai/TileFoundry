# RUN: tilefoundry schedule facts --target cpu %t.facts | filecheck %s --check-prefix=QUIET --allow-empty
# RUN: diff %t.facts tests/core/schedule/Inputs/cpu.facts.txt
# QUIET-NOT: {{.}}

"""The CPU schedule facts match the published text."""
