# RUN: tilefoundry schedule facts --target apple.m2_pro.ane %t.facts | filecheck %s --check-prefix=QUIET --allow-empty
# RUN: diff %t.facts tests/apple/ane/schedule/Inputs/ane.facts.txt
# QUIET-NOT: {{.}}

"""The ANE schedule facts match the published text."""
