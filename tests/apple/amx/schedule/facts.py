# RUN: tilefoundry schedule facts --target apple.m2_pro %t
# RUN: diff %t tests/apple/amx/schedule/Inputs/amx.facts.txt
