# RUN: tilefoundry schedule facts --target apple.m2_pro.gpu %t
# RUN: diff %t tests/apple/metal/schedule/Inputs/metal.facts.txt
