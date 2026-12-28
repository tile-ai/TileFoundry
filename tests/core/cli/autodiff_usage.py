# RUN: not tilefoundry autodiff %s 2>&1 | filecheck %s
# CHECK: tilefoundry autodiff: error: the following arguments are required: --wrt

"""Autodiff requires a differentiation target."""
