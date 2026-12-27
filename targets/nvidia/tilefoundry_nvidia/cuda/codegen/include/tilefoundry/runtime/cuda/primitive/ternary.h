/// Selection under a boolean condition, shared by pointwise operations.
#pragma once

struct select_op {
    template <class T> __device__ T operator()(bool c, T a, T b) const {
        return c ? a : b;
    }
};
