# RUN: roundtrip %s:ScanCopy | filecheck %s --check-prefix=SCAN
# RUN: roundtrip %s:NestedScanCopy | filecheck %s --check-prefix=NESTED
# RUN: as_script %s:SequentialScanCopy > %t.sequential.py
# RUN: as_script %t.sequential.py:SequentialScanCopy > %t.printed.py
# RUN: diff %t.sequential.py %t.printed.py
# RUN: filecheck %s --check-prefix=SEQUENTIAL --input-file %t.sequential.py
# RUN: evaluate %t.sequential.py:SequentialScanCopy %s:Reference

# SCAN: x[row, :]
# NESTED: for row in tf.tile(4, 2):
# NESTED-NEXT: for col in tf.tile(4, 2):
# NESTED: x[row, col]
# NESTED: out = out
# NESTED: return out
# SEQUENTIAL: x[row, :]

"""Authored tile-window syntax shared by parser and printer tests."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="scan_copy", target=cpu.Target())
class ScanCopy:
    @func
    def scan_copy(x: Tensor[(4, 4), "f32"]):
        out = tf.zeros(Tensor[(4, 4), "f32"])
        for row in tf.tile(4, 2):
            out = tf.insert_slice(out, x[row, :], (row, 0))
        return out


@module(entry="nested_scan_copy", target=cpu.Target())
class NestedScanCopy:
    @func
    def nested_scan_copy(x: Tensor[(4, 4), "f32"]):
        out = tf.zeros(Tensor[(4, 4), "f32"])
        for row in tf.tile(4, 2):
            for col in tf.tile(4, 2):
                out = tf.insert_slice(out, x[row, col], (row, col))
        return out


@module(entry="sequential_scan_copy", target=cpu.Target())
class SequentialScanCopy:
    @func
    def sequential_scan_copy(x: Tensor[(4, 4), "f32"]):
        out = tf.zeros(Tensor[(4, 4), "f32"])
        for row in tf.tile(4, 2):
            out = tf.insert_slice(out, x[row, :] + 1.0, (row, 0))
        for row in tf.tile(4, 2):
            out = tf.insert_slice(out, out[row, :] * 2.0, (row, 0))
        return out


@module(entry="run", target=cpu.Target())
class Reference:
    @func
    def run(x: Tensor[(4, 4), "f32"]):
        return (x + 1.0) * 2.0
