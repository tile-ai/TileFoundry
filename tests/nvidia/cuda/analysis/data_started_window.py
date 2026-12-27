# RUN: analyze %s:DataStart.probe --cli-source %s:DataStart.probe | filecheck %s --check-prefix=CASE0
# RUN: analyze %s:MeshStart.probe --cli-source %s:MeshStart.probe | filecheck %s --check-prefix=CASE1

# CASE0: "allocation_over_bound": [],
# CASE0: "functions": [
# CASE0: {
# CASE0: "function_records": {
# CASE0: "memory": {
# CASE0: "footprint": {
# CASE0: "buffers": {
# CASE0: "x": {
# CASE0: "gmem": {
# CASE0: "logical": 256,
# CASE0: }
# CASE0: }
# CASE0: },
# CASE0: "precision": "upper_bound"
# CASE0: },
# CASE0: "peaks": [
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "gmem",
# CASE0-NEXT: "peak_bytes": 3104,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "rmem",
# CASE0-NEXT: "peak_bytes": 8,
# CASE0: },
# CASE0: {
# CASE0-NOT: "memory_level":
# CASE0: "memory_level": "smem",
# CASE0-NEXT: "peak_bytes": 256,
# CASE0: }
# CASE0-NOT: "memory_level":
# CASE0: ],
# CASE0: "traffic": {
# CASE0: "gmem": {
# CASE0: "per_unit": [
# CASE0: {
# CASE0: "read": 520,
# CASE0: }
# CASE0: ],
# CASE0: "total": {
# CASE0: "read": 2080,
# CASE0: }
# CASE0: },
# CASE0: }
# CASE0: },
# CASE0: },
# CASE0: }
# CASE0: ],

# CASE1: "allocation_over_bound": [],
# CASE1: "functions": [
# CASE1: {
# CASE1: "function_records": {
# CASE1: "memory": {
# CASE1: "footprint": {
# CASE1: "buffers": {
# CASE1: "x": {
# CASE1: "gmem": {
# CASE1: "logical": 1024,
# CASE1: }
# CASE1: }
# CASE1: },
# CASE1: "precision": "exact"
# CASE1: },
# CASE1: "peaks": [
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "gmem",
# CASE1-NEXT: "peak_bytes": 3104,
# CASE1: },
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "rmem",
# CASE1-NEXT: "peak_bytes": 0,
# CASE1: },
# CASE1: {
# CASE1-NOT: "memory_level":
# CASE1: "memory_level": "smem",
# CASE1-NEXT: "peak_bytes": 256,
# CASE1: }
# CASE1-NOT: "memory_level":
# CASE1: ],
# CASE1: "traffic": {
# CASE1: "gmem": {
# CASE1: "per_unit": [
# CASE1: {
# CASE1: "read": 512,
# CASE1: }
# CASE1: ],
# CASE1: "total": {
# CASE1: "read": 2048,
# CASE1: }
# CASE1: },
# CASE1: }
# CASE1: },
# CASE1: },
# CASE1: }
# CASE1: ],

"""Minimal: a CTA reads a window whose start is a value loaded from a tensor."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

N, W, D, C = 64, 8, 16, 4


@module(
    entry="probe",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", C),),
)
class DataStart:
    @func
    def probe(x: Tensor[(N, D), "bf16"], starts: Tensor[(C,), "i64"]) -> Tensor[(C, W, D), "bf16"]:
        with Mesh(("cta",), layout=(C,), names=("c",)) as cta:
            start = tf.reshard(tf.reshape(starts[cta.c : cta.c + 1], new_shape=()), (), "rmem")
            tile = tf.reshard(x[start : start + W, :], (W, D), "smem")
            out = tf.zeros(Tensor[(C, W, D), "bf16"])
            back = tf.reshard(tf.reshape(tile, new_shape=(1, W, D)), (1, W, D), "gmem")
            return tf.insert_slice(out, back, (cta.c, 0, 0))


@module(
    entry="probe",
    target=cuda.Target("nvidia.h200_sxm"),
    topologies=(Topology("cta", C),),
)
class MeshStart:
    @func
    def probe(x: Tensor[(N, D), "bf16"], starts: Tensor[(C,), "i64"]) -> Tensor[(C, W, D), "bf16"]:
        with Mesh(("cta",), layout=(C,), names=("c",)) as cta:
            tile = tf.reshard(x[cta.c * W : cta.c * W + W, :], (W, D), "smem")
            out = tf.zeros(Tensor[(C, W, D), "bf16"])
            back = tf.reshard(tf.reshape(tile, new_shape=(1, W, D)), (1, W, D), "gmem")
            return tf.insert_slice(out, back, (cta.c, 0, 0))
