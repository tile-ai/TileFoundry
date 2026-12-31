# RUN: roundtrip %s:ShapeMetadata
# RUN: tilefoundry analyze %s:ShapeMetadata --dim runtime_shape=3 | filecheck %s --check-prefix=METADATA
# RUN: evaluate %s:ShapeMetadata %s:ShapeMetadataReference --dim runtime_shape=3
# RUN: tilefoundry analyze %s:ShapeElementPaths --dim runtime_shape=3 | filecheck %s --check-prefix=ELEMENT
# RUN: evaluate %s:ShapeElementPaths %s:ShapeElementReference --dim runtime_shape=3

# METADATA: tf.shape_of(x)  # Tensor[(2,), "i64", "umat"]{{$}}
# METADATA: tf.rank(x)  # Tensor[(), "i64", "umat"]{{$}}
# ELEMENT: ) -> Tensor[(), "i64", "umat"]:

"""Shape metadata read from a runtime-shaped tensor: the whole shape, its rank, one element."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry.target import cpu

_S = DimVar("runtime_shape", 1, 8)


@module(entry="shape_metadata", target=cpu.Target())
class ShapeMetadata:
    @func
    def shape_metadata(x: Tensor[(_S, 4), "f32"]):
        return (tf.shape_of(x), tf.rank(x))


@module(entry="shape_element_paths", target=cpu.Target())
class ShapeElementPaths:
    @func
    def shape_element_paths(x: Tensor[(_S, 4), "f32"]):
        return tf.shape_of(x)[1]


@module(entry="run", target=cpu.Target())
class ShapeMetadataReference:
    @func
    def run(x: Tensor[(_S, 4), "f32"]):
        return (tf.stack((3, 4), axis=0), 2)


@module(entry="run", target=cpu.Target())
class ShapeElementReference:
    @func
    def run(x: Tensor[(_S, 4), "f32"]):
        return 4
