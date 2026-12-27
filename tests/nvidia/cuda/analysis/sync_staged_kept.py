# REQUIRES: sm89
# RUN: execute %s:Sm89RowsAhead %s:ReferenceRowsAhead
# RUN: execute %s:Sm89HalfOfFourWarps %s:ReferenceHalfOfFourWarps
# RUN: execute %s:Sm89WrittenAfterCopy %s:ReferenceWrittenAfterCopy
# RUN: execute %s:Sm89SharedSeed %s:ReferenceSharedSeed
# RUN: execute %s:Sm89TwoCopiesOneRing %s:ReferenceTwoCopiesOneRing
# RUN: execute %s:Sm89WrittenBeforeCopy %s:ReferenceWrittenBeforeCopy
# RUN: emit %s:CopyInInnerLoop | filecheck %s --check-prefix=INDEX
# RUN: lower %s:CopyInInnerLoop | filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines
# RUN: lower %s:HalfOfFourWarps | filecheck %s --check-prefix=SYNC1 --strict-whitespace --match-full-lines
# RUN: lower %s:ReadInSlice | filecheck %s --check-prefix=SYNC2 --strict-whitespace --match-full-lines
# RUN: lower %s:RowsAhead | filecheck %s --check-prefix=SYNC3 --strict-whitespace --match-full-lines
# RUN: lower %s:SharedSeed | filecheck %s --check-prefix=SYNC4 --strict-whitespace --match-full-lines
# RUN: lower %s:SourceInLoop | filecheck %s --check-prefix=SYNC5 --strict-whitespace --match-full-lines
# RUN: lower %s:TwoCopiesOneRing | filecheck %s --check-prefix=SYNC6 --strict-whitespace --match-full-lines
# RUN: lower %s:TwoWarps | filecheck %s --check-prefix=SYNC7 --strict-whitespace --match-full-lines
# RUN: lower %s:WrittenAfterCopy | filecheck %s --check-prefix=SYNC8 --strict-whitespace --match-full-lines
# RUN: lower %s:WrittenBeforeCopy | filecheck %s --check-prefix=SYNC9 --strict-whitespace --match-full-lines
# RUN: lower %s:WrittenSource | filecheck %s --check-prefix=SYNC10 --strict-whitespace --match-full-lines

# INDEX: ring_stages_{{[0-9]+}}[(i_{{[0-9]+}} % 3)]

# SYNC0-NOT:{{.*}}T.copy_async({{.*}}
# SYNC0-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}
# SYNC0:    def rows({{.*}}
# SYNC0:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                for i in range(0, 4, 1):
# SYNC0:                    with [[MESH0]][:1] as scope_1:
# SYNC0:                        for _ in range(0, 2, 1):
# SYNC0:                            T.cp_async_wait(n=0)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                            T.copy_async({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.cp_async_commit()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.cp_async_wait(n=0)
# SYNC0-NOT:{{.*}}T.copy_async({{.*}}
# SYNC0-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}

# SYNC1:    def rows({{.*}}
# SYNC1:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC1:            with Mesh((Topology("thread", 128),), layout=(128,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1:                with [[MESH0]][:64] as [[MESH1:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1:                    with Mesh(
# SYNC1:                        (Topology("thread", 128),), layout=(64,), names=("thread",)
# SYNC1:                    ) as [[MESH2:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1:                        with [[MESH2]][:1] as scope_3_2:
# SYNC1:                            T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.cp_async_commit()
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    with Mesh(
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        (Topology("thread", 128),), layout=(64,), names=("thread",)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    ) as [[MESH3:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        with [[MESH3]][:1] as scope_3_3:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                            T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.cp_async_commit()
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    for i in range(0, 4, 1):
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        T.cp_async_wait(n=1)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        T.sync([[MESH1]])
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        T.copy({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        if i + 2 < 4:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                            with Mesh(
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                                (Topology("thread", 128),), layout=(64,), names=("thread",)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                            ) as [[MESH4:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                                with [[MESH4]][:1] as scope_3_1:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                                    T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        T.cp_async_commit()

# SYNC2-NOT:{{.*}}T.copy_async({{.*}}
# SYNC2-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}
# SYNC2:    def rows({{.*}}
# SYNC2:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC2:            with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC2:                for i in range(0, 4, 1):
# SYNC2:                    with [[MESH0]][:1] as scope_1:
# SYNC2:                        T.copy_async({{.*}}
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                    T.cp_async_commit()
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                    T.cp_async_wait(n=0)
# SYNC2-NOT:{{.*}}T.copy_async({{.*}}
# SYNC2-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}

# SYNC3-NOT:{{.*}}T.cp_async_wait({{.*}}
# SYNC3:    def rows({{.*}}
# SYNC3:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC3:            with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as scope:
# SYNC3:                for i in range(0, 4, 1):
# SYNC3:                    T.cp_async_wait(n=1)
# SYNC3-NOT:{{.*}}T.cp_async_wait({{.*}}

# SYNC4-NOT:{{.*}}T.cp_async_wait({{.*}}
# SYNC4:    def rows({{.*}}
# SYNC4:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC4:            with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC4:                with [[MESH0]][:1] as scope_1:
# SYNC4:                    T.copy({{.*}}
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                T.sync([[MESH0]])
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                T.copy({{.*}}
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                T.sync([[MESH0]])
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                with [[MESH0]][:1] as scope_2_2:
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                    T.copy_async({{.*}}
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                T.cp_async_commit()
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                with [[MESH0]][:1] as scope_2_3:
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                    T.copy_async({{.*}}
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                T.cp_async_commit()
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                for i in range(0, 4, 1):
# SYNC4-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC4:                    T.cp_async_wait(n=1)
# SYNC4-NOT:{{.*}}T.cp_async_wait({{.*}}

# SYNC5-NOT:{{.*}}T.copy_async({{.*}}
# SYNC5-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}
# SYNC5:    def rows({{.*}}
# SYNC5:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC5:            with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC5:                for i in range(0, 4, 1):
# SYNC5:                    with [[MESH0]][:1] as scope_1:
# SYNC5:                        T.copy_async({{.*}}
# SYNC5-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC5:                    T.cp_async_commit()
# SYNC5-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC5:                    T.cp_async_wait(n=0)
# SYNC5-NOT:{{.*}}T.copy_async({{.*}}
# SYNC5-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}

# SYNC6-NOT:{{.*}}T.copy_async({{.*}}
# SYNC6-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}
# SYNC6:    def rows({{.*}}
# SYNC6:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC6:            with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC6:                for i in range(0, 4, 1):
# SYNC6:                    with [[MESH0]][:1] as scope_1:
# SYNC6:                        T.copy_async({{.*}}
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                    T.cp_async_commit()
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                    T.cp_async_wait(n=0)
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                    T.sync([[MESH0]])
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                    T.copy({{.*}}
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                    T.sync([[MESH0]])
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                    with [[MESH0]][:1] as scope_2:
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                        T.copy_async({{.*}}
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                    T.cp_async_commit()
# SYNC6-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC6:                    T.cp_async_wait(n=0)
# SYNC6-NOT:{{.*}}T.copy_async({{.*}}
# SYNC6-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}

# SYNC7:    def rows({{.*}}
# SYNC7:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC7:            with Mesh((Topology("thread", 64),), layout=(64,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC7:                with [[MESH0]][:1] as scope_1_2:
# SYNC7:                    T.copy_async({{.*}}
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                T.cp_async_commit()
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                with [[MESH0]][:1] as scope_1_3:
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                    T.copy_async({{.*}}
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                T.cp_async_commit()
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                for i in range(0, 4, 1):
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                    T.cp_async_wait(n=1)
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                    T.sync([[MESH0]])
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                    T.copy({{.*}}
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                    if i + 2 < 4:
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                        with [[MESH0]][:1] as scope_1_1:
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                            T.copy_async({{.*}}
# SYNC7-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC7:                    T.cp_async_commit()

# SYNC8:    def rows({{.*}}
# SYNC8:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC8:            with Mesh((Topology("thread", 1),), layout=(1,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC8:                with [[MESH0]][:] as scope_1_2:
# SYNC8:                    T.copy_async({{.*}}
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                T.cp_async_commit()
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                with [[MESH0]][:] as scope_1_3:
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                    T.copy_async({{.*}}
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                T.cp_async_commit()
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                for i in range(0, 4, 1):
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                    T.cp_async_wait(n=1)
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                    T.copy({{.*}}
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                    T.copy({{.*}}
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                    if i + 2 < 4:
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                        with [[MESH0]][:] as scope_1_1:
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                            T.copy_async({{.*}}
# SYNC8-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC8:                    T.cp_async_commit()

# SYNC9-NOT:{{.*}}T.copy_async({{.*}}
# SYNC9-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}
# SYNC9:    def rows({{.*}}
# SYNC9:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC9:            with Mesh((Topology("thread", 1),), layout=(1,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC9:                for i in range(0, 4, 1):
# SYNC9:                    with [[MESH0]][:] as scope_1:
# SYNC9:                        T.copy_async({{.*}}
# SYNC9-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC9:                    T.cp_async_commit()
# SYNC9-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC9:                    T.cp_async_wait(n=0)
# SYNC9-NOT:{{.*}}T.copy_async({{.*}}
# SYNC9-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}

# SYNC10-NOT:{{.*}}T.copy_async({{.*}}
# SYNC10-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}
# SYNC10:    def rows({{.*}}
# SYNC10:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC10:            with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC10:                for i in range(0, 4, 1):
# SYNC10:                    with [[MESH0]][:1] as scope_1:
# SYNC10:                        T.copy_async({{.*}}
# SYNC10-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC10:                    T.cp_async_commit()
# SYNC10-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC10:                    T.cp_async_wait(n=0)
# SYNC10-NOT:{{.*}}T.copy_async({{.*}}
# SYNC10-NOT:{{.*}}T.cp_async_wait(n={{[1-9][0-9]*}}){{.*}}

"""Rows staged through a three-slot ring, with and without the conditions for running ahead.

``RowsAhead`` meets every condition, as do ``WrittenAfterCopy``, which writes row ``i`` over the
copied row ``3 - i`` before reading it, ``SharedSeed``, whose lanes first read a row placed on the
ring's first slot, ``TwoWarps`` on two warps and ``HalfOfFourWarps`` on warps 0 and 1 of four.
``ReadInSlice`` reads the ring off the warp's common path, ``SourceInLoop`` takes the row outside
the copy's region, ``CopyInInnerLoop`` copies from a loop in its region, ``TwoCopiesOneRing``
copies rows ``i`` and ``i + 4`` into one ring, ``WrittenBeforeCopy`` writes the ring before its
copy, and ``WrittenSource`` copies a tensor the program wrote. These six keep each copy in place.
"""

from dataclasses import replace as _replace_target

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

TARGET = cuda.Target("nvidia.rtx_6000_ada")
TOPOLOGIES = (Topology("cta", 1), Topology("thread", 32))


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class RowsAhead:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class ReadInSlice:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    with threads[0:1] as _reader:
                        held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                with threads[0:1] as _out:
                    return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class SourceInLoop:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    source = x[i:i + 1, :]
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((source, ring), op=T.copy_async())
                    held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class CopyInInnerLoop:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        for _ in range(2):
                            ring = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((ring, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class TwoCopiesOneRing:
    @func
    def rows(x: Tensor[(8, 8), "f32"]) -> Tensor[(8, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(8, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _upper:
                        upper = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((upper, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                    with threads[0:1] as _lower:
                        lower = tf.schedule((x[i + 4:i + 5, :], ring), op=T.copy_async())
                    held = tf.schedule((lower, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i + 4, 0))
                return tf.schedule((acc, tf.empty(Tensor[(8, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=(Topology("cta", 1), Topology("thread", 1)))
class WrittenBeforeCopy:
    @func
    def rows(x: Tensor[(8, 8), "f32"]) -> Tensor[(8, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(1,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(8, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    lower = tf.schedule((x[i + 4:i + 5, :], ring), op=T.copy())
                    held = tf.schedule((lower, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i + 4, 0))
                    with threads[0:1] as _upper:
                        upper = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((upper, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(8, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class SharedSeed:
    @func
    def rows(x: Tensor[(5, 8), "f32"]) -> Tensor[(5, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                with threads[0:1] as _seeder:
                    seed = tf.schedule((x[4:5, :], tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"])), op=T.copy())
                kept = tf.schedule((seed, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                acc = tf.insert_slice(tf.zeros(Tensor[(5, 8), "f32", "rmem"]), kept, (4, 0))
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(5, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=(Topology("cta", 1), Topology("thread", 1)))
class WrittenAfterCopy:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(1,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((x[3 - i:4 - i, :], ring), op=T.copy_async())
                    fixed = tf.schedule((x[i:i + 1, :], row), op=T.copy())
                    held = tf.schedule((fixed, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=(Topology("cta", 1), Topology("thread", 64)))
class TwoWarps:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(64,), names=("lane",)) as threads:
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


@module(entry="rows", target=TARGET, topologies=(Topology("cta", 1), Topology("thread", 128)))
class HalfOfFourWarps:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(128,), names=("lane",)) as threads:
                with threads[0:64] as _half:
                    acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                    for i in range(4):
                        ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                        with Mesh(("thread",), layout=(64,), names=("thread",)) as flat:
                            with flat[0:1] as _writer:
                                row = tf.schedule((x[i:i + 1, :], ring), op=T.copy_async())
                        held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                        acc = tf.insert_slice(acc, held, (i, 0))
                    out = tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())
                return out


@module(entry="rows", target=TARGET, topologies=TOPOLOGIES)
class WrittenSource:
    @func
    def rows(x: Tensor[(4, 8), "f32"]) -> Tensor[(4, 8), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as threads:
                source = tf.schedule((x, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())
                acc = tf.zeros(Tensor[(4, 8), "f32", "rmem"])
                for i in range(4):
                    ring = tf.empty(Tensor[(1, 8), "f32", Layout((1, 8), (8, 1)), "smem"], buffers=3)
                    with threads[0:1] as _writer:
                        row = tf.schedule((source[i:i + 1, :], ring), op=T.copy_async())
                    held = tf.schedule((row, tf.empty(Tensor[(1, 8), "f32", (1, 8), "rmem"])), op=T.copy())
                    acc = tf.insert_slice(acc, held, (i, 0))
                return tf.schedule((acc, tf.empty(Tensor[(4, 8), "f32"])), op=T.copy())


Sm89RowsAhead = _replace_target(RowsAhead, target=cuda.Target("nvidia.rtx_6000_ada"))

@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceRowsAhead:
    @func
    def run(x: Tensor[(4, 8), "f32"]):
        return x


Sm89HalfOfFourWarps = _replace_target(HalfOfFourWarps, target=cuda.Target("nvidia.rtx_6000_ada"))

@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceHalfOfFourWarps:
    @func
    def run(x: Tensor[(4, 8), "f32"]):
        return x


Sm89WrittenAfterCopy = _replace_target(WrittenAfterCopy, target=cuda.Target("nvidia.rtx_6000_ada"))

@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceWrittenAfterCopy:
    @func
    def run(x: Tensor[(4, 8), "f32"]):
        return x


Sm89SharedSeed = _replace_target(SharedSeed, target=cuda.Target("nvidia.rtx_6000_ada"))

@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceSharedSeed:
    @func
    def run(x: Tensor[(5, 8), "f32"]):
        return x


Sm89TwoCopiesOneRing = _replace_target(TwoCopiesOneRing, target=cuda.Target("nvidia.rtx_6000_ada"))

@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceTwoCopiesOneRing:
    @func
    def run(x: Tensor[(8, 8), "f32"]):
        return x


Sm89WrittenBeforeCopy = _replace_target(WrittenBeforeCopy, target=cuda.Target("nvidia.rtx_6000_ada"))

@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceWrittenBeforeCopy:
    @func
    def run(x: Tensor[(8, 8), "f32"]):
        return x
