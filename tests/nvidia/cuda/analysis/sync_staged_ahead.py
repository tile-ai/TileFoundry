# RUN: lower %s:FourSlices > %t.first.py
# RUN: as_script %t.first.py > %t.second.py
# RUN: as_script %t.second.py > %t.third.py
# RUN: diff %t.second.py %t.third.py
# RUN: filecheck %s --input-file %t.second.py --check-prefix=SCALARARITH
# SCALARARITH: if k + 64 < 128:
# REQUIRES: sm89
# RUN: execute %s:Sm89OneSlice %s:ReferenceOneSlice
# RUN: execute %s:Sm89FourSlices %s:ReferenceFourSlices
# RUN: execute %s:Sm89FourWarps %s:ReferenceFourWarps
# RUN: execute %s:Sm89MixedSlots %s:ReferenceMixedSlots
# RUN: lower %s:FourSlices | filecheck %s --check-prefix=SYNC0 --strict-whitespace --match-full-lines
# RUN: lower %s:FourWarps | filecheck %s --check-prefix=SYNC1 --strict-whitespace --match-full-lines
# RUN: lower %s:MixedSlots | filecheck %s --check-prefix=SYNC2 --strict-whitespace --match-full-lines
# RUN: lower %s:OneSlice | filecheck %s --check-prefix=SYNC3 --strict-whitespace --match-full-lines

# SYNC0:    def gemm({{.*}}
# SYNC0:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC0:            with Mesh(
# SYNC0:                (Topology("thread", 32),), layout=((4, 8), (1, 4)), names=("warp", "lane")
# SYNC0:            ) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                with Mesh((Topology("thread", 32),), layout=(32,), names=("thread",)) as [[MESH1:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0:                    with [[MESH1]][:16] as scope_2_2:
# SYNC0:                        T.copy_async({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                with Mesh((Topology("thread", 32),), layout=(32,), names=("thread",)) as [[MESH2:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    with [[MESH2]][:8] as scope_4_2:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.copy_async({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.cp_async_commit()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                with Mesh((Topology("thread", 32),), layout=(32,), names=("thread",)) as [[MESH3:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    with [[MESH3]][:16] as scope_2_3:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.copy_async({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                with Mesh((Topology("thread", 32),), layout=(32,), names=("thread",)) as [[MESH4:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    with [[MESH4]][:8] as scope_4_3:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        T.copy_async({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                T.cp_async_commit()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                for k in range(0, 128, 32):
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.cp_async_wait(n=1)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.sync([[MESH0]])
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.copy({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.copy({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    if k + 64 < 128:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        with Mesh(
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                            (Topology("thread", 32),), layout=(32,), names=("thread",)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        ) as [[MESH5:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                            with [[MESH5]][:16] as scope_2_1:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                                T.copy_async({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        with Mesh(
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                            (Topology("thread", 32),), layout=(32,), names=("thread",)
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                        ) as [[MESH6:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                            with [[MESH6]][:8] as scope_4_1:
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                                T.copy_async({{.*}}
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.cp_async_commit()
# SYNC0-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC0:                    T.tiled_mma({{.*}}

# SYNC1:    def gemm({{.*}}
# SYNC1:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC1:            with Mesh(
# SYNC1:                (Topology("thread", 128),), layout=((2, 2, 4, 8), (64, 32, 1, 4)), names=("wm", "wn", "warp", "lane")
# SYNC1:            ) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1:                with Mesh(
# SYNC1:                    (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC1:                ) as [[MESH1:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1:                    with [[MESH1]][:64] as scope_2_2:
# SYNC1:                        T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                with Mesh(
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                ) as [[MESH2:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    with [[MESH2]][:32] as scope_4_2:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                T.cp_async_commit()
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                with Mesh(
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                ) as [[MESH3:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    with [[MESH3]][:64] as scope_2_3:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                with Mesh(
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                ) as [[MESH4:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    with [[MESH4]][:32] as scope_4_3:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                T.cp_async_commit()
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                for k in range(0, 128, 32):
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.cp_async_wait(n=1)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.sync([[MESH0]])
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.copy({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.copy({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    if k + 64 < 128:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        with Mesh(
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                            (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        ) as [[MESH5:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                            with [[MESH5]][:64] as scope_2_1:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                                T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        with Mesh(
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                            (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                        ) as [[MESH6:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                            with [[MESH6]][:32] as scope_4_1:
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                                T.copy_async({{.*}}
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.cp_async_commit()
# SYNC1-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC1:                    T.tiled_mma({{.*}}

# SYNC2:    def gemm({{.*}}
# SYNC2:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC2:            with Mesh(
# SYNC2:                (Topology("thread", 128),), layout=((2, 2, 4, 8), (64, 32, 1, 4)), names=("wm", "wn", "warp", "lane")
# SYNC2:            ) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC2:                with Mesh(
# SYNC2:                    (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC2:                ) as [[MESH1:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC2:                    with [[MESH1]][:64] as scope_2_2:
# SYNC2:                        T.copy_async({{.*}}
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                with Mesh(
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                    (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                ) as [[MESH2:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                    with [[MESH2]][:32] as scope_4_2:
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                        T.copy_async({{.*}}
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                T.cp_async_commit()
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                with Mesh(
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                    (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                ) as [[MESH3:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                    with [[MESH3]][:64] as scope_2_3:
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                        T.copy_async({{.*}}
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                with Mesh(
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                    (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                ) as [[MESH4:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                    with [[MESH4]][:32] as scope_4_3:
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                        T.copy_async({{.*}}
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                T.cp_async_commit()
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                for k in range(0, 256, 32):
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                    T.cp_async_wait(n=1)
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                    T.sync([[MESH0]])
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                    T.copy({{.*}}
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                    T.copy({{.*}}
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                    if k + 64 < 256:
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                        with Mesh(
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                            (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                        ) as [[MESH5:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                            with [[MESH5]][:64] as scope_2_1:
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                                T.copy_async({{.*}}
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                        with Mesh(
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                            (Topology("thread", 128),), layout=(128,), names=("thread",)
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                        ) as [[MESH6:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                            with [[MESH6]][:32] as scope_4_1:
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                                T.copy_async({{.*}}
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                    T.cp_async_commit()
# SYNC2-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC2:                    T.tiled_mma({{.*}}

# SYNC3:    def gemm({{.*}}
# SYNC3:        with Mesh((Topology("cta", 1),), layout=(1,), names=("block",)) as cta:
# SYNC3:            with Mesh(
# SYNC3:                (Topology("thread", 32),), layout=((4, 8), (1, 4)), names=("warp", "lane")
# SYNC3:            ) as [[MESH0:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC3:                with Mesh((Topology("thread", 32),), layout=(32,), names=("thread",)) as [[MESH1:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC3:                    with [[MESH1]][:16] as scope_2_2:
# SYNC3:                        T.copy_async({{.*}}
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                with Mesh((Topology("thread", 32),), layout=(32,), names=("thread",)) as [[MESH2:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                    with [[MESH2]][:8] as scope_4_2:
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                        T.copy_async({{.*}}
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                T.cp_async_commit()
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                T.cp_async_commit()
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                for k in range(0, 32, 32):
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                    T.cp_async_wait(n=1)
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                    T.sync([[MESH0]])
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                    T.copy({{.*}}
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                    T.copy({{.*}}
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                    if k + 64 < 32:
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                        with Mesh(
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                            (Topology("thread", 32),), layout=(32,), names=("thread",)
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                        ) as [[MESH3:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                            with [[MESH3]][:16] as scope_2_1:
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                                T.copy_async({{.*}}
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                        with Mesh(
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                            (Topology("thread", 32),), layout=(32,), names=("thread",)
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                        ) as [[MESH4:[a-zA-Z_][a-zA-Z0-9_]*]]:
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                            with [[MESH4]][:8] as scope_4_1:
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                                T.copy_async({{.*}}
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                    T.cp_async_commit()
# SYNC3-NOT:{{ *T\.(sync|copy|fill|tiled_mma|cp_async|wgmma|fence_proxy_async|cuda\.copy_async).*}}
# SYNC3:                    T.tiled_mma({{.*}}

"""``sm89_e4m3_gemm.py`` with A and B staged through three-slot rings, for one and four K slices.

The schedule is the same; only the stage tiles declare ``buffers=3``. The sync plan issues
each slice's copies two slices ahead, so a slice's read waits for one group less than all.
``FourWarps`` is ``sm89_atom_windows.py:FourWarps`` with both rings of three slots.
``MixedSlots`` is that over eight K slices with a four-slot A ring, so each A copy refills the
slot read two slices before.
"""

from dataclasses import replace as _replace_target

from tests.nvidia.cuda.integration.sm89_atom_windows import four_warps
from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

M = 16
N = 8
BK = 32


def _staged(K):
    @module(
        entry="gemm",
        target=cuda.Target("nvidia.rtx_6000_ada"),
        topologies=(Topology("cta", 1), Topology("thread", 32)),
    )
    class StagedGemm:
        @func
        def gemm(
            a: Tensor[(M, K), "fp8e4m3"],
            b: Tensor[(K, N), "fp8e4m3", ((K, N), (1, K))],
        ) -> Tensor[(M, N), "f32", "umat"]:
            with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
                with Mesh(("thread",), layout=((4, 8), (1, 4)), names=("warp", "lane")) as threads:
                    atom = T.cuda.sm89.Mma()
                    acc = tf.zeros(Tensor[
                        (M, N), "f32",
                        ((2, 8 @ threads.lane, 4 @ threads.warp, 2), (64, 8, 2, 1)), "rmem",
                    ])
                    for k in tf.tile(K, BK):
                        with Mesh(("thread",), layout=(32,), names=("thread",)) as flat:
                            with flat[0:M] as rows:
                                lhs_runs = tf.reshard(
                                    a[:, k],
                                    ShardLayout(layout=Layout((M, BK), (K, 1)), attrs=(S(0),), mesh=rows),
                                )
                                lhs_stage = tf.empty(
                                    Tensor[
                                        (M, BK), "fp8e4m3",
                                        ShardLayout(layout=Layout((M, BK), (BK, 1)), attrs=(S(0),), mesh=rows),
                                        "smem",
                                    ],
                                    buffers=3,
                                )
                                lhs = tf.schedule((lhs_runs, lhs_stage), op=T.copy_async())
                        lhs = tf.reshard(lhs, (M, BK))
                        lhs_frag_dst = tf.empty(
                            Tensor[
                                (M, BK), "fp8e4m3",
                                ((2, 8 @ threads.lane, 2, 4 @ threads.warp, 4), (256, 32, 16, 4, 1)),
                                "rmem",
                            ]
                        )
                        lhs_frag = tf.schedule((lhs, lhs_frag_dst), op=T.copy())
                        with Mesh(("thread",), layout=(32,), names=("thread",)) as flat:
                            with flat[0:N] as columns:
                                rhs_runs = tf.reshard(
                                    b[k, :],
                                    ShardLayout(layout=Layout((BK, N), (1, K)), attrs=(S(1),), mesh=columns),
                                )
                                rhs_stage = tf.empty(
                                    Tensor[
                                        (BK, N), "fp8e4m3",
                                        ShardLayout(layout=Layout((BK, N), (1, BK)), attrs=(S(1),), mesh=columns),
                                        "smem",
                                    ],
                                    buffers=3,
                                )
                                rhs = tf.schedule((rhs_runs, rhs_stage), op=T.copy_async())
                        rhs = tf.reshard(rhs, ((BK, N), (1, BK)))
                        rhs_frag_dst = tf.empty(
                            Tensor[
                                (BK, N), "fp8e4m3",
                                ((2, 4 @ threads.warp, 4, 8 @ threads.lane), (128, 32, 8, 1)),
                                "rmem",
                            ]
                        )
                        rhs_frag = tf.schedule((rhs, rhs_frag_dst), op=T.copy())
                        acc = tf.schedule((acc, lhs_frag, rhs_frag), op=T.tiled_mma(atom=atom))
                    output = tf.zeros(Tensor[(M, N), "f32"])
                    return tf.insert_slice(output, acc, (0, 0))

    return StagedGemm


OneSlice = _staged(32)
FourSlices = _staged(128)
FourWarps = four_warps(128, 3, 3)
MixedSlots = four_warps(256, 4, 3)


Sm89OneSlice = _replace_target(OneSlice, target=cuda.Target("nvidia.rtx_6000_ada"))

@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceOneSlice:
    @func
    def run(a: Tensor[(16, 32), "fp8e4m3"], b: Tensor[(32, 8), "fp8e4m3"]):
        return tf.matmul(tf.cast(a, dtype="f32"), tf.cast(b, dtype="f32"))


Sm89FourSlices = _replace_target(FourSlices, target=cuda.Target("nvidia.rtx_6000_ada"))

@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceFourSlices:
    @func
    def run(a: Tensor[(16, 128), "fp8e4m3"], b: Tensor[(128, 8), "fp8e4m3"]):
        return tf.matmul(tf.cast(a, dtype="f32"), tf.cast(b, dtype="f32"))


Sm89FourWarps = _replace_target(FourWarps, target=cuda.Target("nvidia.rtx_6000_ada"))

@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceFourWarps:
    @func
    def run(a: Tensor[(64, 128), "fp8e4m3"], b: Tensor[(128, 32), "fp8e4m3"]):
        return tf.matmul(tf.cast(a, dtype="f32"), tf.cast(b, dtype="f32"))


Sm89MixedSlots = _replace_target(MixedSlots, target=cuda.Target("nvidia.rtx_6000_ada"))

@module(entry="run", target=cuda.Target("nvidia.rtx_6000_ada"))
class ReferenceMixedSlots:
    @func
    def run(a: Tensor[(64, 256), "fp8e4m3"], b: Tensor[(256, 32), "fp8e4m3"]):
        return tf.matmul(tf.cast(a, dtype="f32"), tf.cast(b, dtype="f32"))
