# RUN: as_script %s:deepseek_v4_flash_module | filecheck %s
# RUN: dot %s:deepseek_v4_flash_module.moe_experts_core | filecheck %s --check-prefix=BATCH
# RUN: dot %s:deepseek_v4_flash_module.moe_topk | filecheck %s --check-prefix=TOPK

# CHECK: @module(entry="deepseek_v4_flash_moe", topologies=(Topology("cta", 132), Topology("thread", 512),))
# CHECK-LABEL: def moe_experts_core(
# CHECK: ) -> Tensor[(1, 6, 4096), "bf16"]:
# CHECK: tf.index_select(w2_weight, flat_eids)
# CHECK: tf.cast({{.*}}, dtype="bf16")
# CHECK: tf.reshape({{.*}}, new_shape=(1, 6, 32, 128, 16, 128))
# CHECK: tf.matmul(w1, token)
# CHECK-LABEL: def moe_topk(
# CHECK: ) -> Tensor[(1, 6, 4096), "bf16"]:
# CHECK: topk = tf.topk(selection, k=6)
# CHECK-NEXT: eids = topk[1]
# CHECK-NOT: topk[
# CHECK: tf.index_select({{.*}})
# CHECK-LABEL: def deepseek_v4_flash_moe(
# CHECK: w1_weight: ConstTensor[(256, 2048, 4096), "fp8e4m3"]
# CHECK: w2_weight: ConstTensor[(256, 4096, 2048), "fp8e4m3"]
# CHECK: routed_experts = moe_topk(
# CHECK-NEXT: routed_experts: where(layout=(_, 6 @ cta, 4096))
# CHECK-NEXT: routed_reduced = tf.reduce(routed_experts, axes=(1,), keepdim=False, kind=ReduceKind.SUM)
# CHECK: combined = combine_expert_outputs(routed_value, shared_value)
# CHECK-NEXT: combined: where(layout=(_, _, 4096) @ {cta @ B()})

# BATCH: tf.matmul\nTensor[(1, 6, 4096, 1),
# TOPK: tf.index_select\nTensor[(6,),
# TOPK: tf.tuple_get_item\nTensor[(1, 6),
# TOPK-NEXT: {{.*}}tf.topk\nTupleType(fields=(TensorType(shape=(1, 6),{{.*}}TensorType(shape=(1, 6),
# TOPK-NOT: tf.tuple_get_item

"""The published MoE routes six experts through batched projections."""

from tilefoundry_nvidia.cuda.models.deepseek_v4_flash import model

deepseek_v4_flash_module = model.deepseek_v4_flash_module
