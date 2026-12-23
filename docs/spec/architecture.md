# TileFoundry Spec — Compiler Architecture Overview

> Architectural entry point: the **map** of the pipeline shape, the support
> network, and the spec-ownership table. Fields, invariants, and procedures live
> in the owner specs ([§8](#8-spec-ownership)).

## 1. Spec relationship map

```mermaid
graph TD
    arch["<b>architecture</b><br/>(this — map only)"]

    subgraph pipeline["pipeline"]
        parser["<b>parser</b>"]
        coreir["<b>core-ir</b>"]
        hir["<b>hir</b>"]
        tir["<b>tir</b>"]
        analysis["<b>analysis</b>"]
        passes["<b>passes</b>"]
        target["<b>target</b>"]
        runtime["<b>runtime</b>"]
    end

    subgraph type_system["type system"]
        types["<b>types</b>"]
        shard["<b>shard</b>"]
    end

    subgraph framework["IR framework"]
        vmutator["<b>visitor-mutator</b>"]
        vregistry["<b>visitor-registry</b>"]
    end

    subgraph aux["auxiliary"]
        inspection["<b>inspection</b>"]
        evaluator["<b>evaluator</b>"]
        cli["<b>cli</b>"]
        codeorg["<b>code-organization</b>"]
    end

    parser --> coreir
    coreir --> hir
    coreir --> tir
    hir --> analysis
    hir --> passes
    tir --> passes
    passes --> target
    target --> runtime
    target -. projects declared Facts .-> analysis

    types -. carried by Expr type .-> coreir
    shard -. layout sublayer .-> types

    vmutator -. used by .-> passes
    vmutator -. used by .-> target
    vregistry -. used by .-> passes
    vregistry -. used by .-> target

    inspection -. side-channel reader .-> hir
    inspection -. side-channel reader .-> tir
    evaluator -. reference oracle .-> hir
    cli -. user entry surface .-> parser
    cli -. reports .-> analysis
```

A TileFoundry compilation flows left to right along the **pipeline**:
`parser → core-ir → {hir, tir} → passes → target → runtime`. The `analysis`
layer states facts about the same typed HIR without joining that flow. The
**type system** (types + shard) and the **IR framework**
(visitor-mutator + visitor-registry) cut across every pipeline stage:
they are co-designed with the IR, not standalone modules. Auxiliary
specs (inspection, evaluator, cli, code-organization) never gain pipeline
ownership.

## 2. IR design

IR design has three regions. `core_ir` holds the shared node algebra
(`Module` / `Expr` / `Op` / `Call` / `Var` / `Constant` / `Tuple`).
`hir` extends it with a value-semantic `Function` (an `Expr`
subclass), `LoopRegion`, and value Ops. `tir` extends it with a
`Stmt` base, `PrimFunction`, structural / effect Stmts, and TIR-owned
tensor-handle / view Exprs. `hir` and `tir` are siblings. Neither
leaks its node kinds into the other's final contract. The owners hold the
class-level diagrams: [core-ir](./core-ir.md) for the shared
algebra, [hir](./hir.md) for the HIR shape, [tir](./tir.md) for the
Stmt hierarchy.

## 3. Type system

The type system is what each `Expr` carries. It is split into a
**core** layer ([types](./types.md)) and a **shard / layout** sublayer
([shard](./shard.md)).

- core types: `Type` (union alias) / `TensorType` / `TupleType` (with `TupleType.Void`) /
  `DType` / `dim.*`.
- shard / layout sublayer: `IntTuple` / `Layout` / `ComposedLayout` /
  `Topology` / `Mesh` family / `ShardAttr` / `ShardLayout`.
  `TensorType.layout` accepts any member of the layout hierarchy.

The type-relationship diagram lives in [types](./types.md); the layout / shard
hierarchy diagram lives in [shard](./shard.md).

## 4. Parser

The parser turns Python DSL source into a `core.Module`. The parser has
two layers. The **module layer** (the `@module` decorator, `parser.module`)
assembles the compilation unit. The **function layer**
(`parse_function(fn, context)`) turns each authored Python `FunctionType`
into a `core.Function` or `core.PrimFunction`. [parser](./parser.md) owns the DSL surface
(authoring namespace, OpSchema registry, dispatch tokens, AST
subset, sugar disambiguation). It also owns the lexical-env rules for
`with Mesh`.

Inspection (DOT, Python DSL pretty-printer, dump integration, interactive
viewer) is a side-channel consumer of the same IR and type objects and owns no
semantics ([inspection](./inspection.md)).

## 5. Analysis & optimization

This stage layers two concerns on top of the same IR:

1. **Per-node analyses** — callable families dispatched on a single IR
   node (Op or Stmt). `typeinfer` covers any
   Expr-producing `Op` `Call` (HIR value Ops + TIR-owned Expr Ops).
   `verify` covers TIR `Stmt` nodes plus cross-function invariants.
   It recursively retriggers `typeinfer` on embedded Expr fields. The
   dispatch pattern (`Registry`, per-class handler
   registration, `(Call, ctx)` / `(Stmt, ctx)` signature families)
   lives in [visitor-registry](./visitor-registry.md). Concrete
   per-node rules live with the node owner ([tir](./tir.md) /
   [hir](./hir.md) / [parser](./parser.md) / [target](./target.md)).
2. **Passes** — module-level transforms sequenced by a `PassManager`
   ([passes](./passes.md)). A transform is an ordinary stage in that
   manager rather than a free function. A pass may use a pass-private
   intermediate representation without elevating it to a peer IR layer.
3. **Fact layer** — the authored-HIR metrics measured over one HIR
   `Function` ([analysis](./analysis.md)). It is neither a pass nor an IR
   layer: it measures, and it decides nothing over what it measures.

IR traversal / rewrite utilities (`ExprVisitor` / `ExprCloner` /
`StmtVisitor` / `StmtMutator` / mixed stmt-expr rewriters) are shared
infrastructure. Both passes and codegen walkers use them. The framework
contract lives in [visitor-mutator](./visitor-mutator.md).

## 6. Target / codegen

Codegen is the back end. **TIR is the lowest IR**. Each target
walks the verified TIR tree and emits the final
target code string directly. There is no intermediate per-target IR
layer. HIR Ops do not reach codegen — any HIR Op participating in
final emission must first be lowered into TIR-owned forms.

A target-resolved emitter visits the functions that one Module holds, each with an
`EmitContext`, and records the source of each in a `LinkableFunction`. The preamble
and these functions form a `LinkableModule`, which is one source file.
All CPU entries share one source file. Linking produces one `LinkedModule`.
The runtime then loads the `LinkedModule` into a `runtime.Module`:

    verified TIR → codegen emit (per-target LinkableModule) → link → LinkedModule → runtime load → runtime.Module

The emit / link pipeline and its products (`LinkableFunction`, `LinkableModule`, and `LinkedModule`) are owned by [codegen](./codegen.md).
Target capability (the `Target` descriptors and the admitted program
topology levels) is owned by [target](./target.md). The hardware numbers those
descriptors stand on are not written in Python. They come from installed,
source-attributed Architecture and Device documents resolved by stable ID.
A composed Target retains each document's ID and content digest
([target §10](./target.md#10-installed-hardware-resources)). The Python-side
`runtime.Module` boundary (field semantics, ABI, launch rules) is owned
by [runtime](./runtime.md).

## 7. Runtime boundary

The runtime is outside the IR compile pipeline. It provides the
execution support used by generated target code and by Python-side
`runtime.Module` objects:

- the Python `runtime.Module` / `runtime.Function` surface returned by
  `build(...)` / `compile(...)` / `jit(...)`;
- the C++ runtime surface. Each target's preamble directly includes its own
  package's runtime header, without an umbrella header or target-selection
  macros. These headers provide `tilefoundry::Topology` / `Mesh` / `ShardLayout`
  primitives and the `tilefoundry::ops::*` op free-function contract;
- the load path that turns a `LinkedModule` ([codegen](./codegen.md))
  into a loadable, callable `runtime.Module`.

## 8. Spec ownership

This table is the authoritative spec-to-box map; ownership changes update it
first.

| Spec | Owns |
|---|---|
| **[architecture](./architecture.md)** (this doc) | The map: pipeline + support-network picture, IR-region overview, spec-ownership table |
| **[core-ir](./core-ir.md)** | core_ir shared node algebra: `Module` / `Expr` / `Op` / `Call` / `Var` / `Constant` / `Tuple`. No types, no `Stmt` |
| **[types](./types.md)** | Core type system: `Type` union / `TensorType` / `TupleType` (with `TupleType.Void`) / `DType` / `dim.*` + TensorType invariants |
| **[shard](./shard.md)** | Shard / layout sublayer: `IntTuple` / `Layout` / `ComposedLayout` / `Mesh` family / `ShardAttr` / `ShardLayout` + shard-binding invariants |
| **[hir](./hir.md)** | HIR dataflow IR: `Function` (`Expr` subclass), op subdirectories (math / tensor / nn / sharding), `LoopRegion`, `MeshRegion` |
| **[tir](./tir.md)** | TIR stmt IR: `Stmt` base (tir-only), `PrimFunction`, `Sequential(Stmt)`, control-flow Stmts, effect / tile Ops in `Evaluate(op, args)` form, user `@intrinsic` Stmt generation |
| **[parser](./parser.md)** | Parser two-layer entry, AST subset, DSL surface rules, OpSchema dispatch contracts, `with Mesh` lexical-env rule |
| **[inspection](./inspection.md)** | Developer-facing IR presentation: DOT, Python DSL pretty-printer, viewer detail rules, dump integration |
| **[evaluator](./evaluator.md)** | HIR reference interpreter: `evaluate` entry, `Value` family (`TensorValue` / `TupleValue`), `evaluator.registry` op registry, node-evaluation + `LoopRegion` + layout-domain rules. Logical reference oracle, no codegen / runtime |
| **[visitor-registry](./visitor-registry.md)** | Derived-visitor dispatch pattern: `Registry`, per-class handler registration, four instances (`typeinfer` / `verify` / `codegen` / `cost`) with their Context / Visitor derivations |
| **[semantic-analysis](./semantic-analysis.md)** | Static analysis service semantics: type propagation (relation-derived type behavior), access relation analysis, shard propagation (logical shape → layout domain, relation-driven propagation, output storage + mesh/layout compatibility). The registration mechanism itself is owned by visitor-registry |
| **[analysis](./analysis.md)** | Fact layer: the composed authored-HIR measurement — its analysis families, their owned Metadata records, and the narrow Target Facts each family declares |
| **[visitor-mutator](./visitor-mutator.md)** | IR traversal / rewrite infrastructure: expr / stmt visitors, mutators, identity-preserving rewrite invariants, mixed stmt-expr traversal |
| **[passes](./passes.md)** | Pass framework + implemented passes: `Pass` / `PassManager`, three pass granularities, per-pass subsections |
| **[target](./target.md)** | Target capability descriptors, architecture/device facts, Facts projection, and admitted program topology levels |
| **[codegen](./codegen.md)** | Target-resolved emission classes, emit / link products (`LinkableFunction`, `LinkableModule`, `LinkedFunction`, and `LinkedModule`), C++ calling conventions, runtime signature metadata, program-shape / dynamic-CTA source contract, ShardLayout emission |
| **[runtime](./runtime.md)** | `runtime.Module` / launcher ABI, C++ runtime surface in target-owned headers, runtime op free-function contract |
| **[cli](./cli.md)** | Command-line grammar and behavior for models, spec, tutorial, check, analyze, target, schedule, and scaffold |
| **[code-organization](./code-organization.md)** | Implementation guide (not architectural): Python source tree layout |

**Cross-spec sync.** A spec change that touches an invariant
defined here MUST update this ownership map in the same change.
