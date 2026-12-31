# Inspection

## Scope

Developer-facing inspection facilities for TileFoundry IR: DOT graph,
Python DSL printer (round-trippable), pattern declaration reports, interactive
HTML viewer, and dump integration.

## 1. HIR DOT

```python
def hir_function_to_dot(fn: core.Function) -> str:
    """Render an SSA HIR function as Graphviz DOT.

    Args:
        fn: Function to render.

    Returns:
        Graphviz DOT text.
    """
    ...


def module_entry_to_dot(module: core.Module) -> str:
    """Render a Module's entry function as Graphviz DOT.

    Args:
        module: Module whose entry is rendered.

    Returns:
        Graphviz DOT text.
    """
    ...
```

- constraints:
  - Each `Var`, `Call`, and `Constant` node MUST show its type, shape, dtype,
    and sharding annotations. Shared expressions MUST be deduplicated by
    object identity.

```python
# example
from tilefoundry.inspection import hir_function_to_dot
print(hir_function_to_dot(fn))
```

## 2. Python DSL Printer

Canonical Python DSL printer that outputs executable `@func` /
`@module` source. The output is round-trippable. Write `as_script(fn)` to a
Python file and import it. The real authoring decorators MUST produce a
structurally equivalent IR. Printing that rebuilt value MUST reproduce the
same canonical text.

`PythonPrinter.print(value, ctx=None, indent="")` is the printer's one public
entry ([core-ir §2.4](./core-ir.md#24-printable-and-printerbase)); callers do not
call `visit`, which is the printers' own dispatch. It writes a `DType` as its
name. It writes a tensor, pointer, mesh or layout type at `indent`. It writes a
`Printable` by handing it the printer. It writes an Enum. It writes a `Target`
through its `to_python()`. It writes a tuple item by item. It writes a Python
scalar as itself. It writes any other IR node through the visitor. Printing
joins statement lines into one text. A value with no Python form
raises `NotImplementedError`. `HirPrinter.print(fn, options=...)` writes a whole
HIR function and prints any other value the same way.

### 2.1 Function printer

```python
class PythonPrintOptions:
    """Control optional non-canonical printer annotations.

    Attributes:
        show_types: attribute; Whether to append inferred types.
        comment_metadata_types: attribute; Metadata classes rendered as comments.
        comment_opt_in: attribute; Declared keys a reader asked a comment for.
    """

    show_types: bool = False
    comment_metadata_types: tuple[type[IRMetadata], ...] = ()
    comment_opt_in: frozenset[str] = frozenset()


def hir_function_to_python(
    fn: core.Function, *, options: PythonPrintOptions | None = None
) -> str:
    """Render a HIR function as Python DSL source.

    Args:
        fn: Function to render.
        options: Optional inspection annotations.

    Returns:
        Python DSL source.
    """
    ...
```

- constraints:
  - The output MUST include imports, a bare `@func` signature with complete
    `Tensor[...]` annotations, and the SSA body.

### 2.2 Module printer

```python
def as_script(
    fn: core.Function | core.PrimFunction | core.Module | tuple[core.Module, ...],
    *,
    module: str | None = None,
    options: PythonPrintOptions | None = None,
) -> str:
    """Render a HIR/TIR function or Module as Python DSL source.

    Args:
        fn: Function or Module to render, or Modules to render as one file.
        module: Optional wrapper class name for a Function.
        options: Optional inspection annotations for HIR only; TIR prints no annotations.

    Returns:
        Python DSL source.
    """
    ...


def module_to_python(fn: core.Function, module_name: str = "M") -> str:
    """Render a function through the module-wrapper compatibility alias.

    Args:
        fn: Function to render.
        module_name: Wrapper class name.

    Returns:
        Python DSL source.
    """
    ...
```

For TIR, `as_script` emits `@prim_func` and statement-form DSL. A
`PrimFunction` passed with `module=None` is rendered standalone; passing
`module="Name"` wraps it in an `@module` class, preserving the caller's
explicit wrapper request. Module output computes imports from names actually
used by the rendered program and MUST remain lint-clean.

- constraints:
  - Module input MUST emit every Function: each HIR Function as `@func` and each
    `PrimFunction` as `@prim_func`. Meshes used by a function are written at
    their scope boundary.
  - A tuple of Modules is one file: one header, then each Module class,
    child slot classes included, once. Each root keeps its own name. One Module
    prints the same text alone and in a tuple.
  - A tuple type prints as `Tuple[...]`, the fields nested as they are, and an
    empty one as `Tuple[()]`; a tuple-typed parameter carries it as its
    annotation. A function that returns a non-empty tuple prints no `->`
    annotation: its body gives the type, and the parser accepts an author's
    optional `-> Tuple[...]`. A function that returns the empty tuple prints
    `-> None`.

The printer MUST emit each Module definition once, before the slots that use it.
Class-body bindings MUST preserve shared definitions and instance keys.
The printer MUST emit only what a Module *declares*. It MUST NOT emit what the
Module resolves to. An inherited Target or topology hierarchy prints nothing.
So the declaration-versus-inheritance split survives the round trip. A declared
Target prints as the `@module(target=...)` argument and a declared hierarchy
as the `@module(topologies=...)` argument
([parser §3](./parser.md#3-implementation-overview)).
Every dimension referenced only by a declared topology expression MUST still
be emitted in the file header. A topology `ShapeDim` MUST use the same DSL
expression text as tensor and Mesh geometry. This includes public constructors such
as `ceildiv`. Importing then restores the same expression tree.

- constraints:
  - The decorator MUST print in its called form, `@module()` included. A bare
    decorator has not run while the class body is evaluated, so a body naming a
    child call could not resolve it ([parser §2.1](./parser.md#21-syntax)).
  - Child definitions MUST precede their slot bindings.

The printer MUST import the concrete Target class from its provider module and
embed `repr(target)` as the constructor expression. That representation MUST
rebuild an equal value of the same concrete class when the emitted source is
executed. A Target subclass with a different constructor customizes ordinary
`__repr__`; there is no printer-specific Target hook or construction registry.

### 2.3 DSL text forms

DSL text forms for tensor / layout / shard annotations are owned by
[parser](./parser.md). Layouts and shard layouts use the forms described in
[shard §6](./shard.md#6-shardattr), with acceptance rules in
[parser §2](./parser.md#2-syntax-and-rules). The printer uses sugar only when it
preserves the value. The value includes mesh, layout and storage information
and the needed lexical bindings. Otherwise the printer emits a complete constructor
(`ShardLayout(...)`). Python-evaluated constructor arguments retain
`Layout(...)` and `ComposedLayout(...)`.

HIR operations and tile-window loops MUST use `tf.<name>(...)` and
`tf.tile(...)`. Op values MUST use their schema name and recursively rendered
attributes, including layout sugar. A single `Tuple[...]` input MUST be emitted
as an explicit tuple of operands, retaining a trailing comma for one operand.
Storage attributes MUST be emitted as strings.

The printer has one type-text surface: the canonical `Tensor[...]` form of
[parser §2.1](./parser.md#21-syntax). The same printer visitor supplies it to
`as_script()`, comments, DOT, the viewer graph, and viewer detail panels. Comments may flatten this text onto one physical line, but MUST NOT
change its syntax or semantics.

The meaning of `Split` / `Partial` / `Broadcast` is owned by
[shard](./shard.md); these forms define only render syntax. Canonical DType text
is the descriptor's `name`. Tensor annotations and DType op attributes MUST
emit that name as a quoted DSL string.

### 2.4 Pretty-print / debug display contract

Sugar, debug dumps, DOT, and viewer type/value text reuse the canonical DSL
text forms of [§2.3](#23-dsl-text-forms). Op attributes that are `DType`,
`TensorType`, `Layout`, or `ShardLayout` are rendered through that printer, not
raw `repr()`.

`repr()` is a debug surface, not the source of truth. It may delegate to the
[§2.3](#23-dsl-text-forms) implementation for context-free values.
Context-dependent printing MUST use an explicit pretty-printer API. An example is
stable mesh names across a whole function.

### 2.5 Mesh bindings and file header

The print context records imports and declarations while the printer visits the
program. After the printer visits the body, the context emits the file header.
The header MUST contain only imports and `DimVar` declarations reached by the output.
Each `@module` class declares, before its functions, the meshes its HIR signatures
name (a slice by its parent), each once, named after its topology with a numeric
suffix on a clash. A dimension and a mesh MUST NOT take a name that the file gives to a
function, class, slot, parameter or value. A function printed alone whose types name a mesh prints its
Module's `@module` line, class header and those declarations around it.

TIR binding names MUST be allocated independently for each `def`, including
every specialization and each parent or child function. Collect all bindings
before allocating names. Preserve valid identifiers. Replace other characters
with underscores. Resolve collisions with `_2`, `_3`, and later suffixes.
Do not consume a later authored identifier. Parameters, LetStmt bindings,
mesh bindings, loop variables, and their references MUST use the same map.
Parent and child modules share the file's import collection, not binding names.

HIR printing MUST preserve existing binding names after identifier normalization
and collision resolution. Only unnamed values receive generated names. Their
numeric positions follow definition order independently of which values already
have names. Name allocation MUST reserve later authored identifiers before
assigning generated names or collision suffixes. A loop carry MAY take a name in use only
when no value with that name is read later.
Constant tensor parameters MUST retain `ConstTensor` annotations.

A `where(...)` prints on the line that defines its value: `y: where(mesh=cta) = tf.add(x, x)`.
Its `mesh=` is the name of an enclosing `with`, of a class mesh, or of a mesh bound at the top
of the function body.

A `FunctionRef` MUST print its child-slot path followed by its function name.
Each component MUST render as a Python identifier. Slot names join with dots.
An instance index is a subscript. A run-time index renders its leading
operand. Only `ref.arguments(args)` appear inside the call parentheses,
e.g. `helper(x)`, `child(x)`, `layers[i](x)`, `child.run(x)`. The printer reads
that path from the IR. It MUST NOT infer it by searching the module tree.
Importing the text rebuilds the same `FunctionRef`. Generated value names avoid
every referenced name.

The DSL surface MUST be imported with `from tilefoundry.dsl import *`, which
re-exports `ir.types` and the `func`, `module`, and `prim_func` decorators.
The file header starts with `from __future__ import annotations`, a blank line,
and `from tilefoundry.dsl import *`, without a `noqa` comment. Imports supplied
by a Target's `to_python()` provider follow unchanged.

A mesh omits row-major strides and uses the layout keyword. The header of a
`with` writes a topology of the enclosing module by its name only and strides
as `(shape, strides)`. Any other `Mesh(...)`, a class-body mesh included, writes
`Topology(...)` and `Layout(...)`. String attributes use double quotes, and TIR
tuple elements occupy separate lines.

Recoverable mesh selections MUST print relative to an active lexical parent;
a matching slice uses the slice form. Otherwise the printer emits a complete
mesh constructor. A mesh region whose mesh is a class-body mesh prints as
`with <name>:`; a named constant outside those bindings does not create a
printable lexical name.
A sharded type uses shard layout sugar only when each referenced mesh topology has
an active binding with the same geometry: in a signature, the class-body mesh
equal to its own; in a body, a `with` binding, or a class-body mesh only for a
Varying axis outside the current scope. Equal mesh axis names and topology sizes
alone do not establish that binding. Otherwise it MUST print the complete
`ShardLayout(..., mesh=Mesh(...))` value, including in a register allocation
outside the scope that uses it.

Analysis annotations use the same type text for value-producing statements.
A structural `LoopRegion` or `MeshRegion` line MUST NOT restate the aggregate
type of its body. The region may still carry selected analysis metadata.

### 2.6 Specialization printing

A dispatch prototype ([hir.md §1.1](./hir.md#11-function))
prints as its base `@func` with a `pass` body, followed by each
variant as an `@<name>.specialize(pattern)` block in declared order:

```python
# example
@func
def f(x: Tensor[(S,), "f32"]) -> Tensor[(S,), "f32"]:
    pass

@f.specialize(pattern.Range("S", 1, 3))
def small_sequence(x: Tensor[(S,), "f32"]) -> Tensor[(S,), "f32"]:
    ...
```

The pattern prints in its constructor form (`pattern.Range("S", 1, 3)`;
other `Pattern` subclasses fall back to `repr(pattern)`). The emitted binding
mirrors the authoring surface ([parser.md §2.1](./parser.md#21-syntax)).
When an IR variant has no display label, the printer synthesizes a valid binding
from its canonical specialization signature. Because a
dispatch prototype has a `DimVar` parameter, its rendering is a
**display-only** surface ([§2.7](#27-round-trip-contract)): human-readable, not a round-trip
validation artifact.

The printer MUST emit a function's weight converters after its definitions using
`@<name>.converter(weight)` with the corresponding weight name.

### 2.7 Round-trip contract

For authored TIR, canonical fixture source is the contract:
`as_script(module) == fixture_source`. This pins the spelling authors consume,
not merely a printer/parser fixed point.

`ShapeOf` has the authored DSL spelling `shape_of(x, axis=0)`. The printer MUST
use that spelling, and the expression MUST survive printing and re-import.
This TIR runtime extent query is distinct from HIR `tf.shape_of`.

A rendering is one of two surfaces:

**Canonical** — the rendering of a function with no `DimVar` parameter. It is
also the rendering of a Module that meets two conditions. Its Functions have no
`DimVar` parameter. Its symbolic dimensions occur in round-trippable tensor,
Mesh, or topology geometry. A canonical rendering MUST round-trip. Printing, importing,
and the test-side structural comparison MUST agree over

- Params: shape, dtype, storage, layout.attrs, layout.shape, layout.strides, mesh identity (topology name/size, layout shape, names)
- Body: op class, args, keyword attrs, types
- DType annotations and op attributes preserve the selected descriptor singleton
  through their canonical names
- Partial layouts preserve mesh names through the canonical
  [parser §2.1](./parser.md#21-syntax) value-state form, and preserve `Partial.reduction` plus the
  attrs-position mesh axis in the underlying IR

**Display-only** — the rendering of a function with a `DimVar` parameter, a
dispatch prototype and its `.specialize` variants ([§2.6](#26-specialization-printing)).
A display-only rendering is
human-readable and MUST NOT be used as a structural round-trip validation
artifact.

The printer MUST emit all LoopRegion `args` before its `for` statement.
Invariant parameters print using their external argument names through the
capture alias chain, including captured tile induction variables. Reparsing
MUST preserve the parameters and arguments across loop and mesh boundaries.
A canonical tile window with static integer scaling and translation MUST retain
its index form (`t * c` or `t * c ± k`). Its start MUST be `c * iv ± k`. Its
element count MUST equal the tile step. Its stride MUST be `c`. This keeps index dimension arithmetic inside
the subscript when reparsed.

A canonical grid loop MUST render each yielded expression under its own unique
binding. The printer
MUST emit one `carry = yield` assignment per carried value, in
`LoopRegion.params[:len(yield_values)]` order. It MUST emit them after the loop
body emits every yielded expression. Those assignments are the final statements
in the loop body. This preserves references to the old carry until the update
point and lets the parser's final-RHS carry rule rebuild the same loop.

A `DimVar` shape entry prints as its bare name. A shape-valued op attribute
holding one MUST print it the same way, not as its repr. The rendering
MUST also emit, once, a declaration for each such name. The declaration binds the
name to the `DimVar` it stands for, with the envelope bounds it was declared with.
This lets the printed file import. The bounds are not recoverable from the name, so
they are restated rather than inferred.
A file MUST bind each name to one `DimVar`. When distinct `DimVar`s would print as one
name, such as one name with other bounds, the first the output reaches keeps it. Each
later one takes the first `_2`, `_3`, or later suffix that no `DimVar` in the file would
print as. Every reference to it writes that name, and its declaration keeps its own name
and bounds, as in `N_2 = DimVar("N", 1, 16)`.

### 2.8 Record comment forms

A record attached to an expression is typed fields and nothing else
([core-ir §2](./core-ir.md#2-expr)). This section decides what a record looks like on a printed line, by walking
its fields. A family MUST NOT write its own form string.

A record MUST declare that it renders as a comment. A record MAY declare which
keys it emits. A key is a field by its own name. Any other key is a projection
that carries its key, its type, and where its value comes from. Metadata with no
declaration renders as nothing. So an annotation that is not a report, such as a
binding name or a constraint, stays off the line.

A record an analysis report projects ([analysis §1](./analysis.md#1-authored-hir-metrics))
MUST NOT emit a key that projection cannot state. It MAY emit fewer. A record no
report projects (for example `SourceSpanMetadata`) is comment-only.

One separator per layer, and a separator MUST NOT appear inside a value it
separates unless that value brackets itself:

| Layer | Separates | With |
|---|---|---|
| value | bytes read from bytes written | `/` |
| value | a whole quantity from one unit's share | `@` |
| value | a mapping's key from its value | `:` |
| value | a mapping's entries | `,` |
| field | a key from its value | `=` |
| record | one field from the next | space |
| line | one record from the next | `; ` |

- constraints:
  - A key MUST be its declared name with `_` written as `-`. It MUST NOT be
    derived from the value. A unit MUST be part of the name, as in `ideal-ns=13`,
    never `ideal=13ns`. The unit is then stated once, where the field states it.
  - A value MUST be an `int`, a `str`, a mapping of them, or a type with a
    declared rendering. `int` and `str` MUST NOT be wrapped in a type that
    renders identically.
  - A `str` that is a token renders bare. Text that is a sentence MUST render as
    a quoted, escaped DSL string literal ([§2.3](#23-dsl-text-forms)). Such a
    literal can hold a separator the ladder uses. A reader splits a layer
    outside the quotes.
  - A record MUST leave out a key whose value equals what the key declared it says
    nothing by. A record that measured nothing then collapses to its family name.
  - A record declaring exactly one key MUST use the family name as that key.
    For a record of one thing, the family and the key state the same thing.
  - The family name MUST be the class name without a trailing `Metadata`, in
    kebab case. A record whose reported name differs MUST state that name where
    its keys are declared.
  - Part zero of a line is the value's own type. It carries no key. It is not
    a measurement of the value. It is the value, and it is DSL text
    ([§2.3](#23-dsl-text-forms)) that pastes back. Every later part is a record.

Analysis rendering prints each reached definition once, with its Function
summary and node records ([analysis §2](./analysis.md#2-composed-analysis)).

### 2.9 Pattern declaration reports

`PatternPrinter` renders operation-declaration patterns as reports, not as
executable Python source. It is a pure MRO-dispatched visitor and takes no print
context:

```python
printer = PatternPrinter()
printer.written(pattern)       # value shape, with named holes
printer.rules(pattern)         # ordered, de-duplicated condition lines
printer.described(pattern)     # value shape with its declared conditions
printer.alternatives(pattern)  # flattened structural Or/Switch branches
printer.declaration(op_type)   # rendered declaration sections, still structured
printer.refusal(refusal)       # consumer-facing match failure
```

Layout values use single-line positional forms such as `Layout((r, W), (l,
1))`, `ComposedLayout(Swizzle(b, 4, 3), p, Layout(...))`, and
`ShardLayout(Layout(...), (B(), B(), B()), Mesh(...))`. Named wildcards print
their names, unnamed wildcards print `_`, and star captures print `*name`.
Predicate conditions retain structural traversal and authored declaration
order; de-duplication keeps the first occurrence. Declaration rendering MUST
traverse the authored pattern directly. Nested switches retain every branch
condition. `pattern.Or` lists its alternatives as a set. Tensor shape, dtype,
storage and layout retain their symbolic constraints. Parameter lines include
declared Enum domains, optionality and defaults. Ordinary boolean and other
literal predicates retain their value constraints.

`PatternPrinter()` has one rendering behavior. `written()`, `rules()`,
`described()` and `declaration()` MUST NOT enumerate Cartesian products or
hoist conditions across branches. `alternatives()` is an explicit enumeration
API, separate from declaration rendering; its bindings retain declaration order.
Every `Pattern` carries its own `predicates` slot. The structural line comes
only from that pattern's structural fields. Its predicate block comes
only from `pattern.predicates`. The printer MUST NOT infer one role from the
text produced for the other. `pattern.ShardLayout` patterns render all
three declared fields through the same visitor/rules dispatch: local layout,
shard attrs, and holder mesh. Instruction declarations call the reserved field
`execution mesh` everywhere, including the standalone facts field and the
declaration attributes section.

A refusal at a `pattern.Switch` reports its parameter name, actual subject,
and declared branch values: `param has no matching branch for subject;
branches: value, ...`. It does not report a predicate from a rejected branch.

Instruction reports use `match_data(paths, reason="")` and
`match_text(identifier, data)`. JSON provides `path`, an ordered list of
`{"name": ..., "value": ...}` entries, and `reason`. Values are printable strings.
All accepted paths merge by the first occurrence of each name; distinct values
join with `|`. Parameters and internal pattern captures receive the same
format. The text starts with the instruction identifier, then two spaces and
`name=value` entries separated by `, `. A refusal places its
`<parameter>: <failed-node text>` reason on the next indented line. A successful
candidate has an empty reason. Type inference uses the same rendering.
Refusal subjects use the same DSL notation as the report operands; dtype and
storage values use their surface names. Structural patterns use that notation
as well, rather than mixing Python repr with DSL text.
Standalone `refusal` renders the path and reason without an instruction id.

This report printer is separate from `PythonPrinter`: it does not inherit the
round-trip source printer, request import or mesh-name registration, or accept
a `PrintContext`. Pattern IR produces no text. Type inference uses
`services.describe_refusal` to render structural `Refusal` evidence without
creating an `ir` to `inspection` dependency.

## 3. Viewer

The viewer is the interactive HIR inspector. `Viewer(root).serve(port,
open_browser)` (root = `core.Function` or `Module`) starts a local HTTP server
and opens a browser page. The page lays the graph out **client-side** with the
vendored WebAssembly Graphviz build (`@hpcc-js/wasm`). No `dot` process exists.
The page offers pan / zoom, a detail panel, collapsible function regions, node
search, and upstream/downstream highlight on the rendered SVG.

### 3.1 Architecture

```
HIR Function / Module
        │  viewer.Builder (visitor)
        ▼
graphviz.Digraph  ──►  /api/dot?collapsed=<csv>   (DOT text)
   + DetailIndex   ──►  /api/expr/<visual_id>       (detail JSON, on demand)
                   ──►  /api/palette                (colour palette)
        │
        ▼ (browser)
@hpcc-js/wasm layout(dot, "svg", "dot")  →  innerHTML  →  SVG in #graph
        │
        ▼
d3-zoom pan/zoom · click → detail + highlight · search · collapse toggle
```

- **Backend** is the `tilefoundry.inspection.viewer` package. `Viewer(root)
  .serve(...)` ensures the vendored JS is cached. It then serves five GET
  routes and returns the bound port. The routes are `/` (page), `/static/<name>`
  (first-party files, then cached vendor JS), `/api/dot?collapsed=<csv>`
  (a fresh `viewer.Builder(root, collapsed).build().source`),
  `/api/expr/<visual_id>` (detail JSON formatted on demand from the
  `DetailIndex`), and `/api/palette` (the colour palette). The server runs on a
  background daemon thread; `serve` returns the bound port immediately
  unless `block` holds the process open. When `block` is unset it
  follows `open_browser`. An interactive call (`open_browser=True`)
  blocks until interrupted, so the page stays reachable. A programmatic
  call returns.
- **Builder.** `viewer.Builder` walks the HIR `Module` (or a `Function`
  that calls no function) directly into a `graphviz.Digraph`; there is no
  intermediate model. A direct call `FunctionRef((), name)` and a top-level
  `Function` share one unified emitter. A collapsed region renders as a
  stand-in node. An expanded region renders as a `subgraph cluster_<region_visual_id>`.
  Each region and call detail carries the context its references resolve
  from. An instance call
  (`child(x)`, `layers[i](x)`) is a call node titled by the reference's dotted
  path. The Builder does not expand it, since the instance may be chosen at run
  time. Its ports and its detail parameters share one naming. The naming is one
  `index` port per run-time index, then the names of the parameters its
  arguments bind. It leaves out the ConstTensor parameters that an instance
  entry omits.
- **Frontend** is `static/index.html` + `static/viewer.js` (first-party,
  committed). On load it fetches `/api/palette`, then renders `/api/dot`;
  each collapse toggle re-fetches `/api/dot?collapsed=...` and re-renders.
  Rendering calls `@hpcc-js/wasm` `layout()` to produce an SVG string that
  is injected via `innerHTML` (no d3-graphviz data-join).
- **Vendored assets.** The browser JS is NOT committed. `ensure_assets()`
  downloads each exact-pinned URL once to a user cache
  (`$TILEFOUNDRY_VIEWER_ASSET_DIR` → `$XDG_CACHE_HOME` →
  `~/.cache/tilefoundry/viewer-assets/<manifest-version>`), verified against a
  baked-in SHA256 manifest; any mismatch raises. The repo's `static/`
  holds only the first-party page assets (an allowlisting `.gitignore`
  keeps vendor JS out).

### 3.2 Visual identity + detail index

`visual_id` is the stable id of every emitted artifact:
`"__".join(call_path) + "__" + local`. The call path namespaces inline
expansions. So two calls to the same callee produce disjoint node ids and
disjoint detail entries. The canonical specialization signature likewise
disambiguates the variants of a dispatch prototype, which share the
base name. `region_visual_id` follows the same scheme, and collapse state
is a set of region ids.

`DetailIndex` maps `visual_id → DetailRef(hir_expr, kind, call_path,
region_visual_id?, param_index?)`. It is a click-lookup index, NOT a graph
model: it holds live HIR references, never pre-formatted panel JSON. Each
`/api/dot` build rebuilds and atomically replaces the index. So
`/api/expr/<visual_id>` always resolves against the currently displayed
graph. An id that was collapsed away returns 404.

### 3.3 Node rendering

- **Function node.** Title row: a `▼/▶` toggle port, the clickable
  `fn <name>` title, then one cell per parameter showing the param name.
  When expanded, the params span two rows. `:pin<i>` (top) is where the
  caller connects. `:pout<i>` (bottom) is where the body reads. So a
  single port is never both an external sink and an internal source. A
  collapsed stand-in instead carries `:out<i>` result ports. The cluster
  is tinted by nesting depth (an independent low-saturation channel).
- **Op call node.** The title row shows the op name and one input port per
  operand, labelled with the Op's declared field names. One field row follows per
  non-input attribute (`axis: 2`, `new_shape: …`). The result-type row comes last.
- **Return producer.** In an expanded function the real body producer of
  each return slot carries a bottom `▼ out<i>` marker. There is no separate anchor
  node. A region's direct return producers share one rank. Output
  ports live on the collapsed stand-in only — an expanded header has no
  output port (that would read as the function depending on itself).
- **Var / Constant / Tuple.** `Var` shows its name; `Constant` uses the
  compact pretty value (`const(0)` / `const([1.0f, …])`, truncated past 8
  elements); `Tuple` bundles its elements. Op attributes that are
  constants / types render through the [§2.4](#24-pretty-print--debug-display-contract) pretty-print, never raw
  `repr`.
- **Type text.** Graph labels and detail panels use the canonical type text from
  [§2.3](#23-dsl-text-forms). The text includes `Tensor[...]` and shard layout
  sugar when a scope binding is available. `Reshard` / layout attrs render through
  the
  same visitor (never raw `repr`).

### 3.4 Interaction contract

- **Detail panel.** Clicking a node title fetches `/api/expr/<visual_id>`.
  The panel renders `params` (name | type), `returns` (idx | type) and `attrs`
  (key | value). The backend formats them on demand from the live HIR expr. Type text is
  canonical ([§3.3](#33-node-rendering)); DimVar / `@storage` tokens are re-coloured client-side
  from `/api/palette` using the same rule as the graph. A stale id (after
  a collapse changed the index) yields 404 and the panel clears.
- **Upstream / downstream highlight.** Clicking a node also highlights its
  connectivity cone: unrelated nodes/edges dim, upstream edges take one
  colour and downstream edges another. A header selector chooses the
  direction — bidirectional / single / upstream / downstream — and
  re-applies to the current selection on change. Clicking empty canvas
  clears. Adjacency is derived from the rendered SVG (`g.edge` titles,
  ports stripped to bare node ids), transitively.
- **Search.** A header search box highlights nodes whose id or visible
  label contains the query and dims the rest. It re-applies after a
  re-render. It is independent of the highlight-direction mode.
- **Collapse / expand.** The `▼/▶` toggle cell on a function node flips
  that region's collapse state, which re-fetches `/api/dot?collapsed=<csv>`
  and re-renders. Collapse state is mirrored in the URL hash so a refresh
  restores it. Highlight/search are pure client-side SVG class switching
  and never re-render the DOT.
- **Pan / zoom.** Mouse wheel zooms and dragging pans (d3-zoom), composed
  on top of Graphviz's own layout transform.

### 3.5 File layout

Vendored browser JS lives only in the user cache, never in the repo.

## 4. Dump Integration

`tilefoundry.dump.Scope` + `FileDumper` / `MemoryDumper` / `NullDumper`
provide per-test, per-pass IR dumping (see [passes §6](./passes.md#6-top-level-api)).

```python
# example
from tilefoundry import dump
dump.dump("ir.py", src, dump.Flags.PASS_IR)
```

```python
class Flags(IntFlag):
    """Enumerate dump categories."""

    NONE = 0
    PASS_IR = 1
    CODEGEN_SOURCE = 2
    BUILD_LOG = 4
    ANALYSIS = 8
    ALL = PASS_IR | CODEGEN_SOURCE | BUILD_LOG | ANALYSIS


class Scope:
    """Install or narrow a dynamically scoped dump destination."""

    def __init__(
        self,
        subdir: str | None = None,
        flags: Flags | None = None,
        *,
        dumper: IDumpper | None = None,
    ) -> None: ...

    def dump(
        self,
        name: str,
        content: str | bytes | Callable[[], str | bytes],
        flag: Flags,
    ) -> None: ...


def dump(
    name: str,
    content: str | bytes | Callable[[], str | bytes],
    flag: Flags,
) -> None: ...
```

- constraints:
  - `Scope(subdir, flags)` MUST nest beneath the active scope and intersect
    its flags with the parent's. Without a parent it MUST remain a no-op.
  - `Scope(dumper=..., flags=...)` MUST replace the active scope.
  - Both `dump(...)` and `Scope.dump(...)` accept strings, bytes, or a
    no-argument callable returning either. Module-level `dump(...)` MUST NOT
    call the producer without an active scope. Both interfaces MUST NOT call
    the producer when the requested flag is disabled. When
    enabled, the producer MUST be called once immediately before writing;
    its exceptions propagate to the caller.
  - Plain child threads MUST start without the parent's scope; asyncio tasks
    MUST inherit a copy of the creating context.
  - Test output MUST be rooted at `test_results/<file-stem>/<test-name>/`.
    A non-master worker appends `__<worker-id>` to the test-name leaf rather
    than adding a worker directory. `pytest.mark.no_dump` disables it.
  - A completed `analyze(...)` call MUST dump its complete report data as
    `analysis.json` when `Flags.ANALYSIS` is enabled. Every conclusion in
    that dump MUST come from the selected typed records. The report layer MUST
    NOT reconstruct target-aware findings that no record carries.
