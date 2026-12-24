# TileFoundry Spec — Target

A `Target` is the immutable capability context compilation and the compiler
algorithms read. Architecture describes compilation identity and instruction
structure. Device describes fixed product resources. A target is a value that
answers questions about hardware. It does not own the operations that ask. It
answers only by projecting the facts an asking algorithm declared.

## 1. `Target`

```python
TargetT = TypeVar("TargetT", bound="Target")
FactsT = TypeVar("FactsT")
T = TypeVar("T")


class Target:
    """Identify a compilation backend."""

    name: ClassVar[str]
    hardware: ClassVar[HardwareSpec | None] = None

    @property
    def identity(self) -> str: ...

    @classmethod
    def from_installed(cls) -> tuple[Target, ...]: ...

    def capabilities(self) -> frozenset[str]: ...
    def documents(self) -> tuple[Document, ...]: ...
    def get_analyzer(self, selector: str) -> Analyzer: ...
    def resolve(self, base: type[T], *args) -> T: ...
    def torch_device_type(self) -> str: ...
    def validate_program_topology(self, topology: Topology) -> None: ...
    def get_facts(
        self,
        facts_type: type[FactsT],
        query: object | None = None,
    ) -> FactsT: ...


def register(cls: type[TargetT]) -> type[TargetT]: ...


def registered() -> Mapping[str, type[Target]]: ...


def bind(target: type[Target], base: type) -> Callable[[type[T]], type[T]]: ...
```

- constraints:
  - A custom Target MUST use one of two modes. A document-backed product adds
    complete Architecture and Device documents to an existing Target class. It
    MUST NOT add a product-specific Target subclass. A new backend implements
    the Target interface directly and answers its hardware through `get_facts`.
    It need not expose Architecture, Device, or hardware documents.
  - Do not inject bare Architecture or Device values into an existing
    document-backed Target. This mode bypasses document schema
    validation and the `facts_result` projection boundary.
  - `bind(target, base)` MUST register a subclass implementation under the exact
    `(Target class, base class)` pair. An implementation that is not a subclass of
    `base` MUST raise `TypeError`. A second binding for the pair MUST raise
    `ValueError`. The error MUST name the Target, base, and existing implementation.
  - `resolve(base, *args)` MUST call `create(self, *args)` on the implementation
    bound to `(type(self), base)`, or on `base` when unbound. Bindings MUST live
    at implementation class definitions; the Target layer MUST NOT import
    codegen implementations. Target subclasses do not inherit another class's
    bindings implicitly.
  - `Target.get_analyzer` MUST select the standard compute-cost, memory,
    roofline, and performance analyzers for every Target. Those algorithms consume
    only requested Facts, so a backend reuses them by answering `get_facts`, not
    by inheriting a backend-specific analysis base class. A missing Facts
    projection MUST fail when the selected analyzer requests it.
  - `facts_result`, `FactsError`, `TopologyFacts`, `TopologyLimits`,
    `MemoryExecutionFacts`, `MemoryHierarchyFacts`, `ThroughputFacts`, and
    `PerformanceServiceFacts`, `AlignmentQuery`, and `AddressAlignmentFacts`
    MUST be importable from `tilefoundry.target`.
  - `name` MUST be a non-empty class variable declared directly by every
    concrete registered Target class. It is the stable class registration
    identity, not a backend-family selector and not an instance value field.
  - `@register` MUST be the only Target registration form. It takes the
    class directly, accepts no decorator arguments, never constructs the class,
    and returns it unchanged.
  - Re-registering a class with the same module, qualified name, and registered
    name MUST be idempotent, including after a provider reload. A different
    provider claiming the same name MUST fail rather than replace the owner.
  - `registered()` MUST expose one read-only `name -> class` view. The
    view MAY be used for inspection but MUST NOT construct a Target.
  - `identity` MUST name one concrete Target value. It MUST be the device
    document ID for a document-backed Target. It MUST be the registered class `name`
    for a Target with no device document.
  - `hardware` MUST be the `HardwareSpec` of a class that owns hardware documents.
    It MUST be `None` for a class that owns none. A subclass inherits it and is not
    a second owner of its schemas.
  - `capabilities()` MUST return the names of the instruction capabilities the
    Target admits. The base returns the empty set. Instruction admission MUST read
    this method.
  - `documents()` MUST return the hardware documents the value was built from,
    architecture first. The base returns the empty tuple.
  - Core code MUST read a Target through the members this section declares. It
    MUST NOT read an attribute of a concrete Target class by name.
  - `from_installed()` MUST return every value of that registered class which can be
    constructed in the current environment. A class with no hardware documents
    MUST return its one parameterless value by default.
  - Authored Target parameters MUST accept a constructed Target instance or
    their documented omitted state. A string MUST fail and MUST NOT be resolved
    through registration.
  - Target values MUST remain immutable hardware values. Their getters select
    immutable descriptors and Facts, and a subclass inherits those selections
    unless it overrides or refuses them.
  - `get_facts(TopologyFacts)` MUST list every topology the Target
    admits, coarsest first, as the `TopologyLimits` of each. A Target that
    states none MUST answer the empty tuple: it runs one program per call.
  - `validate_program_topology` MUST reject a topology outside
    `get_facts(TopologyFacts)`. It MUST reject any resolved static extent that is not
    positive. It MUST reject any resolved static extent that exceeds the finite
    `max_logical_units` of its topology. The shared
    program check MUST use this method rather than reproduce a backend's
    topology limits.
  - A provider MAY import `Analyzer` from `tilefoundry.target`. Codegen base
    classes MUST be imported from their owning `codegen` modules.
  - `torch_device_type()` MUST return the torch device type holding the
    program's tensor arguments. The base implementation returns `"cpu"`; a
    backend for another device type MUST override it. CLI input generation MUST
    use this answer and reject an unavailable non-CPU device.
  - A missing getter capability MUST raise `UnsupportedCapabilityError`. The error MUST name the
    concrete Target class, its registration name, and the requested selector or
    Facts type.
  - Target values MUST NOT own code emission, linking, loading, or the public
    Analyze, compile, build, or jit orchestration.

### 1.1 `Architecture`

```python
class Architecture:
    """Describe compilation architecture identity and structural facts."""

    name: str
    max_threads_per_cta: int
```

- constraints:
  - `Architecture` is a Target-level marker. It marks the architecture-side value
    passed into a Facts projection and its Python reconstruction support.
    It is not a provider extension point.
  - A document-backed Target MUST accept direct values only through its
    backend-specific concrete Architecture type. A further product adds a
    document of that backend's schema; a further backend implements `Target`
    and `get_facts` directly.
  - Concrete backend architecture values MUST be immutable; `name` MUST be the
    stable architecture identity.
  - `max_threads_per_cta` MUST describe the architecture's static CTA thread
    limit when the architecture has a CTA thread topology.

### 1.2 `Device`

```python
class Device:
    """Describe one concrete device's fixed resource facts."""

    name: str
    sm_count: int
```

- constraints:
  - `Device` is a Target-level marker. It marks the device-side value passed into a
    Facts projection and its Python reconstruction support. It is not a
    provider extension point.
  - A document-backed Target MUST accept direct values only through its
    backend-specific concrete Device type. A further product adds a document
    of that backend's schema; a further backend implements `Target` and
    `get_facts` directly.
  - Concrete backend device values MUST be immutable and describe one device;
    `name` MUST be the stable product identity. Capacity, bandwidth, and
    throughput facts belong to concrete subclasses.
  - The split is by what the fact is a property of, not by which consumer reads
    it. An Architecture owns instruction legality and the per-parallel-unit
    structural limits every product built on it shares. A Device owns how many
    such units the product has, its memory system, and its throughput. A fact
    MUST be recorded on exactly one side; the other side MUST NOT restate it.

### 1.3 Target loading and extensions

```python
class LoadError(RuntimeError): ...


def load() -> Mapping[str, type[Target]]: ...
```

- constraints:
  - `load()` MUST import each `tilefoundry.targets` entry point once. Each
    `<name>` MUST point to `tilefoundry_<vendor>.<name>`. Importing it MUST
    complete target, operation, visitor, evaluator and pass registrations.
    Importing it MUST register a Target named `<name>`. Otherwise `load()` raises `LoadError`.
  - A backend MUST ship as `tilefoundry-<vendor>` with only the top-level package
    `tilefoundry_<vendor>`. It MUST depend on `tilefoundry==V` at its own version `V`.
    `load()` MUST reject other top-level packages.
  - A load failure MUST raise `LoadError` naming the entry point or
    distribution and cause. A failed load MUST allow retry; a successful load
    MUST make later calls no-ops.
  - Core MUST NOT import or re-export plugin implementations. CPU MUST remain
    available from `tilefoundry.target`; other backends MUST export target values
    from `tilefoundry_<vendor>`.
  - Importing `tilefoundry` MUST call `load()` once at the end of core
    initialization (`tilefoundry/bootstrap.py`). CLI, DSL lookup, stub generation
    and spec discovery use those registrations. They do not load again. Loading
    skips a plugin package already in `sys.modules`. A user who imports a plugin
    first has that package complete its own registrations after core
    initialization returns.
  - A plugin MUST install its specifications as package data under `docs/spec/`.
    After loading targets, `tilefoundry spec` MUST discover those files through
    `importlib.resources.files(entry_point.value)` in source and installed modes,
    naming each topic `<entry_point.name>/<filename stem>`.
  - `LinkableFunction`, `LinkableModule`, `LinkedFunction` and `LinkedModule` MAY be
    subclassed and bound with `@bind(TargetClass, BaseClass)`. The implementation's
    `create(target, *args)` MUST provide the instance selected by `resolve`.
    `InsertHostEntryPass` and `ConvertHIRToTIR` MAY be bound the same way; their
    `create` takes the Target and the `passes.Options`
    ([passes §7](./passes.md#7-implemented-passes)).
    `LinkableModule.link(project)` MUST contribute source and build settings to
    the shared `CMakeProject`; core MUST build the combined project once.
    A target receives each function and the functions built so far from the
    shared flow ([codegen §1.1](./codegen.md#11-execution-flow)).
    A Target that generates code binds `LinkableFunction` and `LinkableModule`.

## 5. `cpu.Target`

```python
# tilefoundry.target.cpu
class Target(tilefoundry.target.Target):
    """Identify the CPU host backend."""

    name: ClassVar[str] = "cpu"
```

- constraints:
  - `name` MUST be `"cpu"`.
  - CPU host Functions MAY coexist with device Functions in one module and are
    exempt from device hardware-fact equality checks.

## 6. Target ownership and compile resolution

- `tilefoundry.target` MUST own the Target abstraction and CPU implementation (`tilefoundry.target.cpu`);
  plugins MUST own their concrete targets. The IR package MUST NOT own Target
  classes.
- `cpu.Target()` MUST be the omitted-target policy for `core.PrimFunction` /
  `@prim_func` and `jit()`.
- There MUST be no global string-to-Target resolver. A registered name yields a
  class only through `registered()`. It never constructs a value.
- A `Target` belongs to a `core.Module` rather than an authored HIR `core.Function`.
  Target inheritance and its declaration rules are defined by
  [core-ir `target-inheritance`](./core-ir.md#target-inheritance).
- Analyze MUST obtain the Target from `Module.resolve_target()` and nowhere
  else. It does not accept a bare `Function`. It does not default an undeclared
  Target, because hardware-dependent results for an undeclared device are
  silently wrong. It does not read `Module.metadata["target"]`, the
  record of the codegen boundary ([passes §6](./passes.md#6-top-level-api)).
- The compile boundary resolves no default: `build` reports a Module that
  declares no Target ([passes §6](./passes.md#6-top-level-api)) rather than
  compiling against a guess. `cpu.Target()` is the authoring surface's
  omitted-target value, not one the compile supplies.
- A TIR `core.PrimFunction` retains its own `target`. It MUST be the exact Target
  instance resolved from its Module. No later stage rewrites it. It selects
  the bound emission classes that emit it. A synthesized host entry carries a
  `cpu.Target()`.
- Device Functions MUST be grouped by equal Target values in source order.
  More than one unequal device Target group MUST fail before any generator runs.

## 10. Installed hardware resources

Architecture and Device documents are the canonical authored hardware
database, and the only place a hardware number is written. Each is a complete
document in its own right; a target is the pair composed through a declared
compatibility, never a single combined record.

Each document belongs to the Target class that understands its versioned
schema. The class declares one `HardwareSpec` containing its immutable schema
builders and the package holding its built-in documents. There is no
cross-backend hardware registry.

### 10.1 Document envelope

```toml
[spec]
schema = "example.device/v1"
kind = "device"
id = "example.device"

[compatibility]
architectures = ["example.architecture"]

[facts.memory.main.bandwidth]
status = "unavailable"
conditions = "No validated number."
```

- constraints:
  - The envelope MUST carry exactly `schema`, `kind`, and `id`. `kind` MUST be
    `architecture` or `device`. An unknown envelope key MUST fail.
  - An architecture document MUST declare compatibility under `devices` and a
    device document under `architectures`. A pair MUST compose only when at
    least one side names the other; neither MUST be inferred.
  - Tables under `facts` are freely nestable namespaces owned by the target
    package named by `schema`. A leaf is identified by carrying `value` or an
    explicit `status`.
  - An available leaf MUST carry `value` and `origin`. An unavailable leaf MUST
    omit `value`, record `status = "unavailable"`, and state the reason in
    `conditions`. The string `"unavailable"` MUST NOT be used as a value, so no
    caller can read a placeholder as a number.
  - `origin` MUST name how the value was obtained. `vendor` is the vendor's
    published figure. `measured` is a value measured on the described host.
    `reference` is a value from a cited third party. `derived` is a value from
    other facts. `estimated` is a reading that no source states. A value not
    measured on the described host MUST NOT be recorded as `measured`. A reading
    rather than a citation MUST be recorded as `estimated`. `derived` and `estimated` MUST state how in
    `conditions`.
  - Compiler policy and a program's Topology extents MUST NOT appear in a
    hardware document. They are compiler inputs, not immutable hardware truth.
    A fixed-wave parallel capacity is a policy, even when its current value
    equals a device count. The `owner` of an explicit memory level is
    different. It MUST name one topology from the Target's hardware vocabulary,
    or the reserved word `target` for a whole-device allocation.
    The document states that ownership directly and MUST NOT encode it as an
    absent value.
  - Only explicit memory levels MUST record an owner. Implicit caches receive no
    program residency. An implicit cache MUST NOT add an owner leaf merely to make its
    capacity scope look like a Target topology.

### 10.2 Registry and resolution

- constraints:
  - A Target class that consumes hardware documents MUST declare one
    `HardwareSpec`. Its package MUST contain that Target's built-in documents,
    and its schema mapping MUST state every document format the Target accepts.
  - A `HardwareSpec` MUST resolve its documents by exact ID. There MUST be no
    cross-backend document table, search path, overlay, or partial document.
    Built-in package documents MAY be scanned lazily, but resolution MUST NOT
    depend on a previously constructed Target instance.
  - A schema name carries a version. A schema that requires a leaf its previous version did not
    MUST take a new version. A document written against the old version no
    longer loads. Without a new version, the failure is a missing fact, not a
    moved contract.
  - A Target's schema mapping is fixed by its class. A complete document MAY be
    adopted as another product only when its schema is in that mapping.
    Adding another schema adds a backend, not a hardware product.
  - Explicitly registered documents MUST be routed to the one registered Target
    class that declares their schema in its own `HardwareSpec`. An inherited
    reference to another Target's `HardwareSpec` MUST NOT claim that schema.
    Removing such a document MUST discard its ID and its resolved cache entry.
    It MUST NOT change the Target's built-in package data.
  - An adopted device document MUST NOT become available until its declared
    architecture document is present in the same `HardwareSpec`. Explicit
    registration MUST reject that incomplete pair and name the architecture
    document required first.
  - Device document IDs and every provider Target identity share one uniqueness
    boundary. A collision MUST fail before persistent registration. The failure MUST name the
    existing Target value. Registration MUST NOT choose one source by load order.
  - A schema MAY validate the documents of several products when they state the
    same fact paths. Such a schema MUST build one value type from all of them. A product is
    what its document records. A schema MUST NOT select a type by the identity
    a document declares.
  - A typed schema MUST validate exact fact paths, value types, units, required
    fields, and cross-field invariants. It MUST reject any leaf the document
    carries that the schema does not model. A misspelled key then cannot become
    an unused fact.
  - The schema MUST normalize units while it constructs the typed value. Algorithms see
    canonical integers such as bytes and bytes per second. They never see source strings
    or unit conversion.
  - A schema MAY model a leaf as optional. An optional leaf yields the recorded number, or
    `None` for a leaf recorded unavailable. The leaf MUST still be declared. A
    document says either what the value is or that there is none. A missing
    key MUST remain an error and MUST NOT become an absent value.
  - Resolution MUST retain each document's ID and content digest on the
    composed value. A compiled artifact can then name the exact resources it was
    built against. Editing any recorded value or its evidence MUST change the
    digest.
  - A Target constructor MUST accept a custom document through a filesystem
    path. The document MUST be complete and MUST retain its declared ID and digest.
    It MUST NOT enter that Target's available-ID namespace. It can then neither
    shadow nor replace an available resource.
  - These cases MUST each raise their own actionable diagnostic, not one shared parse
    failure: unknown IDs, unsupported schemas, unmodelled or malformed facts, malformed
    envelopes, duplicate document IDs, and incompatible pairs.
  - Reporting the resources behind a target MUST name both documents and their
    digests. A target composed from a directly supplied value has no document to
    report. It MUST say so. It MUST NOT name the installed resource it resembles.

## 11. Target Facts projection

A target-aware algorithm declares the immutable aggregate of facts it needs;
the concrete Target's `get_facts` method builds that aggregate. This is the one
boundary between a hardware specification and an algorithm's own view of it.

```python
class Target:
    def get_facts(
        self,
        facts_type: type[FactsT],
        query: object | None = None,
    ) -> FactsT: ...

    storage_owners: StorageOwners  # cached projection


class StorageOwners:
    order: tuple[str, ...] = ()  # Target topologies, coarse to fine.
    owner: Mapping[StorageKind, str] = {}

    def private(self, storage, topology) -> bool: ...


class TopologyLimits:
    """The program-side and machine-side unit counts for one topology.

    Attributes:
        name: Topology being stated.
        max_logical_units: Maximum units a program may declare, or None.
        max_physical_units: Machine units the topology divides over, or None.
        from_target: Whether the target instance supplies extent and unit ids.
    """

    name: str
    max_logical_units: int | None
    max_physical_units: int | None
    from_target: bool = False


class TopologyFacts:
    topologies: tuple[TopologyLimits, ...]
    parallel_topology: str | None = None

    def topology(self, name: str | None) -> TopologyLimits | None: ...
    def parallel(self) -> TopologyLimits | None: ...


class MemoryExecutionFacts:
    topologies: tuple[str, ...]


class AlignmentQuery:
    op: expr.Op
    operand: str
    type: types.TensorType


class AddressAlignmentFacts:
    bytes: int
```

- constraints:
  - `AlignmentQuery` is a frozen dataclass naming the selected instruction,
    its `ParamDef` operand name, and the operand type. The type's storage names
    the memory level; its layout retains the swizzle.
    `get_facts(AddressAlignmentFacts, query).bytes` MUST give the operand's
    required starting-address alignment in bytes. The base Target MUST return
    `AddressAlignmentFacts(1)`, imposing no additional requirement.
  - `MemoryExecutionFacts.topologies` MUST list the Target's execution topologies
    admitted for synchronous Copy and Fill. Each name MUST occur in
    `TopologyFacts.topologies`. An empty list admits no memory execution scope.
    Shared instruction matching MUST specialize the memory mesh wildcard from
    this projection before checking operands.
  - `storage_owners` projects `MemoryHierarchyFacts` once: each storage's
    owner topology, and `TopologyFacts` order. Storage is private to a unit of
    its owner topology and of each coarser one; the owner `target` is shared.
    `StorageOwners()` is the value for no target: no storage is private.
  - `max_logical_units` is the program-side declaration limit.
    `max_physical_units` is the machine-side count of units the topology
    divides over, independently of hardware residency limits.
  - `parallel_topology`, when present, MUST name an entry in `topologies`.
    `parallel()` MUST return that entry. An empty aggregate MUST use `None` and
    return `None` from `parallel()`.
  - A subclass MUST inherit its base Target's projections through normal Python
    inheritance. It MAY override `get_facts` for hardware that differs and
    delegate unknown requests to `super()`.
  - A missing projection MUST fail immediately and MUST NOT fall back to a
    built-in Target or substitute built-in hardware values.
  - A Facts aggregate MUST be a frozen dataclass. Aggregates MUST NOT inherit
    one universal Facts base.
  - `query` is owned by the requesting algorithm. A hardware-only
    projection MUST require it to be absent, while a program-dependent one MAY
    validate its own private query type. There is no common query base or
    mandatory public program-view type.
  - A returned value that is not an instance of the requested Facts type MUST
    fail at the projection boundary. It MUST NOT fail inside the consuming algorithm.
  - Projection MUST be a read. It MUST NOT analyze IR, build a constraint model,
    solve, or export a plan. It MUST NOT mutate the Target, the IR, or runtime
    state. It only converts what the specification already records.
  - There MUST be no public Facts registration step or global Target Facts
    table. A custom Target provider registers only its Target class.
