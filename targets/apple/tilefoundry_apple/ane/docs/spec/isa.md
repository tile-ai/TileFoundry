# TileFoundry ANE Spec — ISA

The H14 byte layer represents configuration writes as task descriptors (TDs).
It encodes words and shares feature-map geometry with HWX and runtime bindings.

## 1. Fields and blocks

```python
class BitField:
    """An inclusive bit range in a word at a byte address."""

    addr: int
    hi: int
    lo: int

    def get(self, word: int) -> int: ...
    def put(self, word: int, val: int) -> int: ...


class Block:
    """A contiguous range of configuration words with named fields."""

    base: ClassVar[int]
    end: ClassVar[int]
    fields: ClassVar[dict[str, BitField]]

    def pack(self, **name_val: int) -> Writes: ...
```

- constraints:
  - `get` MUST return unshifted bits. `put` MUST preserve bits outside the field.
  - A field value MUST fit its bit range and satisfy any declared value restrictions.
  - A field for a floating-point operand takes its integer bit pattern.
  - A block covers aligned word addresses in the half-open byte range `[base, end)`.
  - `Block.pack` MUST combine named fields into words that start at zero.
  - `Writes` MUST retain the mask of every explicitly assigned field, including zero values.

## 2. Packets

```python
def serialize(image: Mapping[int, int]) -> list[Packet]: ...
```

- constraints:
  - `serialize` MUST reject addresses outside the aligned configuration words.
  - `serialize` MUST keep each packet inside one block and order its values by increasing address.
  - Direct `Packet` encoding MUST reject addresses outside a declared block or crossing blocks.
  - RUN carries up to 64 consecutive words. MASK selects words within 16 words after its first word.
  - At each lowest pending address, compare the RUN and MASK candidates. Choose RUN on a tie.

## 3. Intrinsics

```python
class TensorDesc:
    """A feature map's memory layout as the DMA and the L2 buffer address it."""

    dtype: str
    shape: tuple[int, int, int, int]
    strides: tuple[int, int, int, int]

    def from_shape(cls, dtype: str, shape: tuple[int, int, int, int]) -> "TensorDesc": ...
    def validate(self, layout: str = "canonical") -> None: ...
    def validate_feature(self) -> None: ...


def load(source: TensorDesc) -> dict[int, int]: ...
def store(destination: TensorDesc) -> dict[int, int]: ...
def compute_pe(kind: TaskType, output: TensorDesc, **operands) -> dict[int, int]: ...
def compute_ne(op: NEOp, **operands) -> dict[int, int]: ...
def splice(*parts: Mapping[int, int]) -> Writes: ...
```

- constraints:
  - `isa/tensor_desc.py` MUST own the single feature-map description: dtype (`f16` or `f32`),
    NCHW shape and strides in elements. Names and addresses belong to I/O bindings.
  - `from_shape` MUST derive canonical strides: rows align to 64 bytes, a channel plane spans
    one height of rows, and a batch spans all channel planes.
  - Canonical validation MUST compare only axes with extent greater than one. Byte strides
    and storage size MUST fill singleton axes from the padded inner geometry.
  - Declared layouts MUST have unit W stride for non-singleton W, non-overlapping rows,
    planes and batches, and a positive storage extent below 2**63 bytes. A plane covers its
    padded rows; a plane of one row covers only its W elements, as an L2 `[1, C, 1, 1]` map does.
  - `TensorDesc.l2_channel`, `l2_row` and `l2_extent` MUST derive the L2 pitches and extent from the
    logical shape. Intrinsics MUST receive fp16, N=1 feature maps.
  - `TensorDesc.validate_feature` MUST own this dtype/batch precondition for intrinsics,
    TIR tensor conversion and template entry points. General descriptor geometry still admits f32
    and multiple batches.
  - `load` MUST program the source DMA of one feature map into the planar L2 block at its given base;
    `load_chained` MUST program an L2 source at its given base without DMA.
  - `store` MUST program the L2 result block at its given base and, when it writes out, the result DMA.
  - `compute_pe` MUST program the planar engine options and declare the task kind.
  - `compute_ne` MUST program the neural engine op and MUST arm the kernel DMA path.
  - A primitive MUST build its words from declared fields only. It MUST NOT shift a value into
    position by hand.
  - DRAM bases MUST remain relocatable addends; L2 bases MUST use the planned byte offsets.
  - `splice` MUST combine disjoint field writes and accept repeated equal assignments.
    Different values on overlapping masks MUST raise `ValueError`, including explicit zero
    assignments. Nested splices MUST preserve masks. A plain mapping assigns complete words.

## 4. Default image

```python
RESET_IMAGE: Mapping[int, int]
```

- constraints:
  - `isa.fields.RESET_IMAGE` owns effective decoder defaults.
    `COMPILER_ELIDABLE_WORDS` lists configuration words that codegen may omit when
    they match the compiler initializer.
  - The image MUST hold the value every descriptor starts from, so a word that still holds it is
    not restated.
  - The image MUST NOT hold the node id, which every descriptor writes even at its default.

## 5. Task descriptors

```python
class TD:
    """A task descriptor: a header followed by an ordered packet sequence."""

    def from_values(
        cls, values: Mapping[BitField | int, int], *, base: Mapping[int, int] | None = None, tid: int = 0
    ) -> "TD": ...
    def to_bytes(self) -> bytes: ...
    def writes(self) -> dict[int, int]: ...
    def size_words(self) -> int: ...
```

- constraints:
  - A TD MUST retain its task ID and header as immutable construction values.
  - The header carries the task ID and word count. A dependency flag adds a dependency ID word.
  - `from_values` MUST apply raw words before fields and reject invalid configuration word addresses.
  - Raw words MUST satisfy every named field domain, including before optional base-value elision.
  - Nonzero reserved bits MUST be rejected as not decoded yet.
  - `validate` MUST check every packet and the effective register map from `RESET_IMAGE` plus
    this TD's writes, including flagged address addends. No preceding TD supplies reset values.
  - For field-only writes, `from_values` MUST start from the base word or zero if it is absent.
  - `from_values` MUST omit resulting words equal to words present in `base`.
  - `writes` MUST report literal writes. A later literal write to the same address takes priority.
  - `size_words` MUST count the header and packet words, not alignment padding.
  - `to_bytes` MUST encode little-endian words without stream framing.

## 6. Program stream

```python
class Program:
    """One stream of descriptors with a preamble and alignment padding."""

    tds: tuple[TD, ...]

    def to_bytes(self) -> bytes: ...
```

- constraints:
  - The stream MUST start with one preamble. Each descriptor MUST start at a 16-byte boundary.
  - The stream MUST fill gaps between descriptors with zero bytes and end at the last descriptor word.

## 7. Headers, reset image and packet framing

A task header uses an address space separate from the configuration registers.
Its first word carries task ID, task size and flags. Byte offsets `0x04`, `0x08`,
`0x10`, `0x18` and `0x1C` hold estimated cycles, event mask, debug-event mask,
DRAM event mask and control flags. A dependency sets control bit 1 and adds a
ninth header word with the dependency ID. Codegen preserves that dependency
when replacing a descriptor's header.

The default control word enables task status. Codegen leaves cycle and DRAM event
estimates at zero; they need network cost information beyond stream position.
Neural tasks set engine-enable bits 16–18 to
`ceil_log2(selected nodes) + 1`, and planar tasks leave the code clear. The current NE
schedule selects 16 nodes.

| Position | Event mask | Debug mask | DRAM word |
|---|---|---|---|
| Single | `0x2A` | `0x00FFF868` | 0 |
| First | `0x08` | `0x00FFF868` | 0 |
| Middle | 0 | `0x00FFF800` | 0 |
| Last | `0x22` | `0x00FFF868` | 0 |

The debug-mask variant `0x68` selects event groups and remains outside the
positional default. Each TD starts from the reset configuration independently;
word elision never inherits a prior TD's writes. Intended explicit operation,
control and relocation writes remain present when they agree with a reset word.

A packet's 32-bit header holds a base word address in bits 0–14. RUN uses bits
15–20 for count minus one and bits 21–30 for relocation flags. MASK sets bit 31
and uses bits 15–30 as the window after its first word. The emission pipeline
orders coefficient DMA, common configuration, source DMA, L2, PE, NE and
result DMA. Extended coefficient address pairs precede source, second-source
and destination pairs; single-word extended slots follow the pairs.

The task-size field holds at most 2047 words. Streams begin with the 16-byte
preamble `01000000000000000000000000000000`. A descriptor near a 64-byte boundary
can receive marker packets before its extended address packets. If its end,
rounded to 16 bytes, is on that boundary, a gap shorter than 8 bytes gets one
8-byte marker packet, a gap of 8–15 bytes gets two, and a larger gap gets none.
Each marker writes `0xDEAD` through the destination marker field.

Coefficient register addresses are declared once as `KernelDMA` fields.
`COEFFICIENT_RELOCATIONS` maps their low-word addresses to patch widths: three
64-bit pairs and three 32-bit singles. Extended-packet flags are a separate
encoding choice, so the serializer uses the applicable subset of these slots.
`serialize` takes the flags per base register; `RELOCATION_SLOTS` is the default.

## 8. Field formulas and staging

`rules.channel_groups` computes the log2 number of 16-channel groups, returning
zero for one group. `rules.convolution_groups` caps it at `OCG_MAX` = 4 for a
convolution's OCG: a coefficient lane computes `2**OCG` of its outputs in each pass,
at most 16. The OCG field resets to 3, so a descriptor whose OCG is 3 states no
`0x001C` word. Apple's convolutions program `min(channel_groups, 4)` and omit the word
at code 3 (80–128 output channels). `active_nodes` stores the ceil-log2 of selected
NE nodes. `shift` clamps the ceil-log2 of a selected work-unit count to 0–4; the
current schedule retains its supported geometry and shift policy. `unicast_channels` rounds the number of
16-channel groups up to a power of two and caps it at 8; `rules.check` requires it,
and fill-lower-nodes exactly when it exceeds 1, on a transposing bypass. These
formulas follow the decoded encodings.

With channel step `ch` and channel count `channels`, the staged depth is
`channels × ch`. The L2 row stride is that depth on both engines: the device
computes identical results for every row stride that covers the depth, so no
guard band is programmed.

Feature-map DRAM rows align to the shared `SURFACE_ROW_ALIGN` of 64 bytes;
L2 rows align to 16. A singleton extent causes the DMA row-stride field to
remain zero. Pitch generation and effective-register validation share
`TensorDesc.l2_row` and the constraints in [§9](#9-verified-transfer-validation).

The neural width code is a power-of-two subdivision of 256 bytes. The dense row
MUST divide 256 exactly before its ratio is tested for a power of two. An explicit
code MUST lie in 0–4 and equal the shape-derived code. Other row subdivisions are
rejected as not decoded yet; contradictory explicit codes are errors. A transposing
bypass programs the preferred, minimum and maximum shift slices of `0x0038` to the
code; an identity bypass programs only the maximum slice.
A convolution reading from DRAM programs its kernel height and width, horizontal
and vertical stride, and left/top padding through the declared kernel-window
fields. Its output offsets are both one. A bias selects `0x0D04[4] = 1` and is read
from the coefficient lanes ahead of the weights. ReLU selects the native nonlinear mode
and reserves no lookup-table bytes in the coefficient stream. A lookup-table
nonlinear selects the listed mode `0x0D04[17:16] = 2`, leaves the LUT-mode bit in `0x0D00`, the LUT
enable `0x19E4` and its size and bases at reset, and reads the 128-byte table at
the start of every coefficient lane, so the lane offsets and buffer sizes cover
the table, the bias words and the weights.
`0x0D00` selects the kernel format in `[1:0]`, a palette in `[2]` and the stored
index width in `[7:4]`. Dense fp16 weights leave the word at reset. A 4-bit palette
programs `0x46`, as Apple's compiler does for `constexpr_lut_to_dense` weights; its
1, 2, 6 and 8-bit palettes program `0x16`, `0x26`, `0x66` and `0x86`. Apple's int8
weights program `0x81` (format 1, width 8): a per-tensor scale goes to the post scale
`0x0D10` with binary point 0, a per-channel scale sets `0x0D04[14]` and leads each
lane with one fp16 scale word per output, then bias words divided by the scale, then
the int8 weights. Code generation emits 4-bit palettes and, for ordinary 1x1
convolution with one table per weight window, 6- and 8-bit palettes. It does not
emit 1- or 2-bit palettes or the int8 layout.

## 9. Verified transfer validation

`isa/dma.py` decodes enabled tile DMA from access types and routing, independently
of base-word presence. It accepts DMA_READ source/result, an enabled destination,
source routing 1 for unary or 3 for binary, and second-stream plus PE second-source
2 (add, multiply, min, max) or 3 (subtract: first minus second source) for binary.
Complete-height unary and neural-engine continuation additionally accepts L2_READ
source, result or both, and so does a binary whose two sources are both L2_READ,
with second-source access code 0 and source routing 1. The second-source access
field occupies `0x0504[24:23]`, with code 2 for the supported second-source DMA route. A pool and a spatial reduction
accept an L2_READ source and either result; a pool's L2 source keeps the task words of
its DMA-source form, confirmed on the device. A convolution that reads L2 may change
the channel count; one whose kernel is taller than one row may also shrink the map, and
reads the source rows its windows cover. A descriptor
with neither DMA nor
a second stream that programs an L2 channel or row pitch keeps both in L2; its
geometry comes from the common block alone.
An L2 result MUST disable destination DMA and buffer mode; an L2 source MUST omit
source DMA. Its channel and row pitches MUST be explicit; depth/group pitches
and source DMA format MUST stay at reset zero, matching the decoded
`load_chained` form. Two exceptions follow Apple's layer-normalization tasks: a
reduction of a one-row map with `0x0034[10]` set keeps its result as one L2 row of
`cout` values and programs no result pitches, and a resident binary with `0x0034[7]`
set reads a one-channel second source with a row pitch and no channel pitch.
Other access/routing combinations are rejected as not decoded yet.

The verified transfer format is fp16, N=1, depth=1, common formats 2 and tile format
`(format_mode, trunc, shift, memory_format, offset_ch, interleave, cmp_vec)` equal to
`(1, 3, 0, 2, 0, 1, 0)`. Destination FIFO and both zero-pad flags are one.
Depth/group DMA strides are zero. Other formats, transpose controls and padded
footprints other than the convolution and pools below are rejected as not decoded
yet. The DMA footprint includes the last effective row rounded up to 64 bytes; it does not generalize to other
compressed or tiled encodings.

Source and second-source geometry is `(cin, hin, win)`. Destination geometry is
`(cout, hout, wout)`, except spatial reduction writes `(cout, 1, 1)` while declaring
the input spatial geometry. The verified NE bypass C/W transpose declares source
geometry at both ends, uses the unicast count and fill-lower-nodes that
`rules.check` relates to its channels, reads its source by DMA or from L2, and writes
`(wout, hout, cout)` out by DMA or into L2, or `(hout, wout, cout)` when it exchanges the row
and channel pitches of its result. DMA stride fields are in 64-byte units. A zero row stride in
a singleton geometry uses its canonical padded row. Rows MUST cover width × 2 rounded up to 64 bytes; channel strides MUST cover
height × row when the transfer spans multiple channels. `tile_height` MUST lie in `[1, hout]`.
Elementwise declared geometries MUST agree; pool/conv output dimensions MUST
match their positive kernel window, strides and padding, a pool's one window more when a
last partial window starts inside the map. Only top and left padding
are encoded; the output dimensions imply equal bottom and right padding. The decoded
padded windows are an NE convolution with a 3×3 kernel, stride 1 and padding 1, and
the pools that the Pool emitter admits; the source DMA reads the unpadded
`(cin, hin, win)` map. Other padded windows are rejected as not decoded yet.

`L2_CAPACITY` is defined once in `isa/dma.py` as 2 MiB. For each pass, source,
second-source and result intervals MUST end within that capacity and MUST be
disjoint. L2 byte bases and strides are the fields multiplied by 16. The checked
envelope reserves complete staged rows. A row stride MUST cover the staged depth
`channels × align16(width × 2)`; channel strides MUST cover the aligned width. A stated depth or group stride
MUST cover the staged depth. Pool source rows include the kernel halo, up to the source height;
reduction reserves one result row. A DMA result that leaves its row stride zero occupies the depth, or
one source row for a reduction. An L2-only result MUST explicitly program its
channel and row pitches to the staging geometry that its consumer uses. Depth
and group extents remain one.
Every overlapping live interval MUST be rejected, including equal-geometry 1×1
convolution source/result intervals with alias bits set. The one exception is a
planar unary that reads its source by DMA and keeps its result in L2: its result
MAY occupy exactly the interval its source lands in, which the device computes
correctly; a partial overlap is still rejected. Alias bits describe the relation
between a task access and an earlier overlapping peer access.
The result address field is `L2.l2_result_address` at `0x0534[20:4]` in 16-byte units.
`validation.validate` MUST also
require each L2 source to match an earlier result interval and shape that no
intervening DMA staging or result write has overwritten. A one-row source MAY instead be
tiled by such results of its width: they follow each other without a gap over its interval,
each spans its channels times `align16(width × 2)`, and their channels add up to its own.
Apple's attention programs this: four convolutions write the channel windows of one L2 map
and one task reads the map whole.

Coefficient lane count MUST equal the number of enabled coefficient DMA slots.
The emitter checks its planned count and the container checks the effective slot
enable fields against the bound coefficient layout. Unequal counts are rejected
as not decoded yet; packing and slot programming for equal counts stay unchanged.
All enabled DMA transfers carry the low eight bits of the task's zero-based
ordinal in their user tag. Kernel ID is allocated separately; the current schedule
uses the task ordinal plus one for coefficient tasks. The last task sets the
KernelDMA end-of-network bit. Streamed lanes use the same KernelDMA fields.
Lane `i` starts at `i * stride` relative to the section base and reads `stride`
bytes. Both fields store units of 64 bytes.

## 10. Runtime storage and host tensors

The C ABI `TensorDesc.storage_bytes` MUST be emitted from the Python descriptor's
`storage_bytes`: `(N - 1) * byte_batch_stride + C * byte_channel_stride`, including
complete padded channel planes. The launcher rounds that reservation to 16 KiB
and MUST check that `IOSurfaceGetAllocSize` covers it. It MUST NOT substitute the last
logical element's span for this reservation.

Host I/O tensors MUST be CPU device 0 with matching fp16 dtype, four-dimensional
shape and nonnegative strides. Positive noncontiguous strides and byte offsets
are supported. Pointer, count, shape and index-overflow checks precede host copies.
Python packs contiguous OIHW fp16 weight bytes after checking the host tensor
and taking a contiguous snapshot.
