# Fused 3×3 Depthwise CFU — Implementation Wiki and 5×5 Roadmap

> **Scope:** Document the completed 3×3 depthwise CFU work from baseline through hardware/software integration and verification, then define the next steps toward a 5×5 depthwise CFU for MobileNetV3.
>
> **Status note:** Sections 1–11 describe the implemented 3×3 design and reported results. Section 12 onward is a proposed plan; it does not claim that the 5×5 CFU is already implemented.

## 1. Goal and background

The project extends the CFU Playground MobileNetV2 INT8 execution path. The existing 1×1 convolution CFU remains unchanged. A new 3×3 depthwise datapath is added to the same custom-function-unit system.

The work addresses three issues:

1. Depthwise convolution remains costly after 1×1 convolution acceleration.
2. A nine-product combinational MAC path can fail the FPGA timing target.
3. Neighboring stride-1 windows overlap, so loading every input window from scratch repeats data transfers.

The CPU remains responsible for TFLM execution, tensor traversal/addressing, bias addition, requantization, clamping, and output storage for the new depthwise path. The CFU computes the raw depthwise accumulation.

## 2. System architecture

```mermaid
flowchart TD
    A["INT8 MobileNetV2"] --> B["TFLM on VexRiscv / LiteX"]
    B --> C{"Operator supported by CFU?"}
    C -->|Eligible 1×1 convolution| D["Existing 1×1 CFU — unchanged"]
    C -->|Eligible 3×3 depthwise| E["New 3×3 depthwise CFU"]
    C -->|Other / unsupported| F["TFLM software fallback"]
    D --> G["Continue model execution"]
    E --> G
    F --> G
    G --> H["Software post-processing / output storage as required"]
```

The design is tightly coupled: TFLM invokes the CFU through custom RISC-V instructions. It is not a standalone DMA accelerator. The processor still controls the model and supplies operands.

### 2.1 Main responsibilities

- **Existing 1×1 CFU:** continues to handle its supported 1×1 convolution path.
- **3×3 depthwise CFU:** stores the current input window and weights, performs the nine-term MAC, and returns a 32-bit accumulation.
- **TFLM kernel / CPU:** checks eligibility, packs operands, traverses tensor coordinates, handles output addressing and software-side post-processing.
- **Fallback:** unsupported configurations remain on the reference TFLM path.

## 3. 3×3 depthwise operation

For one output position and channel, the operation is

\[
Y = \sum_{i=0}^{8} X_i W_i
\]

where the nine input values correspond to the nine filter weights. The layer’s quantization offsets are configured through the CFU interface. The CFU returns the raw 32-bit sum; bias, requantization, clamping/output offset, and storage remain in software for this path.

A depthwise filter is channel-specific. The important reuse opportunity is spatial: consecutive stride-1 windows in the same channel overlap.

### Diagram resources

The project material references these image assets:

- `3x3 dsc accumulation.png` — 3×3 input/filter multiplication and accumulation.
- `pipeline mac.png` — staged MAC accumulation.
- `sliding window.png` — horizontal window reuse.

If these files are present in the repository, copy them into a wiki image folder and link them using their exact filenames. Example links, assuming the images are copied to `wiki/images/`:

```markdown
![3×3 depthwise accumulation](images/3x3%20dsc%20accumulation.png)
![Pipelined MAC](images/pipeline%20mac.png)
![Sliding-window reuse](images/sliding%20window.png)
```

The Mermaid diagrams in this wiki are editable alternatives. The original PNG files were referenced in project material, but their exact repository path should be confirmed before publishing.

## 4. Custom instruction interface

| Instruction | `funct7` | Purpose |
|---|---:|---|
| `LOAD` | 40 | Load part of the input window and corresponding weights |
| `RUN` | 41 | Perform MAC accumulation and wait for completion |
| `GET_RESULT` | 42 | Read the completed 32-bit sum |
| `CONFIGURE` | 43 | Set offsets and reset per-layer state |
| `SHIFT_RIGHT` | 44 | Shift the retained window and insert a new input column |

`CONFIGURE` is issued once per accelerated layer. Three `LOAD` instructions populate the nine input/weight entries for the first window. `RUN` starts the computation; `GET_RESULT` returns the completed value. The control handshake must not report completion before the result register is valid.

```mermaid
sequenceDiagram
    participant CPU as TFLM / CPU
    participant CFU as 3×3 CFU
    CPU->>CFU: CONFIGURE (once per layer)
    CPU->>CFU: LOAD × 3
    CPU->>CFU: RUN
    CFU-->>CPU: Completion when result is valid
    CPU->>CFU: GET_RESULT
    CFU-->>CPU: 32-bit accumulation
    Note over CPU: Bias / requantization / clamp / store
```

## 5. Implementation phase 1 — dedicated 3×3 datapath

### Problem

The existing system accelerated eligible 1×1 convolution, but depthwise convolution still performed nine products and their accumulation on the processor.

### Change

A dedicated `Depthwise3x3Mac` unit was added beside the existing 1×1 datapath and connected through the CFU’s custom-instruction dispatcher. The existing 1×1 path was preserved.

### Data flow

1. The depthwise kernel checks whether the layer meets the dispatch requirements.
2. `CONFIGURE` sets offsets and resets state.
3. Three `LOAD` instructions transfer the window and weights.
4. The datapath interprets the quantized operands and forms nine products.
5. `RUN` accumulates the products.
6. `GET_RESULT` returns the raw sum.
7. The processor performs remaining quantized-kernel work and stores the output.

The first implementation formed products and reduced the nine values in a long combinational path. It was functionally testable but created a timing problem.

## 6. Implementation phase 2 — pipelined MAC and timing closure

The initial critical path included operand selection/adjustment, multiplication, and a nine-term reduction. The design was changed to register products and reduce them over three registered accumulation stages.

```mermaid
flowchart LR
    A["LOAD: unpack / offset-adjust"] --> B["Nine product registers"]
    B --> C["Stage 1: pair products → 5 values"]
    C --> D["Stage 2: reduce → 3 values"]
    D --> E["Stage 3: final sum"]
    E --> F["32-bit result register"]
    F --> G["GET_RESULT"]
```

- **Stage 1:** adds four pairs and passes the ninth product through, leaving five values.
- **Stage 2:** adds pairs and passes the remaining value through, leaving three values.
- **Stage 3:** forms the final sum and registers the result.

The reported width progression is 20-bit products, 21-/22-bit partial sums, and a 32-bit result. The control logic signals completion only when the result is valid.

The final C3 configuration met the 75 MHz target with WNS = **+0.322 ns**, TNS = **0.000 ns**, and zero failing endpoints in Vivado 2024.1. The exact pre-pipeline WNS should not be quoted unless the original report is available.

## 7. Implementation phase 3 — sliding-window reuse

### Observation

Two adjacent stride-1 windows share six of nine input values:

```text
Current window          Next window
[A B C]                  [B C J]
[D E F]  -- shift -->    [E F K]
[G H I]                  [H I L]

Retained: B, C, E, F, H, I
New:      J, K, L
```

### Hardware change

The CFU retains the input window and weights. `SHIFT_RIGHT` shifts the stored input window horizontally and inserts the new three-value column. Weights remain unchanged for consecutive outputs in the same channel.

**Important:** `SHIFT_RIGHT` updates the stored window; it does not calculate the MAC. The next `RUN` refreshes products for the shifted window and uses the same pipelined reduction. State tracking marks products stale after a shift so the MAC does not use products from the previous window.

```mermaid
flowchart TD
    A["Retained input and weight windows"] --> B["SHIFT_RIGHT: insert new column"]
    B --> C["Mark products stale"]
    C --> D["RUN refreshes products"]
    D --> E["Three-stage accumulation"]
    E --> F["GET_RESULT"]
```

### Instruction sequence

For the first eligible output in a row/channel traversal:

```text
LOAD × 3 → RUN → GET_RESULT
```

For subsequent eligible horizontal outputs:

```text
SHIFT_RIGHT → RUN → GET_RESULT
```

Stride-2 windows do not use the one-column shift transition. Boundary/padding cases and unsupported cases retain the conventional path.

## 8. Software traversal change

Hardware reuse is useful only if the same channel’s weights remain resident while the input window moves horizontally. A traversal that changes channel at every x position would repeatedly replace the stored weights.

For eligible stride-1 interior regions, the kernel therefore processes work in **output row → channel → horizontal position** order. It loads the first window for a row/channel and uses `SHIFT_RIGHT` for later horizontal positions. Other regions keep their conventional traversal and loading/fallback behavior.

This software loop transformation is part of the optimization; adding the hardware instruction alone would not guarantee reuse.

## 9. Dispatch and fallback rules

Project implementation notes specify the 3×3 CFU path for layers meeting these conditions:

- INT8 input and INT8 filter.
- 3×3 filter.
- Horizontal and vertical strides in `{1, 2}`.
- Dilation = 1.
- Depth multiplier = 1.
- `weights_offset == 0`.

`CONFIGURE` is issued once per accelerated layer. Unsupported layers fall back to the TFLM reference implementation. Sliding-window reuse is more restrictive than basic CFU eligibility: it applies to suitable stride-1 regions where consecutive horizontal windows can reuse the active channel’s state.

Keep this list synchronized with the actual dispatch condition in the active branch.

## 10. Verification

### 10.1 Gateware tests

The reported gateware suite passed **25/25 tests**, covering arithmetic vectors, signed/extreme operands, offsets, sliding rows, latency behavior, and the custom-instruction interface.

### 10.2 Host equivalence

The reported host campaign passed **400/400 cases**, with byte-identical outputs across the previous implementation, the optimized implementation, and the TFLM reference. The tested combinations included relevant shapes, padding, strides, offsets, bias, and quantization parameters.

### 10.3 Model-level check

The model was `mobilenetv2_a035_224_int8.tflite`. The referenced reproducible run used embedded input FNV1a checksum `0xbe3b0c0b`; the optimized execution reported Top-1 class 64 (`green_mamba`) with score 0.406250.

A runtime banner by itself is not proof that the accelerated path executed. Instruction counters and cycle measurements are stronger evidence.

### 10.4 FPGA resources and timing

Reported results for the Artix-7 XC7A100T target at 75 MHz:

| Configuration | Total LUTs | CFU LUTs | Total FFs | CFU FFs | BRAM | DSP | WNS | Failing endpoints |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1: existing 1×1 CFU | 6,187 | 1,511 | 4,504 | 1,081 | 15 | 8 | +0.962 ns | 0 |
| C2: add 3×3 CFU | 6,865 | 1,678 | 4,898 | 1,475 | 15 | 8 | +0.372 ns | 0 |
| C3: add reuse | 8,017 | 2,693 | 5,080 | 1,657 | 15 | 8 | +0.322 ns | 0 |

Reuse adds state/control logic and therefore increases LUT usage, even though it reduces end-to-end cycles. No additional BRAM or DSP slices were reported. Re-run Vivado for the exact source revision before using these figures as release evidence.

## 11. Measured performance and instruction counts

### End-to-end inference

| Configuration | Description | Cycles |
|---|---|---:|
| C1 | Existing 1×1 CFU; depthwise on CPU | 828,991,457 |
| C2 | C1 + 3×3 depthwise CFU | 615,396,021 |
| C3 | C2 + sliding-window reuse | 573,258,998 |

- C1 → C2: **25.8%** fewer cycles and **1.35×** speedup.
- C2 → C3: a further **6.85%** reduction.
- C1 → C3: **30.8%** fewer cycles and about **1.45×** speedup.

### Instruction counters

| Instruction | C2: no reuse | C3: reuse |
|---|---:|---:|
| `LOAD` | 2,529,552 | 726,864 |
| `SHIFT_RIGHT` | 0 | 600,896 |
| `RUN` | 843,184 | 843,184 |
| `GET_RESULT` | 843,184 | 843,184 |
| `CONFIGURE` | 17 | 17 |

LOAD instructions fell by **71.3%**, but that does not mean a 71.3% end-to-end speedup. Every output still requires execution and result retrieval, while software-side processing and other model operators remain. The measured end-to-end reduction from C2 to C3 is 6.85%.

## 12. Lessons learned

1. Functional correctness does not guarantee timing closure.
2. Pipelining is essential when a long arithmetic reduction dominates the critical path.
3. Sliding-window reuse needs both stateful hardware and compatible software traversal.
4. Instruction-count reductions and end-to-end cycle reductions are different metrics.
5. Reuse has a resource cost; evaluate speedup alongside LUTs, FFs, BRAM, DSP, and timing.
6. The existing 3×3 design is a foundation for 5×5 work, not proof that a 5×5 design will have the same timing or resource profile.

---

# 13. Primary next goal — 5×5 depthwise CFU for MobileNetV3

## 13.1 Why move to 5×5?

The primary goal is to support workloads with **5×5 depthwise convolutions**, particularly MobileNetV3. The current 3×3 implementation provides a starting point for instruction integration, retained window state, pipelined accumulation, software scheduling, and verification.

A 5×5 window contains **25 input values and 25 weights** per channel, so its product generation, storage, and reduction network are larger than the 3×3 design. For stride 1, adjacent 5×5 windows share **20 of 25 inputs** horizontally: only the five values in the new rightmost column are needed for the next window. This makes sliding-window reuse potentially valuable, but its area and timing must be measured.

## 13.2 Proposed architecture

The following is a **proposed design**, not an implemented result. `SHIFT_RIGHT_5` is a placeholder name; choose its instruction encoding after checking available function codes and deciding whether the 3×3 and 5×5 paths should share an engine.

```mermaid
flowchart TD
    A["MobileNetV3 INT8 depthwise operator"] --> B{"Supported 5×5 layer?"}
    B -->|No| C["TFLM reference fallback"]
    B -->|Yes| D["Configure offsets and state"]
    D --> E["Load first 5×5 window"]
    E --> F["Register 25 products"]
    F --> G["Pipelined reduction tree"]
    G --> H["32-bit accumulation result"]
    H --> I["CPU post-processing and output store"]
    H --> J{"Next position: eligible stride 1?"}
    J -->|Yes| K["Shift window; insert 5 new values"]
    K --> F
    J -->|No| L["Load next window normally"]
    L --> F
```

### Proposed hardware blocks

- **Window storage:** retain 25 input values and 25 weights for the active channel.
- **Product stage:** calculate and register 25 signed products.
- **Pipelined reduction:** reduce the 25 products over registered stages to avoid a long combinational path.
- **Window-shift control:** retain 20 overlapping inputs and insert five new inputs for eligible stride-1 movement.
- **Product-validity state:** mark products stale after shifting and refresh them before accumulation.
- **Result handshake:** expose a result only when the accumulation is complete.
- **Fallback:** unsupported quantization, stride, dilation, padding, or shape cases remain on the reference path until validated.

## 13.3 Decisions to resolve before coding

### A. Separate 3×3 and 5×5 units, or one configurable unit?

**Separate units** may be easier to validate but duplicate resources. **One configurable engine** may share control and arithmetic, but needs kernel-size-aware state, control, latency, and reset behavior. Compare area and timing estimates before selecting the architecture.

### B. Full or partial parallelism?

A fully parallel design uses 25 multipliers per active window. That may consume substantial LUT/DSP resources. Alternatives include a partially parallel MAC that reuses multipliers over multiple cycles or a hybrid implementation using selected DSP resources. Choose based on throughput, cycles, timing, and FPGA budget rather than assuming maximum parallelism is always best.

### C. Recompute all products after a shift, or retain reusable products?

The straightforward design refreshes all 25 products after a shift. A more advanced design could preserve products corresponding to overlapping input/weight positions and recompute only the new-column products, but this requires careful mapping and control. Treat it as a later optimization after a correct baseline is available.

### D. How should the reduction be pipelined?

Derive intermediate widths from signed range analysis and offset-adjusted input ranges. Do not simply copy the 3×3 bit widths. Test worst-case values and verify that accumulation cannot overflow before the result is returned.

### E. How should the kernel traverse outputs?

For eligible stride-1 regions, keep one channel active across consecutive horizontal positions so that its weights remain resident. Stride-2 and boundary cases should use the normal load/fallback path until explicitly supported and tested.

## 13.4 Step-by-step 5×5 implementation plan

| Step | Task | Evidence required |
|---|---|---|
| 1 | Profile MobileNetV3 and list every 5×5 depthwise layer, shape, stride, padding, and channel count | Layer inventory and baseline per-operator cycles |
| 2 | Define the functional contract: types, offsets, supported shapes, bias/requantization ownership, and fallback | Written specification and dispatch conditions |
| 3 | Estimate fully parallel, partially parallel, and shared-engine designs | Initial LUT/FF/DSP and latency estimates |
| 4 | Build a trusted 5×5 software/reference calculation | Directed vectors including signed extremes and quantization offsets |
| 5 | Implement basic 5×5 CFU without reuse first | Gateware arithmetic and completion-handshake tests |
| 6 | Close timing with registered products/reduction stages | Vivado timing report at the target clock, zero failing endpoints |
| 7 | Integrate a guarded path into the TFLM depthwise kernel | Firmware build and layer-level equivalence |
| 8 | Add 5×5 window-shift reuse | Correctness tests for consecutive stride-1 windows and state refresh |
| 9 | Optimize traversal for channel residency | Correct tensor ordering and instruction counters |
| 10 | Compare basic and reuse configurations | Cycles, counters, FPGA utilization, timing, and correctness |
| 11 | Run the full quantized MobileNetV3 workload | Reproducible end-to-end result and documented fallback coverage |

## 13.5 Evaluation matrix

| Configuration | Question answered |
|---|---|
| Existing system with software 5×5 depthwise | What is the baseline cost? |
| Existing CFUs + basic 5×5 CFU | What benefit comes from the datapath alone? |
| Existing CFUs + 5×5 CFU with reuse | What additional benefit comes from sliding-window reuse? |
| Optional partially parallel/shared design | What is the best resource/performance trade-off? |

Report end-to-end cycles, 5×5 operator cycles, instruction counts, LUTs, FFs, BRAM, DSP slices, WNS/TNS/failing endpoints, supported/fallback layer counts, and layer/full-model correctness. Keep instruction-count reduction distinct from end-to-end speedup.

## 13.6 Main risks

- **Resource growth:** 25 products and a larger reduction tree can consume significantly more logic.
- **Timing:** avoid a single long 25-term combinational reduction.
- **Quantization:** signedness, offsets, accumulation width, bias, and requantization must match TFLM.
- **State bugs:** full loads, shifts, configuration, and product refresh must maintain consistent state.
- **Stride and borders:** a one-column shift applies only to the appropriate stride-1 region.
- **Software ordering:** loop reordering must not mix channels or change output addresses.
- **Limited end-to-end gain:** other operators and CPU-side work may limit whole-model speedup.

## 14. Final objective

The completed 3×3 work demonstrates the full hardware/software co-design process: identify a bottleneck, add a specialized CFU, close timing with pipelining, exploit spatial overlap, align software traversal with hardware state, and validate correctness and end-to-end impact.

The next objective is to apply these principles to **5×5 depthwise workloads in MobileNetV3**. The aim is not merely to scale up the 3×3 arithmetic. It is to develop a resource-aware 5×5 datapath and dataflow that balances parallel multiplication, pipelined accumulation, retained-window reuse, software overhead, FPGA timing, and total inference performance.

## Appendix: repository areas to keep synchronized

Confirm exact paths in the active branch before publishing:

- `Depthwise3x3Mac` hardware and the CFU function-code dispatcher.
- TFLM depthwise kernel: eligibility checks, `CONFIGURE`, load/shift sequence, and fallback.
- CFU software wrapper/header: instruction wrappers.
- Gateware tests: arithmetic, offsets, extreme values, completion latency, shifting, and opcode dispatch.
- Host equivalence tests: optimized output versus previous kernel and TFLM reference.
- Runtime counters: verify actual instruction execution.
- Vivado reports: utilization and timing for the exact source revision.

Suggested wiki image layout:

```text
wiki/
├── fused-3x3-depthwise-cfu.md
└── images/
    ├── 3x3-dsc-accumulation.png
    ├── pipeline-mac.png
    └── sliding-window.png
```
