# Phase 1.7 cost worksheet

**Conditional service pass, unresolved area.** At 10 MHz a job has 1,280,000 cycles. The serial schedule estimates 1,250,504 cold and 235,014 warm. The cold margin is only 29,496 cycles (2.9496 ms). This is a planning model, with no measurements of implemented clocks, area, power or energy.

## Graph and storage

[budget.py](../../sentinel/p17/budget.py) reads the instantiated kernels, strides, BN widths and p14 dependency graph. Forward hooks independently counted the actual sparse convolutional and linear operations. Removing the 96 × 36 plus 36-bias classifier and adding 192 weights plus one bias gives 34,832 − 3,492 + 193 = **31,533** deployed parameters before BN folding. Training holds **35,025**. The FP32 model retains the existing PCM16 input.

| Layer | Cold / warm time rows | Cold / warm neural MACs |
|---|---:|---:|
| Log-Mel input | 56 / 8 | separate frontend |
| Stem, 8 channels | 53 / 8 | 135,680 / 20,480 |
| DS block, 20 | 25 / 4 | 56,000 / 8,960 |
| DS block, 40 | 11 / 2 | 48,400 / 8,800 |
| DS block, 64 | 7 / 2 | 44,240 / 12,640 |
| DS block, 96 | 2 / 1 | 28,416 / 14,208 |
| Two 96 × 96 mixer projections | 2 / 1 | 36,864 / 18,432 |
| Wake | 1 / 1 | 192 / 192 |
| **Total** | | **349,792 / 83,712** |

A MAC is one multiply-accumulate. Counts include zero-padded frequency taps. Warm rows are the set difference from the prior job shifted by eight frames. Early idle hops still update G4b and PCM. Steady warm service at 7.8125 decisions/s needs 654,000 neural MAC/s. Repeated cold work would need 2,732,750 MAC/s. No workload duty or silicon power benefit is inferred.

| Resident resource | Logical bytes | 32 KiB macro equivalents in this example |
|---|---:|---:|
| Raw ring (16,384 × 2) | 32,768 | 1 |
| Parameters + BN running statistics (552 channels) | 126,132 + 4,416 | 4 |
| Cache + two embeddings + layer scratch | 73,216 + 768 + 2,048 | 3 |
| Complex FFT scratch | 4,096 | 2 in lockstep |
| Power and Mel accumulators | 1,156 | 1 |
| Hann, twiddles, sparse Mel indices and weights, normalization | 8,264 | 1 |
| Gate and control allowance | 2,048 | 1 |
| **Total** | **254,912** | **13 (425,984 bytes)** |

The cache reserves both old and newly produced rows at each level (2,048 / 7,808 / 4,640 / 2,080 / 1,152 / 576 scalar slots). Working storage excluding parameters, BN statistics and constant tables is 116,100 bytes. The macro illustration reserves separate single-port address spaces and rounds each up to 32 KiB. The FFT scratch reads a complex pair from two parallel banks. Python tensors and pack buffers are software overhead. The estimator assumes direct indexed hardware access and resident weights.

The [IHP 8192 × 32 LEF](https://github.com/IHP-GmbH/IHP-Open-PDK/blob/e73adb4045731ddec21634146d536380057f6a26/ihp-sg13g2/libs.ref/sg13g2_sram/lef/RM_IHPSG13_1P_8192x32_c4.lef) dimensions specified in the brief are 1,520.16 × 618.30 µm. Three macros occupy about 2.82 mm². Thirteen would occupy **12.22 mm²** before logic or pads, exceeding the supplied 5 mm² total target. This full-FP32 allocation is infeasible for that area budget. Macro choice, actual banking, smaller storage and later arithmetic decisions remain open. No implementation work on them was performed.

## Cycle model

| Serial charge | Cold cycles | Warm cycles |
|---|---:|---:|
| Spectral frontend | 675,864 | 96,552 |
| Neural including BN, residuals, output | 427,616 | 99,168 |
| Continuous PCM writes and gate | 19,944 | 19,944 |
| Transfers and serialized writebacks | 17,408 | 2,944 |
| Startup | 20,000 | 512 |
| Additional service stalls | 89,672 | 15,894 |
| **Total** | **1,250,504** | **235,014** |
| **At 10 MHz** | **125.0504 ms** | **23.5014 ms** |
| Interrupt offset rounded up to 16 kHz | 2,001 samples | 377 samples |

Assumptions chosen for this estimate follow.

- Process oldest PCM first. The earliest cold sample is 1,792 samples from overwrite, leaving 112 ms before that location is reused. Startup plus frontend, gate, transfer and even the entire stall allowance total less than this. No concurrent CNN/FFT credit.
- Per spectrum, budget 512 window cycles, nine 256-butterfly stages with four cycles per butterfly and 16 drain cycles per stage, three cycles for each of 257 powers, two per nonzero Mel tap (489), 12 per log and 64 for normalization. Two complex reads then two complex writes serialize the scratch port. A pipelined butterfly and dedicated coefficient access are assumed.
- Allow one neural MAC/cycle using independent weight and activation ports. Budget four cycles per intermediate for precomputed BN affine scales and offsets, activation and writeback. Allow two per residual for read/add, explicit pooling, 256 output/control cycles, two transfers per Mel value and one per retained block output. There is no deployment charge for the auxiliary head.
- Reserve eight cycles for each of 2,048 incoming samples plus eight hop budgets of 3 × 63 + 4 × 48 + 64. These cover the PCM writer, filter, sorted history, stationarity and control. Startup and 8% extra stalls on spectral, neural and transfer work are assumptions. The cold job would exceed the period above roughly 10.63% stalls with other charges fixed.
- A two-entry queue was tested for 28,118 successive arrivals in each of three patterns (always cold, first cold then warm, restart every 11). Each gave zero drops, backlog and late jobs. Injecting a deliberately impossible 3,000,000-cycle cold service produces drops and lateness in the test. Interrupt-time matching is separate from raw-score matching. Initial ring fill adds 1.024 s before the first possible job. Service time alone does not determine keyword latency.

## Future fit resources

The unpruned dense training graph computes **7,104,096 neural MACs per stream**, including 58,752 auxiliary MACs on the 17 ticks. This is 454,662,144 per batch or 3.274 trillion forward neural MACs over 7,200 updates, excluding spectral processing, gradients, optimizer, preflight and review. One batch has 12 MiB of FP32 PCM and 1.4375 MiB of normalized Mel input. Parameters, gradients and two AdamW moments require about 547 KiB before temporary buffers. Intermediate activations and autograd dominate these small figures. Actual GPU memory high-water mark and runtime are unmeasured. The verified V2 directory takes approximately 3.3 GiB on disk. The sampler reads WAVs on demand. Kaggle input latency and CUDA throughput must be checked in the authorized session.
