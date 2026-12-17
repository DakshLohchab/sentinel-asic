# Signal and evaluation paths

Each runtime diagram follows one selected policy. A frame lasts 16 ms. D and the two E variants belong only to the controlled Goertzel experiment.

## Original gated listener

```mermaid
flowchart TD
    A[Read frame into raw ring] --> B{Gate and capture state}
    B -->|Idle background| D{D and refresh due?}
    D -->|Yes| E[Update one frequency estimate]
    E --> A
    D -->|No| A
    B -->|Busy| F[Keep buffering and count lost edges]
    B -->|Accepted edge| G[Preserve 64 ms including confirming frame]
    G --> F
    F --> H{960 ms more audio ready?}
    H -->|No| A
    H -->|Yes| I[Use full set B or ordered bins C or D]
    I --> J[Compute only missing bins and run masked R0]
    J --> K{Decision}
    K -->|Unsure at 4 or 8| L[Expand to 8 or 16]
    L --> J
    K -->|Reject| A
    K -->|Positive| M{Cooldown clear?}
    M -->|No| A
    M -->|Yes| N[Emit wake and start cooldown]
    N --> A
```

C ranks once by training Fisher score. D snapshots background at the accepted edge. In the E experiment the accepted edge instead requests a guarded one- or four-frame history scan and falls back to C if necessary. The continuous A baseline bypasses this gate.

## Proposed floating-point listener

```mermaid
flowchart TD
    A[Update raw ring and two amplitude estimates] --> B{New edge while idle?}
    B -->|No| A
    B -->|Yes| C[Keep 64 ms history and capture more audio]
    C --> D[Continue writing ring and count dropped edges]
    D --> E{Optional early test at 128, 256 or 512 ms}
    E -->|Clear negative| F[Skip primary verification]
    E -->|Uncertain or disabled| G[Complete 1024 ms window]
    G --> H[Reuse log-Mel frames and run one R4 model]
    H --> I{Score and margin pass twice within 384 ms?}
    I -->|Yes| J{Cooldown clear?}
    J -->|Yes| K[Emit software wake]
    K --> R{First window and late activity?}
    J -->|No| R
    I -->|No| R
    F -->|Keep original clock| R
    R -->|Yes| S[Shift 256 ms and verify one retry]
    S --> H
    R -->|No| A
```

The drawing shows the primary seed. The other two seeds use a single passing window. An early stop can skip the primary verifier but never emits a wake. Counting retries and keeping the same capture schedule avoids credit for missing audio.

## Training and evaluation

```mermaid
flowchart TD
    A[Check archived decisions and protect Phase 1] --> B[Reserve whole speakers and background ranges]
    B --> T[Training data only]
    T --> F[Fit alternative recognizers and transforms]
    F --> V[Development windows select one topology]
    V --> M[Mine training negatives and refit]
    M --> W[Development comparison and gate selection]
    W --> C[Calibration speakers and two negative hours]
    C --> P[Select wake rule and test trained partial scores]
    T --> Q[Fit three partial scores from training captures]
    Q --> P
    B --> X[Archived R0 and original gate]
    X --> Y[Calibrate B C D E1 E4 on the same clocks]
    P --> L[Freeze seeds, checkpoints, gates and thresholds]
    Y --> L
    L --> Z[Run five conditions, their twins and ten negative hours]
    Z --> U[Score events, pair differences and count work]
    U --> R[Report three separate verdicts]
```

[Return to the report](../../results/phase1_1/REPORT.md)
