# Research and documentation

[Repository](../README.md) · [Українською](../README.uk.md) · [Interactive demo](https://latkonazar.github.io/edge-anomaly-detection/)

## Inspection of a known product

The operator selects a product before inspection. The detector decides whether to reject each item. Each study below uses a different training or deployment protocol.

| Study | Question | Main evidence |
|---|---|---|
| [Two-scale PatchCore](paper.md) | Can one active product fit in 15 MB? | [CPU decisions](../benchmarks/edge/indexed.csv), [GPU decisions](../benchmarks/edge/live.csv) |
| [Detector comparison](../paper/quality.md) | How do distillation, retrieval and transformer features compare? | [Accuracy and latency](../benchmarks/quality/overall.csv) |
| [DINOv2 experiments](../quality/vit.md) | How much does a larger encoder gain? | [17 profiles](../benchmarks/vit/results.csv) |
| [96 px baseline](../paper/inspection.md) | What changes after rebuilding a quantized bank? | [Results by product](../benchmarks/categories.csv) |
| [Bottle pilot](../paper/study.md) · [Українською](../paper/study.uk.md) | How did the first single-product experiment work? | [Pilot data](../benchmarks/bottle/) |

## Mixed products and unknown items

These experiments explore automatic routing. The deployed station uses a fixed product bank.

1. [Unknown product or damaged known item?](../paper/consensus.md) Leave out each category in turn and measure confusion with known defects.
2. [Unlabelled bank formation](../paper/stream.md) Shuffle normal examples and recover product groups.
3. [Incremental enrollment](../paper/online.md) Inspect failures when adding products to an existing line.
4. [Return loop](../paper/return-line.md) Evaluate what happens to items held during a product change.
5. [Review before adaptation](../paper/decisions.md) Examine the risk of accepting a damaged example into a normal bank.

## Reproduction and deployment

- [Dataset, environment and baseline](../PROJECT.md) · [Training and export](../quality/README.md)
- [Dual model and local camera](../quality/dual.md) · [Acceptance checks and edge migration](acceptance.md)
- [Glossary](../GLOSSARY.md) · [Migration history](history.md) · [Attribution and licenses](../README.md#credits)
