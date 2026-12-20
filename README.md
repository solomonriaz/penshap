# PenSHAP

**Which stroke made the model say “cat”?** PenSHAP recognizes a sketch and assigns each stroke a share of the evidence for one label over another. Draw, hide a line, or change where the pen lifts. The classifier and its explanations run in your browser.

**[Open the sketch pad](https://solomonriaz.github.io/penshap/)** &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [Pen-lift experiment](#pen-lifts) &nbsp;·&nbsp; [Python](#run-locally) &nbsp;·&nbsp; [Derivation](METHOD.md)

[![PenSHAP shows a cat drawing. Blue strokes favor cat, orange strokes favor dog, and the head outline has the largest impact.](results/preview.png)](https://solomonriaz.github.io/penshap/)

Try **Find a flip** on the opening sketch. It hides the outline of the head. The model goes from **87.0% cat** to **59.9% dog**. Undo, then change the second label to explore how the same lines support a different comparison.

## How the explanations work

A stroke is one continuous path from pen down to pen up. The model encodes each path independently and combines the results with maxima, sums and squared sums. That last term lets pairs of strokes interact.

The readout makes **exact Shapley values** practical. For each feature, PenSHAP sorts the strokes, divides each increase in the maximum among strokes that reach it, and shares each pair interaction equally. After encoding, the explanation costs $O(d n \log n)$ for $n$ strokes and $d$ channels.

The quantity being explained is the **log odds of one label versus another**. Masking keeps the original drawing bounds and stroke-count normalization fixed. A stroke's average contribution across all possible insertion orders can differ from the immediate effect of hiding it. [See the proof and a worked example.](METHOD.md#the-game)

## Results

On **32,000 held-out drawings**, the browser model reached **93.70% top-1** and **97.92% top-3** accuracy across 32 prompts. The network trained on 320,000 drawings containing 1,489,128 paths.

| Readout | Parameters | Top-1 | Macro F1 |
| --- | ---: | ---: | ---: |
| Max and sum | 183,392 | 93.47% | 0.9348 |
| Max, sum, squared sum and a hidden layer | 288,032 | 93.52% | 0.9352 |
| PenSHAP, full precision | 189,536 | 93.69% | 0.9369 |
| **PenSHAP, deployed** | **189,536** | **93.70%** | **0.9371** |

The larger network and PenSHAP scored similarly. The paired 95% interval for their full-precision accuracy difference includes zero. The deployed weights occupy **199,936 bytes** with row-wise int8 storage and floating-point inference. The full-precision and deployed versions agree on 99.77% of top predictions.

**Do the explanations check out?** On 352 drawings with 2–12 strokes, evaluating all 262,016 subsets gave a maximum absolute discrepancy of $3.56 \times 10^{-15}$ or less. On the 26,837 test drawings with at least two strokes, hiding the strongest contributor reversed the original top two labels **26.54%** of the time. A uniformly random stroke would reverse them **9.64%** of the time.

[Per-class results and calibration](results/benchmark.json) · [Attribution audit](results/attribution.json) · [Training curves](results/training)

## Pen lifts

A clock can become a pizza without moving a line. Try **Test pen lifts → Clock → Split each stroke** in the demo. The original network switches to pizza when seven paths split in two. The adapted network keeps its guess of clock.

[![Seven new pen lifts appear on a clock. Across 16,000 new drawings the adapted model gains 8.44 percentage points over the matched control when every nonzero path is split.](results/penlift.svg)](https://solomonriaz.github.io/penshap/)

Splitting every nonzero path changed the original classifier’s top guess on [18.92% of the initial test set](results/stability.json). That finding motivated a second experiment. Two copies of the trained model saw the same 64,000 training drawings again. One trained with additional cuts and pen reversals. Both had the same training budget. A **fresh set of 16,000 drawings** measured the effect.

| Drawing condition | Original model | Continued training | With pen augmentation |
| --- | ---: | ---: | ---: |
| Unchanged | 93.50% | 93.14% | 93.11% |
| Split the longest stroke | 88.69% | 88.33% | 91.40% |
| Split every nonzero stroke | 81.29% | 80.26% | **88.70%** |
| Reverse every stroke | 88.16% | 87.33% | 90.16% |

Augmentation gained **8.44 percentage points** over continued training on the all-split condition, with a paired 95% interval of **7.98 to 8.90 points**. The original model still did best on untouched drawings. The demo uses it for drawing and loads the adapted model for the experiment. [Full comparison](results/penlift.json) · [Protocol](METHOD.md#pen-lift-study)

## Run locally

Python 3.11+ and NumPy are enough for inference. Both models and all 32 gallery examples ship with the package.

```sh
git clone https://github.com/solomonriaz/penshap.git
cd penshap
python -m venv .venv
source .venv/bin/activate
python -m pip install .
penshap --example cat
penshap --example clock --pen all
penshap --example clock --pen all --model adapted
```

To use your own drawing, supply a JSON array of paths to `penshap sketch.json --json` or use the Python API. Each point is `[x, y]` with y increasing down the page.

```python
from math import isclose
from penshap import explain

paths = [
    [[0, 50], [50, 0], [100, 50]],
    [[15, 35], [15, 90], [85, 90], [85, 35]],
    [[43, 90], [43, 60], [58, 60], [58, 90]],
]
result = explain(paths, favor="house", against="tree")
print(result["shapley"])
assert isclose(result["base"] + sum(result["shapley"]), result["margin"])
```

To serve just the browser app, run `python -m http.server 8000 --directory docs` and open [localhost](http://localhost:8000/). There is no build step. The app fetches local static assets and keeps drawing coordinates in the tab.

[Reproduce the training and benchmarks](METHOD.md#reproduction) · [Run tests or contribute](CONTRIBUTING.md) · [Download a release](https://github.com/solomonriaz/penshap/releases)

## Data

PenSHAP uses a balanced subset of [Google’s Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset). Each prompt contributes 10,000 training drawings, 500 validation drawings, 500 calibration drawings, 1,000 test drawings and 100 reserved gallery candidates. Examples are curated from that last pool. The [manifest](results/sources.json) records source and split hashes.

The labels are prompts. Ambiguous and unfinished drawings stay in the evaluation. The deployed classifier gets 95.73% on drawings the original game recognized and 60.36% on those it missed. The split holds out drawing IDs and duplicate path records. It cannot guarantee distinct artists. A sketch outside the 32 labels still receives a prediction, sometimes a confident one.

The [code is MIT licensed](LICENSE). Model weights and sample drawings are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [credits and licenses](NOTICE.md) for dataset, illustration and font attribution.
