# From pen paths to exact attributions

## The game

Let $N$ be the set of $n$ strokes in the original drawing. A stroke is an ordered sequence of coordinates. The model ignores the order of the **strokes** but uses the order of points **within** a stroke. This distinction explains why reversing a path can change a prediction.

Normalize the full drawing once. Each stroke $i$ produces two vectors $m_i \geq 0$ and $u_i$ of width $d = 192$. The second vector already includes the scale $1/\sqrt{n}$. For any visible subset $S$, define

$$
M(S)=\max_{i\in S} m_i,\qquad U(S)=\sum_{i\in S}u_i.
$$

All operations here, including the maximum, act coordinate by coordinate. Both pools are zero on the empty set. The game for two fixed labels $A,B$ is

$$
v(S)=\log\frac{P(A\mid S)}{P(B\mid S)}
=b+w_m^\top M(S)+w_u^\top U(S)+w_q^\top U(S)^{\odot 2}.
$$

The softmax denominator cancels. The weights and bias are differences of the two output rows divided by the temperature. The term $b$ is the baseline score $v(\varnothing)$.

**What stays fixed matters.** Bounds, resampling, $n$, temperature and the label pair stay fixed over subsets. With this definition, every selected stroke has exactly the same encoded channels regardless of which others are present. Feeding a smaller drawing back through preprocessing would define a different game. A newly drawn stroke or the pen-lift experiment starts a fresh game.

### Why the algorithm is exact

A Shapley value is the expected marginal change from inserting a stroke into a uniform random ordering. Expectation is linear, so we can compute each pool's contribution separately.

**Maximum.** In one channel, sort the activations as $0=h_0\le h_1\le\cdots\le h_n$. For a positive increment $h_k-h_{k-1}$, exactly $n-k+1$ strokes reach that height. The first such stroke in an ordering contributes this entire increment. Each is equally likely to arrive first. The stroke of rank $r$ therefore receives

$$
\phi^{\max}_{(r)}=\sum_{k=1}^r\frac{h_k-h_{k-1}}{n-k+1}.
$$

Equal activations cause zero increments, so ties receive equal contributions. This is the maximum-cost allocation rule of [Littlechild and Owen](https://doi.org/10.1287/mnsc.20.3.370).

**Sum.** Inserting stroke $i$ adds $u_i$ in every ordering.

**Squared sum.** Write one coordinate as a sum of squares and pair terms. The term $u_i^2$ belongs to $i$. Each $2u_i u_j$ first appears when the later of the two strokes arrives. Both orderings are equally likely, so $i$ receives $u_i u_j$. Summing gives

$$
\phi_i^{\mathrm{square}}=u_i^2+\sum_{j\ne i}u_i u_j=u_i U(N).
$$

This works for signed activations. Weighting and summing the channel contributions gives the final $\phi_i$ and the identity $b+\sum_i\phi_i=v(N)$. The [NumPy implementation](penshap/attribution.py) sorts each column and performs one cumulative sum. This costs $O(d n\log n)$ time and $O(d n)$ memory after encoding. The [browser implementation](docs/network.mjs) works one channel at a time.

### Two strokes by hand

Take one channel with $m=(2,5)$, $u=(1,-2)$ and all weights one. Let the bias be zero.

| Visible strokes | Maximum | Sum | Square | Score |
| --- | ---: | ---: | ---: | ---: |
| None | 0 | 0 | 0 | 0 |
| First | 2 | 1 | 1 | 4 |
| Second | 5 | −2 | 4 | 7 |
| Both | 5 | −1 | 1 | 5 |

The first stroke gets $(4 + (5-7))/2=1$ across both orderings. The second gets $(7 + (5-4))/2=4$. The shortcut gives maximum shares $(1,4)$, sum shares $(1,-2)$ and square shares $(-1,2)$. Adding those three vectors gives the same $(1,4)$.

Removing the first stroke from the finished pair raises the score from 5 to 7 even though its Shapley value is positive. Average contributions and final deletion effects answer different questions.

### Finding a flip

For one deletion, cache the two highest activations in each maximum channel. For each candidate subtract its signed channels from the current sum, square the result and use the best surviving maximum. All one-stroke scores take $O(d n)$ work. For two deletions, the largest three entries suffice and the search costs $O(d n^2)$.

The browser checks singles first and then pairs. It chooses the strongest reversal among solutions with the fewest deletions, requires at least one visible path, and never tests larger sets. It reverses the selected pair's order. A third class can still be the overall winner. The browser allows up to 128 hand-drawn paths.

## Data and training

[The Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset) supplies simplified vector drawings. [The downloader](penshap/data.py) requests byte ranges and ignores any incomplete final record. For each of the [32 labels](penshap/__init__.py), it takes the first 12,100 eligible records in file order. It excludes empty or zero-extent sketches, repeated drawing IDs and repeated serialized stroke geometry across all classes. It keeps both recognized and unrecognized examples.

A NumPy permutation seeded with 3100 plus the zero-based class index assigns records in this order.

| Split | Per class | Total | Use |
| --- | ---: | ---: | --- |
| Training | 10,000 | 320,000 | Optimize parameters |
| Validation | 500 | 16,000 | Select the checkpoint by mean negative log likelihood |
| Calibration | 500 | 16,000 | Fit one temperature after weight quantization |
| Test | 1,000 | 32,000 | Report scores and diagnose failures |
| Gallery | 100 | 3,200 | Select one recognizable, correctly classified example per prompt |

The [manifest](results/sources.json) stores the SHA-256 digest of each byte prefix and its complete ordered list of selected IDs. [Gallery choices](scripts/examples.py) can be regenerated. The prefix sample can reflect the order of the source files. Artists can appear in multiple splits, and the prompt can be a poor description of what someone drew.

### Representation and optimization

Each polyline is sampled at 24 evenly spaced arc lengths including both ends. Single points repeat. The [112 features](penshap/features.py) include 48 coordinates in the local stroke frame, 46 normalized steps and 18 descriptors for position, shape and scale within the drawing. Small denominators are floored.

[StrokeNet](penshap/model.py) applies three 192-unit linear layers with layer normalization and SiLU, then projects to 384 channels. The first half passes through ReLU and the second through tanh followed by division by the square root of the full stroke count. The readout maps the three pooled vectors to 32 logits.

Training uses PyTorch, seed 41, 24 epochs, AdamW with weight decay 0.015, a one-cycle schedule peaking at 0.003 and gradient norm clipping at 3. Batches group similar stroke counts, with up to 1,024 drawings per batch. Augmentation reflects horizontally with probability 0.5 and adds Gaussian feature noise with standard deviation 0.012.

Both comparison networks train from scratch under this schedule. The linear pooling baseline omits the squared term. The larger nonlinear baseline adds a 192-unit SiLU hidden layer after pooling. The names describe their final readouts. All three use nonlinear stroke encoders.

### Deployment and calibration

Each matrix row uses signed int8 codes in $[-127,127]$ and one float32 scale. Biases and normalization parameters stay in float32. Runtimes decode the matrices to floating point at load time. The primary model's 199,936-byte size excludes the manifest, code, examples and optional second model.

[Calibration](penshap/export.py) uses bisection on inverse temperature over $[0.2,5]$ to minimize calibration-set negative log likelihood. The fitted temperature of 1.1683 reduced test negative log likelihood from 0.2364 to 0.2327. **Expected calibration error got worse**, from 0.58% to 0.95% with 15 equal-width confidence bins. These summaries measure different aspects of probability quality. Temperature scaling preserves rankings.

### Evaluation and audits

[Classification metrics](penshap/benchmark.py) use the prompt as ground truth. Macro F1 gives each prompt equal weight. Paired intervals resample drawings with replacement within prompt, keeping all model outputs for each drawing together. Each interval uses the 2.5th and 97.5th percentiles of 2,000 replicates with seed 419. Intervals describe variation in held-out drawings for these checkpoints. They exclude variability across training runs and carry no multiple-comparison correction.

The full-precision analytic model gained 0.219 percentage points over the linear baseline (95% interval 0.019 to 0.416) and 0.175 points over the nonlinear one (−0.038 to 0.378). The smaller model's useful property is that its head admits the exact decomposition above.

The [audit](penshap/audit.py) checks three properties.

- **Additivity.** On all 32,000 test drawings, the largest absolute residual between the reconstructed and directly evaluated margin was below $5\times10^{-14}$.
- **Reference agreement.** For each stroke count from 2 through 12, sample 32 drawings without replacement, seeded with 92. Enumerate every subset and apply the Shapley formula. The maximum absolute difference from the fast method was below $4\times10^{-15}$. Sampling 8 or 64 random permutations instead gave mean absolute errors of 0.1912 or 0.0666 log-odds units per stroke.
- **Deletion.** On drawings with at least two paths, compute the effect of removing each stroke separately. The stroke with the highest Shapley value also causes the largest margin drop 87.87% of the time, including ties. Reversal rates are 26.54% for the highest contribution, 9.64% averaged uniformly over all possible single deletions and 27.33% for the best single deletion. The label pair stays fixed throughout.

These tests check the specified model game. They cannot establish which features a human used or whether a particular masked sketch is plausible.

## Pen-lift study

The [first diagnostic](results/stability.json) on the original test set revealed a sensitivity to path segmentation. Splitting each nonzero path at half its arc length preserves every line segment, yet the base model changed predictions on 18.92% of drawings. Pen lifts change which features the encoder sees and how many vectors enter the pools.

The [follow-up](penshap/penlift.py) uses the first 2,000 shuffled **training** IDs per class. Each of two models starts at the selected analytic checkpoint, sees two views of each drawing, and trains for six epochs at seed 73 with a peak learning rate of 0.0007. Both retain the final epoch and reuse the calibration split. Their fresh evaluation set contains the next 500 eligible drawings per prompt after the initial source prefix selection. The code checks IDs and geometry against every initial split and other fresh samples.

The control duplicates the original view. The adapted model's second view is generated once, seeded with 5740 plus the label index. With equal probability, reverse every path, split the longest, split a random subset with independent probability 0.5, or split all paths. Each cut samples a fraction from 0.3 to 0.7 along the path. Zero-length paths stay intact. Both models retain the usual reflection and noise. The number of sketch views and epochs matches, while longer augmented examples can change padding and batch composition.

The [fresh evaluation](results/penlift.json) uses deterministic midpoint splits and path reversals. Improvement is specific to these transformations and this subset. Real pen lifts may also change line shape, spacing or drawing order.

## Reproduction

Use Python 3.11+ from the repository root. The reference run used Python 3.12.14, NumPy 2.5.5 and PyTorch 2.16.0 on Apple Silicon with MPS. CPU and CUDA are selectable. Hardware and library changes can affect training. For exact checkpoint comparisons, use the [release artifacts](https://github.com/solomonriaz/penshap/releases) instead of retraining.

Run the following in a fresh clone. Training and export replace local model files, and evaluation writes reports under `results/`. The original data remain under `build/`.

```sh
python -m pip install ".[train,test]"
python -m penshap.data --verify results/sources.json
python -m scripts.examples

device=cpu  # or mps / cuda
for head in analytic linear nonlinear; do
  python -m penshap.train --head "$head" --device "$device"
done
python -m penshap.export
python -m penshap.benchmark
python -m penshap.audit
python -m penshap.stability

python -m penshap.penlift prepare
python -m penshap.penlift control --device "$device"
python -m penshap.penlift adapted --device "$device"
python -m penshap.penlift compare
python -m scripts.figure
```

To skip training, extract `penshap-checkpoints.zip` at the repository root. Run the data preparation command, then `penshap.benchmark`, `penshap.audit`, `penshap.stability`, `penshap.penlift prepare` and `penshap.penlift compare` as Python modules. The repository includes the two browser models. The archive supplies the three training checkpoints, the two fine-tuned checkpoints and the exported control. Training logs in `build/models/` and `build/penlift/` correspond to the reference copies in [results/training](results/training).

The CLI and web demo need neither the source dataset nor PyTorch. See [CONTRIBUTING.md](CONTRIBUTING.md) for fast local checks.

## Background

- [Zaheer et al., Deep Sets](https://arxiv.org/abs/1703.06114) develops permutation-invariant set functions.
- [Littlechild and Owen, A Simple Expression for the Shapley Value in a Special Case](https://doi.org/10.1287/mnsc.20.3.370) gives the shared-increment rule.
- [Lundberg and Lee, A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874) connects additive model explanations to Shapley values.
- [Guo et al., On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) describes temperature scaling.
