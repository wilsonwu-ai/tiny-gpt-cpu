# tiny-gpt-cpu

A small GPT in NumPy that trains on a laptop CPU, checks its own gradients, and prints predicted vs measured speed.

![License: MIT](https://img.shields.io/badge/license-MIT-0A2942) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0A2942) ![Dependencies: numpy](https://img.shields.io/badge/dependencies-numpy-0A2942)

![Layers diagram: two-digit sums enter as characters, pass through token and position embeddings, a stack of attention and MLP blocks and an output head, then a loss counted on the answer digits only, with a FLOPs check beside the stack that predicts the training speed.](docs/diagram.svg)

## S: Situation

A model airplane that really flies teaches you more than a poster of a jet. You can hold it, see every part, and watch what changes when you bend a wing. Most language models are the poster: huge, run on rented GPUs, and hidden behind a library.

A GPT is a program that reads text one character at a time and guesses the next character. Training means showing it many examples and nudging its numbers, called parameters, so the guesses improve. The nudging uses backpropagation, which works out how much each parameter contributed to the error. It is easy to get a detail of that wrong and still see a loss number that goes down a bit, so a bug can hide for a long time.

A second question is rarely asked: how fast should training be on this machine? Counting the arithmetic in the model gives a prediction. Few small projects print that prediction next to a real timing.

## T: Task

Picture building the plane on a kitchen table with only the tools in a drawer. You still want a scale to check your work, and a stopwatch to compare the flight with what the maths promised.

This repo has to train a real GPT from scratch with nothing but NumPy, on a laptop CPU, in a few minutes. It has to prove its own backward pass is right, learn a task that can be scored exactly, and print its predicted speed beside its measured speed. It must work offline, give the same results for the same seed, and install nothing beyond NumPy.

The task is two-digit addition written as text, such as `07+35=240`. The answer digits are written in reverse order (`042` becomes `240`), so the ones digit comes first and the carry flows in the same direction the model writes. Held-out sums are pairs of operands the model never saw during training, in either order, so a correct answer cannot be a memorised one.

## A: Action

You build a plane in stages and test a glide after each one. The repo follows the same order, and each stage has its own tests.

1. **Data** (`data.py`). Build the toy language with a character vocabulary of digits, `+` and `=`. Split by operand pair, with both orderings of a pair on the same side.
2. **Layers** (`layers.py`). Each operation has a forward function that remembers what it needs and a backward function written by hand: linear, LayerNorm, GELU, embedding, softmax attention with a causal mask, MLP and cross-entropy. The staged build order comes from [karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt), and the habit of commenting the subtle details (the mask, the LayerNorm gradient, the gradient shapes) comes from [tanishqkumar/beyond-nanogpt](https://github.com/tanishqkumar/beyond-nanogpt).
3. **Model** (`model.py`). Token and position embeddings, then blocks of pre-LayerNorm attention and pre-LayerNorm MLP, each added back onto a residual stream, then a final LayerNorm and an output head. The forward pass keeps its activations and the backward pass walks the same steps in reverse. The whole thing sits in one readable place, in the spirit of [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT).
4. **Gradient check** (`gradcheck.py`). Nudge a number up and down by a tiny amount, watch the loss move, and compare that slope with the hand-written gradient. It runs in float64 for every layer type and for the whole model.
5. **Optimiser** (`optim.py`). AdamW with decoupled weight decay, gradient clipping and a warmup-then-cosine learning rate.
6. **Training** (`train.py`). The loss is counted on the answer digits only, so the score reflects answering the question, not copying it. This follows the answer-only loss idea in [FareedKhan-dev/train-llm-from-scratch](https://github.com/FareedKhan-dev/train-llm-from-scratch), which also suggested a start-of-training sanity test: a model that knows nothing should have a loss near the log of the vocabulary size. Accuracy is exact match: the model writes the answer greedily and every digit must be right.
7. **FLOPs and speed** (`flops.py`). A FLOP is one addition or multiplication. The module counts training FLOPs per token from the model's shape, times a big matrix multiplication to learn this machine's FLOP rate, and divides one by the other to predict tokens per second. It then times real training steps only, leaving out batch drawing and logging, the way [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) keeps its benchmark separate from the rest of the loop. The `flops` command and the end of `train` print the prediction and the measurement together with their ratio.
8. **Honest reporting.** [jingyaogong/minimind](https://github.com/jingyaogong/minimind) pairs its time estimates with the named hardware, so the bench prints the machine's measured matmul rate beside every speed. [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) only compares speeds measured on the same hardware, so the bench never quotes a figure from another computer, and it asks for more than one run before a claim, so this bench says plainly when it used one seed.

The formula for training FLOPs per token is:

```
6 * N_lin  +  12 * n_layers * T * d_model
```

`N_lin` counts the weights inside matrix multiplications (not the embedding tables, biases or LayerNorm gains). Each weight costs two FLOPs per token going forward, and the backward pass costs twice the forward, which gives the 6. The second term is attention, with `T` the sequence length. The code states the same formula in the `flops.py` docstring.

## R: Result

After the glide tests, you throw the plane for real and see how far it goes and how long it stays up.

The bench trains the default model on the toy sums and reports its held-out exact-match accuracy, then prints the FLOPs math next to the measured training speed on the machine that ran it, and repeats the speed check at double the width.

<!-- RESULT:START -->
| Model and training | Value |
|---|---|
| Parameters | 102,156 |
| Training steps (batch of 64 sums) | 5,000 |
| Seeds | 1 |
| Loss before training (held-out, answer digits) | 2.4391 |
| Uniform-guess loss, ln(vocabulary size) | 2.4849 |
| Train loss after training | 0.0000 |
| Held-out loss after training | 0.0000 |
| Held-out exact-match accuracy (2,003 unseen sums) | 100.0% |

| Speed on this machine | Value |
|---|---|
| FLOPs per training token | 606,720 |
| Measured matmul rate (GFLOP/s) | 1340.07 |
| Predicted tokens/s | 2,208,718 |
| Measured tokens/s | 158,273 |
| Measured / predicted | 0.072 |
| Time inside training steps (s) | 16.2 |

Width check, each width timed over 30 steps:

| Width | Parameters | FLOPs per token | Predicted tokens/s | Measured tokens/s | Measured / predicted |
|---|---|---|---|---|---|
| 64 | 102,156 | 606,720 | 2,209,315 | 161,102 | 0.073 |
| 128 | 400,908 | 2,393,088 | 605,722 | 86,140 | 0.142 |

A GPT with 102,156 parameters, trained for 5,000 steps on 7,997 two-digit sums with one seed, wrote the whole answer correctly for 100.0% of 2,003 sums it never saw in training, starting from a loss of 2.4391 against 2.4849 for a uniform guess.
On this machine (16 logical CPUs) the FLOPs math predicted 2,208,718 tokens per second and training measured 158,273, so the measured speed was 0.072 times the prediction.
Doubling the width from 64 to 128 multiplied the predicted speed by 0.27 and the measured speed by 0.53, so both fell.

Measured with python3 bench/run_bench.py, Python 3.12.13, arm64.
<!-- RESULT:END -->

## Quickstart

```bash
git clone https://github.com/wilsonwu-ai/tiny-gpt-cpu
cd tiny-gpt-cpu
python3 -m pip install numpy
python3 -m unittest discover -s tests
python3 bench/run_bench.py
```

The bench trains the default model and takes a few minutes on a laptop CPU. `python3 bench/run_bench.py --quick` runs a short version in seconds.

Train, then double the width and see whether the predicted and measured speeds move together:

```bash
python3 -m tiny_gpt train --steps 3000 --width 64
python3 -m tiny_gpt train --steps 300 --width 128
```

The last line of each run prints the predicted tokens per second, the measured tokens per second, and their ratio. For the speed check alone:

```bash
python3 -m tiny_gpt flops --width 64
python3 -m tiny_gpt flops --width 128
```

Check the gradients, then save a model and let it answer unseen sums:

```bash
python3 -m tiny_gpt gradcheck
python3 -m tiny_gpt train --steps 3000 --save sums.npz
python3 -m tiny_gpt sample --load sums.npz -n 8
```

`--width` must be divisible by `--heads` (default 4). Pass the same `--seed` to `sample` that you used for training, so it picks the same held-out sums.

## How it works

| File | What it holds |
|---|---|
| `tiny_gpt/data.py` | The toy language, vocabulary, loss mask and the train and held-out split |
| `tiny_gpt/layers.py` | Forward and hand-written backward for every operation |
| `tiny_gpt/model.py` | Parameters, the GPT forward pass with cached activations, the full backward pass |
| `tiny_gpt/gradcheck.py` | Finite-difference checks for one layer or the whole model |
| `tiny_gpt/optim.py` | AdamW, gradient clipping, the learning-rate schedule |
| `tiny_gpt/train.py` | Training loop, evaluation loss, exact-match accuracy by greedy decoding |
| `tiny_gpt/flops.py` | Parameter count, FLOPs per token, matmul microbenchmark, predicted vs measured speed |
| `tiny_gpt/checkpoint.py` | Save and load a model as one `.npz` file |
| `tiny_gpt/cli.py` | The `train`, `sample`, `gradcheck` and `flops` commands |
| `bench/run_bench.py` | The bench that prints the Result tables |
| `tests/` | One file per module, plus the CLI and the bench |

## Limits

- NumPy on a CPU only. Training is float32, and float64 is used only for the gradient check. There is no GPU path, no dropout and no mixed precision.
- The language is a toy. Learning two-digit sums says the training loop and the backward pass work. It says nothing about how the model would do on real text.
- "Unseen" means an operand pair that was not in training. The digit-level patterns inside a held-out sum still appear in training, so held-out accuracy tests combining them, not discovering new arithmetic.
- The bench uses one seed, so its accuracy is one draw. A different seed or step count can land elsewhere.
- The FLOPs formula counts matrix multiplications and the attention scores. It leaves out softmax, GELU, LayerNorm, the optimiser and NumPy's per-call overhead, which are a large share of the time for a model this small. Expect the measured speed to sit below the prediction, and read the ratio as how far, not as an error.
- The matmul rate comes from one matrix shape (the model's widest layer) and depends on how many threads your BLAS library uses. Speed figures describe the machine that printed them and are not comparable across computers.
- The finite-difference check samples a fixed number of entries from each large tensor, so it is a strong spot check and not a proof for every entry.

Portability notes: constants inside the layers are plain Python floats, because a NumPy float64 scalar can silently turn float32 arrays into float64 on newer NumPy versions. Checkpoints are plain `.npz` files with no pickle. The tests need nothing but Python and NumPy. Operating systems and BLAS builds other than the one the suite was run on have not been tried.

## Built on ideas from

| Repo | Licence | Idea we took | Code copied |
|---|---|---|---|
| [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | MIT | A benchmark kept apart from the training loop, covering only the core step, so a speed figure is not padded by other work | No |
| [jingyaogong/minimind](https://github.com/jingyaogong/minimind) | Apache-2.0 | Name the hardware beside a time claim (its 2 hours is one fine-tuning epoch on one NVIDIA 3090), so readers can judge whether a run suits their machine | No |
| [FareedKhan-dev/train-llm-from-scratch](https://github.com/FareedKhan-dev/train-llm-from-scratch) | MIT | Measure your own machine's speed before a long run, train on answer tokens only, and expect the starting loss near the log of the vocabulary size | No |
| [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) | MIT | Compare speeds only on the same hardware, and ask for several runs before a claim | No |
| [tanishqkumar/beyond-nanogpt](https://github.com/tanishqkumar/beyond-nanogpt) | MIT | Code comments that explain the subtle details papers and production code skip | No |
| [karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt) | none (ideas only) | Build the model one small step at a time, and keep errata for readers whose setup differs | No |

## License

MIT, see [LICENSE](LICENSE).
