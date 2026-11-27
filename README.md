# FedJQCD Standalone

A PyTorch implementation of **Jointly Correcting Quantization Bias and Client
Drift in Heterogeneous Federated Learning (FedJQCD)**. The implementation uses
control variates to correct local SGD updates and supports separate residual error
feedback for the model and control-variate uploads. Both channels default to
**4-bit stochastic quantization**.

## Installation

Use Python 3.10–3.13. The requirements pair PyTorch 2.8.0 with torchvision 0.23.0.
Run the commands below from a terminal with Python and Git available.

~~~sh
git clone https://github.com/tao-xiaoyan/FedJQCD-Standalone.git
cd FedJQCD-Standalone
python -m pip install -r requirements.txt
~~~

The runner defaults to `--device auto`, which selects CUDA when available and
otherwise runs on CPU. Use `--device cpu` to force CPU execution or `--device cuda`
to require a CUDA-capable PyTorch installation.

## Quick start

Run one communication round with two clients on a Dirichlet non-IID MNIST
partition with both error-feedback channels enabled. Torchvision downloads the
dataset on the first run. The command
prints per-round accuracy and estimated uplink volume and saves them to
`results/metrics.csv`.

~~~sh
python FedJQCD.py --dataset MNIST --device cpu --num-clients 2 --rounds 1 --noniid --use-ef --ef-control
~~~

## How FedJQCD works

1. **Broadcast.** The server sends full-precision model weights and each
   selected client simulates receiving a quantized copy of the global control
   variate.
2. **Local training.** Each selected client runs local SGD with the correction
   `received global control − local control`. The change in weights and the
   actual number of SGD steps determine the raw control-variate increment.
3. **Dual error feedback.** On each upload channel with feedback enabled, the
   client adds the previous residual to the new increment, quantizes the result,
   and stores the difference between the compensated input and its reconstruction.
   The client updates its local control variate with the reconstructed control
   increment.
4. **Server aggregation.** The server averages the reconstructed model
   increments across selected clients and applies the server learning rate.
   It scales the mean reconstructed control increment by the fraction of
   clients selected before adding it to the global control variate.

Quantization uses one minimum and scale per flattened vector, with stochastic
rounding. Constant vectors reconstruct to their constant value.

## Datasets and example runs

| Dataset | Preparation | Model and evaluation |
| --- | --- | --- |
| MNIST | Downloaded by torchvision into the data directory. Supports a shuffled split or a label-wise Dirichlet split. | CNN, standard torchvision test set |
| CIFAR-10 | Downloaded by torchvision. Uses the same partition options as MNIST, with random crops and horizontal flips during training. | CNN, standard torchvision test set |
| Shakespeare | Requires numbered client shards in `train/` and `test/`. | Character LSTM, combined test shards for the configured clients |

**CIFAR-10.** The following example runs three seeds with ten configured clients,
50% round participation, and Dirichlet concentration 0.1. The settings
illustrate how to configure a run.

~~~sh
python FedJQCD.py --dataset CIFAR10 --num-clients 10 --c 0.5 --rounds 20 --noniid --noniid-alpha 0.1 --seeds 0 1 2 --output results/cifar10_noniid.csv --use-ef --ef-control
~~~

**Shakespeare.** Point `--shakespeare-dir` to the folder containing the prepared
`train/0.npz` and `test/0.npz` files and the other numbered shards. The runner
loads client IDs 0 through `--num-clients - 1`. Use trusted shards because the
upstream format contains pickled NumPy objects. The prepared shards are
available in the [upstream Shakespeare dataset](https://github.com/tao-xiaoyan/FedJQCD/tree/a08cfe705945233e60e7a8a806efe2d206661a74/dataset/Shakespeare).

~~~sh
python FedJQCD.py --dataset Shakespeare --shakespeare-dir "/path/to/Shakespeare" --num-clients 2 --rounds 1 --device cpu --output results/shakespeare.csv --use-ef --ef-control
~~~

## Training options

| Option | Default | Purpose |
| --- | --- | --- |
| `--num-clients`, `--c` | `10`, `1.0` | Configured client count and round participation fraction. Sampling uses nonempty training partitions. |
| `--rounds`, `--local-epochs`, `--batch-size` | `10`, `1`, `64` | Communication rounds, local passes through each selected client's data, and training batch size. |
| `--eta-local`, `--eta-global` | `0.02`, `1.0` | Local SGD and server model learning rates. |
| `--noniid`, `--noniid-alpha` | Off, `0.5` | Enable the label-wise Dirichlet split for image data and set its concentration. Shakespeare uses the supplied client partitions. |
| `--seeds` | `0` | One or more seeds. Each seed starts a fresh run. |
| `--output` | `results/metrics.csv` | Destination CSV. Existing files at that path are replaced. |

Run `python FedJQCD.py --help` for the full option list.

### Quantization and error feedback

| Channel | Bit width | Enable residual error feedback |
| --- | --- | --- |
| Model update | `--quant-bits` controls the uploaded model increment. The global model is distributed at full precision. | `--use-ef` |
| Control-variate update | `--quant-control-bits` controls the uploaded control increment and simulated global-control downlink. | `--ef-control` |

Both channels support 1, 2, 4, and 8 bits. Each flag enables error feedback for
its own upload channel. When the flag is omitted, that channel quantizes the raw
increment. The control downlink uses quantization directly.

This example uses 4-bit model updates and 8-bit control variates, with residual
error feedback on both upload channels:

~~~sh
python FedJQCD.py --dataset MNIST --device cpu --num-clients 2 --rounds 1 --quant-bits 4 --quant-control-bits 8 --use-ef --ef-control
~~~

The [upstream runner](https://github.com/tao-xiaoyan/FedJQCD/blob/a08cfe705945233e60e7a8a806efe2d206661a74/FedJQCD.py)
also provides alternative feedback rules for ablation experiments.

## Metrics and communication accounting

The output has one row per seed and communication round. `train_loss` is the
mean of the selected clients' average batch losses. `test_loss` is the mean
per-example test loss, and `accuracy` is reported as a fraction from 0 to 1.

For a model with $P$ parameters, the estimated uplink per selected client per
round is the sum of the model and control-variate payloads. A channel with bit
width $b$ contributes $Pb + 64$ bits. The metadata accounts for a 32-bit scale
and a 32-bit minimum for the vector. `cumulative_uplink_bits` sums this estimate from the
first round of the current seed. The runner reconstructs quantized values in
PyTorch and estimates a packed payload. The estimate excludes downlink traffic,
transport overhead, and transmission latency.

## Reproducing experiments

Record the code revision, dataset and partition settings, model, learning rates,
participation fraction, quantization settings, and seeds when comparing runs.
With both feedback flags enabled, the client and server updates follow the
upstream dual-quantization configuration with residual feedback, whole-vector
quantization, and full-precision model downlink. This implementation preserves
constant values in reconstruction and supports unsigned quantization code
ranges. The upstream runner also draws additional random samples for its
quantization-error diagnostic. These details, along with the standalone
uplink accounting, can produce different metrics. Reproducing a paper table
requires the corresponding experiment revision, configuration, and evaluation
protocol.

## Repository layout and license

| File | Purpose |
| --- | --- |
| [FedJQCD.py](FedJQCD.py) | CLI, data loading and partitioning, training loop, evaluation, and CSV output |
| [fedjqcd_core.py](fedjqcd_core.py) | Quantization, dual error feedback, client updates, and server aggregation |
| [requirements.txt](requirements.txt) | Python package dependencies |

Adapted from the [upstream FedJQCD repository](https://github.com/tao-xiaoyan/FedJQCD/tree/a08cfe705945233e60e7a8a806efe2d206661a74).
Distributed under the [Apache License 2.0](LICENSE).
