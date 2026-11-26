# FedJQCD Lite

Standalone PyTorch implementation of FedJQCD (*Jointly Correcting
Quantization Bias and Client Drift in Heterogeneous Federated Learning*).
It runs client-drift correction with groupwise stochastic quantization and
separate residual error feedback for the model update and the control-variate
update. Both channels default to 4 bits and groups of 64 parameters.

| File | Purpose |
| --- | --- |
| [fedjqcd_core.py](fedjqcd_core.py) | Quantization, client updates, and server aggregation |
| [FedJQCD.py](FedJQCD.py) | Dataset loading, training, evaluation, and CSV metrics |

## Quick start

Use Python 3.10–3.13. Install dependencies, then run one CPU round on a
Dirichlet non-IID MNIST partition. Torchvision downloads MNIST on the first run.

```sh
python -m pip install -r requirements.txt
python FedJQCD.py --dataset MNIST --device cpu --num-clients 2 --rounds 1 --noniid
```

Use `--dataset CIFAR10` for CIFAR-10. Image runs evaluate on the standard
torchvision test split. `--device auto` selects CUDA when available.

For Shakespeare, provide the trusted, prepared client shards from the original
repository. Use the directory that contains `train/0.npz`, `test/0.npz`, and
the other numbered shards. The upstream format uses pickled NumPy objects.
The runner uses the train and test shards for client IDs 0 through
`--num-clients - 1`.

```sh
python FedJQCD.py --dataset Shakespeare --shakespeare-dir /path/to/Shakespeare --num-clients 2 --rounds 1
```

Run `python FedJQCD.py --help` for all options. Each run writes one row per seed
and round to `results/metrics.csv` by default. The file is replaced on the next
run, or you can choose a different path with `--output`. Accuracy is a fraction
between 0 and 1. `--c` sets the fraction of nonempty clients selected per round.

## Implementation scope

The server sends full-precision model weights. Each selected client simulates
receiving a quantized copy of the global control variate. Clients apply residual
feedback to both upload channels and update their local control state with the
reconstructed control delta. The server averages the selected model updates
and scales the control update by the selected fraction of clients.

Cumulative uplink bits estimate two packed messages per selected client per
round. Each group in each message accounts for two FP32 metadata values, the
scale and the minimum. The simulation computes reconstructed values directly
in PyTorch.

This standalone runner uses its own defaults, simulated uplink accounting,
and corrected groupwise reconstruction, including for constant and partial
groups. The quick-start commands illustrate the implementation. Reproducing
paper tables requires the corresponding experiment configurations and
implementation revision.

Based on the FedJQCD runner and Shakespeare support code from the
[upstream repository](https://github.com/tao-xiaoyan/FedJQCD/tree/a08cfe705945233e60e7a8a806efe2d206661a74).
The code is licensed under the [Apache License 2.0](LICENSE).
