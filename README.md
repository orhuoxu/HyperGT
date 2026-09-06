# HyperGT

HyperGT is a graph representation learning project for node classification. The
training pipeline augments the input graph with structure-aware supernodes and
uses neighborhood sampling together with Transformer-based encoders. The
objective combines supervised classification with a graph contrastive loss.

This repository contains two training entry points:

- `train_contrast_dy.py`: trains the dynamic supernode Transformer model.
- `train_contrast.py`: trains the cross-structure/content Transformer model.

## Requirements

The provided environment was exported from a Linux CUDA environment. The main
versions used by the project are:

- Python 3.10
- PyTorch 2.0.1 with CUDA 11.7
- DGL 0.9.1
- PyTorch Geometric 2.3.1
- `torch-scatter` 2.1.1
- `torch-sparse` 0.6.17
- NumPy 1.23.4
- SciPy 1.9.3
- scikit-learn 1.7.0

The exact dependency file is available at `environment.yml`. It includes Linux
and CUDA-specific packages, so creating the environment on macOS or a CPU-only
machine may require installing compatible replacements.

## Installation

Clone the repository and enter its root directory:

```bash
git clone https://github.com/orhuoxu/HyperGT.git
cd HyperGT
```

Create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate HyperGT
```

Check that PyTorch can see the intended device:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The training scripts interpret `--device` as a CUDA device ID and construct the
device from that integer. For example, `--device 0` selects the first CUDA GPU.
The examples therefore expect a CUDA-capable Linux environment. On a machine
without CUDA, the current scripts require adaptation before CPU execution.

## Data Preparation

Create a `dataset` directory under the project root when using local datasets:

```bash
mkdir -p dataset
```

### DGL Built-in Datasets

The following datasets are loaded directly through DGL and do not need to be
manually copied into `dataset`:

| Dataset names | Loader |
| --- | --- |
| `pubmed`, `corafull`, `computer`, `photo`, `cs`, `physics`, `cora`, `citeseer` | `get_dataset()` in `data.py` |

DGL may download these datasets the first time they are requested. Network
access is required for that initial download.

### Heterogeneous Datasets

`squirrel`, `actor`, and `texas` are loaded with `get_hetero_dataset()`. The
loader searches the following locations, in order:

```text
dataset/<name>.pt
dataset/
../dataset/<name>.pt
../dataset/
../../dataset/<name>.pt
../../dataset/
~/datasets/<name>
~/datasets/
```

The expected `.pt` object is a sequence containing:

```text
[adjacency, features, labels]
```

The adjacency object must be convertible to a SciPy COO matrix. Features and
labels must be loadable by `torch.load()`.

### Large Datasets

`reddit`, `aminer`, and `Amazon2M` are loaded with `get_large_dataset()`.
Place each dataset in one of the paths searched by `data.py`, preferably using
the following layout:

```text
dataset/
├── reddit/
│   ├── reddit_adj.npz
│   ├── reddit_feat.npy
│   └── reddit_labels.npy
├── aminer/
│   ├── aminer.adj.sp.pkl
│   ├── aminer.features.pkl
│   └── aminer.labels.pkl
└── Amazon2M/
    ├── Amazon2M_adj.npz
    ├── Amazon2M_feat.npy
    └── Amazon2M_labels.npy
```

The project authors provide Reddit, Aminer, and Amazon2M data through this
[Google Drive folder](https://drive.google.com/drive/folders/1I_QGjMEc5ZjW8UpDfdz4mp6K0UggGkca?usp=sharing).
These datasets can also be traced to the original
[GRAND-plus repository](https://github.com/THUDM/GRAND-plus).

The Squirrel and Actor data are also available from the same Google Drive
folder and can be traced to the
[DGL dataset documentation](https://docs.dgl.ai/en/2.0.x/api/python/dgl.data.html).


## Citation

Please cite the associated paper if you use HyperGT in academic work. The
paper citation is not included in the current repository metadata; add the
 official BibTeX entry here when it is available.

## Codebase Acknowledgment

This codebase acknowledges the following related works:

- NAGphormer: A Tokenized Graph Transformer for Node Classification in Large Graphs
- Influence-Based Mini-Batching for Graph Neural Networks
- GRAND+: Scalable Graph Random Neural Networks
- Large Scale Learning on Non-Homophilous Graphs: New Benchmarks and Strong Simple Methods
- VCR-Graphormer: A Mini-batch Graph Transformer via Virtual Connections
