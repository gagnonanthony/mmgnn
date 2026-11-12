# mmgnn

![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![CI](https://github.com/gagnonanthony/mmgnn/actions/workflows/ci.yaml/badge.svg) 

Multimodal graph neural networks for brain connectivity analysis. Structural connectomes derived from diffusion MRI, functional connectomes, and regional anatomical measures are encoded jointly into a latent representation of brain organization. Graph autoencoders learn this representation by reconstructing connectivity, supporting quantitative evaluation and downstream analyses of brain–behavior associations.

## Install

```bash
uv venv --python 3.12
uv pip install -e .
```

The editable install registers the `train`, `evaluate`, and `inference` console scripts. `command --help` lists every option and the full configuration schema.

## Inputs

Subject lists are plain-text files with one subject identifier per line.

- `subjects_file` in the dataset configuration defines the cohort. One graph is constructed per subject.
- The training, validation, and test lists assign subjects to splits. Every identifier must be present in `subjects_file`.

Structural and functional connectivity are stored as `.npy` matrices. A file is assigned to a subject when its filename contains both the subject identifier and the metric tag (for example `count` or `corr`).

Regional anatomy is provided as a table (CSV, TSV, or Excel) with a `sid` column and one column per parcel.

**Dataset configuration.** Required fields:

```json
{
  "subjects_file": "data/subjects.txt",
  "dmri_folder": "data/dmri",
  "fc_folder": "data/fc",
  "fc_metric": "corr",
  "anatomical_df": "data/schaefer_volume.csv",
  "primary_dmri_key": "count",
  "edge_attributes": ["count"]
}
```

- `dmri_folder` and `fc_folder` are the directories containing the diffusion and functional matrices.
- `fc_metric` is the functional-connectivity metric tag used to resolve those matrices.
- `primary_dmri_key` is the diffusion metric that defines graph topology and edge weights. It must also appear in `edge_attributes`.
- `edge_attributes` lists the diffusion metrics stored as edge attributes. Functional connectivity is appended to those attributes under `fc_metric`.

**Model configuration.** Required fields:

```json
{
  "hidden_dim": 64,
  "node_feature_keys": ["volume"],
  "edge_feature_keys": ["count", "corr"]
}
```

- `hidden_dim` is the width of the encoder latent space.
- `node_feature_keys` selects anatomical channels. A filename stem containing `volume`, `thickness`, or `surface` is labeled with that token; otherwise the stem itself is the channel name.
- `edge_feature_keys` selects edge attributes. Valid names are the entries of `edge_attributes` together with `fc_metric`.

Set `"model_type": "vgae"` to train a variational graph autoencoder. In that case, inference also writes per-node posterior uncertainty. Training runs on CUDA when a GPU is available, and on CPU otherwise. Node features, edge attributes, and edge weights are standardized by default using statistics estimated on the training split and written to `normalization_stats.json`.

## Train

```bash
train \
  --dataset_config configs/dataset.json \
  --model_config configs/model.json \
  --train_subjects splits/train.txt \
  --val_subjects splits/val.txt \
  --test_subjects splits/test.txt \
  --output_dir runs/exp1 \
  --verbose
```

`--verbose` enables epoch-level logging. The run directory contains:

- `dataset_config.json` and `model_config.json`, the validated configurations
- `checkpoints/checkpoint_epoch_<n>.pt`, written whenever validation loss improves
- `normalization_stats.json`, when standardization is enabled
- `training_history.png`, the loss curves

After training, the checkpoint with the lowest validation loss is restored, and reconstruction losses are reported for the validation and test splits.

## Evaluate

```bash
evaluate \
  --dataset_config configs/dataset.json \
  --model_config configs/model.json \
  --train_subjects splits/train.txt \
  --val_subjects splits/val.txt \
  --test_subjects splits/test.txt \
  --checkpoint_path runs/exp1/checkpoints/checkpoint_epoch_40.pt \
  --output_dir runs/exp1/eval
```

`--checkpoint_path` is a checkpoint produced by `train`. The command reports reconstruction loss on the training, validation, and test splits.

By default, connectivity matrices are also exported for five subjects drawn from the test split: predicted edge-presence probabilities and, for each edge attribute, a figure with the empirical matrix, the reconstruction masked by predicted edge presence, the residual, and the correlation over shared edges in the upper triangle. `--help` documents the sampling and threshold options. `--no-save_reconstruction_artifacts` disables these maps.

The output directory contains:

- `evaluation_metrics.json`, reconstruction losses for each split
- `attribute_correlations.json`, per-subject Pearson correlations between reconstructed and empirical node and edge attributes
- the resolved configuration files
- `reconstruction_maps/`, when artifact export is enabled

If `--output_dir` is omitted, results are written to the parent of the training run directory. `--checkpoint_dir` should point to the directory that contains `normalization_stats.json` when that file is not resolved from the checkpoint path. Pass `--refit_normalizer` to re-estimate standardization statistics on the training split instead of loading the saved values.

## Inference

```bash
inference \
  --dataset_config configs/dataset.json \
  --model_config configs/model.json \
  --checkpoint_path runs/exp1/checkpoints/checkpoint_epoch_40.pt \
  --subjects_file splits/test.txt \
  --output_dir runs/exp1/embeddings \
  --verbose
```

`--subjects_file` lists the subjects for which embeddings are extracted, one identifier per line. The output directory contains:

- `embeddings.npy` and `embeddings.csv`, one graph-level embedding per subject
- `subject_ids.json`, subject order corresponding to those embeddings
- `subject_summaries.json` and `inference_metadata.json`
- `subjects/<id>/node_embeddings.npy`, the latent vector of each node
- for a variational checkpoint, `subjects/<id>/node_logvar.npy` and `subjects/<id>/node_sigma.npy`

`--checkpoint_dir` has the same role as in evaluation: it locates `normalization_stats.json` when the file is not found beside the checkpoint or in the training run directory.