# TrafficML — Command-Line Usage

TrafficML is a configuration-driven traffic speed forecasting framework supporting LSTM and Transformer models. It provides a unified interface for data preparation, model training, hyperparameter tuning, ablation studies, and prediction. Experiments can be configured without modifying the Python source code.

## 1. Getting started

Run the following commands from the project root (the directory containing `src/`, `config/`, and `data/`). Use a Python environment with NumPy and PyTorch installed, along with any other project dependencies. If a `requirements.txt` file is provided, install it with `python -m pip install -r requirements.txt`.

The raw dataset should be placed as follows:

```text
data/
├── train.npz
├── validation.npz
├── test_features.npz
└── sample_submission.csv
```

To display command-line help:

```bash
python src/traffic_ml.py --help
python src/traffic_ml.py train --help
```

### Optional: register the `trafficml` command (Linux)

```bash
chmod +x src/traffic_ml.py
mkdir -p "$HOME/.local/bin"
ln -sfn "$PWD/src/traffic_ml.py" "$HOME/.local/bin/trafficml"
export PATH="$HOME/.local/bin:$PATH"
```

After registration, `trafficml` can replace `python src/traffic_ml.py` in the examples below. Use the Python environment containing the project dependencies.

## 2. Prepare the dataset

```bash
python src/traffic_ml.py prepare -output processed
```

This prepares the raw traffic data, performs cleaning and normalization, and generates time-related features. The processed dataset is saved to `processed/`.

Run this step before training or prediction. You do not need to repeat it when changing only model hyperparameters or ablation switches.

## 3. Train a model

### LSTM

```bash
python src/traffic_ml.py train -config config/lstm.json -output checkpoints
```

### Transformer

```bash
python src/traffic_ml.py train -config config/transformer.json -output checkpoints
```

The model is selected by `modelType` inside the JSON file, not by its filename. The `-output` argument specifies an output directory and overrides `checkpointDir` for the current run without editing the JSON file.

## 4. Modify the configuration files

The supplied configuration files are `config/lstm.json` and `config/transformer.json`. Copy an existing file to create a new experiment, then edit its values using any text editor. Preserve the JSON structure and case-sensitive field names.

### Example: LSTM configuration

```json
{
    "modelType": "lstm",
    "parameters": {
        "seed": 42,
        "dataDir": "processed",
        "checkpointDir": "checkpoints",
        "batchSize": 256,
        "epochs": 20,
        "learningRate": 0.001,
        "beta1": 0.9,
        "beta2": 0.999,
        "l2": 0.0001,
        "gradientClip": 1.0,
        "device": "auto",
        "useTimeOfDay": true,
        "useWeekend": true,
        "dropout": 0.1,
        "useBatchNorm": false,
        "initialization": "xavier",
        "hiddenSize": 64,
        "numLayers": 1
    },
    "ablation": {
        "enabled": false,
        "experiments": {
            "useTimeOfDay": true,
            "useWeekend": true,
            "useDropout": true,
            "useL2": false,
            "useGradientClip": false
        }
    }
}
```

### Common parameters

| Parameter | Description |
|---|---|
| `seed` | Random seed for reproducible experiments |
| `dataDir` | Processed data directory |
| `checkpointDir` | Configured checkpoint directory (overridden by CLI output) |
| `batchSize` | Number of samples per training batch |
| `epochs` | Number of training epochs |
| `learningRate` | Optimizer learning rate |
| `beta1`, `beta2` | Adam optimizer coefficients |
| `l2` | L2 regularization coefficient |
| `gradientClip` | Gradient clipping threshold |
| `dropout` | Dropout probability |
| `useTimeOfDay` | Enable cyclical time-of-day features |
| `useWeekend` | Enable weekend indicator |
| `useBatchNorm` | Enable batch normalization |
| `initialization` | `default` or `xavier` |
| `device` | `auto`, `cpu`, or `cuda` |
| `numLayers` | Number of model layers |

### Model-specific parameters

| Model | Parameter | Example value | Description |
|---|---|---:|---|
| LSTM | `hiddenSize` | 64 | Hidden-state dimension |
| Transformer | `modelSize` | 64 | Model embedding dimension |
| Transformer | `numHeads` | 4 | Number of attention heads |
| Transformer | `feedforwardSize` | 128 | Feed-forward network dimension |

For Transformer, `modelSize` must be divisible by `numHeads`. Use the supplied Transformer configuration rather than simply renaming the LSTM configuration.

## 6. Hyperparameter tuning

For example, copy `config/lstm.json` to `config/lstm_hidden128.json`. Change these entries inside the existing `parameters` object:

```json
"hiddenSize": 128,
"epochs": 50,
"learningRate": 0.0005
```

These are example values, not optimized settings. Run:

```bash
python src/traffic_ml.py train -config config/lstm_hidden128.json -output checkpoints/lstm_hidden128
```

For controlled comparisons, change one parameter at a time and keep other conditions fixed. Repeat runs with different `seed` values when possible.

## 7. Ablation studies

Set `ablation.enabled` to `false` for a normal run (`full`). In this mode, the `experiments` switches are ignored.

To perform an ablation, copy the base configuration and replace its `ablation` section. For example, disable only time-of-day features:

```json
"ablation": {
    "enabled": true,
    "experiments": {
        "useTimeOfDay": false,
        "useWeekend": true,
        "useDropout": true,
        "useL2": true,
        "useGradientClip": true
    }
}
```

| Switch | Effect when false |
|---|---|
| `useTimeOfDay` | Remove time-of-day features |
| `useWeekend` | Remove weekend features |
| `useDropout` | Disable dropout |
| `useL2` | Disable L2 regularization |
| `useGradientClip` | Disable gradient clipping |

A `true` switch preserves the corresponding base parameter or its default; it does not force a disabled base parameter to become enabled. A `false` switch disables it. Keep all five switches in the JSON object.

Each training command runs **one configuration**. Enabling ablation does not automatically run five separate experiments. To measure the contribution of each component, create separate configuration files and disable one component per file, using a base run with all tested components enabled.

```bash
python src/traffic_ml.py train -config config/lstm.json -output checkpoints/full
python src/traffic_ml.py train -config config/lstm_no_time.json -output checkpoints/no_time
python src/traffic_ml.py train -config config/lstm_no_weekend.json -output checkpoints/no_weekend
python src/traffic_ml.py train -config config/lstm_no_dropout.json -output checkpoints/no_dropout
python src/traffic_ml.py train -config config/lstm_no_l2.json -output checkpoints/no_l2
python src/traffic_ml.py train -config config/lstm_no_clip.json -output checkpoints/no_clip
```

Create the five variant files before running these commands. Apply the same procedure to Transformer configurations. Keep the dataset, seed, training budget, and evaluation procedure consistent.

## 8. Generate predictions

```bash
python src/traffic_ml.py predict -config checkpoints/lstm/full_YYYYMMDD_HHMMSS.pt -output submission
```

Replace the example checkpoint path with the actual `.pt` file generated during training. Unlike `train`, `predict` takes a model checkpoint rather than a training JSON configuration. Use the processed test features and normalization parameters corresponding to that checkpoint. Keep its companion JSON alongside the checkpoint for compatibility with versions that still read it.

The generated submission is saved to `submission/submission.csv`. An existing submission file in the output directory may be overwritten; use separate output directories for different models.

## 9. Training results and experiment analysis

Training artifacts can include the following files, sharing the same run name:

| File | Purpose |
|---|---|
| `*.pt` | Trained model checkpoint |
| `*.json` | Effective experiment configuration |
| `*_history.json` | Training history for learning curves |
| `*_metrics.json` | Evaluation metrics, including MAE, RMSE, and MAPE |
| `*_predictions.npz` | Saved prediction arrays, when prediction saving is invoked |

Use the metrics and history files in notebooks to compare models and plot learning curves. Not every artifact is necessarily generated by every command. Compare MAE and RMSE on the same validation data and with the same evaluation procedure; lower values indicate smaller errors.

