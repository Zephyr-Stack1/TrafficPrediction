#!/bin/sh
set -eu

python ./src/traffic_ml.py train --config ./config/lstm.json -output checkpoints

