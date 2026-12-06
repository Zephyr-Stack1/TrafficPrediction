#!/bin/sh
set -eu

python ./src/traffic_ml.py predict -config checkpoints/lstm/full_20261206_090225.pt -output ./submission

