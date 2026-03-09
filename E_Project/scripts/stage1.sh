#!/bin/bash

# Base config
EPOCHS=20
BASE_CMD="python src/train_breeds.py --num_epochs $EPOCHS --l2_reg True "

echo "=== Running Simultaneous Fine-Tuning Experiments ==="
for l in 5 6
do
  echo "Simultaneous unfreeze with l=$l"
  $BASE_CMD --strategy simultaneous --l $l
done

echo "=== Running Gradual Fine-Tuning Experiment ==="
EPOCHS=30
$BASE_CMD --strategy gradual
