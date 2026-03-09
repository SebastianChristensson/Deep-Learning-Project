#!/bin/bash

# Base config
EPOCHS=16
BASE_CMD="python src/train_breeds.py --num_epochs $EPOCHS --l2_reg True"

echo "=== Running Simultaneous Fine-Tuning ==="
for l in -1 16 13 9 3 
do
  echo "Simultaneous unfreeze with l=$l" 
  # $BASE_CMD --strategy simultaneous --layerwise_lr True
  # $BASE_CMD --strategy simultaneous --layerwise_lr True --freeze_bn True
  # $BASE_CMD --strategy simultaneous --layerwise_lr True --eval_bn True
  # $BASE_CMD --strategy simultaneous --layerwise_lr True --freeze_bn True --eval_bn True
   $BASE_CMD --strategy simultaneous --layerwise_lr True --use_data_aug True --l $l
done

echo "=== Running Gradual Fine-Tuning ==="
EPOCHS=32
BASE_CMD="python src/train_breeds.py --num_epochs $EPOCHS --l2_reg True"
  $BASE_CMD --layerwise_lr True --use_data_aug True
