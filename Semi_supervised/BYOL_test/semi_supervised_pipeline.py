# semi_supervised_pipeline.py
import os
import subprocess

byol_model_path = "models/byol_resnet34_backbone.pth"

# Step 1: Run BYOL Pretraining if not already saved
if os.path.exists(byol_model_path):
    print(f"✅ Found BYOL model at {byol_model_path}. Skipping pretraining.")
else:
    print("🔁 Running BYOL pretraining...")
    subprocess.run(["python", "byol_pretrain.py"])

# Common args
common_args = [
    "--strategy", "simultaneous",
    "--num_epochs", "32",
    "--use_data_aug", "True",
    "--l2_reg", "True",
    "--freeze_bn", "False",
    "--eval_bn", "False",
    "--layerwise_lr", "True"
]

# Step 2A: Fine-tuning WITH BYOL
print("\n🎯 Fine-tuning WITH BYOL...")
subprocess.run(["python", "train_finetune.py", "--use_byol", "True"] + common_args)

# Step 2B: Fine-tuning WITHOUT BYOL
print("\n🧪 Fine-tuning WITHOUT BYOL...")
subprocess.run(["python", "train_finetune.py", "--use_byol", "False"] + common_args)

# Step 3: Plot comparison
print("\n📊 Plotting BYOL vs Scratch comparison...")
if os.path.exists("logs/metrics_byol.json") and os.path.exists("logs/metrics_scratch.json"):
    subprocess.run(["python", "plot_comparison.py"])
else:
    print("❌ Cannot plot comparison — missing metric files.")

