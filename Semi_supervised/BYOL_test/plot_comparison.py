import json
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Load both metric files
with open("logs/metrics_byol.json", "r") as f:
    metrics_byol = json.load(f)

with open("logs/metrics_scratch.json", "r") as f:
    metrics_scratch = json.load(f)

# Extract args from one of the runs (they should be identical)
args = metrics_byol["args"]
filename_suffix = (
    f"strategy-{args['strategy']}_"
    f"data_aug-{args['use_data_aug']}_"
    f"l2reg-{args['l2_reg']}_"
    f"freezeBN-{args['freeze_bn']}_"
    f"lwlr-{args['layerwise_lr']}_"
    f"l-{args['l']}"
)

epochs = range(1, len(metrics_byol["val_accuracies"]) + 1)

fig, ax1 = plt.subplots(figsize=(10, 5))

# Validation Loss
ax1.plot(epochs, metrics_byol["val_losses"], label='Val Loss (BYOL)', color='tab:blue', linewidth=2)
ax1.plot(epochs, metrics_scratch["val_losses"], label='Val Loss (Scratch)', color='tab:orange', linewidth=2)
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Validation Loss")
ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

# Accuracy
ax2 = ax1.twinx()
ax2.plot(epochs, metrics_byol["val_accuracies"], label='Val Accuracy (BYOL)', color='tab:green', linestyle='--', linewidth=2)
ax2.plot(epochs, metrics_scratch["val_accuracies"], label='Val Accuracy (Scratch)', color='tab:red', linestyle='--', linewidth=2)
ax2.set_ylabel("Validation Accuracy (%)")

# Legends
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center')

plt.title("📊 Comparison: With vs Without BYOL")
plt.tight_layout()

# Save with full config naming
plt.savefig(f"logs/byol_vs_scratch_comparison_{filename_suffix}.png")
