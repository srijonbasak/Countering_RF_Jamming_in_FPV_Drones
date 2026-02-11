import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv(r"rfjamming\uavs_jamming_detection\Feature-based Approach\data.csv")
df.columns = [c.strip() for c in df.columns]

# Type -> binary: Clean=0, others=1
type_norm = (
    df["Type"].astype(str).str.strip().str.lower()
    .str.replace("_", " ", regex=False)
    .str.replace(r"\s+", " ", regex=True)
)
df["Type_binary"] = (type_norm != "clean").astype(int)

# Correlation matrix (Type_binary + numeric features)
cols = ["Type_binary"] + [c for c in df.columns if c != "Type" and pd.api.types.is_numeric_dtype(df[c])]
corr = df[cols].corr(method="pearson").abs()   # ✅ ABSOLUTE

# Save CSV
corr.to_csv("correlation_matrix_absolute.csv", index=True)
print("Saved: correlation_matrix_absolute.csv")

# Plot heatmap WITHOUT numbers
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(corr.values, aspect="auto")

ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.index)))
ax.set_xticklabels(corr.columns, rotation=45, ha="right")
ax.set_yticklabels(corr.index)

fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_title("ABSOLUTE Correlation Heatmap (no numbers)")
fig.tight_layout()

fig.savefig("absolute_correlation_heatmap.png", dpi=300)
plt.show()

print("Saved: absolute_correlation_heatmap.png")
