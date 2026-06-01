import torch

print("Loading MiDaS...")

midas = torch.hub.load(
    "intel-isl/MiDaS",
    "DPT_Hybrid"
)

print("Loaded successfully!")