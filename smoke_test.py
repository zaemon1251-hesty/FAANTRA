#!/usr/bin/env python3
"""
Smoke test for FAANTRA / FUTR model.

Checks:
  1. Model instantiation
  2. Augmentation (RandomResizedCrop + RandomErasing) on 4D tensors
  3. Forward pass with mixed obs_perc batch (NaN-prone scenario)
  4. No NaN in outputs
  5. Backward pass with no NaN in gradients
"""
import sys
import types
import torch

print("=" * 50)
print("FAANTRA Smoke Test")
print("=" * 50)

# ---- Args (Exp2-like) ----
args = types.SimpleNamespace(
    feature_arch='rny004_gsf',
    temporal_arch='none',
    clip_len=64,
    cheating_dataset=False,
    cheating_range=[0.0, 1.0],
    obs_perc=[0.25, 0.5, 0.75],
    jointtrain=None,
    seg=True,
    anticipate=True,
    actionness=True,
    pos_emb=True,
    max_pos_len=2000,
    n_layers=2,
    sgp_ks=9,
    sgp_r=4,
)

device = torch.device('cpu')
n_class = 11   # 10 action classes + background
src_pad_idx = 0

# ---- Model ----
print("\n[1/4] Instantiating model (may download pretrained regnety_004 weights)...")
from model.futr import FUTR

model = FUTR(
    n_class=n_class,
    hidden_dim=256,   # smaller than prod (512) for speed
    src_pad_idx=src_pad_idx,
    device=device,
    args=args,
    n_query=4,        # smaller than prod (8) for speed
    n_head=4,
    num_encoder_layers=2,
    num_decoder_layers=2,
)
model.train()
print("    OK")

# ---- Augmentation check ----
print("\n[2/4] Checking augmentation on 4D tensor (S, C, H, W)...")
S_test = 8
fake_clip = torch.randint(0, 256, (S_test, 3, 224, 224)).float() / 255.0
augmented = model.augmentation(fake_clip)
assert augmented.shape == (S_test, 3, 224, 224), \
    f"Expected (S, 3, 224, 224), got {augmented.shape}"
print(f"    Input:  {fake_clip.shape}  Output: {augmented.shape}  OK")

# ---- Fake batch with mixed obs lengths ----
# obs_perc=[0.25, 0.5, 0.75] → max obs len = int(64 * 0.75) = 48
# Sample 0: obs_perc=0.25 → 16 valid, 32 padded  ← NaN-prone (32/48 positions masked)
# Sample 1: obs_perc=0.5  → 32 valid, 16 padded
# Sample 2: obs_perc=0.75 → 48 valid,  0 padded
B = 3
S = int(max(args.obs_perc) * args.clip_len)  # 48
src = torch.randint(0, 256, (B, S, 3, 224, 224)).float()

src_label = torch.zeros(B, S, dtype=torch.long)  # 0 = pad_idx (masked)
for i, perc in enumerate([0.25, 0.5, 0.75]):
    obs_len = int(perc * args.clip_len)
    src_label[i, :obs_len] = 1  # mark as valid

masked_per_sample = (src_label == 0).sum(dim=1).tolist()
print(f"\n[3/4] Forward pass  —  batch shape: {list(src.shape)}")
print(f"    Masked positions per sample: {masked_per_sample}  (sample 0 is NaN-prone)")

outputs = model((src, src_label), mode='train')

nan_found = False
for k, v in outputs.items():
    has_nan = torch.isnan(v).any().item()
    status = "NaN!" if has_nan else "OK"
    print(f"    output['{k}']: {list(v.shape)}  {status}")
    if has_nan:
        nan_found = True

if nan_found:
    print("\nFAIL: NaN detected in forward pass outputs")
    sys.exit(1)
print("    Forward pass OK")

# ---- Backward pass ----
print("\n[4/4] Backward pass...")
loss = (
    outputs['action'].mean()
    + outputs['offset'].mean()
    + outputs['seg'].mean()
    + outputs['actionness'].mean()
)
loss.backward()

nan_grads = [
    name for name, p in model.named_parameters()
    if p.grad is not None and torch.isnan(p.grad).any()
]
if nan_grads:
    print(f"    FAIL: NaN gradients in: {nan_grads[:5]}")
    sys.exit(1)
print("    Backward pass OK")

print("\n" + "=" * 50)
print("Smoke test PASSED")
print("=" * 50)
