# Streaming policy training

Run from the repository root on a CUDA machine with sufficient GPU memory for the selected base model. Install Python 3.11+, PyTorch with CUDA, transformers, peft, safetensors, numpy, scipy and mujoco. The simulator layout module imports scipy and mujoco. Use versions compatible with the selected model. The original runs used bfloat16 and eager attention.

Provide local Hugging Face model directories with tokenizer and weights. Set STREAM_BASE for the 0.6B model and STREAM_Q17 for the 1.7B model. The defaults are base and explore13/q17 respectively. For example, on Linux:

```bash
export STREAM_BASE=/path/to/0.6b-model
export STREAM_Q17=/path/to/1.7b-model
CUDA_VISIBLE_DEVICES=0 python explore13/train_stream.py s43_06_714031_plainproj
```

Each invocation writes to explore13/jobs/NAME. The 768-update runs use the released train20 shards, batch size 16, LoRA rank 8, alpha 16, q_proj and v_proj, AdamW at 2e-4, and gradient checkpointing. A completed job is protected from overwrite. Run each command in its own process. Outputs include adapter checkpoints and training metrics.

## Confirmation lineup

```bash
for size in 06 17; do
  for seed in 714031 714037; do
    for head in plainproj plainfixed; do
      CUDA_VISIBLE_DEVICES=0 python explore13/train_stream.py s43_${size}_${seed}_${head}
    done
  done
done
for name in x20lg_plainproj x20_plainproj x20lg_plainfixed x20_plainfixed \
            x20_nearfixed x20rep_nearfixed x20rep_plainproj x20rep_plainfixed; do
  CUDA_VISIBLE_DEVICES=0 python explore13/train_stream.py "$name"
done
```

The x20 runs use seed 61308, or 61320 for names containing rep. The lg variants use the 1.7B model. The other x20 variants use the 0.6B model. The s43 size codes 06 and 17 select the same respective models.

## Additional timing policies

Train the x20 parents first. The nearproj run is also used in the suffix comparison.

```bash
CUDA_VISIBLE_DEVICES=0 python explore13/train_stream.py x20_nearproj
for name in x25_dup x25_neg x25_repdup x25_repneg \
            x28_core x28_rotate x28_repcore x28_reprotate; do
  CUDA_VISIBLE_DEVICES=0 python explore13/train_stream.py "$name"
done
```

The continuations use 192 updates at 3e-5 from the corresponding seed's step-768 adapter. The x25 runs start from nearfixed and the x28 runs from plainfixed. Training shards and their SHA-256 manifests are included under explore13/train20, train24 and train25. No pretrained weights are included. Exact numerical reproduction can depend on CUDA and library versions.
