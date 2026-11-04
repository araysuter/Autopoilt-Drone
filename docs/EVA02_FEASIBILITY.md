# EVA-02 feasibility assessment

Research date: 2026-11-04. This is a source/specification assessment, not a
measured EVA benchmark. No EVA weights or dependencies were installed.

The user subsequently chose full-model MobileNet fine-tuning first; see
[FULL_MODEL_FINETUNE_PILOT.md](FULL_MODEL_FINETUNE_PILOT.md).

## Model and compute

The requested [timm EVA-02 Large checkpoint](https://huggingface.co/timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k)
has 305.1M parameters, 448x448 input and 362.3 GMAC/image. It is a pretrained
image-classification/feature backbone, with 1,024-dimensional patch features.
The [original paper](https://arxiv.org/abs/2303.11331) describes masked visual
representation pretraining, not learned flight dynamics or route planning.
Its pretrained representations may help; parameter count alone does not
establish better navigation, temporal reasoning or physical understanding.

[EVA-02 Small](https://huggingface.co/timm/eva02_small_patch14_336.mim_in22k_ft_in1k)
has 22.1M parameters and 15.5 GMAC/image at336x336, roughly23times fewer MACs
than the requested Large at its default resolution. This is a useful eventual
deployment comparison, not proof that either model will navigate better.

Verified Studio hardware is M5 Max/64GB, PyTorch2.8.0/MPS available; timm is not
installed in the current learner environment. Large's FP32 weights alone are
about1.22GB. Weights, gradients and two FP32 Adam moments total about4.88GB,
excluding activations, workspaces and other memory. Small-batch fine-tuning
is plausible but full forward/backward compatibility, throughput and no-swap
memory behavior remain unmeasured. Old cached-head batch512 is inapplicable.

## Shared Jetson constraint

Four or five drones at10Hz require40–50 new image encodings per second.
At362.3 GMAC/image, that is approximately29–36 dense FP16 TFLOP/s, counting
two arithmetic operations per MAC. [NVIDIA's Orin comparison](https://www.nvidia.com/en-gb/autonomous-machines/embedded-systems/jetson-orin/)
lists17 dense FP16 TFLOP/s for Orin Nano8GB/Super. An idealized compute-only
ceiling is23.5images/s, before other operations or inefficiency. This is not
a measured benchmark. The full448 Large model is therefore a poor fit for
the stated shared-Nano target in dense FP16. Quantization, lower resolution,
a smaller student or different hardware would require separate validation.
The80Hz tracker remains separate from the10Hz visual planner.

## Project-specific implications

- Recent policy has6,335,810 total parameters, only1,385,993 trainable. The
  complete4,949,817-parameter original planner was frozen during memory runs.
- Raw observations are224x224; resizing them to448 does not restore detail.
- The approximately400k historical dataset refers to381,624 original plus
  corrective observations. Current recipe references349,323 raw observations
  across960 recorded flights; repeated prefixes, actors and retention views
  mean these are not independent scenes or deduplicated images.
- Existing MobileNet feature caches cannot be treated as EVA features or as
  student inputs while the MobileNet encoder learns. Raw images are required.
- Preserve spatial information before adding the same causal state/action
  memory concept. A new encoder requires a new feature/model/checkpoint
  contract and a fresh optimizer; existing GRU weights are not automatically
  compatible with a new feature representation.
- For400k frames, pooled1024 FP16 features use0.819GB; all1024x1024 patch
  features use838.9GB, excluding headers and other arrays. Compact spatial
  summaries are essential if caching patch representations.
- Keep successful examples mixed with corrections. Adjacent frames and
  imperfect or privileged teacher labels do not become better supervision
  simply because the student is larger.

Recommendation: first measure the unfrozen current model, then consider a
controlled pretrained EVA comparison. Large may serve as an offline teacher
for distillation if it actually improves closed-loop results. No new dataset,
model, weights, or training job was created as part of this EVA research.
