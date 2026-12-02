# Model Cards — PathoAI-Cancer-Detection

## Evaluated Architectures
| Architecture | Family | Purpose | Explainability Target |
|---|---|---|---|
| `baseline_cnn` | Custom 4-block CNN | Lightweight baseline comparator | Final Conv2d block |
| `resnet50` | Residual CNN (`timm`) | Standard pathology transfer-learning backbone | `layer4[-1]` |
| `efficientnet_b0` | Compound-scaled CNN (`timm`) | Compute-efficient high-accuracy backbone | `conv_head` |
| `densenet121` | Densely connected CNN (`timm`) | Feature-reuse histopathology/cytology backbone | `features.denseblock4` |
| `convnext_tiny` | Modernized ConvNet (`timm`) | High-capacity convolutional comparator | `stages[-1].blocks[-1]` |
| `vit_tiny_patch16_224` | Vision Transformer (`timm`) | Global self-attention patch comparator | `blocks[-1].norm1` |
| `swin_tiny_patch4_window7_224` | Hierarchical Transformer (`timm`) | Shifted-window multi-scale comparator | `layers[-1].blocks[-1]` |
| `AttentionMIL` | Gated Attention MIL | WSI / multi-patch bag aggregation | Patch attention weights |

## Calibration & Uncertainty
- **Temperature Scaling:** Fit solely on the validation split (`src/training/train.py`).
- **Thresholds:** Operating binary thresholds selected via Youden's J on validation probabilities, never on test labels.
- **OOD Guardrail:** Energy score $E(x) = -\log \sum_k e^{z_k}$ compared against validation 95th percentile, plus normalized Shannon entropy warning threshold.
