# TMDS Architecture — Mathematical Principles Report

**Model:** Topology-aware Morphological Decoupled Segmentation  
**Date:** 2026-04-08

---

## Table of Contents

0. [Notation](#0-notation)
1. [Backbone — DINOv3 ConvNeXt-Tiny](#1-backbone--dinov3-convnext-tiny)
2. [MRM — Morphological Routing Module](#2-mrm--morphological-routing-module)
   - 2.7 [Routing Collapse & GT-Supervised Fix](#27-routing-collapse--gt-supervised-fix)
3. [Routing Operation](#3-routing-operation)
4. [DSA Decoder — Deformable Strip Attention](#4-dsa-decoder--deformable-strip-attention)
5. [Areal Decoder — FPN + PPM](#5-areal-decoder--fpn--ppm)
6. [CMIM — Cross-Morphology Interaction Module](#6-cmim--cross-morphology-interaction-module)
7. [Classification Heads & Loss Function](#7-classification-heads--loss-function)
   - 7.5 [Routing Loss](#75-routing-loss)
8. [End-to-End Gradient Flow & Training Dynamics](#8-end-to-end-gradient-flow--training-dynamics)

---

## 0. Notation

| Symbol | Meaning |
|--------|---------|
| $B, H, W, C$ | Batch size, height, width, channels |
| $F_k \in \mathbb{R}^{B \times C_k \times H_k \times W_k}$ | Backbone feature at stage $k$ |
| $\odot$ | Element-wise multiplication (broadcast over $C$) |
| $\sigma(x) = (1+e^{-x})^{-1}$ | Sigmoid |
| $\text{GN}(G, C)$ | GroupNorm with $G$ groups over $C$ channels |
| $\text{GELU}(x) = x \cdot \Phi(x)$ | GELU activation ($\Phi$ = standard normal CDF) |
| $\text{LN}$ | LayerNorm |

---

## 1. Backbone — DINOv3 ConvNeXt-Tiny

### 1.1 Input / Output

$$x \in \mathbb{R}^{B \times 3 \times 512 \times 512} \xrightarrow{\text{Backbone}} \{C_1, C_2, C_3, C_4\}$$

| Stage | Shape | Stride |
|-------|-------|--------|
| $C_1$ | $B \times 96 \times 128 \times 128$ | 1/4 |
| $C_2$ | $B \times 192 \times 64 \times 64$ | 1/8 |
| $C_3$ | $B \times 384 \times 32 \times 32$ | 1/16 |
| $C_4$ | $B \times 768 \times 16 \times 16$ | 1/32 |

### 1.2 Mathematical Formulation

ConvNeXt-Tiny is a hierarchical CNN with 4 stages. Each stage block applies:

$$\text{Block}(X) = X + \gamma \cdot \text{MLP}(\text{DWConv}_{7\times7}(X))$$

where $\gamma$ is a learnable channel-wise scale (LayerScale), and DWConv is a $7 \times 7$ depthwise convolution. Between stages, a strided $2 \times 2$ patch-merging convolution halves the spatial resolution and doubles the channels.

**DINOv3 pretraining**: weights are distilled from a ViT teacher via DINO-v3 self-supervised learning on LVD-1689M. This provides strong prior structure sensitivity — the backbone already encodes texture, shape, and semantic features before any task-specific fine-tuning.

**FP32 precision guard** (code: `dinov3_convnext.py:forward`): the backbone's forward is wrapped in `autocast(enabled=False)`, forcing float32 execution. This prevents LayerNorm from receiving large gradients in float16, which can produce NaN when the feature variance is small.

### 1.3 Why Multi-Scale Representation Is Effective

A single-scale feature map at stride 1/4 has high spatial resolution but shallow semantics; at stride 1/32 it has rich semantics but poor localization. The four-scale hierarchy simultaneously satisfies both requirements:

- $C_1, C_2$: edge-, texture-, and fine-detail sensitivity. Essential for crack boundary precision.
- $C_3$: balances semantic richness and spatial granularity. Chosen as MRM's input because it sees enough context to judge "linear vs. areal" while retaining sufficient spatial resolution.
- $C_4$: global semantic context. Essential for PPM in the Areal Decoder.

### 1.4 Context Interaction

$\{C_1, C_2, C_3, C_4\}$ are passed to:
- **MRM**: receives $C_3$ only.
- **DSA Decoder** and **Areal Decoder**: receive all four stages after the routing operation.

### 1.5 Trainability

The backbone is pretrained. During three-stage training:
- **Stage 1**: `frozen_stages=1` (stem + stage 0 frozen), backbone LR = $0.05 \times$ base LR.
- **Stage 2/3**: `frozen_stages=-1` (fully frozen). Only decoders are trained.

This staged unfreezing prevents gradient from overwriting pretrained general features too early. The backbone's learnable $\gamma$ (LayerScale) parameters provide additional stabilization by initialising the block's contribution near zero.

---

## 2. MRM — Morphological Routing Module

### 2.1 Input / Output

$$C_3 \in \mathbb{R}^{B \times 384 \times 32 \times 32} \xrightarrow{\text{MRM}} \alpha \in \mathbb{R}^{B \times 1 \times 32 \times 32}$$

### 2.2 Mathematical Formulation

**Linear branch** (asymmetric decomposed convolution):

$$L^{(1)}_{b,c',i,j} = \sum_{c=0}^{383} \sum_{q=-7}^{7} W^{(1)}_{c',c,q} \cdot C_{3,b,c,i,\,j+q}$$

$$L^{(2)}_{b,c'',i,j} = \sum_{c'=0}^{63} \sum_{p=-7}^{7} W^{(2)}_{c'',c',p} \cdot L^{(1)}_{b,c',\,i+p,j}$$

$$\mathbf{L} = \text{GELU}(\text{GN}(L^{(2)})) \in \mathbb{R}^{B \times 64 \times 32 \times 32}$$

**Effective receptive field**: The composition of $1 \times 15$ followed by $15 \times 1$ creates a **cross-shaped receptive field** of $15 \times 15$ pixels. However, the two-step decomposition biases the filter toward structures that are **simultaneously horizontally and vertically extended** — i.e., lines in any orientation, including diagonals (captured via the cross intersection).

**Areal branch** (isotropic convolution):

$$\mathbf{A} = \text{GELU}(\text{GN}(\text{Conv}_{7\times7}(C_3))) \in \mathbb{R}^{B \times 64 \times 32 \times 32}$$

A $7 \times 7$ convolution has a **square receptive field**, equally sensitive to all spatial orientations. Its parameters are free to learn spatial co-occurrence patterns that are characteristic of homogeneous blob-like regions (leakage, spalling).

**Router**:

$$z = W_r \cdot \text{cat}(\mathbf{L}, \mathbf{A}) + b_r \in \mathbb{R}^{B \times 1 \times 32 \times 32}$$

$$\alpha = \sigma(z) = \frac{1}{1 + e^{-z}}$$

where $W_r \in \mathbb{R}^{1 \times 128}$, $b_r \in \mathbb{R}$.

**Clamping**: $\alpha \leftarrow \text{clamp}(\alpha,\, 0.1,\, 0.9)$.

### 2.3 Why the Asymmetric Kernel Is Effective

The $1 \times k$ + $k \times 1$ factorization is a special case of **rank-1 separable convolution**. If we define row filter $\mathbf{u} \in \mathbb{R}^k$ and column filter $\mathbf{v} \in \mathbb{R}^k$, the composed filter kernel is:

$$K_{p,q} = v_p \cdot u_q$$

This is a rank-1 outer product — it can **only respond to structures that simultaneously have horizontal extent (matched by $\mathbf{u}$) and vertical extent (matched by $\mathbf{v}$)**. A crack, regardless of orientation, always projects onto both the horizontal and vertical axes (unless it is a perfect point), making it detectable.

In contrast, a uniform circular blob of radius $r$ would produce a constant response under both filters, making it harder to distinguish from background by a linear branch — which is precisely why the areal branch (with its square kernel) is better suited to blob detection.

**Parameter efficiency**: $1 \times 15$ + $15 \times 1$ uses $15C_{in}C_{mid} + 15C_{mid}^2 = 15 \cdot 384 \cdot 64 + 15 \cdot 64^2 = 368,640 + 61,440 = 430,080$ parameters, compared to $15^2 \cdot 384 \cdot 64 = 3,440,640$ for a full $15 \times 15$ kernel — an **8× reduction**.

### 2.4 Why the Clamp [0.1, 0.9] Is Necessary

If $\alpha_{ij} \to 0$, then for the linear stream:

$$F_{ij}^{\text{linear}} = F_{ij} \cdot \alpha_{ij} \approx \mathbf{0}$$

The subsequent GroupNorm computes:

$$\hat{F}^{\text{linear}} = \frac{F^{\text{linear}} - \mu_g}{\sqrt{\text{Var}_g(F^{\text{linear}}) + \epsilon}}$$

With $F^{\text{linear}} \approx \mathbf{0}$, $\text{Var}_g \approx 0$, causing $\hat{F}^{\text{linear}} \approx 0/\sqrt{\epsilon}$. The gradient $\partial \hat{F}/\partial F \propto 1/\sqrt{\epsilon}$ explodes. In FP16, with $\max \approx 65504$, this directly overflows to NaN.

The clamp ensures $\text{Var}_g \geq (0.1)^2 \cdot \text{Var}(F_k) > 0$, keeping GroupNorm's denominator bounded away from zero.

### 2.5 Context Interaction

- **Upstream**: receives $C_3$ from the backbone — the most semantically informative mid-resolution feature.
- **Downstream**: $\alpha$ is bilinearly interpolated to each of $C_1, C_2, C_3, C_4$'s resolutions before routing.

### 2.6 Trainability Analysis

By default, MRM receives gradients only indirectly via the routing operation. When `routing_loss_weight > 0`, a direct GT-supervised path is added (see §2.7). The gradient with respect to $\alpha$ at position $(i,j)$ is:

$$\frac{\partial \mathcal{L}}{\partial \alpha_{ij}} = \sum_k \sum_c \left( \frac{\partial \mathcal{L}}{\partial F_{k,c,i',j'}^{\text{linear}}} - \frac{\partial \mathcal{L}}{\partial F_{k,c,i',j'}^{\text{areal}}} \right) \cdot F_{k,c,i',j'}$$

where $(i', j')$ indexes the interpolated position. This difference signal has a clear interpretation: if the linear stream benefits more from increasing feature energy at $(i,j)$ than the areal stream, $\alpha_{ij}$ is pushed upward (toward crack routing). This constitutes **indirect but well-structured supervision** — MRM effectively learns the Bayes-optimal routing policy for minimizing segmentation loss.

The Sigmoid's gradient $\sigma'(z) = \sigma(z)(1-\sigma(z)) \leq 0.25$ avoids gradient explosion. Clamping to [0.1, 0.9] keeps $\sigma'$ in the active range $[0.09, 0.25]$, preventing saturation-induced vanishing gradients.

### 2.7 Routing Collapse & GT-Supervised Fix

#### Observed Phenomenon

In practice, MRM exhibits **routing collapse**: empirical measurement on validation images yields mean $\alpha \approx 0.535$, std $= 0.013$, with $> 99.9\%$ of pixels satisfying $\alpha > 0.5$ — even on images containing both cracks and areal defects. The router is effectively treating every pixel as belonging to the linear stream.

#### Root Causes

**1. Router bias dominance.** The router head's bias term $b_r$ initialises at zero but quickly drifts to $b_r \approx +0.14$ during early training (crack class is visually sharper — gradients push toward the linear stream). Once shifted, $z \approx b_r > 0$ everywhere, so $\alpha = \sigma(b_r) \approx 0.54$ for all positions.

**2. Symmetric gradient cancellation.** The indirect gradient

$$\frac{\partial \mathcal{L}}{\partial \alpha_{ij}} = \sum_k \sum_c \left( \frac{\partial \mathcal{L}}{\partial F_{k,c}^{\text{linear}}} - \frac{\partial \mathcal{L}}{\partial F_{k,c}^{\text{areal}}} \right) \cdot F_{k,c}$$

requires the decoder gradients to disagree in sign for $\alpha$ to move. In the first few epochs, both decoders are poorly initialised and their gradients are nearly equal in magnitude, yielding a near-zero difference signal.

#### RoutingLoss — Mathematical Formulation

To break collapse, a BCE loss directly supervises $\alpha$ from the GT mask $Y \in \mathbb{Z}^{B \times H \times W}$:

**Step 1 — Downsample GT to $\alpha$ resolution** (nearest-neighbour to preserve integer labels):

$$\tilde{Y} = \text{NearestInterp}(Y,\; (H_\alpha, W_\alpha)) \in \mathbb{Z}^{B \times H_\alpha \times W_\alpha}$$

**Step 2 — Build supervision masks**:

$$M_{\text{crack}} = \mathbf{1}[\tilde{Y} = 1], \quad M_{\text{areal}} = \bigcup_{c \in \{2,3,4,5,6\}} \mathbf{1}[\tilde{Y} = c]$$

$$M_{\text{valid}} = M_{\text{crack}} \cup M_{\text{areal}} \quad \text{(background excluded)}$$

**Step 3 — Build soft target**:

$$T_{ij} = \begin{cases} 1.0 & \text{if } M_{\text{crack},ij} \\ 0.0 & \text{if } M_{\text{areal},ij} \end{cases}$$

**Step 4 — Masked BCE**:

$$\mathcal{L}_{\text{routing}}(\alpha, Y) = \frac{1}{|M_{\text{valid}}|} \sum_{(i,j) \in M_{\text{valid}}} \text{BCE}(\alpha_{ij},\; T_{ij})$$

$$= -\frac{1}{|M_{\text{valid}}|} \sum_{(i,j) \in M_{\text{valid}}} \left[ T_{ij} \log \alpha_{ij} + (1-T_{ij}) \log(1-\alpha_{ij}) \right]$$

When $M_{\text{valid}} = \emptyset$ (pure-background patch), the loss returns $\alpha \cdot \mathbf{0}$ — preserving gradient graph connectivity while contributing zero loss.

#### Why This Breaks Routing Collapse

The target $T$ is **asymmetric by construction**: crack pixels receive $T=1$, areal pixels receive $T=0$. The gradient

$$\frac{\partial \mathcal{L}_{\text{routing}}}{\partial \alpha_{ij}} = \begin{cases} -1/(\alpha_{ij} \cdot |M_{\text{valid}}|) & \text{if crack} \\ +1/((1-\alpha_{ij}) \cdot |M_{\text{valid}}|) & \text{if areal} \end{cases}$$

directly pushes crack pixels toward $\alpha \to 1$ and areal pixels toward $\alpha \to 0$, regardless of decoder convergence state. This resolves both root causes simultaneously.

#### NaN Safety Guarantees

| Guard | Mechanism |
|-------|-----------|
| $\alpha \in [0.1, 0.9]$ (clamp in `segmentor_tmds.py`) | Keeps $\log \alpha$ and $\log(1-\alpha)$ bounded away from $-\infty$ |
| `valid_mask.any()` guard | Returns `alpha.sum() * 0.0` for empty batches — preserves gradient graph |
| `torch.amp.autocast(enabled=False)` in `RoutingLoss.forward` | `F.binary_cross_entropy` is unsafe under AMP; forced float32 execution |
| `alpha.float()` cast in `TMDSCriterion.forward` | Ensures float32 even when model runs in AMP |

---

## 3. Routing Operation

### 3.1 Mathematical Formulation

For each backbone stage $k \in \{1,2,3,4\}$, let $\tilde{\alpha}_k$ be $\alpha$ bilinearly interpolated to $(H_k, W_k)$:

$$\tilde{\alpha}_k = \text{Interp}(\alpha,\, (H_k, W_k)) \in \mathbb{R}^{B \times 1 \times H_k \times W_k}$$

Then:

$$F_k^{\text{linear}} = F_k \odot \tilde{\alpha}_k \in \mathbb{R}^{B \times C_k \times H_k \times W_k}$$

$$F_k^{\text{areal}} = F_k \odot (1 - \tilde{\alpha}_k) \in \mathbb{R}^{B \times C_k \times H_k \times W_k}$$

Note the **energy conservation property**:

$$F_k^{\text{linear}} + F_k^{\text{areal}} = F_k$$

The total feature energy is preserved; only its allocation between the two streams varies spatially.

### 3.2 Why Soft Routing Outperforms Hard Routing

A hard routing ($\alpha \in \{0, 1\}$) would be non-differentiable, making end-to-end gradient-based training impossible. Soft routing allows $\alpha$ to be treated as a continuous parameter, and the gradient $\partial \mathcal{L}/\partial \alpha$ is well-defined everywhere (except at the clamped boundaries, which are measure-zero events).

Furthermore, soft routing is semantically appropriate: a pixel at the boundary between a crack and leakage should contribute to both streams with proportional weights, not be assigned entirely to one.

---

## 4. DSA Decoder — Deformable Strip Attention

### 4.1 Input / Output

$$\{F_k^{\text{linear}}\}_{k=1}^{4} \xrightarrow{\text{DSADecoder}} F_L \in \mathbb{R}^{B \times 160 \times 128 \times 128}$$

### 4.2 FPN Fusion (Lateral + Top-Down)

**Lateral projections**: for each stage $k$,

$$\hat{F}_k = \text{GELU}(\text{GN}(\text{Conv}_{1\times1}(F_k^{\text{linear}}))) \in \mathbb{R}^{B \times 160 \times H_k \times W_k}$$

**Top-down fusion** (iterating from deep to shallow):

$$\hat{F}_{k-1} \leftarrow \hat{F}_{k-1} + \text{Interp}(\hat{F}_k,\, (H_{k-1}, W_{k-1}))$$

After all four FPN convolutions, all scales are upsampled to $H_1 \times W_1 = 128 \times 128$ and added:

$$F_{\text{fused}} = \sum_{k=1}^{4} \text{Interp}(\text{FPNConv}_k(\hat{F}_k),\, 128 \times 128) \in \mathbb{R}^{B \times 160 \times 128 \times 128}$$

### 4.3 Deformable Strip Attention (DSA)

The fused feature is downsampled 2× to $64 \times 64$ before DSA to reduce memory:

$$F_{\text{half}} = \text{AvgPool}_{2}(F_{\text{fused}}) \in \mathbb{R}^{B \times 160 \times 64 \times 64}$$

**Direction prediction** (global, per-image):

$$\mathbf{d} = W_d \cdot \text{AvgPool}_{\text{global}}(F_{\text{half}}) \in \mathbb{R}^{B \times N_h \times N_s \times 2}$$

$$\hat{\mathbf{d}}_{h,s} = \frac{\mathbf{d}_{h,s}}{\|\mathbf{d}_{h,s}\|_2} = (\cos\theta_{h,s},\, \sin\theta_{h,s})$$

where $N_h = 4$ heads, $N_s = 4$ strips per head, each strip is a unit direction vector. This is executed in float32 to avoid $\mathbf{0}/0$ in FP16 when the norm is near zero.

**Sampling grid** (for head $h$, strip $s$, spatial position $(i,j)$):

Let $\mathbf{b}_{ij} = (2j/(W-1)-1,\; 2i/(H-1)-1) \in [-1,1]^2$ be the normalized base coordinate. The $m$-th sample along strip $s$ is:

$$\mathbf{g}_{h,s,ij,m} = \mathbf{b}_{ij} + t_m \cdot \hat{\mathbf{d}}_{h,s}$$

where $t_m = -\delta + 2\delta m/(M-1)$, $\delta = 0.5$ (max offset), $M = 8$ points per strip. Grid coordinates are clamped to $[-1,1]^2$.

**Bilinear sampling**:

$$K_{h,s,ij,m} = \text{GridSample}(K_h,\; \mathbf{g}_{h,s,ij,m}) \in \mathbb{R}^{d_h}$$

$$V_{h,s,ij,m} = \text{GridSample}(V_h,\; \mathbf{g}_{h,s,ij,m}) \in \mathbb{R}^{d_h}$$

where $d_h = C / N_h = 40$.

**Attention** (in float32 to avoid FP16 overflow):

$$\text{Attn}_{ij} = \text{softmax}\!\left(\frac{Q_{h,ij} \cdot [K_{h,s,ij,m}]^{\top}}{\sqrt{d_h}}\right) \in \mathbb{R}^{1 \times N_s M}$$

$$\text{Out}_{h,ij} = \text{Attn}_{ij} \cdot [V_{h,s,ij,m}] \in \mathbb{R}^{d_h}$$

The $1/\sqrt{d_h}$ scaling prevents attention logits from growing with $d_h$, which would sharpen the softmax toward a one-hot and collapse the gradient (attention collapse).

**Residual and output projection**:

$$\text{DSA}(X) = \text{OutProj}(\text{GN}(\text{cat}_h(\text{Out}_h))) + X$$

The residual connection ensures that if attention provides no useful signal, the module acts as identity — a safe initialization property.

Finally:

$$F_L = \text{GN}(\text{Interp}(\text{DSA}(F_{\text{half}}),\, 128 \times 128))$$

### 4.4 Why DSA Is Effective for Cracks

Standard convolution has a fixed, isotropic receptive field. For a crack of length $L$ pixels at angle $\theta$, a $k \times k$ convolution captures at most $k\sqrt{2}$ pixels along the crack direction — insufficient for long-range connectivity.

DSA's learned direction $\hat{\mathbf{d}}_{h,s}$ allows the attention to sample along the crack's actual orientation. With $M=8$ points and $\delta = 0.5$ (normalized), the effective spatial extent in the original image (64×64 resolution) is:

$$\Delta_{\text{spatial}} = 0.5 \times 64 = 32 \text{ pixels at } 1/8 \text{ scale} = 256 \text{ pixels at full scale}$$

This means DSA can capture crack connectivity over **256 pixels** in any learned direction — far exceeding what any fixed convolution achieves.

Furthermore, because $\hat{\mathbf{d}}$ is predicted from a global average of $F_{\text{half}}$, it captures the **dominant orientation in the current image**, making it adaptive per image rather than fixed per class.

### 4.5 Memory Optimization: Why H/8 Not H/4

At $H/4 = 128$: $N_{\text{tokens}} = 128^2 = 16{,}384$. The attention matrix size per head per strip is $16{,}384 \times N_s M = 16{,}384 \times 32 = 524{,}288$ floats × $N_h = 4$ heads = $\approx 8.4$ M floats = **32 MB** per sample, times batch size 2 = 64 MB. This is manageable but grows quadratically with resolution.

At $H/8 = 64$: $N_{\text{tokens}} = 4{,}096$, same computation gives $\approx 4$ MB per sample — an **8× reduction**.

### 4.6 Context Interaction

- **Upstream**: receives $\{F_k^{\text{linear}}\}$ from the routing operation.
- **Downstream**: $F_L$ is fed to CMIM and then to `linear_aux_cls`.

### 4.7 Trainability

The gradient to the direction predictor is:

$$\frac{\partial \mathcal{L}}{\partial W_d} = \frac{\partial \mathcal{L}}{\partial \hat{\mathbf{d}}} \cdot \frac{\partial \hat{\mathbf{d}}}{\partial \mathbf{d}} \cdot \frac{\partial \mathbf{d}}{\partial W_d}$$

The normalization layer $\hat{\mathbf{d}} = \mathbf{d}/\|\mathbf{d}\|$ has Jacobian:

$$\frac{\partial \hat{d}_i}{\partial d_j} = \frac{\delta_{ij}}{\|\mathbf{d}\|} - \frac{d_i d_j}{\|\mathbf{d}\|^3}$$

This is well-conditioned as long as $\|\mathbf{d}\| > 0$, which is enforced by the float32 normalization with $\epsilon = 10^{-6}$.

The bilinear sampling in `grid_sample` is differentiable with respect to both the feature values and the grid coordinates, providing smooth gradient flow to both the Q/K/V projection weights and the direction predictor.

The residual connection $\text{DSA}(X) = f(X) + X$ ensures the gradient norm satisfies:

$$\left\|\frac{\partial \mathcal{L}}{\partial X}\right\| \geq \left\|\frac{\partial \mathcal{L}}{\partial \text{output}}\right\| - \left\|\frac{\partial \mathcal{L}}{\partial f(X)}\right\|$$

preventing vanishing gradients even if the attention branch learns to output near-zero corrections early in training.

---

## 5. Areal Decoder — FPN + PPM

### 5.1 Input / Output

$$\{F_k^{\text{areal}}\}_{k=1}^{4} \xrightarrow{\text{ArealDecoder}} F_A \in \mathbb{R}^{B \times 160 \times 128 \times 128}$$

### 5.2 Pyramid Pooling Module (PPM)

Acting on $F_4^{\text{areal}} \in \mathbb{R}^{B \times 768 \times 16 \times 16}$:

For each bin scale $s \in \{1, 2, 4, 8\}$:

$$P_s = \text{Interp}\!\left(\text{ReLU}(\text{BN}(\text{Conv}_{1\times1}(\text{AvgPool}_s(F_4^{\text{areal}})))),\; (16,16)\right)$$

$$F_4^{\text{ppm}} = \text{Bottleneck}(\text{cat}(F_4^{\text{areal}},\; P_1,\; P_2,\; P_4,\; P_8)) \in \mathbb{R}^{B \times 160 \times 16 \times 16}$$

The bottleneck is a $3 \times 3$ convolution with GroupNorm and ReLU, mapping the concatenated channels (768 + 4×160 = 1408) down to 160.

**What each bin captures**:
- $s=1$: global average — single context vector for the whole feature map, encoding the overall scene state.
- $s=2$: 4 quadrant averages — coarse spatial context.
- $s=4, 8$: progressively finer spatial context, approaching local per-region averages.

### 5.3 Top-Down FPN

**Lateral projections** for stages 1–3 (ReLU used here, not GELU, unlike DSA Decoder):

$$\hat{F}_k^a = \text{ReLU}(\text{GN}(\text{Conv}_{1\times1}(F_k^{\text{areal}}))) \in \mathbb{R}^{B \times 160 \times H_k \times W_k}$$

**Top-down fusion** starting from $F_4^{\text{ppm}}$:

$$\hat{F}_k^a \leftarrow \hat{F}_k^a + \text{Interp}(\hat{F}_{k+1}^a, (H_k, W_k))$$

All scales are then upsampled to $128 \times 128$, concatenated (4 × 160 = 640 channels), and passed through a $3 \times 3$ bottleneck:

$$F_A = \text{ReLU}(\text{GN}(\text{Conv}_{3\times3}(\text{cat}(\hat{F}_1^a, \text{Interp}(\hat{F}_2^a), \text{Interp}(\hat{F}_3^a), \text{Interp}(F_4^{\text{ppm}}))))) \in \mathbb{R}^{B \times 160 \times 128 \times 128}$$

### 5.4 Why PPM Is Effective for Areal Defects

Leakage and spalling have **uncertain spatial extent**. A pixel at the center of a large leakage region looks similar to one at the center of a small region; the boundary pixels are ambiguous without context.

PPM provides **multi-scale global context**. Formally, the $s=1$ branch computes:

$$P_1 = \frac{1}{HW}\sum_{i,j} F_{4,ij}^{\text{areal}}$$

This global average is broadcast back to every spatial position, giving each pixel access to the overall scene statistics. A model without PPM would need to aggregate context through many convolutional layers, each with limited receptive field — PPM short-circuits this by directly computing the global mean.

The benefit is captured by the **mutual information** $I(P_1;\, \text{class}_{\text{areal}}) > I(\text{local patch};\, \text{class}_{\text{areal}})$ for areal defects that span large fractions of the image.

### 5.5 Context Interaction

- **Upstream**: receives $\{F_k^{\text{areal}}\}$ from routing. The deeper stages carry PPM's global context back up through FPN.
- **Downstream**: $F_A$ is fed to CMIM and then to `areal_aux_cls`.

### 5.6 Trainability

GroupNorm (not BatchNorm) is used throughout. With batch size 2, BatchNorm's per-batch statistics have high variance ($\text{Var}[\hat{\mu}] = \sigma^2 / (B \cdot HW)$, which is large when $B=2$), causing unstable training. GroupNorm with $G = C/8$ groups computes statistics over $C/G = 8$ channels × $H \times W$ elements — independent of $B$, giving stable normalization even with $B=2$.

---

## 6. CMIM — Cross-Morphology Interaction Module

### 6.1 Input / Output

$$F_L,\; F_A \in \mathbb{R}^{B \times 160 \times 128 \times 128} \xrightarrow{\text{CMIM}} F_L^{\text{enh}},\; F_A^{\text{enh}} \in \mathbb{R}^{B \times 160 \times 128 \times 128}$$

### 6.2 Mathematical Formulation

**Step 1 — Downsample for attention** ($s = 4$, so $H/s = 32$):

$$F_L^s = \text{AvgPool}_4(F_L) \in \mathbb{R}^{B \times 160 \times 32 \times 32}$$

$$F_A^s = \text{AvgPool}_4(F_A) \in \mathbb{R}^{B \times 160 \times 32 \times 32}$$

Flatten to sequence form: $\mathbf{f}_L, \mathbf{f}_A \in \mathbb{R}^{B \times 1024 \times 160}$ (tokens × channels).

**Step 2 — Bidirectional cross-attention**:

Linear stream attends to areal context (L queries A):

$$\tilde{\mathbf{c}}_L = \text{MHA}(Q=\mathbf{f}_L,\; K=\mathbf{f}_A,\; V=\mathbf{f}_A) \in \mathbb{R}^{B \times 1024 \times 160}$$

Areal stream attends to linear context (A queries L):

$$\tilde{\mathbf{c}}_A = \text{MHA}(Q=\mathbf{f}_A,\; K=\mathbf{f}_L,\; V=\mathbf{f}_L) \in \mathbb{R}^{B \times 1024 \times 160}$$

The multi-head attention with $N_{\text{head}} = 5$ heads ($160 / 32 = 5$, since `cmim_heads = head_channels // 32`) computes:

$$\text{MHA}(Q,K,V) = \text{cat}_h\!\left(\text{softmax}\!\left(\frac{Q_h K_h^{\top}}{\sqrt{d_h}}\right) V_h\right) W^O$$

where $d_h = 160 / 5 = 32$.

**Step 3 — Upsample attention context back to full resolution**:

$$\mathbf{c}_L = \text{Interp}(\tilde{\mathbf{c}}_L,\; 128 \times 128) \in \mathbb{R}^{B \times 160 \times 128 \times 128}$$

$$\mathbf{c}_A = \text{Interp}(\tilde{\mathbf{c}}_A,\; 128 \times 128)$$

**Step 4 — Gated fusion at full resolution**:

Let $\mathbf{f}_L^{\text{full}}, \mathbf{c}_L^{\text{full}} \in \mathbb{R}^{B \times HW \times 160}$ be the flattened full-resolution versions. Then:

$$g_L = \sigma(W_g [\mathbf{f}_L^{\text{full}},\; \mathbf{c}_L^{\text{full}}] + b_g) \in \mathbb{R}^{B \times HW \times 160}$$

$$F_L^{\text{enh}} = \text{LN}(\mathbf{f}_L^{\text{full}} + g_L \odot \mathbf{c}_L^{\text{full}})$$

and symmetrically for $F_A^{\text{enh}}$.

### 6.3 Why Bidirectional Context Is Effective

Cracks and leakage are **not independent**. Water ingress often follows crack paths; spalling is often initiated at crack tips. A model that segments each defect type in isolation risks:
- Missing leakage that shares appearance with background but is co-located with cracks.
- Over-segmenting dark patches as leakage when they are dry crack shadows.

The cross-attention mechanism allows the linear stream to **ask**: "where does the areal stream see high confidence for leakage? I should reduce my crack confidence in those regions (or increase it, if cracks co-occur with leakage)." The optimal weighting is learned from the training data.

Formally, the cross-attention computes:

$$\text{Attn}_{L \to A}(i) = \text{softmax}\left(\frac{q_i^L \cdot [k_j^A]^{\top}}{\sqrt{d_h}}\right)$$

The attention weight $\text{Attn}_{L \to A}(i,j)$ is large when query position $i$ (in $F_L$) is similar to key position $j$ (in $F_A$). This is high when crack features and areal features co-occur spatially — exactly the informative correlation structure we want to exploit.

### 6.4 Memory Optimization Analysis

**Without stride** (full $128 \times 128$ attention): attention matrix per head = $128^2 \times 128^2 = 268$ M entries × 4 bytes × 5 heads × 2 directions × $B=2$ ≈ **10.7 GB** — infeasible.

**With stride = 4** ($32 \times 32$ attention): attention matrix = $1024 \times 1024 \times 4$ bytes × 5 heads × 2 × 2 = **84 MB** — feasible.

The upsampling of $\tilde{\mathbf{c}}_L$ from $32 \times 32$ back to $128 \times 128$ introduces a mild spatial smoothing (bilinear), which is acceptable because attention context is inherently low-frequency (it captures global relationships, not local edges).

### 6.5 Context Interaction

- **Upstream**: receives $F_L$ and $F_A$ from the two decoders.
- **Downstream**: $F_L^{\text{enh}}$ and $F_A^{\text{enh}}$ are concatenated for the main classification head, and each is also passed to its respective auxiliary head.

### 6.6 Trainability

The gating mechanism $g_L = \sigma(\cdot)$ controls information flow. At initialization, $W_g \approx 0$ (Xavier init), so $g_L \approx \sigma(0) = 0.5$ — the module incorporates roughly half of the cross-modal context. This is a **safe initialization**: neither ignoring context (which would waste the module) nor fully trusting it (which could corrupt early-training representations).

LayerNorm after gated fusion prevents the variance of $F_L^{\text{enh}}$ from growing relative to $F_L$ (which would amplify gradients in downstream modules).

The attention mechanism's gradient:

$$\frac{\partial \mathcal{L}}{\partial Q_h} = \frac{1}{\sqrt{d_h}} \cdot \text{softmax}'(\cdot) \cdot \left(\frac{\partial \mathcal{L}}{\partial O_h} V_h^{\top}\right)$$

is bounded by $\|\partial \mathcal{L}/\partial O_h\| \cdot \|V_h\| / \sqrt{d_h}$, which is stable for moderate $d_h = 32$.

---

## 7. Classification Heads & Loss Function

### 7.1 Classification Head Formulation

**Main head** (concatenated features):

$$\hat{Y}^{\text{main}} = \text{Interp}\!\left(\text{Conv}_{1\times1}^{\text{main}}(\text{cat}(F_L^{\text{enh}},\; F_A^{\text{enh}})),\; 512 \times 512\right) \in \mathbb{R}^{B \times 7 \times 512 \times 512}$$

where `Conv_1×1: 320 → 7` channels.

**Auxiliary heads**:

$$\hat{Y}^{\text{lin}} = \text{Interp}(\text{Conv}_{1\times1}^{\text{lin}}(F_L^{\text{enh}}),\; 512 \times 512), \quad \text{Conv}_{1\times1}^{\text{lin}}: 160 \to 7$$

$$\hat{Y}^{\text{are}} = \text{Interp}(\text{Conv}_{1\times1}^{\text{are}}(F_A^{\text{enh}}),\; 512 \times 512), \quad \text{Conv}_{1\times1}^{\text{are}}: 160 \to 7$$

### 7.2 Loss Function

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{base}}(\hat{Y}^{\text{main}}, Y) + \lambda_{\text{aux}} \left[\mathcal{L}_{\text{base}}(\hat{Y}^{\text{lin}}, Y) + \mathcal{L}_{\text{base}}(\hat{Y}^{\text{are}}, Y)\right] + \lambda_{\text{routing}} \cdot \mathcal{L}_{\text{routing}}(\alpha, Y)$$

with $\lambda_{\text{aux}} = 0.4$ and $\lambda_{\text{routing}} \in \{0.0\text{ (disabled)},\; 0.1\text{ (recommended)}\}$. See §7.5 for the full formulation of $\mathcal{L}_{\text{routing}}$.

**Base loss composition** (Stage 2 & 3: `dice+focal`):

$$\mathcal{L}_{\text{base}} = 2 \cdot \mathcal{L}_{\text{Dice}} + 1 \cdot \mathcal{L}_{\text{Focal}}$$

**Dice loss**:

$$\mathcal{L}_{\text{Dice}} = 1 - \frac{2\sum_{i,c} p_{ic} y_{ic} + \epsilon}{\sum_{i,c} p_{ic}^2 + \sum_{i,c} y_{ic}^2 + \epsilon}$$

where $p_{ic} = \text{softmax}(\hat{Y})_{ic}$. Dice loss is **class-imbalance robust**: it directly optimizes F1 score, treating the dice coefficient as a differentiable proxy. For rare classes (e.g., `segment_damage` occupying <1% of pixels), CE loss's gradient is dominated by the background class; Dice loss normalizes by the predicted volume, giving rare classes proportional gradient magnitude.

**Focal loss** (with $\gamma = 2$):

$$\mathcal{L}_{\text{Focal}} = -\sum_{i,c} y_{ic} (1-p_{ic})^{\gamma} \log p_{ic}$$

The $(1-p_{ic})^{\gamma}$ modulation downweights easy examples (high confidence correct predictions) and upweights hard examples (low confidence or misclassified pixels). For tunnel defects, easy examples are background pixels; Focal loss prevents them from dominating the gradient.

### 7.3 Why Auxiliary Losses Improve Training



The auxiliary heads provide **direct gradient supervision to $F_L^{\text{enh}}$ and $F_A^{\text{enh}}$ independently**, rather than only through the concatenated main head. Without auxiliary losses:

$$\frac{\partial \mathcal{L}}{\partial F_L^{\text{enh}}} = \frac{\partial \mathcal{L}}{\partial \hat{Y}^{\text{main}}} \cdot \frac{\partial \hat{Y}^{\text{main}}}{\partial F_L^{\text{enh}}}$$

The gradient magnitude depends on whether the main head weights have learned to extract the linear stream's contribution. Early in training, when main head weights are random, this gradient can be near-zero for the linear stream — causing the DSA decoder to receive insufficient training signal.

With auxiliary losses ($\lambda_{\text{aux}} = 0.4$):

$$\frac{\partial \mathcal{L}}{\partial F_L^{\text{enh}}} = \frac{\partial \mathcal{L}^{\text{main}}}{\partial F_L^{\text{enh}}} + 0.4 \cdot \frac{\partial \mathcal{L}^{\text{lin}}}{\partial F_L^{\text{enh}}}$$

The second term provides **direct, unconditional gradient** to $F_L^{\text{enh}}$ throughout training, ensuring the DSA decoder always has a training signal regardless of the main head's state.

### 7.5 Routing Loss

The routing loss (see §2.7 for derivation) is a masked BCE that directly supervises $\alpha$:

$$\mathcal{L}_{\text{routing}}(\alpha, Y) = -\frac{1}{|M_{\text{valid}}|} \sum_{(i,j) \in M_{\text{valid}}} \left[ T_{ij} \log \alpha_{ij} + (1-T_{ij}) \log(1-\alpha_{ij}) \right]$$

**Why BCE is appropriate.** $\alpha$ is the output of a Sigmoid — it is already a probability in $(0,1)$ (further clamped to $[0.1, 0.9]$). Binary cross-entropy is the canonical loss for a single Bernoulli variable. Using BCE on $\alpha$ is mathematically equivalent to maximum likelihood estimation of a Bernoulli routing policy conditioned on morphological class.

**Gradient analysis.** The derivative with respect to $z = W_r \cdot [\mathbf{L}, \mathbf{A}] + b_r$ is:

$$\frac{\partial \mathcal{L}_{\text{routing}}}{\partial z_{ij}} = \frac{\alpha_{ij} - T_{ij}}{|M_{\text{valid}}|}$$

This is the **prediction error** of the routing policy at each valid pixel — a clean, interpretable signal. Its magnitude is bounded by $1/|M_{\text{valid}}|$ (small when many valid pixels exist) and is always non-zero when $\alpha_{ij} \neq T_{ij}$, providing a persistent correction signal until the router converges.

**Gradient path length comparison.** The segmentation loss reaches MRM through at least 5 sequential modules (cls head → CMIM → decoder → routing → MRM). Each Jacobian multiplication can attenuate the gradient. The routing loss reaches MRM in **2 steps** (RoutingLoss → Sigmoid → MRM router), with gradient magnitude depending only on the prediction error — far less susceptible to vanishing.

---

## 8. End-to-End Gradient Flow & Training Dynamics

### 8.1 Full Gradient Path

The complete computation graph can be summarized as follows. For a crack pixel at position $(i,j)$:

```
L_seg
  │ ∂L/∂Ŷ_main  [7-class logits]
  ▼
main_cls weights        ← direct weight update
  │ ∂L/∂(cat[F_L_enh, F_A_enh])
  ▼
CMIM gate + attn        ← gate_L, gate_A, MHA weights
  │ ∂L/∂F_L, ∂L/∂F_A
  ▼
DSA Decoder             ← direction_pred W_d, Q/K/V projections, out_proj
  │ ∂L/∂F_k^linear = ∂L/∂F_L × ∂F_L/∂F_k^linear
  ▼
Routing  F_k^lin = F_k × α_k
  │ ∂L/∂α = Σ_k (∂L/∂F_k^lin - ∂L/∂F_k^are) · F_k
  ▼
MRM router W_r          ← router weight update
  │ ∂L/∂[L, A]
  ▼
MRM linear/areal branch ← Conv(1×15), Conv(15×1), Conv(7×7) updates
  │ ∂L/∂C3
  ▼
Backbone (if not frozen) ← ConvNeXt stage parameters
```

Simultaneously, the auxiliary loss provides direct paths:

```
λ_aux × L_lin_aux  →  linear_aux_cls  →  F_L_enh  →  DSA Decoder  →  ...
λ_aux × L_are_aux  →  areal_aux_cls   →  F_A_enh  →  Areal Decoder →  ...
```

When `routing_loss_weight > 0`, a **short-circuit path** reaches MRM directly:

```
λ_routing × L_routing(α, Y)
  │ ∂L_routing/∂α_2d = (α - T)[valid] / |valid|
  ▼
MRM router W_r          ← direct weight update (2-hop path)
  │ ∂z/∂W_r = [L, A]   (σ'(z) ∈ [0.09, 0.25])
  ▼
MRM linear/areal branches ← Conv(1×15), Conv(15×1), Conv(7×7)
```

This path bypasses all decoder and CMIM modules, delivering a lower-variance gradient signal to MRM from the first training step.

### 8.2 Three-Stage Training Curriculum

| Stage | Epochs | frozen_stages | base LR | Loss |
|-------|--------|--------------|---------|------|
| 1 | 20 | −1 (backbone fully frozen) | 1×10⁻³ | CE + Dice |
| 2 | 40 | 2 (freeze stem + stages 0–1) | 5×10⁻⁴ | CE + Dice + Focal |
| 3 | 40 | 0 (backbone fully unfrozen) | 1×10⁻⁴ | CE + Dice + Focal (+ Routing if $\lambda > 0$; + Skeleton if enabled) |

**Stage 1**: Backbone is fully frozen. Decoder heads train at high LR against fixed, high-quality pretrained features. This ensures the decoders form a reasonable solution before any backbone fine-tuning begins, preventing gradient instability from two rapidly changing components.

**Stage 2**: Backbone is partially thawed (stages 2–3 unfrozen). Decoder LR drops, allowing the now-interacting decoder and backbone gradients to co-adapt at a moderate pace.

**Stage 3**: Backbone fully unfrozen. LR drops to fine-tune the entire network end-to-end. Optional skeleton loss provides geometric supervision on crack center-lines; optional routing loss (§7.5) provides direct MRM supervision.

**Backbone LR ratio**: `backbone_lr_mult = 0.05`, so backbone LR = $0.05 \times \text{base\_LR}$ when not frozen — 20× smaller than decoders. This prevents catastrophic forgetting of DINOv3's pretrained representations.

### 8.3 Gradient Stability Mechanisms

| Mechanism | Location | Problem Addressed |
|-----------|----------|-------------------|
| GroupNorm (not BN) | All decoder layers | Batch size = 2 makes BN statistics unreliable |
| LayerNorm | CMIM gate fusion | Prevents variance explosion after cross-attention |
| Residual connections | DSA (out+x), CMIM (F_L + gate×ctx) | Ensures gradient norm ≥ downstream gradient |
| Gradient clipping (norm=1.0) | `trainer/engine.py` | Prevents gradient explosions from attention |
| AMP + float32 for attention/normalization | DSA, backbone | Prevents FP16 overflow in dot products and norms |
| α clamping [0.1, 0.9] | Routing | Prevents GroupNorm denominator collapse |
| Sigmoid with bounded derivative | MRM router, CMIM gate | $\sigma'(x) \leq 0.25$ prevents gradient explosion |
| 1/√d_h scaling | DSA, CMIM attention | Prevents attention logit explosion with large d_h |
| RoutingLoss float32 guard | `criteria/routing_loss.py` | `F.binary_cross_entropy` is unsafe under AMP — `autocast(enabled=False)` forced locally |

### 8.4 Why the Combined Architecture Is More Trainable Than a Single Decoder

A single-decoder baseline must learn to simultaneously handle:
1. Long-range linear continuity (crack detection)
2. Global blob-context (leakage/spalling segmentation)
3. Cross-defect spatial correlation

These objectives impose conflicting gradient pressures on shared decoder weights: gradients from crack pixels push toward elongated receptive fields, while gradients from leakage pixels push toward isotropic fields. This results in a compromise solution that is suboptimal for both.

TMDS's decoupled architecture allows each stream's parameters to specialize:
- DSA decoder weights receive gradients only from crack-weighted positions (via α routing).
- Areal decoder weights receive gradients only from leakage/spalling-weighted positions.
- CMIM learns the interaction pattern as a separate, downstream module.

This **gradient decoupling** is the mathematical justification for why the decoupled architecture is more trainable: each parameter set receives a cleaner, less conflicted gradient signal.

---

*End of Report*
