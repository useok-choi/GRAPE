# GRAPE: Rethinking the Velocity Field and Integration for Inversion-Free Flow Editing

**Useok Choi, Sunyoung Jung, Seong Jae Hwang**  
MICV Lab, Yonsei University

[Project page](https://useok-choi.github.io/GRAPE/) · [Paper (arXiv)](https://arxiv.org/abs/2612.46980)

![GRAPE edits on SD3](assets/teaser.webp)

*Top: source images. Bottom: GRAPE edits on SD3, with no inversion, optimisation or mask.*

Official implementation of GRAPE for Stable Diffusion 3, together with the baselines from the paper under the
same backbone, schedule and guidance conventions.

## Overview

GRAPE revisits two choices in inversion-free flow editing: where the editing velocities are evaluated, and how
far each step follows them.

**Gradient-aligned (GA) field.** Both conditions are evaluated at one shared noisy observation of the current edit:

```math
s_i = (1-\sigma_i)\,z_i + \sigma_i\,\epsilon_i, \qquad
u_i^{\mathrm{GA}} = v_{\mathrm{src}}(s_i,\sigma_i) - v_{\mathrm{tgt}}(s_i,\sigma_i).
```

Under population-optimal velocities, this field is a positive multiple of the gradient of the edit's
target-relative preference:

```math
\nabla_{z_i} \log \frac{p_{\sigma_i}(s_i \mid c_{\mathrm{tgt}})}{p_{\sigma_i}(s_i \mid c_{\mathrm{src}})}
= \frac{(1-\sigma_i)^2}{\sigma_i}\, u_i^{\mathrm{GA},*}.
```

FlowEdit evaluates the two conditions at different states, which adds a source-field correction and costs
four network calls per step instead of three.

**Progress-adaptive integration (PAI).** Steps sized by the noise schedule, $`\ell_i = \sigma_i - \sigma_{i+1}`$,
let the edit fall behind. PAI lengthens a step only when the edit is behind the schedule, up to $`M\ell_i`$
([`grape/step.py`](grape/step.py)):

```math
z_{i+1} = z_i + \min(\ell_i + \Delta\ell_i,\; M\ell_i)\, u_i^{\mathrm{GA}}.
```

At the default SD3 budget, GRAPE uses 99 network evaluations to FlowEdit's 132.

## Installation

```bash
git clone https://github.com/useok-choi/GRAPE.git
cd GRAPE
pip install -r requirements.txt
```

SD3 Medium weights are gated on the Hugging Face Hub. Accept the model license and run
`huggingface-cli login` once, or pass a local path with `--model_key`.

## Quick start

```bash
python edit.py --image cat.png \
  --src "a cat sitting on a bench" \
  --tgt "a dog sitting on a bench"
```

Or from Python:

```python
from grape import get_editor

editor = get_editor("grape").to("cuda")
img = editor.sample(src_img, "a cat sitting on a bench", "a dog sitting on a bench")  # src_img: [1,3,H,W] in [-1,1]
```

All options and implemented methods are listed at the top of [`edit.py`](edit.py).

This release covers SD3 Medium; the FLUX.1-dev and Qwen-Image backbones from the paper are not included.

## Citation

```bibtex
@inproceedings{choi2027grape,
  title     = {{GRAPE}: Rethinking the Velocity Field and Integration for Inversion-Free Flow Editing},
  author    = {Choi, Useok and Jung, Sunyoung and Hwang, Seong Jae},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## Acknowledgements

This code is adapted from [FlowAlign](https://github.com/FlowAlign/FlowAlign) (MIT License; see
[`licenses/FlowAlign_LICENSE`](licenses/FlowAlign_LICENSE)) and builds on
[diffusers](https://github.com/huggingface/diffusers) and
[Stable Diffusion 3](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers).
