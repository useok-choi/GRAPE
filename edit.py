#!/usr/bin/env python
"""Edit one image with any of the implemented methods.

  python edit.py --image cat.png --src "a cat sitting on a bench" --tgt "a dog sitting on a bench"
  python edit.py --image cat.png --src ... --tgt ... --method flowedit --cfg_scale 7.5

Defaults are the PIE-Bench CLIP-T 26.5 anchors at NFE 50 / n_start 33; --cfg_scale overrides the method's own.
The source image is resized to a square --size, which must be a multiple of 16.

Options
  --method            editor to run (default grape; see Methods)
  --NFE               length of the sigma schedule, T in the paper (default 50)
  --n_start           schedule steps used for editing; editing starts at sigma[NFE - n_start] (default 33)
  --cfg_scale         target-branch guidance (default: the method's own, 5.5 for GRAPE)
  --src_cfg_scale     source-branch guidance (default: the method's own, 3.5)
  --safety_max_scale  PAI cap M on the step length, as a multiple of ell (default 3.0)
  --size              square resize of the input, a multiple of 16 (default 512)
  --seed              random seed (default 123)

Methods (network calls per step)
  grape                   GRAPE: GA field + PAI (3)
  ga_field                GA field only, ablation without PAI (3)
  flowedit_adaptive_step  FlowEdit + PAI, ablation (4)
  flowedit                FlowEdit (4)
  flowalign               FlowAlign (3)
  drfs                    Delta Rectified Flow Sampling (4)
  dnaedit                 DNAEdit (2-4)
  sdedit                  SDEdit (2)
  ddib                    DDIB (2)

Matching the paper's SD3 step budget: the defaults run steps 33-50 of a 50-step schedule for every method
except FlowAlign and DDIB, which ignore n_start and need a shorter schedule:
  python edit.py ... --method flowalign --NFE 33   # 33 steps from sigma = 1
  python edit.py ... --method ddib --NFE 17        # 17 inversion + 17 editing steps
"""
import argparse
import inspect

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from grape import DEFAULT_MODEL, available_editors, get_editor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--src", required=True, help="source prompt")
    ap.add_argument("--tgt", required=True, help="target prompt")
    ap.add_argument("--out", default="edited.png")
    ap.add_argument("--method", default="grape", choices=available_editors())
    ap.add_argument("--model_key", default=DEFAULT_MODEL)
    ap.add_argument("--NFE", type=int, default=50)
    ap.add_argument("--n_start", type=int, default=33)
    ap.add_argument("--cfg_scale", type=float, default=None, help="target guidance; default is the method's")
    ap.add_argument("--src_cfg_scale", type=float, default=None)
    ap.add_argument("--safety_max_scale", type=float, default=None, help="M, adaptive-step cap")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tf = transforms.Compose([transforms.Resize((args.size,) * 2), transforms.ToTensor()])
    src_img = tf(Image.open(args.image).convert("RGB")).unsqueeze(0) * 2.0 - 1.0

    editor = get_editor(args.method, model_key=args.model_key).to(args.device)

    kw = dict(NFE=args.NFE, n_start=args.n_start)
    for name, value in (("cfg_scale", args.cfg_scale), ("src_cfg_scale", args.src_cfg_scale),
                        ("safety_max_scale", args.safety_max_scale)):
        if value is not None:
            kw[name] = value

    # a method that does not take one of these (FlowAlign has no src_cfg_scale, say) should say so plainly
    accepted = inspect.signature(editor.sample).parameters
    unknown = [k for k in kw if k not in accepted]
    if unknown:
        raise SystemExit(f"{args.method} does not accept: {', '.join(unknown)}")

    img = editor.sample(src_img, args.src, args.tgt, "", **kw)
    save_image(img.float() * 0.5 + 0.5, args.out)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
