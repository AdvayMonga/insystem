"""How far a bf16 run of the reference model moves log-probabilities from the fp32 reference.

Feeds each reference prompt plus its reference tokens through transformers in bf16 and reports
the largest difference from the reference's own log-probabilities: the drift bf16 alone causes,
which an engine running in bf16 cannot be expected to beat. Writes the largest and the mean
into the reference as `bf16_floor` and `bf16_mean`, which `insystem check` holds an engine to.

    python tools/precision_floor.py --model DIR --reference ref.json [--device cuda]
"""

import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    ref = json.load(open(a.reference))
    cfg = json.load(open(os.path.join(a.model, "config.json")))
    kw = {}
    if cfg.get("quantization_config", {}).get("quant_method") == "mxfp4":
        from transformers import Mxfp4Config
        kw["quantization_config"] = Mxfp4Config(dequantize=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager", device_map=a.device, **kw).eval()
    diffs = []
    with torch.no_grad():
        for i, (p, o) in enumerate(zip(ref["prompts"], ref["outputs"])):
            ids = torch.tensor([p + o["tokens"]], device=a.device)
            lp = torch.log_softmax(model(ids).logits[0].float(), dim=-1)
            for j, (t, want) in enumerate(zip(o["tokens"], o["logprobs"])):
                diffs.append((abs(float(lp[len(p) - 1 + j, t]) - want), i, j))
    worst, i, j = max(diffs)
    mean = sum(d for d, _, _ in diffs) / len(diffs)
    ref["bf16_floor"], ref["bf16_mean"] = worst, mean
    json.dump(ref, open(a.reference, "w"))
    print(json.dumps({"bf16_floor": worst, "prompt": i, "token": j, "bf16_mean": mean}))


if __name__ == "__main__":
    main()
