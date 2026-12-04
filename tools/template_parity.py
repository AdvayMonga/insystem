"""Checks that `insystem chat-prompt` renders a chat request exactly as transformers'
apply_chat_template does.

    python tools/template_parity.py --model DIR --request req.json [--insystem target/release/insystem]
"""

import argparse
import difflib
import json
import subprocess
import sys

from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--request", required=True)
    ap.add_argument("--insystem", default="target/release/insystem")
    a = ap.parse_args()
    req = json.load(open(a.request))
    want = AutoTokenizer.from_pretrained(a.model).apply_chat_template(
        req["messages"], tools=req.get("tools"), add_generation_prompt=True, tokenize=False, **req.get("chat_template_kwargs", {}))
    got = subprocess.run([a.insystem, "chat-prompt", "--model", a.model, a.request], capture_output=True, text=True, check=True).stdout
    if got != want:
        sys.stdout.writelines(difflib.unified_diff(want.splitlines(True), got.splitlines(True), "transformers", "insystem"))
        sys.exit(f"{a.model}: prompts differ")
    print(f"{a.model}: identical ({len(got)} chars)")


if __name__ == "__main__":
    main()
