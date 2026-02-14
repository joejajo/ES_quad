# quadratics/quad_task.py
#
# Self-contained utilities for the ES quadratic task.
# No import from the GRPO script.

from typing import Any, Dict, List, Optional, Tuple
import json
import os
import re


# ---------------------------------------------------------------------
# Config (only the parts we actually need for ES)
# ---------------------------------------------------------------------


class QuadraticConfig:
    # Default dataset location (can be overridden via --data_path)
    dataset_path: str = os.environ.get(
        "DATASET_PATH",
        "quadratics/data/quadratics_grpo.jsonl",
    )

    # Reward shaping
    use_shaped_rewards: bool = True
    correct_reward: float = 1.0       # both roots correct
    partial_reward: float = 0.3       # exactly one root correct
    wrong_reward: float = -0.2        # parsed but wrong
    missing_reward: float = -0.2      # cannot parse any roots


_cfg = QuadraticConfig()


# ---------------------------------------------------------------------
# Basic utilities: load_jsonl, equation formatting, prompt building
# ---------------------------------------------------------------------


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # try to salvage {...} from noisy line
                s, e = line.find("{"), line.rfind("}")
                if s != -1 and e != -1:
                    try:
                        rows.append(json.loads(line[s:e + 1]))
                    except Exception:
                        pass
    return rows


def coeffs_to_equation(a: int, b: int, c: int) -> str:
    """Turn (a,b,c) into a nice 'ax^2 + bx + c = 0' string."""

    def term(coef, body):
        if coef == 0:
            return ""
        sign = "+" if coef > 0 else "-"
        mag = abs(coef)
        if body in ("x^2", "x") and mag == 1:
            mag_str = ""
        else:
            mag_str = str(mag)
        return f" {sign} {mag_str}{body}"

    s = ""
    s += term(a, "x^2")
    s += term(b, "x")
    s += term(c, "")
    s = s.strip()
    if s.startswith("+ "):
        s = s[2:]
    if s.startswith("- "):
        s = "-" + s[2:]
    return (s or "0") + " = 0"


def build_chat_prompt(tokenizer, base_equation_or_prompt: str) -> str:
    """
    Build a chat-style prompt with few-shots that force the model to output
    only 'x1=<int>, x2=<int>'.
    """

    few_shots = """Example 1:
Solve: x^2 - 5x + 6 = 0
Answer: x1=2, x2=3

Example 2:
Solve: x^2 - 4x + 4 = 0
Answer: x1=2, x2=2

Example 3:
Solve: x^2 + x - 6 = 0
Answer: x1=-3, x2=2
"""

    user_msg = (
        few_shots
        + "\nNow solve this new equation.\n"
        f"Solve: {base_equation_or_prompt}\n"
        "Answer using exactly this format (no extra text): x1=<int>, x2=<int>"
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise math assistant. "
                "For each quadratic equation, output ONLY the final integer roots "
                "in the exact format: x1=<int>, x2=<int>. "
                "Do not print anything else."
            ),
        },
        {"role": "user", "content": user_msg},
    ]

    # If tokenizer has a chat template, use it; otherwise manually craft one.
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    # Fallback manual chat-style prompt
    return (
        "<|im_start|>system\n"
        "You are a precise math assistant. For each quadratic equation, "
        "output ONLY: x1=<int>, x2=<int>.<|im_end|>\n"
        "<|im_start|>user\n"
        f"{user_msg}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


# ---------------------------------------------------------------------
# Parsing the model's answer into numeric roots
# ---------------------------------------------------------------------


def parse_roots(text: str) -> Optional[Tuple[int, int]]:
    """
    Extract (x1, x2) from the completion.

    Strategy:
      1. Prefer explicit 'x1=..., x2=...' anywhere in the text.
      2. If that fails, take the last two integers in the text.
    """
    if not text:
        return None

    # Explicit x1=.., x2=.. pattern
    m = re.search(
        r"x1\s*=\s*(-?\d+)\s*,\s*x2\s*=\s*(-?\d+)",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return int(m.group(1)), int(m.group(2))

    # Explicit x2, x1 variant
    m = re.search(
        r"x2\s*=\s*(-?\d+)\s*,\s*x1\s*=\s*(-?\d+)",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return int(m.group(2)), int(m.group(1))

    # Fallback: last pair of integers in the text
    nums = re.findall(r"-?\d+", text)
    if len(nums) >= 2:
        a, b = int(nums[-2]), int(nums[-1])
        return a, b

    return None


# ---------------------------------------------------------------------
# Dataset adapter for the ES loop
# ---------------------------------------------------------------------


def load_quadratic_tasks(
    tokenizer,
    data_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Load the quadratic JSONL dataset and return a list of dicts:
        {"prompt": <chat_prompt>, "gold_roots": [r1, r2]}
    """

    if data_path is None:
        data_path = _cfg.dataset_path

    rows = load_jsonl(data_path)
    tasks: List[Dict[str, Any]] = []

    for row in rows:
        # Base text of the equation
        if row.get("prompt"):
            base = str(row["prompt"]).strip()
        elif all(k in row for k in ("a", "b", "c")):
            base = coeffs_to_equation(int(row["a"]), int(row["b"]), int(row["c"]))
        else:
            base = str(row.get("equation") or row.get("eq") or "").strip()

        if not base:
            continue

        roots = row.get("roots_sorted")
        if not roots or len(roots) != 2:
            continue

        gold_roots = [int(roots[0]), int(roots[1])]

        prompt = build_chat_prompt(tokenizer, base)

        tasks.append(
            {
                "prompt": prompt,
                "gold_roots": gold_roots,
            }
        )

    if not tasks:
        raise RuntimeError(f"No valid quadratic samples from {data_path}")

    return tasks


# ---------------------------------------------------------------------
# ES-style reward wrapper (single scalar per response)
# ---------------------------------------------------------------------


def reward_function(response: str, gold_roots: List[int]) -> Dict[str, Any]:
    """
    ES reward:

      +1.0  both roots correct (order-insensitive)
      +0.3  exactly one root correct  (if shaped rewards enabled)
      -0.2  parsed but wrong
      -0.2  no parse
    """
    gold_sorted: Tuple[int, int] = tuple(sorted(int(x) for x in gold_roots))
    pred = parse_roots(response)

    if pred is None:
        r = _cfg.missing_reward
        status = "missing"
    else:
        pred_sorted = tuple(sorted(pred))
        if pred_sorted == gold_sorted:
            r = _cfg.correct_reward
            status = "exact"
        else:
            common = set(pred_sorted).intersection(set(gold_sorted))
            if _cfg.use_shaped_rewards and len(common) == 1:
                r = _cfg.partial_reward
                status = "partial"
            else:
                r = _cfg.wrong_reward
                status = "wrong"

    return {
        "reward": float(r),
        "reward_info": {
            "status": status,
            "pred": pred,
            "gold": gold_sorted,
        },
    }

