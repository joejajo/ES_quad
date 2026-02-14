import argparse
from datetime import datetime
import gc
import json
import os
import random
import shutil
import signal
import sys
import time

import numpy as np
import ray
from ray.util.placement_group import placement_group, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
import torch
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.utils import get_ip, get_open_port

from quadratics.quad_task import load_quadratic_tasks, reward_function


# ---------------------------------------------------------------------------
# Default Hyperparameters
# ---------------------------------------------------------------------------

SIGMA = 0.001          # exploration noise scale
ALPHA = 0.0005         # ES learning rate
POPULATION_SIZE = 30
NUM_ENGINES = 4
NUM_ITERATIONS = 1000
EXPERIMENT_DIR = "es-ft-experiment"


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="ES Fine-tuning for Quadratic Equation Task with multi-engine NCCL sync"
    )
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--sigma", type=float, default=SIGMA)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--population_size", type=int, default=POPULATION_SIZE)
    parser.add_argument("--num_engines", type=int, default=NUM_ENGINES)
    parser.add_argument("--num_iterations", type=int, default=NUM_ITERATIONS)
    parser.add_argument("--experiment_dir", type=str, default=EXPERIMENT_DIR)
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Path to quadratics_grpo.jsonl (if None, quad_task uses its default)",
    )
    parser.add_argument(
        "--cuda_devices",
        type=str,
        default="0,1,2,3",
        help='Visible CUDA devices on the host, e.g. "0,1,2,3" or "0"',
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print verbose logs during training",
    )
    parser.add_argument(
        "--global_seed",
        type=int,
        help="Global random seed (for Python / NumPy / Torch)",
    )

    args = parser.parse_args()

    # Optional: restrict host-visible devices; Ray/vLLM will still place actors by PG
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_devices

    # Global seeds (host side)
    if args.global_seed is not None:
        random.seed(args.global_seed)
        np.random.seed(args.global_seed)
        torch.manual_seed(args.global_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.global_seed)

    return args


# ---------------------------------------------------------------------------
# vLLM wrapper with NCCL extension
# ---------------------------------------------------------------------------

class ESNcclLLM(LLM):
    def __init__(self, *args, **kwargs):
        # Let Ray placement groups decide the actual GPU
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        # We keep vLLM single-process per engine
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        super().__init__(*args, **kwargs)


def launch_engines(num_engines: int, model_name: str):
    """Launch one vLLM engine per GPU, each isolated in its own PG."""
    # One GPU per engine; CPUs are not really used inside the actor
    pgs = [
        placement_group([{"GPU": 1, "CPU": 0}], lifetime="detached")
        for _ in range(num_engines)
    ]
    ray.get([pg.ready() for pg in pgs])

    strategies = [
        PlacementGroupSchedulingStrategy(
            placement_group=pg,
            placement_group_capture_child_tasks=True,
            placement_group_bundle_index=0,
        )
        for pg in pgs
    ]

    engines = [
        ray.remote(
            num_cpus=0,
            num_gpus=0,
            scheduling_strategy=strategy,
        )(ESNcclLLM).remote(
            model=model_name,
            tensor_parallel_size=1,
            distributed_executor_backend="ray",
            worker_extension_cls="utils.worker_extn.WorkerExtension",
            dtype="float16",
            enable_prefix_caching=False,
            enforce_eager=False,
        )
        for strategy in strategies
    ]

    return engines, pgs


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_quadratic_handle(llm, task_datas):
    """
    Send a batch of prompts to a given engine and return the Ray handle + start time.
    """
    prompts = [d["prompt"] for d in task_datas]
    sampling_params = SamplingParams(
        temperature=0.0,
        seed=42,
        max_tokens=64,   # answers are just the roots
    )
    handle = llm.generate.remote(prompts, sampling_params, use_tqdm=False)
    return handle, time.time()


def _postprocess_outputs(outputs, task_datas):
    """
    Turn vLLM outputs into rewards using the quadratics reward_function.
    """
    rewards = []
    avg_rewards = []

    for output, data in zip(outputs, task_datas):
        response = output.outputs[0].text
        r = reward_function(response, data["gold_roots"])
        rewards.append(r)
        avg_rewards.append(r["reward"])

    return {
        "rewards": rewards,
        "avg_reward": float(np.mean(avg_rewards)) if avg_rewards else 0.0,
    }


# ---------------------------------------------------------------------------
# Main ES training loop
# ---------------------------------------------------------------------------

def main(args):
    # Make sure we run a local Ray instance
    os.environ.pop("RAY_ADDRESS", None)
    os.environ.pop("RAY_HEAD_IP", None)
    os.environ.pop("RAY_GCS_SERVER_ADDRESS", None)
    ray.init(address="local", include_dashboard=False, ignore_reinit_error=True)

    # Logging
    logging_dir = (
        f"{args.experiment_dir}/quadratics_nccl_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    writer = SummaryWriter(log_dir=logging_dir)

    # Prepare a local HF checkpoint for vLLM to load
    model_saves_dir = f"{logging_dir}/model_saves"
    os.makedirs(model_saves_dir, exist_ok=True)

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16,
    ).to("cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    base_model_path = f"{model_saves_dir}/base_model"
    if os.path.exists(base_model_path):
        shutil.rmtree(base_model_path)
    os.makedirs(base_model_path, exist_ok=True)

    tokenizer.save_pretrained(base_model_path)
    base_model.save_pretrained(base_model_path)
    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Load quadratic tasks
    task_datas = load_quadratic_tasks(tokenizer, args.data_path)
    # For quick debugging you can uncomment:
    # task_datas = task_datas[:200]

    # Launch vLLM engines
    engines, pgs = launch_engines(args.num_engines, base_model_path)

    # Init NCCL inter-engine communicator once
    master_address = get_ip()
    master_port = get_open_port()
    ray.get(
        [
            engines[i].collective_rpc.remote(
                "init_inter_engine_group",
                args=(master_address, master_port, i, args.num_engines),
            )
            for i in range(args.num_engines)
        ]
    )

    def cleanup():
        for llm in engines:
            try:
                ray.kill(llm)
            except Exception:
                pass
        for pg in pgs:
            try:
                remove_placement_group(pg)
            except Exception:
                pass
        ray.shutdown()

    def sig_handler(signum, frame):
        print(f"Received signal {signum}, cleaning up...")
        cleanup()
        sys.exit(0)

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    # ----------------------------------------------------------------------
    # ES loop
    # ----------------------------------------------------------------------
    for i in range(args.num_iterations):
        print(f"\n\n=== Generation {i} ===")
        total_iter_start = time.time()

        # Population of exploration seeds
        seeds = [random.randint(0, 1_000_000) for _ in range(args.population_size)]
        seeds_perf = {}

        seed_iter = iter(seeds)
        inflight = {}
        results_this_gen = []

        # Kick off one eval on each engine
        for eng_idx, llm in enumerate(engines):
            try:
                seed = next(seed_iter)
            except StopIteration:
                break

            # Add exploration noise
            ray.get(
                llm.collective_rpc.remote(
                    "perturb_self_weights",
                    args=(seed, args.sigma, False),
                )
            )
            handle, start_ts = evaluate_quadratic_handle(llm, task_datas)
            inflight[handle] = {
                "engine": llm,
                "engine_idx": eng_idx,
                "seed": seed,
                "start_ts": start_ts,
            }

        # Process evaluations as they finish and schedule new ones
        while inflight:
            done, _ = ray.wait(list(inflight.keys()), num_returns=1)
            h = done[0]
            meta = inflight.pop(h)

            outputs = ray.get(h)
            metrics = _postprocess_outputs(outputs, task_datas)
            elapsed = time.time() - meta["start_ts"]

            seeds_perf[meta["seed"]] = metrics
            results_this_gen.append(
                {
                    "seed": meta["seed"],
                    "avg_reward": metrics["avg_reward"],
                    "time": elapsed,
                }
            )

            llm = meta["engine"]

            # Remove exploration noise for that seed
            ray.get(
                llm.collective_rpc.remote(
                    "restore_self_weights",
                    args=(meta["seed"], args.sigma),
                )
            )

            # Schedule next seed on this engine, if any
            try:
                next_seed = next(seed_iter)
            except StopIteration:
                continue

            ray.get(
                llm.collective_rpc.remote(
                    "perturb_self_weights",
                    args=(next_seed, args.sigma, False),
                )
            )
            handle, start_ts = evaluate_quadratic_handle(llm, task_datas)
            inflight[handle] = {
                "engine": llm,
                "engine_idx": meta["engine_idx"],
                "seed": next_seed,
                "start_ts": start_ts,
            }
            if args.verbose:
                print(f"Scheduled seed {next_seed} on engine {meta['engine_idx']}")

        # Normalize rewards
        all_avg_rewards = [v["avg_reward"] for v in seeds_perf.values()]
        mean_reward = float(np.mean(all_avg_rewards)) if all_avg_rewards else 0.0
        std_reward = float(np.std(all_avg_rewards)) if all_avg_rewards else 0.0
        min_reward = float(np.min(all_avg_rewards)) if all_avg_rewards else 0.0
        max_reward = float(np.max(all_avg_rewards)) if all_avg_rewards else 0.0

        print(
            f"Mean reward: {mean_reward}, std: {std_reward}, "
            f"min: {min_reward}, max: {max_reward}"
        )

        for k in seeds_perf:
            seeds_perf[k]["norm_reward"] = (
                (seeds_perf[k]["avg_reward"] - mean_reward) / (std_reward + 1e-8)
            )
            if args.verbose:
                print(
                    f"Seed {k} normalized reward: {seeds_perf[k]['norm_reward']}"
                )

        writer.add_scalar("reward/mean", mean_reward, i)
        writer.add_scalar("reward/std", std_reward, i)
        writer.add_scalar("reward/min", min_reward, i)
        writer.add_scalar("reward/max", max_reward, i)

        # ES update on engine 0 only
        per_seed_coeffs = [
            (
                seed,
                (args.alpha / args.population_size)
                * float(seeds_perf[seed]["norm_reward"]),
            )
            for seed in seeds
        ]

        perturb_start = time.time()
        handles = []
        for seed, coeff in per_seed_coeffs:
            # Reuse the same noise with different scale
            handles.append(
                engines[0].collective_rpc.remote(
                    "perturb_self_weights",
                    args=(seed, coeff, False),
                )
            )
        ray.get(handles)
        if args.verbose:
            print(
                f"Applied ES perturbations to baseline in "
                f"{time.time() - perturb_start}s"
            )
        writer.add_scalar(
            "time/perturbation_application", time.time() - perturb_start, i
        )

        # Broadcast updated weights from engine 0 to all others
        bcast_start = time.time()
        ray.get(
            [
                engines[j].collective_rpc.remote(
                    "broadcast_all_weights",
                    args=(0,),
                )
                for j in range(args.num_engines)
            ]
        )
        if args.verbose:
            print(f"Broadcasted updated weights in {time.time() - bcast_start}s")
        writer.add_scalar(
            "time/weights_broadcast", time.time() - bcast_start, i
        )

        total_iter_time = time.time() - total_iter_start
        print(f"Wall clock time for iteration {i}: {total_iter_time}s")
        writer.add_scalar("time/iteration", total_iter_time, i)

    # Save final model from engine 0
    final_model_path = f"{model_saves_dir}/final_model_iteration_{args.num_iterations}"
    os.makedirs(final_model_path, exist_ok=True)
    ray.get(
        engines[0].collective_rpc.remote(
            "save_self_weights_to_disk",
            args=(f"{final_model_path}/pytorch_model.pth",),
        )
    )
    print(f"Final model weights saved to {final_model_path}.")

    cleanup()


if __name__ == "__main__":
    args = parse_args()
    main(args)
