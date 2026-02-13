import gc
import time
import torch
from typing import List, Tuple, Optional, Set, Any


def _stateless_init_process_group(master_address, master_port, rank, world_size, device):
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.distributed.utils import StatelessProcessGroup

    pg = StatelessProcessGroup.create(
        host=master_address, port=master_port, rank=rank, world_size=world_size
    )
    return PyNcclCommunicator(pg, device=device)


class WorkerExtension:
    """
    PEFT-LoRA ES worker extension:
      - finds LoRA adapter tensors (lora_A / lora_B) on the vLLM worker
      - applies deterministic Gaussian perturbations in-place
      - restores by applying same noise with negate=True
      - broadcasts only adapter tensors with NCCL
    """

    # ----------------------------
    # NCCL inter-engine broadcast
    # ----------------------------
    def init_inter_engine_group(self, master_address: str, master_port: int, rank: int, world_size: int):
        self.inter_pg = _stateless_init_process_group(
            master_address, master_port, rank, world_size, self.device
        )
        return True

    # ----------------------------
    # Adapter tensor discovery
    # ----------------------------
    def configure_lora(self, rank: int = 16, target_substrings: Optional[List[str]] = None):
        # rank isn't used for shapes here (PEFT already defines shapes), but keep it for API compatibility.
        self.lora_rank = int(rank)

        # PEFT parameter names usually contain: lora_A / lora_B
        # Some systems use: lora_a / lora_b
        if target_substrings is None:
            target_substrings = [
                "lora_A", "lora_B",
                "lora_a", "lora_b",
            ]
        self.lora_targets = list(target_substrings)

        self._cache_lora_tensors()
        return True

    def _is_lora_tensor_name(self, name: str) -> bool:
        return any(t in name for t in self.lora_targets)

    def _cache_lora_tensors(self):
        """
        First try: model.named_parameters() (works if LoRA tensors are registered as Parameters)
        Fallback: search likely LoRA containers (best-effort) if they are not registered.
        """
        tensors: List[Tuple[str, torch.Tensor]] = []

        # 1) Preferred: direct parameters (fast, stable)
        for name, p in self.model_runner.model.named_parameters():
            if p is None:
                continue
            if p.ndim == 2 and self._is_lora_tensor_name(name) and name.endswith("weight"):
                tensors.append((name, p))

        # 2) Fallback: try to locate LoRA tensors inside vLLM LoRA manager structures
        if len(tensors) == 0:
            mgr = None
            for path in [
                ("model_runner", "lora_manager"),
                ("model_runner", "model", "lora_manager"),
                ("model_runner", "model", "punica_wrapper"),
            ]:
                obj = self
                ok = True
                for attr in path:
                    obj = getattr(obj, attr, None)
                    if obj is None:
                        ok = False
                        break
                if ok:
                    mgr = obj
                    break

            if mgr is not None:
                tensors.extend(self._collect_lora_tensors_best_effort(mgr, max_depth=4))

        # Keep only CUDA tensors that we can mutate
        self._lora_tensors: List[Tuple[str, torch.Tensor]] = []
        seen_ptrs = set()
        for n, t in tensors:
            if not torch.is_tensor(t):
                continue
            if t.ndim != 2:
                continue
            if t.device.type != "cuda":
                continue
            # avoid duplicates
            ptr = t.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            self._lora_tensors.append((n, t))

        return True

    def _collect_lora_tensors_best_effort(self, root: Any, max_depth: int = 4):
        """
        Best-effort traversal to find torch.Tensors with "lora" in their path.
        This is only used if named_parameters() had no LoRA tensors.
        """
        out: List[Tuple[str, torch.Tensor]] = []
        visited: Set[int] = set()

        def rec(obj: Any, prefix: str, depth: int):
            if obj is None or depth > max_depth:
                return
            oid = id(obj)
            if oid in visited:
                return
            visited.add(oid)

            if torch.is_tensor(obj):
                name = prefix
                if ("lora" in name.lower()) and obj.ndim == 2:
                    out.append((name, obj))
                return

            if isinstance(obj, dict):
                for k, v in obj.items():
                    k = str(k)
                    # only follow likely lora keys to avoid scanning the universe
                    if "lora" in k.lower() or depth < 2:
                        rec(v, f"{prefix}.{k}" if prefix else k, depth + 1)
                return

            if isinstance(obj, (list, tuple)):
                for i, v in enumerate(obj):
                    rec(v, f"{prefix}[{i}]", depth + 1)
                return

            # objects: only traverse attrs that look relevant
            for attr in dir(obj):
                if attr.startswith("_"):
                    continue
                if ("lora" not in attr.lower()) and depth >= 2:
                    continue
                try:
                    v = getattr(obj, attr)
                except Exception:
                    continue
                rec(v, f"{prefix}.{attr}" if prefix else attr, depth + 1)

        rec(root, "", 0)
        return out

    def count_lora_targets(self):
        if not hasattr(self, "_lora_tensors"):
            self._cache_lora_tensors()
        return len(self._lora_tensors)

    # ----------------------------
    # ES perturb / restore
    # ----------------------------
    @torch.inference_mode()
    def perturb_lora_weights(self, seed: int, noise_scale: float, negate: bool = False):
        if not hasattr(self, "_lora_tensors"):
            self._cache_lora_tensors()
        if len(self._lora_tensors) == 0:
            raise RuntimeError(
                "No LoRA tensors found on worker. "
                "Make sure a PEFT-LoRA adapter is actually loaded into vLLM, "
                "then call configure_lora(...) AFTER loading."
            )

        scale = float(noise_scale)
        if scale == 0.0:
            return True

        sign = -1.0 if negate else 1.0

        # Deterministic noise WITHOUT generator=... (your torch build complained)
        dev_index = None
        try:
            dev_index = self._lora_tensors[0][1].device.index
        except Exception:
            dev_index = None

        devices = [dev_index] if dev_index is not None else []

        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

            for name, p in self._lora_tensors:
                eps = torch.randn_like(p)
                p.add_(eps, alpha=(sign * scale))

        return True

    @torch.inference_mode()
    def restore_lora_weights(self, seed: int, sigma: float):
        return self.perturb_lora_weights(seed, sigma, negate=True)

    # ----------------------------
    # NCCL broadcast only adapters
    # ----------------------------
    @torch.inference_mode()
    def broadcast_lora_weights(self, src_rank: int):
        if not hasattr(self, "_lora_tensors"):
            self._cache_lora_tensors()
        for _, p in self._lora_tensors:
            self.inter_pg.broadcast(p, src=int(src_rank), stream=torch.cuda.current_stream())
        torch.cuda.synchronize()
        return True

    # ----------------------------
    # Optional save (raw tensors)
    # ----------------------------
    def save_lora_tensors_to_disk(self, filepath: str):
        if not hasattr(self, "_lora_tensors"):
            self._cache_lora_tensors()
        sd = {name: t.detach().cpu() for name, t in self._lora_tensors}
        torch.save(sd, filepath)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        time.sleep(0.05)
        return True
