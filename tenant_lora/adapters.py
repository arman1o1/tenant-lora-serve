"""Prepare a catalog of generated or trained PEFT LoRA adapters."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory


DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SCHEMA = "tenant-lora-synthetic-v1"
IMPORTED_SCHEMA = "tenant-lora-peft-v1"
SUPPORTED_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)
WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_id(model):
    path = Path(model)
    return str(path.resolve()) if path.is_dir() else model


def tenant_name(index):
    return f"tenant-{index:04d}"


def load_catalog(root, model):
    root = Path(root)
    marker = root / "manifest.json"
    if not marker.is_file():
        raise ValueError(f"{root} has no adapter manifest; choose a new output directory")
    data = json.loads(marker.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("schema") not in (SCHEMA, IMPORTED_SCHEMA)
            or data.get("model") != model_id(model)):
        raise ValueError(f"Adapter catalog schema or base model mismatch in {marker}")
    revision = data.get("revision")
    if "revision" not in data or (not Path(model).is_dir()
                                  and not (isinstance(revision, str) and re.fullmatch(r"[a-f0-9]{40}", revision))):
        raise ValueError(f"Invalid model revision in {marker}")
    count, rank = data.get("count"), data.get("rank")
    if type(count) is not int or count < 1 or type(rank) is not int or rank not in SUPPORTED_RANKS:
        raise ValueError("Invalid adapter count or rank")
    entries = data.get("files")
    if not isinstance(entries, list) or len(entries) != count:
        raise ValueError("Adapter manifest is incomplete")
    for i, hashes in enumerate(entries):
        directory = root / tenant_name(i)
        if not isinstance(hashes, dict):
            raise ValueError(f"Invalid adapter hashes in {marker}")
        for name in (WEIGHTS, CONFIG):
            file = directory / name
            if not file.is_file() or digest(file) != hashes.get(name):
                raise ValueError(f"Missing or changed adapter file: {file}")
    if data["schema"] == SCHEMA and len({entry[WEIGHTS] for entry in entries}) != count:
        raise ValueError("The catalog contains duplicate adapter weights")
    return data


def model_config(model, revision=None):
    if Path(model).is_dir():
        config = Path(model) / "config.json"
        revision = None
    else:
        from huggingface_hub import hf_hub_download

        config = Path(hf_hub_download(model, "config.json", revision=revision))
        # Use the same Hub snapshot when vLLM later loads the model/tokenizer.
        revision = config.parent.name
        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError(f"Could not resolve the Hub revision of {model}")
    return json.loads(config.read_text(encoding="utf-8")), revision


def adapter_tensors(cfg, rank, rng):
    import numpy as np

    if cfg.get("model_type") not in ("qwen2", "llama", "mistral"):
        raise ValueError("Choose a Qwen2, Qwen2.5, Llama or Mistral dense causal LM")
    hidden, heads = cfg["hidden_size"], cfg["num_attention_heads"]
    width = cfg.get("head_dim") or (hidden // heads)
    kv_heads = cfg.get("num_key_value_heads", heads)
    tensors = {}
    for layer in range(cfg["num_hidden_layers"]):
        for module, out_features in (("q_proj", heads * width), ("v_proj", kv_heads * width)):
            prefix = f"base_model.model.model.layers.{layer}.self_attn.{module}"
            for side, shape in (("A", (rank, hidden)), ("B", (out_features, rank))):
                # Both factors are nonzero, unlike zero-initialized PEFT B.
                values = rng.standard_normal(shape, dtype=np.float32) * (0.1 / math.sqrt(shape[1]))
                tensors[f"{prefix}.lora_{side}.weight"] = values.astype(np.float16)
    return tensors


def validate_peft(directory, peft, cfg):
    from safetensors import safe_open

    rank = peft.get("r")
    if type(rank) is not int or not 1 <= rank <= max(SUPPORTED_RANKS):
        raise ValueError(f"{directory}: unsupported LoRA rank {rank}")
    if peft.get("peft_type") != "LORA" or peft.get("bias", "none") != "none":
        raise ValueError(f"{directory}: expected bias-free PEFT LoRA")
    unsupported = ("use_dora", "rank_pattern", "alpha_pattern", "modules_to_save",
                   "layer_replication", "lora_bias", "use_qalora", "alora_invocation_tokens")
    if any(peft.get(key) for key in unsupported):
        raise ValueError(f"{directory}: unsupported PEFT configuration")
    alpha = peft.get("lora_alpha")
    if type(alpha) not in (int, float) or not math.isfinite(alpha):
        raise ValueError(f"{directory}: lora_alpha must be a finite number")
    targets = peft.get("target_modules")
    if not (isinstance(targets, str) and targets.strip()
            or isinstance(targets, list) and targets and all(isinstance(t, str) and t.strip() for t in targets)):
        raise ValueError(f"{directory}: target_modules must be a module list or pattern")
    if cfg.get("model_type") not in ("qwen2", "llama", "mistral"):
        raise ValueError("Catalog import supports Qwen2, Qwen2.5, Llama or Mistral dense causal LMs")
    hidden = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    head_dim = cfg.get("head_dim") or (hidden // heads)
    kv_dim = head_dim * cfg.get("num_key_value_heads", heads)
    dims = {"self_attn.q_proj": (hidden, heads * head_dim),
            "self_attn.k_proj": (hidden, kv_dim), "self_attn.v_proj": (hidden, kv_dim),
            "self_attn.o_proj": (heads * head_dim, hidden)}
    if "intermediate_size" in cfg:
        inter = cfg["intermediate_size"]
        dims.update({"mlp.up_proj": (hidden, inter), "mlp.gate_proj": (hidden, inter),
                     "mlp.down_proj": (inter, hidden)})
    found = {}
    with safe_open(str(directory / WEIGHTS), framework="np") as f:
        for name in f.keys():
            match = re.fullmatch(r"base_model\.model\.model\.layers\.(\d+)\."
                                 r"((?:self_attn|mlp)\.\w+_proj)\.lora_([AB])\.weight", name)
            if not match or match[2] not in dims or int(match[1]) >= cfg["num_hidden_layers"]:
                raise ValueError(f"{directory}: unsupported tensor {name}")
            inp, out = dims[match[2]]
            shape = [rank, inp] if match[3] == "A" else [out, rank]
            if f.get_slice(name).get_shape() != shape:
                raise ValueError(f"{directory}: incorrect shape for {name}")
            found.setdefault((match[1], match[2]), set()).add(match[3])
    if not found or any(sides != {"A", "B"} for sides in found.values()):
        raise ValueError(f"{directory}: incomplete LoRA A/B factors")
    return rank


def publish(staged, output, catalog):
    (staged / "manifest.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    try:
        staged.rename(output)
    except OSError:
        if not output.exists():
            raise
        if load_catalog(output, catalog["model"]) != catalog:
            raise ValueError(f"{output} already contains a different catalog")
    return catalog


def import_adapters(model, output, sources):
    sources = [Path(source).resolve() for source in sources]
    if not sources:
        raise ValueError("Provide at least one local PEFT adapter directory")
    output = Path(output).resolve()
    identifier = model_id(model)
    config_bytes = [(src / CONFIG).read_bytes() for src in sources]
    configs = [json.loads(raw) for raw in config_bytes]
    if any(not isinstance(cfg, dict) or not isinstance(cfg.get("base_model_name_or_path"), str)
           or not cfg["base_model_name_or_path"] or model_id(cfg["base_model_name_or_path"]) != identifier
           for cfg in configs):
        raise ValueError("Every adapter must declare the selected base model in adapter_config.json")
    revisions = {cfg["revision"] for cfg in configs if cfg.get("revision")}
    if len(revisions) > 1:
        raise ValueError("The adapters declare conflicting base model revisions")
    files = [{WEIGHTS: digest(src / WEIGHTS), CONFIG: hashlib.sha256(raw).hexdigest()}
             for src, raw in zip(sources, config_bytes)]
    if output.exists():
        existing = load_catalog(output, model)
        if existing["schema"] != IMPORTED_SCHEMA or existing["files"] != files:
            raise ValueError(f"{output} already contains a different catalog")
        return existing
    cfg, revision = model_config(model, next(iter(revisions), None))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tenant-lora-", dir=output.parent) as temp:
        staged = Path(temp) / "catalog"
        staged.mkdir()
        ranks = []
        for i, src in enumerate(sources):
            dst = staged / tenant_name(i)
            dst.mkdir()
            for name in (WEIGHTS, CONFIG):
                shutil.copyfile(src / name, dst / name)
                if digest(dst / name) != files[i][name]:
                    raise ValueError(f"{src / name} changed during import; retry")
            ranks.append(validate_peft(dst, configs[i], cfg))
        rank = next(bucket for bucket in SUPPORTED_RANKS if bucket >= max(ranks))
        catalog = dict(schema=IMPORTED_SCHEMA, model=identifier, count=len(sources),
                       rank=rank, revision=revision, files=files)
        return publish(staged, output, catalog)


def prepare(model, output, count=64, rank=8, seed=17):
    if count < 1 or rank not in SUPPORTED_RANKS or seed < 0:
        raise ValueError(f"Supply a positive count, a nonnegative seed and rank in {SUPPORTED_RANKS}")
    output = Path(output).resolve()
    settings = dict(schema=SCHEMA, model=model_id(model), count=count, rank=rank, seed=seed)

    def verify_existing():
        data = load_catalog(output, model)
        if any(data.get(key) != value for key, value in settings.items()):
            raise ValueError(f"{output} contains a catalog with different settings")
        return data

    if output.exists():
        return verify_existing()

    import numpy as np
    from safetensors.numpy import save_file

    cfg, revision = model_config(model)
    peft = dict(base_model_name_or_path=settings["model"], peft_type="LORA",
                task_type="CAUSAL_LM", r=rank, lora_alpha=rank, lora_dropout=0.0,
                target_modules=["q_proj", "v_proj"], bias="none", inference_mode=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Stage everything together. Interrupted and racing runs never publish a partial catalog.
    with TemporaryDirectory(prefix=".tenant-lora-", dir=output.parent) as temp:
        staged = Path(temp) / "catalog"
        staged.mkdir()
        files = []
        for i in range(count):
            directory = staged / tenant_name(i)
            directory.mkdir()
            rng = np.random.default_rng([seed, i])
            save_file(adapter_tensors(cfg, rank, rng), directory / WEIGHTS, metadata={"format": "pt"})
            (directory / CONFIG).write_text(json.dumps(peft, indent=2) + "\n", encoding="utf-8")
            files.append({name: digest(directory / name) for name in (WEIGHTS, CONFIG)})
        catalog = dict(settings, revision=revision, files=files)
        return publish(staged, output, catalog)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--count", type=int)
    group.add_argument("--from-dirs", type=Path, nargs="+", metavar="DIR",
                       help="import trained PEFT adapters; argument order defines tenant IDs")
    parser.add_argument("--rank", type=int, choices=SUPPORTED_RANKS)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    try:
        if args.from_dirs:
            if args.rank is not None or args.seed is not None:
                parser.error("--rank and --seed apply to synthetic adapters only")
            catalog = import_adapters(args.model, args.output, args.from_dirs)
        else:
            catalog = prepare(args.model, args.output, 64 if args.count is None else args.count,
                              8 if args.rank is None else args.rank, 17 if args.seed is None else args.seed)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Ready: {catalog['count']} adapters in {args.output} (GPU rank capacity {catalog['rank']})")


if __name__ == "__main__":
    main()
