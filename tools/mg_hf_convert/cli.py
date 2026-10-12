from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mg_hf_convert",
        description="HuggingFace <-> Megatron weight conversion toolkit",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", help="Available subcommands")

    p_inspect = sub.add_parser("inspect", help="Inspect checkpoint format/structure")
    p_inspect.add_argument("path", help="Path to checkpoint directory")

    p_gate = sub.add_parser("gate", help="Resource gate check (RAM/disk/VRAM)")
    p_gate.add_argument("model_path", help="Path to HF model directory")
    p_gate.add_argument("--tp", type=int, default=1)
    p_gate.add_argument("--pp", type=int, default=1)
    p_gate.add_argument("--output-dir", default=None)

    p_convert = sub.add_parser("convert", help="Convert between HF and MG formats")
    p_convert.add_argument("--direction", required=True, choices=["hf2mg", "mg2hf"])
    p_convert.add_argument("--format", default="sharded", choices=["legacy", "sharded"])
    p_convert.add_argument("--tp", type=int, default=1)
    p_convert.add_argument("--pp", type=int, default=1)
    p_convert.add_argument("--input", required=True, dest="input_dir")
    p_convert.add_argument("--output", required=True, dest="output_dir")
    p_convert.add_argument("--arch", default="llama_like")
    p_convert.add_argument("--family", default="")
    p_convert.add_argument("--mapping-yaml", default=None)

    p_verify = sub.add_parser("verify", help="Round-trip + completeness verification")
    p_verify.add_argument("--hf-path", required=True, help="Path to HF checkpoint")
    p_verify.add_argument("--mg-path", required=True, help="Path to MG checkpoint")
    p_verify.add_argument("--arch", default="llama_like")
    p_verify.add_argument("--atol", type=float, default=1e-6)

    p_smoke = sub.add_parser("smoke", help="HF forward smoke test")
    p_smoke.add_argument("model_path", help="Path to HF model directory")
    p_smoke.add_argument("--max-length", type=int, default=8)

    p_select = sub.add_parser("select", help="Select mapping module from config")
    p_select.add_argument("family", help="Model family name")
    p_select.add_argument("--tp", type=int, default=1)
    p_select.add_argument("--pp", type=int, default=1)
    p_select.add_argument("--format", default="sharded")
    p_select.add_argument("--mapping-yaml", default=None)

    return parser


def _cmd_inspect(args):
    from .ops.inspect import inspect_checkpoint
    result = inspect_checkpoint(args.path)
    print(json.dumps(result, indent=2, default=str))
    if result.get("format") == "unknown":
        sys.exit(3)


def _cmd_gate(args):
    from .config import load_model_config_from_hf
    from .ops.gate import gate_resources

    config = load_model_config_from_hf(args.model_path)
    result = gate_resources(config, args.tp, args.pp, args.output_dir)
    print(json.dumps(result, indent=2, default=str))
    if not result["passed"]:
        sys.exit(2)


def _cmd_convert(args):
    from .config import load_model_config_from_hf, ModelConfig
    from .registry import get_mapping
    from .format.io import get_format
    from .layout.vocab import pad_vocab, crop_vocab, compute_padded_vocab_size
    from .layout.pp import validate_pp_config
    import torch
    import shutil

    if args.direction == "hf2mg":
        model_config = load_model_config_from_hf(args.input_dir)
    else:
        model_config = load_model_config_from_hf(args.input_dir)

    if not validate_pp_config(args.pp, model_config.num_layers):
        print(f"Error: PP={args.pp} > num_layers={model_config.num_layers}", file=sys.stderr)
        sys.exit(3)

    hf_to_mg_fn, mg_to_hf_fn = get_mapping(args.arch)

    if args.direction == "hf2mg":
        from safetensors.torch import load_file as load_safetensors

        hf_state = _load_hf_state(args.input_dir)
        mg_state = hf_to_mg_fn(hf_state, model_config)

        if model_config.vocab_size > 0:
            padded = compute_padded_vocab_size(
                model_config.vocab_size, model_config.make_vocab_size_divisible_by
            )
            if padded != model_config.vocab_size:
                for key in list(mg_state.keys()):
                    if "word_embeddings" in key or "output_layer" in key:
                        mg_state[key] = pad_vocab(mg_state[key], padded)

        fmt = get_format(args.format)
        fmt.save(mg_state, args.output_dir, args.tp, args.pp, model_config)

        _copy_aux_files(args.input_dir, args.output_dir)

    elif args.direction == "mg2hf":
        fmt = get_format(args.format)
        mg_state = fmt.load(args.input_dir, args.tp, args.pp, model_config)

        if model_config.vocab_size > 0:
            for key in list(mg_state.keys()):
                if "word_embeddings" in key or "output_layer" in key:
                    mg_state[key] = crop_vocab(mg_state[key], model_config.vocab_size)

        hf_state = mg_to_hf_fn(mg_state, model_config)

        _save_hf_state(hf_state, args.output_dir)
        _copy_aux_files(args.input_dir, args.output_dir)

    print(f"Conversion complete: {args.direction}")


def _load_hf_state(model_path: str) -> dict:
    import torch
    from pathlib import Path

    p = Path(model_path)
    state = {}

    safetensor_files = sorted(p.glob("*.safetensors"))
    if safetensor_files:
        from safetensors.torch import load_file
        for sf in safetensor_files:
            state.update(load_file(str(sf)))
        return state

    bin_files = sorted(p.glob("*.bin"))
    if bin_files:
        for bf in bin_files:
            state.update(torch.load(str(bf), map_location="cpu", weights_only=True))
        return state

    model_file = p / "pytorch_model.bin"
    if model_file.exists():
        return torch.load(str(model_file), map_location="cpu", weights_only=True)

    raise FileNotFoundError(f"No model weights found in {model_path}")


def _save_hf_state(state_dict: dict, output_dir: str):
    from pathlib import Path
    from safetensors.torch import save_file

    p = Path(output_dir)
    p.mkdir(parents=True, exist_ok=True)
    save_file(state_dict, str(p / "model.safetensors"))


def _copy_aux_files(src_dir: str, dst_dir: str):
    import shutil
    from pathlib import Path

    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    aux_patterns = ["config.json", "tokenizer*", "special_tokens_map.json", "generation_config.json"]
    for pattern in aux_patterns:
        for f in src.glob(pattern):
            dst_f = dst / f.name
            if not dst_f.exists():
                if f.is_file():
                    shutil.copy2(str(f), str(dst_f))
                elif f.is_dir():
                    if dst_f.exists():
                        shutil.rmtree(str(dst_f))
                    shutil.copytree(str(f), str(dst_f))


def _cmd_verify(args):
    from .config import load_model_config_from_hf
    from .registry import get_mapping
    from .format.io import detect_format, get_format
    from .verify.roundtrip import verify_roundtrip
    from .verify.completeness import verify_completeness

    config = load_model_config_from_hf(args.hf_path)
    hf_to_mg_fn, mg_to_hf_fn = get_mapping(args.arch)

    hf_state = _load_hf_state(args.hf_path)

    mg_format = detect_format(args.mg_path)
    if mg_format is None:
        print(f"Error: Cannot detect MG checkpoint format at {args.mg_path}", file=sys.stderr)
        sys.exit(3)

    fmt = get_format(mg_format)
    
    inspect_result = fmt.inspect(args.mg_path)
    tp_size = inspect_result.get("tp", 1)
    pp_size = inspect_result.get("pp", 1)
    
    mg_state = fmt.load(args.mg_path, tp_size=tp_size, pp_size=pp_size, config=config)

    reconstructed_hf = mg_to_hf_fn(mg_state, config)

    rt_result = verify_roundtrip(
        hf_state, reconstructed_hf, max_abs_err=args.atol, config=config
    )
    print("Round-trip verification:")
    print(json.dumps(rt_result, indent=2, default=str))

    if not rt_result["passed"]:
        sys.exit(5)

    expected_keys = list(hf_state.keys())
    comp_result = verify_completeness(hf_state, reconstructed_hf, expected_keys=expected_keys)
    print("\nCompleteness check:")
    print(json.dumps(comp_result, indent=2, default=str))

    if not comp_result["passed"]:
        sys.exit(4)

    print("\nAll verifications passed.")


def _cmd_smoke(args):
    from .verify.smoke import smoke_test

    result = smoke_test(args.model_path, max_length=args.max_length)
    print(json.dumps(result, indent=2, default=str))
    if not result["passed"]:
        sys.exit(6)


def _cmd_select(args):
    from .ops.select import select_mapping

    result = select_mapping(args.family, args.mapping_yaml)
    print(json.dumps(result, indent=2, default=str))


def main():
    parser = _build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    commands = {
        "inspect": _cmd_inspect,
        "gate": _cmd_gate,
        "convert": _cmd_convert,
        "verify": _cmd_verify,
        "smoke": _cmd_smoke,
        "select": _cmd_select,
    }

    cmd_fn = commands.get(args.command)
    if cmd_fn is None:
        parser.print_help()
        sys.exit(1)

    cmd_fn(args)
