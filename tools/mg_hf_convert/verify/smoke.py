from __future__ import annotations

from typing import Optional

import torch

from ..config import ModelConfig


def smoke_test(
    hf_model_path: str,
    config: Optional[ModelConfig] = None,
    max_length: int = 8,
    head_verify_fn: Optional[callable] = None,
) -> dict:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    except ImportError:
        return {"passed": False, "error": "transformers not installed", "has_nan": True, "output_valid": False}

    try:
        model = AutoModelForCausalLM.from_pretrained(
            hf_model_path, torch_dtype=torch.float32, device_map="cpu"
        )
    except Exception as e:
        return {"passed": False, "error": f"Failed to load model: {e}", "has_nan": True, "output_valid": False}

    try:
        tokenizer = AutoTokenizer.from_pretrained(hf_model_path)
    except Exception:
        tokenizer = None

    model.eval()

    try:
        hf_config = AutoConfig.from_pretrained(hf_model_path)
        vocab_size = getattr(hf_config, "vocab_size", 32000)
    except Exception:
        vocab_size = config.vocab_size if config else 32000

    try:
        with torch.no_grad():
            input_ids = torch.randint(0, vocab_size, (1, max_length))
            outputs = model(input_ids=input_ids)

            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]

            has_nan = torch.isnan(logits).any().item()
            has_inf = torch.isinf(logits).any().item()

            if has_nan:
                return {"passed": False, "error": "NaN detected in forward pass output", "has_nan": True, "output_valid": False}

            if has_inf:
                return {"passed": False, "error": "Inf detected in forward pass output", "has_nan": False, "output_valid": False}

        result = {
            "passed": True,
            "output_shape": list(logits.shape),
            "has_nan": False,
            "has_inf": False,
            "output_valid": True,
        }

        if head_verify_fn is not None:
            try:
                head_result = head_verify_fn(model, logits, config)
                result["head_verify"] = head_result
            except Exception as e:
                result["head_verify"] = {"error": str(e)}

        return result

    except Exception as e:
        import traceback
        error_msg = f"Forward pass failed: {e}\n{traceback.format_exc()}"
        return {"passed": False, "error": error_msg, "has_nan": True, "output_valid": False}
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
