import pytest
import subprocess
import sys
import os
from pathlib import Path


def _get_env():
    env = os.environ.copy()
    parent_dir = str(Path(__file__).parent.parent.parent)
    if "PYTHONPATH" in env:
        env["PYTHONPATH"] = parent_dir + os.pathsep + env["PYTHONPATH"]
    else:
        env["PYTHONPATH"] = parent_dir
    return env


class TestCLIHelp:
    def test_cli_help_output(self):
        result = subprocess.run(
            [sys.executable, "-m", "mg_hf_convert", "--help"],
            capture_output=True,
            text=True,
            env=_get_env(),
        )
        
        assert result.returncode == 0
        assert "usage:" in result.stdout.lower() or "mg_hf_convert" in result.stdout

    def test_cli_subcommand_help(self):
        for subcmd in ["inspect", "gate", "convert", "verify", "smoke"]:
            result = subprocess.run(
                [sys.executable, "-m", "mg_hf_convert", subcmd, "--help"],
                capture_output=True,
                text=True,
                env=_get_env(),
            )
            
            assert result.returncode == 0


class TestCLISubcommands:
    def test_inspect_subcommand(self, tiny_gqa_untied_model, tmp_output_dir):
        model_path = tmp_output_dir / "tiny_model"
        tiny_gqa_untied_model.save_pretrained(str(model_path))
        
        result = subprocess.run(
            [sys.executable, "-m", "mg_hf_convert", "inspect", str(model_path)],
            capture_output=True,
            text=True,
            env=_get_env(),
        )
        
        assert result.returncode == 0
        assert "num_layers" in result.stdout or "layers" in result.stdout.lower()

    def test_gate_subcommand(self, tiny_gqa_untied_model, tmp_output_dir):
        model_path = tmp_output_dir / "tiny_model"
        tiny_gqa_untied_model.save_pretrained(str(model_path))
        
        result = subprocess.run(
            [
                sys.executable, "-m", "mg_hf_convert", "gate",
                str(model_path),
                "--tp", "1",
                "--pp", "1",
            ],
            capture_output=True,
            text=True,
            env=_get_env(),
        )
        
        assert result.returncode == 0

    def test_convert_subcommand(self, tiny_gqa_untied_model, tmp_output_dir):
        model_path = tmp_output_dir / "tiny_model"
        tiny_gqa_untied_model.save_pretrained(str(model_path))
        output_path = tmp_output_dir / "converted"
        
        result = subprocess.run(
            [
                sys.executable, "-m", "mg_hf_convert", "convert",
                "--input", str(model_path),
                "--output", str(output_path),
                "--format", "sharded",
                "--tp", "1",
                "--pp", "1",
                "--direction", "hf2mg",
            ],
            capture_output=True,
            text=True,
            env=_get_env(),
        )
        
        assert result.returncode == 0

    def test_verify_subcommand(self, tiny_gqa_untied_model, tmp_output_dir):
        model_path = tmp_output_dir / "tiny_model"
        tiny_gqa_untied_model.save_pretrained(str(model_path))
        mg_path = tmp_output_dir / "mg_output"
        
        subprocess.run(
            [
                sys.executable, "-m", "mg_hf_convert", "convert",
                "--input", str(model_path),
                "--output", str(mg_path),
                "--format", "sharded",
                "--tp", "1",
                "--pp", "1",
                "--direction", "hf2mg",
            ],
            capture_output=True,
            text=True,
            env=_get_env(),
        )
        
        result = subprocess.run(
            [
                sys.executable, "-m", "mg_hf_convert", "verify",
                "--hf-path", str(model_path),
                "--mg-path", str(mg_path),
            ],
            capture_output=True,
            text=True,
            env=_get_env(),
        )
        
        assert result.returncode == 0

    def test_smoke_subcommand(self, tiny_gqa_untied_model, tmp_output_dir):
        model_path = tmp_output_dir / "tiny_model"
        tiny_gqa_untied_model.save_pretrained(str(model_path))
        
        result = subprocess.run(
            [sys.executable, "-m", "mg_hf_convert", "smoke", str(model_path)],
            capture_output=True,
            text=True,
            env=_get_env(),
        )
        
        assert result.returncode == 0


class TestCLIErrorCodes:
    def test_exit_code_2_gate_failure(self, tiny_gqa_untied_model, tmp_output_dir):
        model_path = tmp_output_dir / "tiny_model"
        tiny_gqa_untied_model.save_pretrained(str(model_path))
        
        result = subprocess.run(
            [
                sys.executable, "-m", "mg_hf_convert", "gate",
                str(model_path),
                "--tp", "999",
                "--pp", "999",
            ],
            capture_output=True,
            text=True,
            env=_get_env(),
        )
        
        assert result.returncode in (2, 3)

    def test_exit_code_3_invalid_config(self, tmp_output_dir):
        invalid_path = tmp_output_dir / "nonexistent"
        
        result = subprocess.run(
            [sys.executable, "-m", "mg_hf_convert", "inspect", str(invalid_path)],
            capture_output=True,
            text=True,
            env=_get_env(),
        )
        
        assert result.returncode == 3

    def test_exit_code_4_conversion_error(self, tmp_output_dir):
        invalid_input = tmp_output_dir / "nonexistent_model"
        output_path = tmp_output_dir / "output"
        
        result = subprocess.run(
            [
                sys.executable, "-m", "mg_hf_convert", "convert",
                "--input", str(invalid_input),
                "--output", str(output_path),
                "--format", "sharded",
                "--direction", "hf2mg",
            ],
            capture_output=True,
            text=True,
            env=_get_env(),
        )
        
        assert result.returncode != 0

    def test_exit_code_5_verification_failure(self, tmp_output_dir):
        invalid_path = tmp_output_dir / "nonexistent"
        
        result = subprocess.run(
            [
                sys.executable, "-m", "mg_hf_convert", "verify",
                "--hf-path", str(invalid_path),
                "--mg-path", str(invalid_path),
            ],
            capture_output=True,
            text=True,
            env=_get_env(),
        )
        
        assert result.returncode != 0

    def test_exit_code_6_smoke_failure(self, tmp_output_dir):
        invalid_path = tmp_output_dir / "nonexistent"
        
        result = subprocess.run(
            [sys.executable, "-m", "mg_hf_convert", "smoke", str(invalid_path)],
            capture_output=True,
            text=True,
            env=_get_env(),
        )
        
        assert result.returncode == 6
