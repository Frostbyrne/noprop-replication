import json, os
import pytest
import torch
from noprop import train


def run(out, extra, max_batches=0):
    args = ["--dataset", "synthetic", "--T", "3", "--epochs", "2", "--full_eval_every", "2",
            "--eval_runs", "2", "--eval_bs", "256", "--threads", "2", "--out", str(out)] + extra
    if max_batches:
        args += ["--max_batches", str(max_batches)]
    with pytest.raises(SystemExit) as e:
        train.main(args)
    return e.value.code


@pytest.mark.parametrize("method", ["noprop", "backprop"])
def test_resume_is_bit_exact(tmp_path, method):
    extra = ["--method", method, "--seed", "1"]
    assert run(tmp_path / "a", extra) == 0
    codes = []
    while True:  # 4 batches/phase; stop every 5 (3) batches -> splits mid-phase and mid-epoch
        codes.append(run(tmp_path / "b", extra, max_batches=5 if method == "noprop" else 3))
        if codes[-1] == 0:
            break
    assert 75 in codes and len(codes) >= 3
    A = torch.load(tmp_path / "a" / "ckpt.pt", weights_only=False)
    B = torch.load(tmp_path / "b" / "ckpt.pt", weights_only=False)
    for k in A["model"]:
        assert torch.equal(A["model"][k], B["model"][k]), k
    ma = [{k: v for k, v in r.items() if "secs" not in k and k != "steps_per_sec"} for r in A["state"]["metrics"]]
    mb = [{k: v for k, v in r.items() if "secs" not in k and k != "steps_per_sec"} for r in B["state"]["metrics"]]
    assert ma == mb
    assert json.load(open(tmp_path / "b" / "status.json"))["done"]


def test_extend_epochs_and_config_guard(tmp_path):
    extra = ["--method", "noprop"]
    assert run(tmp_path / "c", extra) == 0
    with pytest.raises(SystemExit) as e:
        train.main(["--dataset", "synthetic", "--T", "4", "--epochs", "3", "--out", str(tmp_path / "c")])
    assert "config mismatch" in str(e.value.code)


def test_out_init_embed_and_legacy_checkpoint(tmp_path):
    # backprop with --out_init embed: p_out starts as the identity on one-hot embeddings
    assert run(tmp_path / "e", ["--method", "backprop", "--out_init", "embed", "--epochs", "0"]) == 0
    ck = torch.load(tmp_path / "e" / "ckpt.pt", weights_only=False)
    assert torch.equal(ck["model"]["out.weight"], torch.eye(10))
    assert torch.equal(ck["model"]["out.bias"], torch.zeros(10))
    # a checkpoint written before out_init existed resumes as out_init=default, and is refused for embed
    assert run(tmp_path / "f", ["--method", "noprop", "--epochs", "0"]) == 0
    p = tmp_path / "f" / "ckpt.pt"
    ck = torch.load(p, weights_only=False)
    del ck["config"]["out_init"]
    torch.save(ck, p)
    assert run(tmp_path / "f", ["--method", "noprop", "--epochs", "0"]) == 0
    with pytest.raises(SystemExit) as e:
        train.main(["--dataset", "synthetic", "--T", "3", "--epochs", "0", "--full_eval_every", "2",
                    "--eval_runs", "2", "--eval_bs", "256", "--threads", "2", "--out", str(tmp_path / "f"),
                    "--method", "noprop", "--out_init", "embed"])
    assert "config mismatch" in str(e.value.code)
