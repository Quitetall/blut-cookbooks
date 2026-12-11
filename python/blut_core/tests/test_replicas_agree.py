"""`_check_replicas_agree` over two real gloo ranks on the CPU: replicas that
differ only in buffers (BatchNorm running statistics) pass with one warning
naming them; a parameter that really diverged still fails the run."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import blut_core.trainer as trainer  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.distributed.is_available(), reason="no torch.distributed")

WORKER = '''
import os, sys
from pathlib import Path
import torch
import torch.distributed as dist
sys.path.insert(0, sys.argv[2])
import blut_core.trainer as trainer

case, out = sys.argv[1], Path(sys.argv[3])
rank = int(os.environ["RANK"])
dist.init_process_group("gloo")
torch.manual_seed(0)  # the same weights on both ranks, as after DDP's broadcast
model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4))
if case == "batchnorm":
    # Each rank's running statistics come from its own batch.
    torch.manual_seed(100 + rank)
    model.train()(torch.randn(8, 3))
elif case == "param":
    with torch.no_grad():
        model[0].weight[0, 0] += 1.0 * rank
verdict = "ok"
try:
    trainer._check_replicas_agree(model)
except RuntimeError as e:
    verdict = "raised: " + str(e)
(out / f"verdict-{rank}.txt").write_text(verdict)
dist.destroy_process_group()
'''


def _two_ranks(tmp_path, case):
    worker = tmp_path / "worker.py"
    worker.write_text(textwrap.dedent(WORKER))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    python_dir = str(Path(trainer.__file__).resolve().parents[1])
    proc = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2",
         str(worker), case, python_dir, str(tmp_path)],
        env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    verdicts = [(tmp_path / f"verdict-{r}.txt").read_text() for r in (0, 1)]
    return proc.stdout, verdicts


def test_batchnorm_statistics_do_not_fail_the_run_and_are_named_once(tmp_path):
    out, verdicts = _two_ranks(tmp_path, "batchnorm")
    assert verdicts == ["ok", "ok"]
    assert out.count("warning: buffers differ across ranks") == 1
    warning = next(l for l in out.splitlines() if "buffers differ" in l)
    assert "1.running_mean" in warning and "1.running_var" in warning
    assert "replicas agree across 2 ranks" in out


def test_identical_replicas_pass_without_a_warning(tmp_path):
    out, verdicts = _two_ranks(tmp_path, "same")
    assert verdicts == ["ok", "ok"]
    assert "buffers differ" not in out


def test_a_diverged_parameter_still_fails_every_rank(tmp_path):
    out, verdicts = _two_ranks(tmp_path, "param")
    assert all(v.startswith("raised: DDP replicas diverged") for v in verdicts), verdicts
