"""The Nautilus job (nautilus/) renders to a pod that fits a shared namespace and matches its run.sh."""

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
NAUTILUS = ROOT / "nautilus"
RUN_ID = "ftstudy-20261219-120000"


# Git Bash or a Linux bash from PATH (on Windows a bare "bash" can start WSL's, from System32, instead)
BASH = next((b for b in [shutil.which("bash")] if b and "system32" not in b.lower()), None)
EXISTS = [{"key": "nvidia.com/gpu.product", "operator": "Exists"}]


def run_sh(name: str) -> str:
    m = re.search(rf"^{name}=(.+?)\s*(#.*)?$", (NAUTILUS / "run.sh").read_text(encoding="utf-8"), re.MULTILINE)
    assert m, name
    return m.group(1)


def gpu_needs() -> list[dict]:
    """The node-affinity expressions nrp.sh renders by default, from run.sh's GPU_MIN_COMPUTE and GPU_MIN_GB."""
    compute, gb = int(run_sh("GPU_MIN_COMPUTE")), int(run_sh("GPU_MIN_GB"))
    return [{"key": "nvidia.com/gpu.compute.major", "operator": "Gt", "values": [str(compute - 1)]},
            {"key": "nvidia.com/gpu.memory", "operator": "Gt", "values": [str(gb * 1000)]},
            {"key": "nvidia.com/gpu.memory", "operator": "Lt", "values": ["50000"]}]


def render(match: list[dict] | None = None) -> str:
    """The template as nrp_render fills it: "- __GPU_MATCH__" becomes one line per expression."""
    text = (ROOT / run_sh("TEMPLATE")).read_text(encoding="utf-8")
    for key, value in {"__RUN_ID__": RUN_ID, "__NAMESPACE__": "my-lab", "__PVC__": "cv-projects"}.items():
        text = text.replace(key, value)
    exprs = gpu_needs() if match is None else match
    return re.sub(r"^(\s*)- __GPU_MATCH__$", lambda m: "\n".join(f"{m[1]}- {json.dumps(e)}" for e in exprs),
                  text, flags=re.MULTILINE)


def gpu_terms(job: dict) -> list:
    node = job["spec"]["template"]["spec"]["affinity"]["nodeAffinity"]
    return node["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"][0]["matchExpressions"]


def test_template_placeholders_are_the_ones_nrp_sh_fills():
    template = (ROOT / run_sh("TEMPLATE")).read_text(encoding="utf-8")
    filled = set(re.findall(r"__[A-Z_]+__", (NAUTILUS / "nrp.sh").read_text(encoding="utf-8")))
    used = {p for line in template.splitlines() if not line.lstrip().startswith("#")
            for p in re.findall(r"__[A-Z_]+__", line)}
    assert used and used <= filled
    code = [ln for ln in render().splitlines() if not ln.lstrip().startswith("#")]
    assert not re.search(r"__[A-Z_]+__", "\n".join(code))


def test_job_fits_a_shared_namespace():
    job = yaml.safe_load(render())
    assert job["kind"] == "Job" and job["metadata"]["namespace"] == "my-lab"
    assert job["spec"]["backoffLimit"] == 0 and "activeDeadlineSeconds" not in job["spec"]
    pod = job["spec"]["template"]["spec"]
    assert pod["activeDeadlineSeconds"] > 0  # on the pod: queueing for a GPU does not count
    containers = pod.get("initContainers", []) + pod["containers"]
    gpus = 0
    for c in containers:
        res = c["resources"]
        assert res["requests"] == res["limits"], c["name"]
        assert {"cpu", "memory"} <= set(res["limits"]), c["name"]
        gpus += int(res["limits"].get("nvidia.com/gpu", 0))
    assert gpus == 1
    for sidecar in pod.get("initContainers", []):
        assert sidecar["restartPolicy"] == "Always" and "startupProbe" in sidecar
    assert gpu_terms(job) == gpu_needs()  # any free GPU that meets the job's needs
    assert gpu_terms(yaml.safe_load(render(EXISTS))) == EXISTS


def test_job_matches_run_sh():
    job = yaml.safe_load(render())
    app = run_sh("APP")
    # status, logs and fetch select the job and its pods by this label
    assert job["metadata"]["labels"]["app.kubernetes.io/name"] == app
    assert job["spec"]["template"]["metadata"]["labels"]["app.kubernetes.io/name"] == app
    pod = job["spec"]["template"]["spec"]
    main = [c for c in pod["containers"] if c["name"] == run_sh("MAIN")]
    assert len(main) == 1
    script = main[0]["args"][0]
    assert f"/data/state/{app}" in script  # fetch copies state/<APP>/
    volumes = {v["name"]: v for v in pod["volumes"]}
    assert volumes["data"]["persistentVolumeClaim"]["claimName"] == "cv-projects"
    assert volumes["code"]["configMap"]["name"] == RUN_ID
    shipped = set(re.findall(r'"([\w.-]+):', run_sh("CODE"))) | {"run.env"}
    assert set(re.findall(r"/code/([\w.-]+)", script)) <= shipped
    assert run_sh("SIDECARS") == ("1" if pod.get("initContainers") else "0")


def test_job_moves_the_mlflow_database_onto_the_volume():
    # the job rewrites this uri so that every run lands in one database on the shared volume
    script = yaml.safe_load(render())["spec"]["template"]["spec"]["containers"][0]["args"][0]
    assert "sqlite:///mlflow.db" in (ROOT / "configs" / "gpu.yaml").read_text(encoding="utf-8")
    assert 's#sqlite:///mlflow.db#sqlite:///$state/mlflow.db#' in script
    for d in ("results", "adapters", "data"):  # what later runs (--lora-from) and fetch rely on
        assert d in script.split("for d in ")[1].split(";")[0]
    forwarded = run_sh("FORWARD")
    for name in ("STAGES", "SWEEP", "CONFIG", "TORCH_INDEX_URL"):
        assert name in forwarded and name in script


@pytest.mark.skipif(BASH is None, reason="bash not installed")
def test_nrp_render_chooses_gpus_by_need_or_by_name():
    """The real nrp_render: by default the job's needs; NRP_GPU=any; or named GPU models."""
    settings = "".join(f"{v}={run_sh(v)}\n" for v in ("TEMPLATE", "GPU_MIN_COMPUTE", "GPU_MIN_GB"))
    named = [{"key": "nvidia.com/gpu.product", "operator": "In", "values": ["NVIDIA-L4", "NVIDIA-A10"]}]
    for gpu, want in (("", gpu_needs()), ("any", EXISTS), ("NVIDIA-L4,NVIDIA-A10", named)):
        script = f"{settings}NRP_GPU={gpu}\nsource nautilus/nrp.sh\nRUN_ID={RUN_ID} NS=my-lab\nnrp_render\n"
        # on stdin: Windows hands a command line to Git Bash with its backslashes parsed as escapes
        run = subprocess.run([BASH, "-s"], input=script, cwd=ROOT, capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stderr
        assert gpu_terms(yaml.safe_load(run.stdout)) == want


def test_gpus_reads_the_pod_size_from_the_template():
    """`run.sh gpus` passes the template to nautilus/gpus.py, which sums the pod's CPU and memory requests."""
    spec = importlib.util.spec_from_file_location("gpus", NAUTILUS / "gpus.py")
    gpus = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gpus)
    pod = yaml.safe_load(render())["spec"]["template"]["spec"]
    containers = pod.get("initContainers", []) + pod["containers"]
    cpu = sum(float(c["resources"]["requests"]["cpu"]) for c in containers)
    mem = sum(float(c["resources"]["requests"]["memory"].removesuffix("Gi")) for c in containers)
    assert gpus.job_requests(ROOT / run_sh("TEMPLATE")) == (cpu, mem)
    nrp = (NAUTILUS / "nrp.sh").read_text(encoding="utf-8")
    assert '--job "$TEMPLATE"' in nrp and "gpus)   nrp_gpus" in nrp


def test_hub_kernels_stay_off_unless_asked_for():
    """transformers 5 loads Hub kernels by default; the first Nautilus run died compiling one. ftstudy says no."""
    probe = "import os, ftstudy; print(os.environ['USE_HUB_KERNELS'])"
    env = {k: v for k, v in os.environ.items() if k != "USE_HUB_KERNELS"}
    for given, expected in ((None, "0"), ("1", "1")):
        run_env = env if given is None else {**env, "USE_HUB_KERNELS": given}
        out = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, env=run_env, capture_output=True, text=True,
                             check=True).stdout.strip()
        assert out == expected
