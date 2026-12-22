"""Print a small, read-only GPU environment report as JSON."""
import json
import platform
import shutil
import subprocess

report = {"os": platform.system(), "arch": platform.machine(),
          "python": platform.python_version()}
if shutil.which("nvidia-smi"):
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
             "--format=csv"], capture_output=True, text=True, timeout=15)
        report["nvidia_smi"] = (result.stdout if result.returncode == 0 else
                                result.stderr or result.stdout).strip().splitlines()
    except (OSError, subprocess.TimeoutExpired) as exc:
        report["nvidia_smi"] = str(exc)
else:
    report["nvidia_smi"] = "not found"

try:
    import torch
    report["torch"] = torch.__version__
    report["torch_cuda_build"] = torch.version.cuda
    report["cuda_available"] = torch.cuda.is_available()
    report["visible_cuda_devices"] = [
        torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
    ]
except (ImportError, RuntimeError, OSError) as exc:
    report["torch_error"] = str(exc)

print(json.dumps(report, indent=2))
