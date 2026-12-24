"""Per-card checks for resident workers sharing the host with the two local services."""

import os
from pathlib import Path
import subprocess

PROC = Path("/proc")
KFD = Path("/sys/class/kfd/kfd")
# Both backends open every render device during discovery. The measured passive
# allocations are per DRM client, even when a process duplicates its descriptor.
PASSIVE = {"localllm-glimmer.service": ("2100 KiB", 1024), "localllm-embedding-stock.service": ("2 MiB", 12)}
COEXIST = {"localllm-embedding.service", "localllm-embedding-stock.service"}
COEXIST_LIMIT = 12 << 30  # 12 GiB ceiling for Qwen3-Embedding-8B-Q8_0 on Vulkan
_UNITS = {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}


def _vram_bytes(text):
    value, unit = text.split()
    if unit not in _UNITS or not value.isdecimal():
        raise RuntimeError(f"invalid DRM VRAM value {text!r}")
    return int(value) * _UNITS[unit]


class WorkerLost(RuntimeError):
    pass


def clients(node):
    result = subprocess.run(["/usr/bin/fuser", node], capture_output=True, text=True, timeout=5)
    if result.returncode == 1 and not result.stdout and not result.stderr:
        return set()
    # fuser writes PIDs to stdout and a separate 'm' per mapping owner to stderr.
    fields = result.stdout.split()
    label, separator, markers = result.stderr.rstrip("\n").rpartition(":")
    markers = markers.lstrip(" ")  # Short device names are padded to a fixed column.
    if (result.returncode or not fields or any(not t.isdecimal() or int(t) <= 0 for t in fields)
            or not separator or label != str(node) or markers.strip("m") or len(markers) > len(fields)):
        raise RuntimeError(f"cannot verify clients of {node} (status {result.returncode}, "
                           f"diagnostic {result.stderr[:160]!r})")
    return {int(t) for t in fields}


def passive(pid, node, bdf, *, shared_gpus=False):
    proc = PROC / str(pid)
    unit = (proc / "cgroup").read_text().strip().split("/")[-1]
    embedding = shared_gpus and unit in COEXIST
    if ((unit not in PASSIVE and not embedding) or proc.stat().st_uid != os.getuid()
            or (proc / "exe").resolve(strict=True).name != "llama-server"):
        raise RuntimeError(f"unexpected client {pid} on {bdf}")
    ticks = (proc / "stat").read_text().rsplit(") ", 1)[1].split()[19]
    ids = set()
    for fd in (proc / "fd").iterdir():
        try:
            path = fd.readlink()
        except FileNotFoundError:
            continue
        if path != node:
            continue
        info = (proc / "fdinfo" / fd.name).read_text().splitlines()
        fields = {k: v.strip() for k, v in (line.split(":", 1) for line in info)}
        if fields["drm-driver"] != "amdgpu" or fields["drm-pdev"] != bdf:
            raise RuntimeError(f"active DRM client {pid} on {bdf}")
        size = _vram_bytes(fields["drm-total-vram"])
        if embedding:
            if not 0 <= size <= COEXIST_LIMIT:
                raise RuntimeError(f"embedding VRAM limit exceeded by {pid} on {bdf}")
        else:
            gtt, limit = PASSIVE[unit]
            vram, units = fields["drm-total-vram"].split()
            if (units != "KiB" or not 0 < int(vram) <= limit or fields["drm-total-gtt"] != gtt
                    or fields["drm-total-doorbell"] != "0" or any(k.startswith("drm-engine-") for k in fields)):
                raise RuntimeError(f"active DRM client {pid} on {bdf}")
        ids.add((int(fields["drm-client-id"]), size))
    if not ids or (not embedding and len(ids) != 1):
        raise RuntimeError(f"ambiguous DRM client {pid} on {bdf}")
    total = sum(size for _, size in ids)
    if embedding and total > COEXIST_LIMIT:
        raise RuntimeError(f"embedding VRAM limit exceeded by {pid} on {bdf}")
    client = min(cid for cid, _ in ids)
    return (unit, ticks, client), total, embedding


def gpu_id(node, uid):
    for entry in (KFD / "topology/nodes").iterdir():
        props = dict(line.split() for line in (entry / "properties").read_text().splitlines())
        if props["drm_render_minor"] == node.name.removeprefix("renderD"):
            if int(props["unique_id"]) == int(uid, 16):
                return int((entry / "gpu_id").read_text())
    raise RuntimeError(f"missing KFD identity for {node}")


def check_queues(gpu, worker):
    for proc in (KFD / "proc").iterdir():
        if int(proc.name) == worker:
            continue
        if int((proc / f"vram_{gpu}").read_text()) or any(
                int((q / "gpuid").read_text()) == gpu for q in (proc / "queues").iterdir()):
            raise RuntimeError(f"competing KFD process {proc.name} on GPU {gpu}")


class Ownership:
    def __init__(self, card, uid, dev, *, shared_gpus=False):
        render, = (card / "drm").glob("renderD*")
        primary, = (card / "drm").glob("card[0-9]*")
        self.node = dev / "dri" / render.name
        self.primary = dev / "dri" / primary.name
        self.bdf = card.name
        self.gpu = gpu_id(self.node, uid)
        self.shared_gpus = shared_gpus
        self.baseline, self.overhead, _ = self.snapshot(None)

    def snapshot(self, worker):
        if clients(self.primary) - {worker}:
            raise RuntimeError(f"unexpected primary DRM client on {self.bdf}")
        pids = clients(self.node)
        check_queues(self.gpu, worker)
        rows = {pid: passive(pid, self.node, self.bdf, shared_gpus=self.shared_gpus)
                for pid in pids if pid != worker}
        tracked = {pid: key for pid, (key, _, emb) in rows.items() if not emb}
        return tracked, sum(size for _, size, _ in rows.values()), worker in pids

    def verify(self, worker=None, *, resident=True):
        owners, overhead, present = self.snapshot(worker)
        if owners != self.baseline:
            raise RuntimeError(f"GPU client change on {self.bdf}")
        if resident and worker is not None and not present:
            raise WorkerLost(f"worker missing from {self.bdf}")
        return overhead
