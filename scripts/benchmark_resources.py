"""Isolated process RSS, CPU use, and optional Linux resource controls."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
import tempfile


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def command(*args):
    try:
        return subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def process_usage():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # ru_maxrss is bytes on macOS and KiB on Linux, not portable elsewhere.
    scale = 1 if sys.platform == 'darwin' else (1024 if sys.platform.startswith('linux') else None)
    return dict(peak_rss_bytes=usage.ru_maxrss * scale if scale else None,
                cpu_seconds=usage.ru_utime + usage.ru_stime,
                user_cpu_seconds=usage.ru_utime, system_cpu_seconds=usage.ru_stime,
                rss_method='getrusage(RUSAGE_SELF).ru_maxrss' if scale else None)


def positive_int(value):
    return int(value) if value is not None and value.isdecimal() and int(value) > 0 else None


def inventory():
    host = dict(platform=platform.platform(), machine=platform.machine(), node=platform.node(),
                logical_cpus=os.cpu_count(), affinity_cpus=None, physical_memory_bytes=None,
                available_memory_bytes=None, available_memory_method=None, cpu=platform.processor() or None, gpus=None,
                power_source=None, ambient_cgroup=None, gpu_backend_support=False)
    if hasattr(os, 'sched_getaffinity'):
        host['affinity_cpus'] = sorted(os.sched_getaffinity(0))
    if sys.platform.startswith('linux'):
        meminfo = read_text('/proc/meminfo') or ''
        for label, field in (('MemTotal', 'physical_memory_bytes'), ('MemAvailable', 'available_memory_bytes')):
            match = re.search(rf'^{label}:\s+(\d+)\s+kB', meminfo, re.M)
            if match:
                host[field] = int(match[1]) * 1024
        if host['available_memory_bytes'] is not None:
            host['available_memory_method'] = '/proc/meminfo MemAvailable'
        cpu = re.search(r'^model name\s*:\s*(.+)', read_text('/proc/cpuinfo') or '', re.M)
        if cpu:
            host['cpu'] = cpu[1]
        cgroup_path = next((l[3:] for l in (read_text('/proc/self/cgroup') or '').splitlines()
                            if l.startswith('0::')), None)
        if cgroup_path is not None:
            group = Path('/sys/fs/cgroup') / cgroup_path.lstrip('/')
            if group.is_dir():
                host['ambient_cgroup'] = dict(path=cgroup_path, controls={
                    name: read_text(group / name) for name in ('cpu.max', 'cpuset.cpus.effective', 'memory.max')})
        if Path('/sys/class/drm').is_dir():
            host['gpus'] = [dict(device=p.name, vendor=read_text(p / 'device/vendor'),
                                 pci_device=read_text(p / 'device/device'))
                            for p in sorted(Path('/sys/class/drm').glob('card*'))
                            if p.name[4:].isdigit() and (p / 'device').exists()]
        sources = [read_text(p / 'type') for p in sorted(Path('/sys/class/power_supply').glob('*'))
                   if read_text(p / 'online') == '1']
        host['power_source'] = sources or None
    elif sys.platform == 'darwin':
        host['physical_memory_bytes'] = positive_int(command('sysctl', '-n', 'hw.memsize'))
        profile = command('vm_stat') or ''
        page_size = re.search(r'page size of (\d+) bytes', profile)
        free = re.search(r'^Pages free:\s+(\d+)', profile, re.M)
        if page_size and free:
            host['available_memory_bytes'] = int(page_size[1]) * int(free[1])
            host['available_memory_method'] = 'vm_stat free pages only (excludes reclaimable memory)'
        host['cpu'] = command('sysctl', '-n', 'machdep.cpu.brand_string') or host['cpu']
        display = command('system_profiler', 'SPDisplaysDataType', '-json')
        if display:
            try:
                host['gpus'] = [dict(name=g.get('sppci_model') or g.get('_name'),
                                     cores=g.get('sppci_cores'))
                                for g in json.loads(display).get('SPDisplaysDataType', [])]
            except ValueError:
                pass
        power = command('pmset', '-g', 'batt')
        if power and '\n' in power:
            host['power_source'] = power.splitlines()[0]
    return host


@contextmanager
def memory_group(parent, limit_bytes):
    """Use a delegated cgroup v2; never silently replace this with an estimate."""
    if limit_bytes is None:
        yield None
        return
    if not sys.platform.startswith('linux') or parent is None:
        raise ValueError('Hard memory caps require an explicit delegated Linux cgroup v2 directory')
    parent = Path(parent).resolve()
    if 'memory' not in (read_text(parent / 'cgroup.subtree_control') or '').split():
        raise ValueError('Delegated cgroup must have the memory controller enabled for its children')
    group = Path(tempfile.mkdtemp(prefix='dqsim-', dir=parent))
    try:
        if not all((group / name).is_file() for name in ('cgroup.procs', 'memory.max', 'memory.swap.max',
                                                        'memory.events')):
            raise ValueError('The selected directory is not a delegated memory cgroup v2')
        (group / 'memory.max').write_text(str(limit_bytes))
        (group / 'memory.swap.max').write_text('0')
        if read_text(group / 'memory.max') != str(limit_bytes) or read_text(group / 'memory.swap.max') != '0':
            raise ValueError('Could not verify requested cgroup memory or swap cap')
        yield group
    finally:
        # subprocess.run has already reaped the worker (including timeout paths).
        group.rmdir()


def group_usage(group):
    if group is None:
        return {}
    events = {key: int(value) for key, value in
              (line.split() for line in (read_text(group / 'memory.events') or '').splitlines())}
    peak = read_text(group / 'memory.peak')
    return dict(cgroup_peak_bytes=int(peak) if peak is not None and peak.isdecimal() else None,
                cgroup_memory_events=events)


def energy_snapshot(zone):
    if zone is None:
        return None
    energy = read_text(Path(zone) / 'energy_uj')
    return int(energy) if energy is not None and energy.isdecimal() else None


def energy_delta(before, after):
    if before is None or after is None or after < before:
        return None  # A reset, invalid read, or visible counter wrap is not a measurement.
    return (after - before) / 1e6
