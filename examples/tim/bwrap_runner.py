#!/usr/bin/env python3
"""Run a prepared bundle using an exported local container filesystem.

This fallback does not create Docker layers or install packages. User, PID,
network, IPC and hostname namespaces isolate each run. Only selected GPU device
nodes, read-only inputs and the run's writable output are exposed. Namespace UID
0 maps to the calling host user, so new artifacts remain owned by that user.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as runner


def write(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def mountpoint(rootfs, target, directory=True):
    path = rootfs / target.lstrip('/')
    # Mount targets are our own empty placeholders, never host filesystem paths.
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() and not path.is_symlink():
        path.mkdir(exist_ok=True) if directory else path.touch()
    if directory and not path.is_dir():
        raise ValueError('Expected directory mountpoint: ' + str(path))
    return path


def elf_identity(path):
    """Read class, byte order and machine without loading a shared library."""
    with Path(path).open('rb') as stream:
        header = stream.read(20)
    if len(header) < 20 or header[:4] != b'\x7fELF' or header[5] not in (1, 2):
        return None
    byteorder = 'little' if header[5] == 1 else 'big'
    return header[4], header[5], int.from_bytes(header[18:20], byteorder)


def driver_libraries():
    result = {}
    host_abi = elf_identity(sys.executable)
    if host_abi is None:
        raise RuntimeError('Cannot determine the host Python ELF architecture')
    ldconfig = shutil.which('ldconfig') or '/sbin/ldconfig'
    text = subprocess.check_output([ldconfig, '-p'], text=True)
    prefixes = ('libcuda.so.', 'libnvidia-ml.so.', 'libnvidia-ptxjitcompiler.so.',
                'libnvidia-fatbinaryloader.so.', 'libnvidia-allocator.so.', 'libnvidia-nvvm.so.')
    for line in text.splitlines():
        if '=>' not in line:
            continue
        name = line.split()[0]
        if name.startswith(prefixes):
            source = Path(line.partition('=>')[2].strip()).resolve()
            if source.is_file() and elf_identity(source) == host_abi:
                # ldconfig can list both x86-64 and i386 under one SONAME.
                # Keep the matching ABI and its first search-priority entry.
                result.setdefault(name, source)
    if 'libcuda.so.1' not in result:
        raise RuntimeError('Host NVIDIA libcuda.so.1 is required')
    return result


def gpu_device_nodes(gpu_uuids):
    """Resolve NVML UUIDs to Linux character device minors."""
    inventory = ET.fromstring(subprocess.check_output(['nvidia-smi', '-q', '-x'], text=True))
    minors = {gpu.findtext('uuid'): gpu.findtext('minor_number') for gpu in inventory.findall('gpu')}
    if any(not str(minors.get(uuid, '')).isdigit() for uuid in gpu_uuids):
        raise RuntimeError('Cannot determine NVIDIA device minors for the selected UUIDs')
    devices = ['/dev/nvidia' + minors[uuid] for uuid in gpu_uuids]
    if len(devices) != len(set(devices)):
        raise RuntimeError('Selected GPU UUIDs resolve to duplicate device minors')
    return devices


def build_command(plan, rootfs, snapshot, action, gpu_uuids, command):
    output = Path(plan['paths']['output'])
    env_path = rootfs.parent / 'source-env-allowlist.json'
    raw = json.loads(env_path.read_text()) if env_path.exists() else {}
    # The exporter can record a flat allowlist or its two source dictionaries.
    candidates = raw.get('container_environment', raw.get('container_env', raw))
    if not isinstance(candidates, dict):
        candidates = {}
    allowed = {'PATH', 'LD_LIBRARY_PATH', 'CUDA_VERSION', 'NVIDIA_DRIVER_CAPABILITIES', 'NVIDIA_REQUIRE_CUDA'}
    environment = {key: str(value) for key, value in candidates.items() if key in allowed and value is not None}
    environment.setdefault('PATH', '/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/local/nvidia/bin')
    environment.setdefault('LD_LIBRARY_PATH', '/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64')
    environment.update(plan['environment'])
    environment.update(LANG='C.UTF-8', LC_ALL='C.UTF-8', PYTHONIOENCODING='utf-8')
    # Only selected character devices are mounted. CUDA enumerates those as
    # logical ordinals; Slime's Ray placement code expects integer GPU IDs.
    environment['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    environment['CUDA_VISIBLE_DEVICES'] = ','.join(str(index) for index in range(len(gpu_uuids)))
    environment['NVIDIA_VISIBLE_DEVICES'] = ','.join(gpu_uuids) if gpu_uuids else 'void'
    if action == 'preflight':
        environment['TORCH_CUDA_ARCH_LIST'] = '8.0'
    for folder in ('tmp/container', 'logs'):
        (output / folder).mkdir(parents=True, exist_ok=True)
    hosts = output / 'tmp/bwrap-hosts'
    hostname = 'tim-' + hashlib.sha256(str(output).encode()).hexdigest()[:12]
    hosts.write_text('127.0.0.1 localhost ' + hostname + '\n::1 localhost\n')
    mounts = [
        (output, '/output', False, True),
        (output / 'sources/slime', '/runtime/slime', True, True),
        (output / 'sources/extensions', '/runtime/extensions', True, True),
        (output / 'sources/entry', '/runtime/entry', True, True),
        (Path(plan['paths']['model_mount']), '/model', True, True),
        (Path(plan['paths']['train']), '/datasets/train.jsonl', True, False),
        (Path(plan['paths']['evaluation']), '/datasets/eval.jsonl', True, False),
        (output / 'tmp/container', '/tmp', False, True),
        (hosts, '/etc/hosts', True, False),
    ]
    if plan['paths'].get('noise_bank'):
        mounts.append((Path(plan['paths']['noise_bank']), '/noise-bank', True, True))
    libraries = driver_libraries()
    for name, path in libraries.items():
        mounts.append((path, '/usr/local/nvidia/lib64/' + name, True, False))
    smi = shutil.which('nvidia-smi')
    if smi:
        mounts.append((Path(smi).resolve(), '/usr/local/nvidia/bin/nvidia-smi', True, False))
    for _, destination, _, directory in mounts:
        mountpoint(rootfs, destination, directory)
    for path in ('/proc', '/sys', '/dev', '/run'):
        mountpoint(rootfs, path)
    args = [shutil.which('bwrap') or '/usr/bin/bwrap', '--unshare-user', '--uid', '0', '--gid', '0',
            '--unshare-pid', '--unshare-net', '--unshare-ipc', '--unshare-uts', '--hostname', hostname,
            '--new-session', '--die-with-parent', '--ro-bind', str(rootfs), '/',
            '--proc', '/proc', '--ro-bind', '/sys', '/sys', '--dev', '/dev', '--tmpfs', '/dev/shm',
            '--tmpfs', '/run']
    for source, destination, readonly, _ in mounts:
        args.extend(['--ro-bind' if readonly else '--bind', str(source), destination])
    if gpu_uuids:
        # NVML indices can differ from Linux device minors after GPU ordering
        # changes. Mount the UUID's actual character device, never its index.
        devices = gpu_device_nodes(gpu_uuids)
        devices += ['/dev/nvidiactl', '/dev/nvidia-uvm', '/dev/nvidia-uvm-tools']
        for device in devices:
            if Path(device).exists():
                args.extend(['--dev-bind', device, device])
            elif device not in ('/dev/nvidia-uvm-tools',):
                raise RuntimeError('Missing NVIDIA device: ' + device)
    for key, value in environment.items():
        args.extend(['--setenv', key, value])
    args.extend(['--chdir', '/runtime/entry'])
    entrypoint = '/opt/nvidia/nvidia_entrypoint.sh'
    if (rootfs / entrypoint.lstrip('/')).is_file():
        args.append(entrypoint)
    args.extend(command)
    return args, {name: str(path) for name, path in libraries.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['preflight', 'train', 'command'])
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--rootfs', required=True, type=Path)
    parser.add_argument('--gpus', default='')
    parser.add_argument('--exec-args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    output, rootfs = args.output_dir.resolve(), args.rootfs.resolve()
    snapshot = json.loads((rootfs.parent / 'export-status.json').read_text())
    if (snapshot.get('state') not in ('ready', 'completed')
            or snapshot.get('export_cli_returncode') != 0 or snapshot.get('tar_returncode') != 0
            or not snapshot.get('stream', {}).get('export_stdout_eof')):
        raise RuntimeError('The exported environment has not completed validation')
    plan = json.loads((output / 'resolved-config.json').read_text())
    if snapshot['source_image_id'] != plan['image_id']:
        raise RuntimeError('Filesystem snapshot and prepared source image differ')
    runner.verify_prepared(plan)
    devices = [x.strip() for x in args.gpus.split(',') if x.strip()]
    if args.action == 'preflight' and devices:
        raise ValueError('CPU preflight must not expose GPUs')
    if args.action != 'preflight' and len(devices) != plan['required_gpus']:
        raise ValueError('Provide exactly the prepared number of idle GPUs')
    selected = runner.idle_gpu_uuids(devices) if devices else []
    if args.action == 'command':
        if not args.exec_args:
            raise ValueError('command action requires --exec-args PROGRAM ARG...')
        command = args.exec_args
    else:
        command = ['python', '/runtime/entry/container_driver.py', args.action]
    actual, libraries = build_command(plan, rootfs, snapshot, args.action, selected, command)
    record = dict(isolation='bubblewrap', action=args.action, gpu_uuids=selected, host_uid=os.getuid(),
                  source_image_id=plan['image_id'], source_container_id=snapshot['source_container_id'],
                  snapshot_state=snapshot['state'], rootfs=str(rootfs),
                  snapshot_export_sha256=snapshot.get('stream', {}).get('sha256'),
                  launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source_bundle_sha256=plan['source_bundle_sha256'], driver_libraries=libraries,
                  command=actual, resource_limits='OMP/MAX_JOBS are bounded; Docker cgroup CPU/RAM limits do not apply to this fallback')
    write(output / ('bwrap-' + args.action + '-launch.json'), record)
    # Older bubblewrap has no --clearenv. Supply a clean host environment and
    # add only the recorded allowlist via --setenv, avoiding inherited secrets.
    return subprocess.call(actual, env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'})


if __name__ == '__main__':
    raise SystemExit(main())
