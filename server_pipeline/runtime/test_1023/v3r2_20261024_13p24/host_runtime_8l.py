"""明确区分 Linux 绑核与 Mac 未绑核；不伪造 affinity。"""
import os
import platform
import sys


def configure_host(config, process, bind=False):
    mode = config.get('runtime_platform')
    if mode == 'macos_arm64_native':
        if sys.platform != 'darwin' or platform.machine() != 'arm64':
            raise RuntimeError('macOS ARM64 configuration on another host')
        if (os.cpu_count() or 0) < 4:
            raise RuntimeError('At least four CPU cores required')
        return None
    if mode != 'linux_original_native' or sys.platform != 'linux':
        raise RuntimeError('Unsupported explicit runtime platform')
    affinity = process.cpu_affinity()
    if bind:
        process.cpu_affinity(sorted(affinity)[:8])
    if len(process.cpu_affinity()) != 8:
        raise RuntimeError('Eight CPU affinity required')
    return process.cpu_affinity()
