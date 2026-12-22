"""Vast V100 的 NCCL 安装锁和运行时检查。仅依赖标准库，可独立复制到镜像。"""
import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path

# KV-20G6 实测的 cu12 wheel 与 Ubuntu 24.04 amd64 运行包中的动态库相同。
NCCL_VERSION = "2.29.7-1+cuda12.9"
NCCL_CODE = 22907
NCCL_SHA256 = "19d9851b65feef08fb78280ffc0d3e9067d23bc1c637e4c93e3a6dd6e20b06e6"


def _identity(info):
    """/** 缓存键包含纳秒级修改时间，不受读取文件导致的访问时间变化影响。 */"""
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=4)
def _digest(path, identity):
    """/** 按文件身份缓存大库摘要，路径被替换或文件变更时重新校验。 */"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
        if _identity(os.fstat(stream.fileno())) != identity:
            raise RuntimeError(f"NCCL 校验期间文件被替换 {path}")
    return digest.hexdigest()


def verify_process(pid, version):
    """/** 核对实际进程的 NCCL 版本和唯一映射文件，拒绝旧库、混装或证据缺失。
     * @param pid 同一 Linux PID 命名空间中的当前进程或已就绪 worker。
     * @param version 该进程调用 ncclGetVersion 得到的整数。
     * @return 通过校验的库路径；加载错误时停止本次启动。
     */"""
    libraries = set()
    for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and Path(fields[5]).name.startswith("libnccl.so"):
            libraries.add((fields[3], int(fields[4]), fields[5]))
    if version != NCCL_CODE or len(libraries) != 1:
        raise RuntimeError(f"PID {pid} 需要 NCCL {NCCL_VERSION}，实际版本号 {version}，"
                           f"映射 {sorted(libraries)}。请检查 LD_PRELOAD 和 LD_LIBRARY_PATH")

    device, inode, name = libraries.pop()
    if name.endswith(" (deleted)"):
        raise RuntimeError(f"PID {pid} 仍在使用已删除的 NCCL 文件 {name}")
    path = Path(name)
    info = path.stat()
    if (info.st_ino != inode or info.st_dev != os.makedev(*(int(v, 16) for v in device.split(":")))
            or _digest(path, _identity(info)) != NCCL_SHA256):
        raise RuntimeError(f"PID {pid} NCCL 文件与锁定的 {NCCL_VERSION} 不符 {name}")
    return name


def verify_local():
    """/** 按当前环境加载 NCCL 并检查实际映射，不初始化 GPU 或通信组。 */"""
    lib = ctypes.CDLL("libnccl.so.2")
    version = ctypes.c_int()
    if lib.ncclGetVersion(ctypes.byref(version)) != 0:
        raise RuntimeError("ncclGetVersion 调用失败")
    print(f"NCCL {NCCL_VERSION} SHA256 OK {verify_process(os.getpid(), version.value)}", flush=True)
