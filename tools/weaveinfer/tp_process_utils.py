"""Linux 进程组生命周期：正式文本入口和验收器共用，不依赖 PID 1 回收 worker。"""

from contextlib import contextmanager
import ctypes
import os
import signal
import subprocess
import time

from .process_admission import PRIORITY_KEY


def native_environment(environment=None):
    """/**
     * 构造协调进程和设备检查进程的独立环境，优先级凭据只由服务入口使用。
     * @param environment 启动时冻结的设备与模型环境。未提供时复制当前环境，显式空环境保持为空。
     * @return 不含服务凭据的新字典。保留 CUDA 设备顺序，不修改调用者或服务进程的环境。
     */"""
    child = dict(os.environ if environment is None else environment)
    child.pop(PRIORITY_KEY, None)
    child.pop(os.fsencode(PRIORITY_KEY), None)
    return child


def enable_child_subreaper():
    """接管协调器退出后的孤儿 worker；配置失败时拒绝启动，避免依赖容器 PID 1。"""
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    prctl.restype = ctypes.c_int
    if prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        error = ctypes.get_errno()
        raise OSError(error, "cannot enable child subreaper: " + os.strerror(error))


def wait_case(process, timeout):
    """有界等待但不回收组长，保留 PID/PGID 所有权直至整组清理完成。"""
    deadline = time.monotonic() + timeout
    while True:
        result = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if result is not None:
            return result.si_status if result.si_code == os.CLD_EXITED else -result.si_status
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(process.args, timeout)
        time.sleep(min(0.02, remaining))


class GroupCleanupTimeout(RuntimeError):
    """/** 隔离组到期仍未收齐退出状态。仅允许持有原进程的监督任务补收，禁止重发信号。 */"""

    def __init__(self, process):
        super().__init__(f"process group {process.pid} cleanup timed out")
        self.process = process  # 保留同一次启动的组长对象，供原监督任务核实归属，不按 PID 查找其他组。


def cleanup_process_group(process, timeout=5):
    """终止并回收该组所有后代；超时报错，不回收其他并发进程组的子进程。"""
    deadline = time.monotonic() + timeout
    try:
        # SIGKILL 对 SIGSTOP 中的 worker 同样生效；先杀整组，再回收组长。
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    wait_group_exit(process, deadline)


def wait_group_exit(process, deadline):
    """/**
     * 只收取已发终止信号的自有进程组退出状态。仅由原清理任务调用，不重新发信号或改变隔离结论。
     * @param process 独立会话组长。组长先退出后，尚未收取的子进程仍属于此进程组。
     * @param deadline 本次收取截止时刻，按单调时钟秒数计。逾期仍有子进程时报告回收超时。
     */"""
    try:
        process.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired as error:
        raise GroupCleanupTimeout(process) from error

    # 仅收取原组后代，不能使用 waitpid(-1) 抢走其他子进程的状态。
    while True:
        try:
            pid, _ = os.waitpid(-process.pid, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GroupCleanupTimeout(process)
            time.sleep(min(0.02, remaining))


@contextmanager
def isolated_process(command, **kwargs):
    """创建独立进程组；调用者须用 wait_case 保留组长 PID，退出时有界回收整组。"""
    enable_child_subreaper()
    kwargs["env"] = native_environment(kwargs.get("env"))
    process = subprocess.Popen(command, start_new_session=True, **kwargs)
    try:
        yield process
    finally:
        cleanup_process_group(process)
