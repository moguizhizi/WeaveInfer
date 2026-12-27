"""进程后端的启动参数和会话回执校验。实际排序、计时和资源预留由 C++ 协调器负责。"""

DEFAULT_POLICY = dict(policy="fcfs", lookahead=8, protection_ms=5000)
PRIORITY_KEY = "WEAVEINFER_PRIORITY_API_KEY"


def add_arguments(parser):
    """/** 为模型入口和独立 HTTP 服务注册同一组准入参数。 */"""
    parser.add_argument("--scheduling-policy", choices=("fcfs", "priority"), default=DEFAULT_POLICY["policy"],
                        help="等待请求的准入顺序，priority 模式下较小的整数优先")
    parser.add_argument("--admission-lookahead", type=int, default=DEFAULT_POLICY["lookahead"],
                        help="每轮首次受阻后最多再检查的请求数，0 禁止跳过")
    parser.add_argument("--waiting-protection-ms", type=int, default=DEFAULT_POLICY["protection_ms"],
                        help="累计等待保护阈值，单位毫秒")


def options(args):
    """/** 从命令行或模型配置提取会话参数，未指定时沿用默认值。 */"""
    return dict(scheduling_policy=getattr(args, "scheduling_policy", DEFAULT_POLICY["policy"]),
                admission_lookahead=getattr(args, "admission_lookahead", DEFAULT_POLICY["lookahead"]),
                waiting_protection_ms=getattr(args, "waiting_protection_ms", DEFAULT_POLICY["protection_ms"]))


def settings(scheduling_policy, admission_lookahead, waiting_protection_ms):
    """/** 校验显式配置，包括通过配置文件或 Python 接口绕过 argparse 的值。 */"""
    if scheduling_policy not in ("fcfs", "priority"):
        raise ValueError("--scheduling-policy must be fcfs or priority")
    if type(admission_lookahead) is not int or not 0 <= admission_lookahead <= 2147483647:
        raise ValueError("--admission-lookahead must be a nonnegative int32")
    if type(waiting_protection_ms) is not int or not 1 <= waiting_protection_ms <= 2147483647:
        raise ValueError("--waiting-protection-ms must be a positive int32")
    return dict(policy=scheduling_policy, lookahead=admission_lookahead, protection_ms=waiting_protection_ms)


def check_receipt(report, expected):
    """/** 核对副本实际启用的准入策略。未声明策略的旧程序只接受默认配置。 */"""
    if "admission_policy" not in report and expected == DEFAULT_POLICY:
        return
    actual = report.get("admission_policy")
    if (report.get("continuous_batching") != 1 or actual != expected or
            any(type(actual[key]) is not type(value) for key, value in expected.items())):
        raise RuntimeError("invalid admission policy receipt")
