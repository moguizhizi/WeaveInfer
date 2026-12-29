# 项目待办

状态整理日期：2026-11-28；实现梳理参照 `9849a51f`，各次服务器验收的具体 Git 提交待补充。先看下方状态表，点击编号定位详情，再展开原始需求、验收条件与证据。
**实现、验证、验收分开判断：有代码、有脚本、局部 PASS，均不等于整项验收成功。**

跨会话继续测试先读 [PD 测试交接记录](PD_TEST_HANDOFF.md)。其中保存部署快照、命令归档与接续方法；当前状态仍以本文件主表为准。

**2026-11-27 用户确认：本次 C++/CUDA 版本的编译与加载、protocol 41/41、Router 20/20、GPU IPC 24/24 均已通过。**
后续用户回传非 PD 基线 1/1，以及 TP1→TP1、Graph/Prefix 关闭的 pull、push 生成对照各 15/15 exact PASS。
同配置的 push、pull 取消与资源释放用例也分别回传 7/7 PASS、退出码 0。
随后 TP1→TP1、Graph 开启 / Prefix 关闭的 pull、push 也分别回传 15/15 exact PASS，D/对照服务实际 Graph 回放核查均通过，总退出码均为 0。
本次 TP1→TP1、Graph/Prefix 均开启的 pull、push 分别回传 15/15 exact PASS；D/对照 Graph 回放、P/对照前缀复用核查均通过，总退出码均为 0。
随后 Graph 关闭 / Prefix 开启的 pull、push 分别回传 15/15 exact PASS；实际 Eager 执行、P/对照前缀复用核查均通过，总退出码均为 0。
随后 GPU 1、3 的非 PD TP2 离线基线回传 15/15 PASS；两个 rank 的 NCCL 调用各增加 3864 次，录制与总退出码均为 0，已生成完整基线文件；该项不代表 TP2→TP2 PD exact 通过。
随后 P=[0,2]、D=[1,3] 的 TP2→TP2 pull 回传 15/15 exact PASS；P 两个 rank 的 NCCL 调用各增加 504 次，D 各增加 3864 次；D 完成 1008 个传输批次、1290338304 字节，生成与总退出码均为 0。
同部署的 TP2→TP2 push 随后回传 15/15 exact PASS；P 两个 rank 的 NCCL 调用各增加 504 次，D 各增加 3864 次；P 本轮完成 1008 个传输批次、1290338304 字节，生成与总退出码均为 0。
随后 GPU 1、3 的非 PD TP2 Graph 基线录制通过；两个 rank 的 Graph 捕获各增加 20 次、回放各增加 140 次、NCCL 调用各增加 4344 次，录制与总退出码均为 0，已保存对应离线基线；该项不代表同配置 PD exact 通过。
随后同四卡部署的 TP2→TP2 pull、D Graph 开启 / Prefix 关闭回传 15/15 exact PASS；P 两个 rank 的 NCCL 各增加 504 次，D 各增加 4368 次，D 各 rank 的 Graph 捕获增加 21 次、回放增加 161 次；D 本轮拉取 1008 批、1290338304 字节，生成与总退出码均为 0。
同配置 TP2→TP2 push 随后回传 15/15 exact PASS；P 两个 rank 的 NCCL 各增加 504 次，D 各增加 4368 次；D 各 rank 的 Graph 捕获增加 21 次（累计各 42 次）、回放增加 161 次；P 本轮推送 1008 批、1290338304 字节，生成与总退出码均为 0。
随后 GPU 1、3 的非 PD TP2、Graph/Prefix 均开启基线录制回传 15/15 PASS；两个 rank 各增加 Graph 捕获 20 次、回放 140 次、NCCL 调用 4344 次、前缀命中 9 次及复用 3456 Token。基线完整性检查通过，录制与总退出码均为 0；该项不代表同配置 PD exact 通过。
随后 P/D 均开启 Prefix、P Eager / D Graph 的 TP2→TP2 pull 回传 15/15 exact PASS；P 各 rank 的 NCCL 增加 504 次、原生前缀命中增加 2 次、复用增加 512 Token，另记录本轮请求 local_reused=2944；D 各 rank 的 NCCL 增加 4368 次、Graph 捕获增加 21 次、回放增加 161 次。D 本轮拉取 1008 批、1290338304 字节，生成及总退出码均为 0。
同配置 TP2→TP2 push 随后回传 15/15 exact PASS；P 各 rank 的 NCCL 增加 504 次、原生前缀命中增加 2 次、复用增加 768 Token，另记录本轮请求 local_reused=3328；D 各 rank 的 NCCL 增加 4368 次、Graph 捕获增加 21 次（累计各 42 次）、回放增加 161 次。P 本轮推送 1008 批、1290338304 字节，生成及总退出码均为 0。
随后 GPU 1、3 的非 PD TP2、Graph 关闭 / Prefix 开启基线录制回传 15/15 PASS；两个 rank 各增加 Eager Decode 140 次、NCCL 调用 3864 次、前缀命中 9 次及复用 3456 Token，Graph 捕获/回放增量均为 0。基线完整性与 P 保持不变核查通过，录制及总退出码均为 0；该项不代表同配置 PD exact 通过。
随后 TP2→TP2、Graph 关闭 / 双端 Prefix 开启的 pull 回传 15/15 exact PASS；P 各 rank 的 NCCL 增加 504 次、前缀命中增加 2 次、原生复用增加 512 Token，服务级本轮新请求 local_reused=1664；D 各 rank 的 Eager Decode 增加 161 次、NCCL 增加 3864 次。两端 Graph 捕获/回放增量均为 0，D 本轮拉取 1008 批、1290338304 字节，生成及总退出码均为 0。
同配置 TP2→TP2 push 随后回传 15/15 exact PASS；P 各 rank 的 NCCL 增加 504 次、前缀命中增加 2 次、原生复用增加 768 Token，服务级本轮新请求 local_reused=3584；D 各 rank 的 Eager Decode 增加 161 次、NCCL 增加 3864 次。两端 Graph 捕获/回放增量均为 0，P 本轮推送 1008 批、1290338304 字节，生成及总退出码均为 0。
以上各自约定范围均标记“验收成功”，直接列在 [PD 分离状态表](#pd-分离) 最前面；依据为用户服务器结果，本地未代跑。
当前重点：**原计划第 6 步的普通 TP1→TP1 基础矩阵已完成：Graph 关闭/开启 × Prefix 关闭/开启 × pull/push 共 8 种组合，各 15/15 exact PASS（PD-V06/V07/V10/V11/V12/V13/V14/V15）。第 7 步：非 PD TP2 离线基线（PD-V16）及 P=[0,2]、D=[1,3]、Graph/Prefix 关闭的 TP2→TP2 pull（PD-V17）、push（PD-V18）均已通过。Graph 开启 / Prefix 关闭的非 PD TP2 基线（PD-V19）及 D Graph 开启的 TP2→TP2 pull（PD-V20）、push（PD-V21）也已通过；Graph/Prefix 均开启的非 PD TP2 基线（PD-V22）及 P/D 均开启 Prefix、P Eager / D Graph 的 TP2→TP2 pull（PD-V23）、push（PD-V24）均已通过；TP2 Eager/Prefix 非 PD 基线（PD-V25）及对应 pull（PD-V26）、push（PD-V27）均已通过。至此当前 TP2→TP2 部署的 D Graph 开关 × 双端 Prefix 开关 × pull/push 共 8 种配置各 15/15 exact PASS，P 保持 Eager；普通 DP2×TP1 的 load、Graph/Prefix 关闭配置下 pull（PD-V29）与 push（PD-V31）均已通过；普通 DP2 Graph 基线（PD-V32）及 P Eager / D Graph、Prefix 关闭的 pull（PD-V33）与 push（PD-V34）均已通过；普通 DP2 Graph/Prefix 均开启的非 PD 基线（PD-V35）及双端 Prefix 开启、P Eager / D Graph 的 pull（PD-V36）、push（PD-V37）均已由用户确认全部 PASS。普通 DP2 Eager/Prefix 非 PD 基线（PD-V38）及对应 pull（PD-V39）、push（PD-V40）均已由用户确认全部 PASS；至此当前普通 DP2×TP1、load 部署的 D Graph 开关 × 双端 Prefix 开关 × pull/push 共 8 种配置全部通过，P 保持 Eager、回传关闭。Attention DP2/EP2→Attention DP2/EP2 的 load、Eager、Prefix 关闭 pull（PD-V45）与 push（PD-V46）均已通过；对应 D Graph 开启 / Prefix 关闭的 pull（PD-V48）与 push（PD-V49）也均已通过；Graph+Prefix 非 PD 基线（PD-V50）及双端 Prefix 开启的 pull（PD-V51）、push（PD-V52）均已通过，Eager/Prefix 非 PD 基线（PD-V53）也已通过，双端 Eager/Prefix pull（PD-V54）与 push（PD-V55）均已通过；至此 Attention DP2/EP2、load、P Eager 的 D Graph 开关 × 双端 Prefix 开关 × pull/push 八种基础配置全部验收成功。普通 TP1→TP2、Eager/Prefix 关闭的 pull（PD-V56）随后通过：15/15 exact PASS，分片配对、D 双 rank 执行、释放及拉取核查通过。同配置 push（PD-V57）也已通过：15/15 exact PASS，P 推送、双目标 rank、配对、释放及模型服务不变核查通过。反向 TP2→TP1 pull（PD-V58）修正设备分配后续验通过：15/15 exact PASS，双源 rank、分片合并、Eager、释放及 D 拉取核查通过；使用在线同配置普通 TP1 对照。同配置反向 push（PD-V59）随后通过：15/15 exact PASS，双源 rank、分片合并、Eager、释放及 P 推送核查通过。普通 TP1→TP2 与 TP2→TP1、Eager/Prefix 关闭的 pull/push 四种组合均已验收成功；混合部署 P Attention DP2/EP2 → D 普通 TP1、Eager/Prefix 关闭的 pull（PD-V60）随后通过：15/15 exact PASS，双源副本、连续到分页 KV、完成释放及 D 拉取核查通过；同配置 push（PD-V61）随后通过：15/15 exact PASS，双源副本、连续到分页 KV、完成释放、P 推送及模型服务不变核查通过。普通 TP1 → Attention DP2/EP2 pull（PD-V62）原报告 13/15 exact PASS、2 FAIL；2026-11-28 改为三级接受后，两条原生贪心对照已由 Top5 接受（PD-E02），历史运行核查已由用户回传 6/6 PASS、退出码 0（PD-E03），正式请求候选证据仍待补齐。同配置 push（PD-V63）已完成：独立运行核查 6/6 PASS、退出码 0（PD-E06），生成 13/15 exact PASS、两项缺候选证据，生成及总退出码 1；不再以贪心数值或逐层定位作为接受前置，其他配置、规模与策略继续单列待验。第 8 步 Graph/Prefix 关闭的 TP1→TP1 push、pull 各 7/7 已通过；普通 TP1→Attention DP2/EP2、Eager/Prefix 关闭的 pull/push 也已由用户回传各 7/7 PASS，子组及总退出码均为 0（PD-V64/V65）；新机普通 TP1→TP2、Eager/Prefix/回传关闭的 pull/push 随后各 7/7 PASS，运行与清理核查通过，总报告 8/8 PASS（PD-V72/V73）；反向 TP2→TP1 随后也各 7/7 PASS、子组退出码 0、总报告 8/8 PASS（PD-V74/V75），至此本机 TP1↔TP2 四组合共 28 项基础生命周期通过；随后普通 TP1→DP2×TP1、load 的 pull/push 各 11/11 PASS、子组退出码 0、总报告 8/8 PASS（PD-V76/V77），4 个配对/断连场景均覆盖 D 副本 0/1，非目标副本不变、KV 全归还。反向普通 DP2×TP1→TP1 的 pull/push 随后各 11/11 PASS、子组退出码 0、总报告 8/8 PASS（PD-V78/V79），双源副本实际 Prefill、隔离与释放核查通过。随后 Attention DP2/EP2→普通 TP1 的 pull/push 各 11/11 PASS、子组退出码 0、总报告 8/8 PASS（PD-V80/V81），双源实际 Prefill、共享 EP 组身份、请求释放及正常卸载检查通过。本机 V72～V81 十组合累计 94 项生命周期通过；随后 V82/V83 D Graph 各 11/11 生命周期及运行核查通过，共同收尾首次缺 D 正常卸载证据；最小入口修正后的 E09 已由用户回传 4/4 PASS，实际 Graph、正常卸载与进程清理通过，约定范围完成，历史 FAIL 原样保留。本机 V72～V83 十二组合累计 116 项生命周期通过；随后 V84/V85 普通 TP1→TP1、P Eager/D Graph 的 pull/push 各 7/7 PASS、子组退出码 0，总编排 8/8 PASS，Graph 实际执行、释放与正常卸载通过。随后 V86/V87 普通 TP1→TP2、P Eager/D Graph 的 pull/push 也各 7/7 PASS、子组退出码 0，总编排 8/8 PASS；双 rank Graph/NCCL、分片、传输方向及正常卸载检查通过。随后 V88/V89 反向 TP2→TP1、P Eager/D Graph 的 pull/push 也各 7/7 PASS、子组退出码 0，总编排 8/8 PASS；P 双 rank NCCL、源分片、D Graph、释放及正常卸载检查通过。随后 V90/V91 普通 TP1→DP2×TP1、load、P Eager/D Graph 的 pull/push 各 11/11 PASS、子组退出码 0、总编排 8/8 PASS；双目标副本覆盖、隔离、Graph 执行、释放及正常卸载检查通过，10 个进程无强杀或残留。随后 V92/V93 普通 DP2×TP1→TP1、load、P Eager/D Graph 的 pull/push 各 11/11 PASS、子组退出码 0、总编排 8/8 PASS；双源副本覆盖、实际 Prefill、隔离、D Graph、释放及正常卸载检查通过，10 个进程无强杀或残留。随后 V94/V95 普通 TP1→Attention DP2/EP2、load、P Eager/D Graph 的 pull/push 各 11/11 PASS、子组退出码 0、总编排 8/8 PASS；双目标副本覆盖、分页到连续 KV、共享 EP 组 Graph 复用及请求释放通过，正常卸载时 D 固定 KV/Graph 归零，9 个进程无强杀或残留。本机 V72～V95 二十四组合累计 224 项生命周期通过，E09 四项独立另计；此前列明的 108 项 Graph 扩展批次已全部完成，剩余 0 项，用户随后明确回传 V98/V99 普通 TP1→TP1、双端 Eager、P Prefix 开启/D Prefix 关闭的总报告 PASS 及 PD 验证 PASS，按既定 pull/push 各 9 项范围验收成功；该次未提供目录、逐项表、退出码及原始 runtime/shutdown。用户随后单独确认 V96/V97 P Prefix、D Graph 生命周期 PASS，按两方向各 9 项与共同收尾范围验收成功；已知原运行目录，未回传逐项表或原始运行日志。本机 V72～V99 二十八组合累计 260 项生命周期通过，V96～V99 四组合共 36 项均已完成；用户随后单独确认 V100 普通 TP1→TP2、P Prefix 开启/D Graph 的 pull 生命周期 PASS，按既定 9 项及运行/清理范围验收成功，本机 V72～V100 二十九组合累计 269 项。用户随后明确确认 V101 同配置 push 生命周期 PASS，按既定 9 项及运行/清理范围验收成功；V100/V101 两方向共 18 项完成，本机 V72～V101 三十组合累计 278 项。用户随后明确确认 V102 同拓扑 P Prefix/D Eager pull 生命周期 PASS，按既定 9 项及运行/清理范围验收成功；本机 V72～V102 三十一组合累计 287 项。用户随后明确确认 V103 同配置 push 生命周期 PASS，按既定 9 项及运行/清理范围验收成功；V102/V103 两方向共 18 项完成，本机 V72～V103 三十二组合累计 296 项。用户随后明确确认 V104 反向 TP2→TP1 P Prefix/D Graph pull 生命周期 PASS，按既定 9 项及运行/清理范围验收成功；本机 V72～V104 三十三组合累计 305 项。用户随后明确确认 V105 同配置 push 生命周期 PASS，按既定 9 项及运行/清理范围验收成功；V104/V105 两方向共 18 项完成，本机 V72～V105 三十四组合累计 314 项，完成不重跑；V106 双端 Eager pull 首次启动检查因 Address already in use 失败，原报告及退出码 1 保留；只读排障后用户明确回传续验总报告 PASS，按既定 9 项生命周期及运行/清理范围验收成功，本机 V72～V106 三十五组合累计 323 项，完成不重跑；用户随后明确确认 V107 同配置 push 生命周期 PASS，按既定 9 项及运行/清理范围验收成功；V106/V107 两方向共 18 项完成，本机 V72～V107 三十六组合累计 332 项，完成不重跑；V108 TP1→DP2×TP1 P Prefix/D Graph pull 首次启动检查因端口冲突失败、退出码 1，原失败保留；带监听/TCP 证据和端口等待的新目录续验随后由用户明确确认总报告 PASS，按既定 15 项生命周期及运行/清理范围验收成功，本机 V72～V108 三十七组合累计 347 项，完成不重跑；用户随后明确确认 V109 同配置 push 生命周期 PASS，按既定 15 项及运行/清理范围验收成功；V108/V109 两方向共 30 项完成，本机 V72～V109 三十八组合累计 362 项，已交付的本批用例完成不重跑；其他 Prefix 配置、并发/在途取消和真实超时等范围仍待展开。其他配置、并发/在途取消、超时、回传、压力、故障及性能仍待验。Attention DP/EP 前缀缓存一致性仍失败。**
第 7 步的普通 DP2×TP1 非 PD 离线基线（PD-V28）已由用户回传通过：正式 `load` 调度、Graph/Prefix 关闭，15/15 录制用例 PASS，GPU 1、3 的两个副本各增加 70 次 Eager Decode，基线完整性与 P 保持不变核查通过，录制及总退出码均为 0。该项不代表 DP 的 PD exact 或负载策略全量验收。
第 7 步普通 DP 的配对缺口已补入正式 C++ 路径：按实际分片传输边筛选候选，再选副本并绑定本次交接；调度预留不提前分配 D 的 KV。用户服务器已完成新核心构建；35 个配对控制用例（PD-V30）补齐测试输入后复验 35/35 PASS、退出码 0，首次缺字段失败保留为历史。随后 P=[0,2]、D=[1,3] 的 DP2×TP1→DP2×TP1、load、pull、Graph/Prefix/回传关闭（PD-V29）回传 15/15 exact PASS；两端各副本承接请求数均为 [11,10]，D 的 Eager Decode 增量为 [81,80]，D 本轮拉取 504 批、1290338304 字节；配对与实际执行核查通过，生成与总退出码均为 0。本机仅 0↔1、2↔3 支持 P2P，本次核查确认请求只走对应可达配对。
配对修复后的既有回归已由用户回传：protocol 41/41、Router 20/20 全部 PASS，两项退出码均为 0（PD-V02/PD-V03）。上述控制回归与 PD-V29 的真实模型 pull 分别记录验收。同配置普通 DP push（PD-V31）随后由用户回传 15/15 exact PASS；修正核查脚本的角色条件后，对原始快照离线复核 PASS、退出码 0：双方请求分配均为 [10,11]，各 21 次交接均完成并释放，D 的 Eager Decode 增量为 [80,81]，P 推送 504 批、1290338304 字节。原始脚本误报的 FAIL 保留。普通 DP2×TP1、Graph 开启 / Prefix 关闭的非 PD 基线（PD-V32）随后由用户回传 15/15 录制 PASS；两个副本各新增捕获 10 次、回放 70 次，基线完整性与 P 保持不变核查通过，录制及总退出码均为 0。随后普通 DP2、P Eager / D Graph、Prefix 关闭的 pull（PD-V33）由用户回传 15/15 exact PASS；两端请求分配均为 [11,10]，D 捕获增量 [11,10]、回放增量 [81,80]，P 捕获/回放增量均为 0，D 拉取 504 批、1290338304 字节，生成及总退出码均为 0。同配置 push（PD-V34）随后回传 15/15 exact PASS；两端请求分配均为 [10,11]，D 捕获增量 [10,11]、回放增量 [80,81]，P 捕获/回放增量均为 0，P 推送 504 批、1290338304 字节；配对、完成释放及实际执行核查通过，生成及总退出码均为 0。普通 DP2 Graph+Prefix 非 PD 基线（PD-V35）随后由用户明确确认“已经全部pass”，按约定的录制与运行核查范围验收；详细运行目录与计数尚未回传。随后用户明确确认 PD-V36“全部pass”，按双端 Prefix 开启、P Eager / D Graph 的普通 DP2 pull 约定范围验收：15 个 exact 用例及双副本前缀复用、Graph、配对、完成释放和实际拉取核查；详细运行目录与计数尚未回传。同配置 push（PD-V37）随后由用户明确确认“全部pass了”，按约定的 15 个 exact 用例及双副本前缀复用、D Graph、配对、完成释放、P 端实际推送与服务保持不变核查验收；详细运行目录与计数尚未回传。普通 DP2×TP1、Graph 关闭 / Prefix 开启的非 PD 基线（PD-V38）随后由用户明确确认“全部pass”，按约定的 15 个录制用例及双副本 Eager/前缀复用、Graph 关闭、基线完整性和 P/Router 不变核查验收；详细运行目录与计数尚未回传。随后同配置普通 DP pull（PD-V39）由用户明确确认“全部pass”，按约定的 15 个 exact 用例及双副本前缀复用、D Eager、Graph 关闭、配对、完成释放、D 端实际拉取和 P/Router 不变核查验收；详细运行目录与计数尚未回传。同配置普通 DP push（PD-V40）随后由用户明确确认“全部pass”，按约定的 15 个 exact 用例及双副本前缀复用、D Eager、两端 Graph 关闭、配对、完成释放、P 端实际推送与服务保持不变核查验收；详细运行目录与计数尚未回传。当前普通 DP2×TP1、load 的基础八种配置全部通过；异构 TP、Attention DP/EP、其他规模与策略、回传及压力/性能继续保留待验。
迁移前的 PASS 与构建失败记录保留为历史证据；当前基础验证和生成验收状态以本次 C++/CUDA 版本确认结果为准。
GGUF 的两项兼容补丁已随 `986b9685` 回退；表格不再将它们列为当前已实现。
2026-11-27 曾尝试按上游提交替换两个 GGUF 文件，因不构成完整依赖版本升级已撤销；
随后按用户确认，完整同步 FastLLM 上游 `e33b3cb7` 的 GGUF 组件（全部 7 个文件），
在第三方目录外新增版本清单与完整性校验，并保留 FT 自有 CPU 算子的三处指令集条件修正。
当前完整版本与静态检查已接入，服务器构建、GGUF 及模型回归仍待验收；此前四项 PASS 不覆盖本次升级。

状态口径：

- **实现**：未实现 / 部分实现 / 已接入 / 已实现 / 已回退 / 待核对。已接入只说明已有路径，完整要求仍待验证。
- **验证**：待验证 / 待复验 / 部分通过 / 未通过 / 已通过 / 待核对。待核对表示证据不足，不能据此断言没有运行。
- **验收**：未验收 / 部分验收 / 未通过 / 验收成功。部分验收表示列明的范围已通过、整项仍有剩余验证；该条目全部约定范围通过后标记“验收成功”。
- 表格括号内注明适用范围；旧版、局部或模拟结果不能替代当前版本的真实模型/GPU 验收。
- 更新事项时在主表维护当前状态，详情保存验收范围、证据与历史，不另建当前状态入口；历史报告、FAIL 与原始证据不改写。

**当前问题（2026-11-28 规则更新后）**：原 PD-V62 为 13/15 exact PASS；原生完整生成的两条贪心对照已按用户新规则在 Top5 级接受，exact 差异保留为 WARNING，见 PD-E02。历史运行核查已通过（PD-E03），正式 PD 请求及基线的候选证据仍待补齐，重点为原采样用例；跨后端 RNG 不同不能用来直接接受原采样差异。同配置 push（PD-V63）也已完成，运行核查 6/6 PASS（PD-E06）、生成 13/15 exact PASS；采样第 4 个和并发 4 第 7 个 Token 分歧，缺候选仍未通过。两方向分歧位置相同不等于逐请求输出已证实一致。用户随后要求第 7 步先暂停；离线对照、候选补证与扩展矩阵暂不执行，4 个生成 case 保持待验。保留全部历史报告，详见 [PD-V62](#pd-v62) 与 [PD-V63](#pd-v63)。

## 状态总览

### PD 分离

**当前执行安排（2026-11-29 用户换机）**：环境与拓扑采集已回传（PD-E07）：4×V100，GPU0/1/2 相互 P2P 读写 OK，GPU3 与其余卡均 TNS，无 NVLink；默认 nvcc 13.0 不支持 SM70。工具链补查后，四个原生目标已由用户回传编译 PASS、退出码 0（PD-V66）；新产物位于本轮独立结果目录的 build 下。V67 新扩展加载与 V68 protocol 41/41 均已由用户回传 PASS，按各自范围验收成功；本轮使用 Python 标准库，无需先安装服务依赖。GPU0/1（PD-V69）、GPU0/2（PD-V70）与 GPU1/2（PD-V71）的真实 IPC 均已由用户回传各 24/24 全部通过，本轮三组共 72/72 PASS；V71 总退出码 0、stderr 为空，三组不重跑。用户已授权第 8 步在当前拓扑可验证的范围继续验证，硬件受限配置留待后续。PD-E08 依赖补齐并修正协调器检查后，用户已回传 10/10 PASS（新目录 20261129T031952Z_pd_e08_dependency_recheck_a5973ea1），部署前核查约定范围验收成功；本次未单独贴出退出码和 stderr，不声称已核对这两份文件。原 7 PASS/3 FAIL、退出码 1 的历史报告保留。普通 TP1→TP2、P=GPU0/D=GPU1/2 的第 8 步生命周期随后已由用户回传 pull/push 各 7/7 PASS（PD-V72/V73），8/8 编排核查全部 PASS，含模型就绪、双 rank 通信、传输方向、释放与进程清理。本组验收成功，不重跑；反向 P=GPU1/2 普通 TP2→D=GPU0 普通 TP1 的 PD-V74/V75 随后也由用户回传 pull/push 各 7/7 PASS、两个子组退出码 0，总报告 8/8 PASS，运行与清理核查通过。至此本机 Eager/Prefix/回传关闭的 TP1↔TP2 四种生命周期组合共 28 项约定范围验收成功；随后普通 TP1→普通 DP2×TP1、load 的 V76/V77 已由用户回传 pull/push 各 11/11 PASS、子组退出码 0、总报告 8/8 PASS，双目标副本覆盖、非目标副本状态不变、KV 全归还、传输方向和进程清理均通过；本机已完成上述六组合共 50 项生命周期。本轮总退出码文件未单独贴出，验收依据为用户完整 PASS 报告。反向 P=GPU1/2 普通 DP2×TP1→D=GPU0 普通 TP1 的 V78/V79 随后也由用户回传 pull/push 各 11/11 PASS、子组退出码 0、总报告 8/8 PASS：四个配对/断连场景覆盖两个 P 源副本，需计算场景实际 Prefill、未选中 P 不变、KV 全归还，传输方向与清理核查通过。本机 V72～V79 八组合累计 72 项生命周期按各自范围验收成功；本次总退出码文件未单独贴出。随后 PD-V80/V81：P=GPU1/2 Attention DP2/EP2→D=GPU0 普通 TP1 的 pull/push 已由用户回传各 11/11 PASS、子组退出码 0、总报告 8/8 PASS。四个配对/断连场景均覆盖双源副本，需计算场景实际 Prefill、共享 EP 组身份、请求释放、传输方向与正常卸载检查通过。本机 V72～V81 十组合累计 94 项生命周期按各自范围验收成功；本次总退出码文件和 shutdown 原文未单独贴出。PD-V82/V83 随后已回传：P Eager/D Graph、Prefix/回传关闭的 pull/push 各 11/11 PASS、子组退出码 0，双源覆盖、Graph 实际捕获/回放及请求释放通过；两个 runtime 均 PASS。总报告 7 PASS/1 FAIL，唯一失败为 process_cleanup 缺少唯一 D 正常卸载证据。用户随后回传总退出码 1、P/D 各 143、外层 cleanup forced/remaining 为空，D 原生日志为空、shutdown.json 为 0 个；与 SIGTERM→SystemExit→普通 TP 异常回收机制吻合。已在正式 PD Python 入口作最小修正：仅已排空的 SIGTERM 延后传播，先正常关闭模型上下文再保留 143；异常及未排空仍沿用原路径。第 8 步 PD-E09 首次补验已回传启动检查 FAIL：服务器合并 sk 后 Git 提交变化，旧命令仍要求与 E08 完全一致；cleanup 的 pids/forced/remaining 均为空，模型服务和请求未启动。随后按实际代码差异、已审查 sk 版本与修复摘要核查的新目录续验已由用户回传 4/4 PASS（20261129T054318Z_pd_e09_shutdown_retry_fa1d8d0b）：1 次 pull 生成 8 Token，D Graph 捕获 1/回放 8/Eager 0，D 正常卸载记录 PASS、KV/Graph 工作区归零，cleanup 无强杀或残留。E09 验收成功；V82/V83 以原 22 项及本次共同收尾补验组合收尾，原总 FAIL 和 22 项 PASS 均保留，不重跑。本机 V72～V83 十二组合累计 116 项生命周期通过，E09 的 4 项另计。随后 PD-V84/V85 已由用户回传 PASS（20261129T060055Z_pd_v84_v85_tp1_tp1_graph_lifecycle_a224a00c）：普通 TP1→TP1、P=GPU1 Eager/D=GPU0 Graph、Prefix/回传关闭，pull/push 各 7/7 PASS、两个子组退出码 0，总报告 8/8 PASS。两次断连各 Graph 捕获 1/回放 3/warmup 1/Eager 0、重试 0；请求与 KV/Graph 释放、运行方向及正常卸载检查通过，cleanup 的 8 个 PID 无强杀、无残留。随后 PD-V86/V87 已由用户回传 PASS（20261129T071003Z_pd_v86_v87_tp1_tp2_graph_lifecycle_c205a32b）：P=GPU0 TP1 Eager、D=GPU1/2 TP2 Graph，pull/push 各 7/7 PASS、子组退出码 0，总编排 8/8 PASS；断连各捕获 1/回放 3/Eager 0/重试 0，双 rank Graph/NCCL、分片、释放和正常卸载检查通过，cleanup 的 9 个 PID 无强杀或残留。本次总退出码、原始 runtime 和 shutdown 文件未单独贴出，按完整 PASS 报告与子组/清理证据验收。随后 PD-V88/V89 已由用户回传 PASS（20261129T072923Z_pd_v88_v89_tp2_tp1_graph_lifecycle_b5743ad7）：P=GPU1/2 TP2 Eager、D=GPU0 TP1 Graph，pull/push 各 7/7 PASS、子组退出码 0，总编排 8/8 PASS；断连各捕获 1/回放 3/Eager 0/重试 0，P 双 rank NCCL、分片、释放和正常卸载检查通过，cleanup 的 9 个 PID 无强杀或残留。本次总退出码、原始 runtime 和 shutdown 文件未单独贴出，按完整 PASS 报告与子组/清理证据验收。随后 PD-V90/V91 已由用户回传 PASS（20261129T074400Z_pd_v90_v91_tp1_dp2_graph_lifecycle_2a5a1a96）：P=GPU0 TP1 Eager、D=GPU1/2 两个独立 TP1 Graph 副本，load、Prefix/回传关闭；pull/push 各 11/11 PASS、子组退出码 0、总编排 8/8 PASS。四个配对/断连场景均覆盖 D 副本 0/1，非目标副本不变，四次断连各捕获 1/回放 3/warmup 1/Eager 0/重试 0；KV/Graph 释放、传输方向和正常卸载检查通过，cleanup 的 10 个 PID 无强杀或残留。本次总退出码、原始 runtime、shutdown 和服务退出码未单独贴出，按用户完整 PASS 报告与子组/清理证据验收。随后 PD-V92/V93 已由用户回传 PASS（20261129T081610Z_pd_v92_v93_dp2_tp1_graph_lifecycle_fec5f05c）：P=GPU1/2 普通 DP2×TP1 Eager、load，D=GPU0 TP1 Graph，Prefix/回传关闭；pull/push 各 11/11 PASS、子组退出码 0、总编排 8/8 PASS。四个配对/断连场景均覆盖 P 副本 0/1，双源实际 Prefill、未选中 P 不变、KV/Graph 释放通过；四次断连各捕获 1/回放 3/warmup 1/Eager 0/重试 0。传输方向和正常卸载检查通过，cleanup 的 10 个 PID 无强杀或残留；总退出码、原始 runtime、shutdown 和服务退出码未单独贴出，按用户完整 PASS 报告与子组/清理证据验收。随后 PD-V94/V95 已由用户回传 PASS（20261129T083834Z_pd_v94_v95_tp1_ep2_graph_lifecycle_29e26e97）：P=GPU0 TP1 Eager、D=GPU1/2 Attention DP2/EP2 Graph，load、Prefix/回传关闭；pull/push 各 11/11 PASS、子组退出码 0、总编排 8/8 PASS。四个配对/断连场景均覆盖 D 副本 0/1；每方向 P Prefill 6 次、双目标各 3 次。共享 EP 组 Graph 的 pull 捕获/回放增量为 1/6，push 为 0/6，Eager 增量均为 0；两方向各传输 96 批、3145728 字节，分别由 D 拉取、P 推送。请求占用与传输预算逐项归还，Attention 固定 KV/Graph 按模型保留并复用；已贴 D 正常卸载原文证明两个 rank 的请求、固定 KV/Graph 工作区及计数归零。cleanup 的 9 个 PID 无强杀或残留；本次总退出码、P shutdown 与服务退出码原文未单独贴出，依据用户完整 PASS 报告及已贴原始 runtime、D shutdown 验收，不编造未读原文。本机 V72～V95 累计 224 项生命周期通过，108 项 Graph 扩展批次已全部完成、剩余 0 项；用户随后明确回传第 8 步 PD-V98/V99 TP1→TP1 P Prefix/D Eager 生命周期总报告 PASS 及 PD 验证 PASS；按既定 P=GPU1、D=GPU0、双端 Eager、仅 P Prefix 开启、回传关闭、固定 257 Token 的 pull/push 各 9 项与共同收尾范围验收成功。该次仅有 PASS 标题，运行目录、逐项表、退出码及原始 runtime/shutdown 未提供，不编造计数或日志。用户随后单独回传 V96/V97 P Prefix 生命周期 PASS，按既定 P Eager/Prefix 开启、D Graph/Prefix 关闭、pull/push 各 9 项与共同收尾范围验收成功；原目录为 20261129T085628Z_pd_v96_v97_tp1_prefix_lifecycle_b0f2100c，本次未提供逐项表、退出码或原始 runtime/shutdown。本机 V72～V99 明确确认累计为 260 项，V96～V99 四组合共 36 项均已完成；用户随后明确回传 V100 TP1→TP2 P Prefix pull 生命周期 PASS，按既定 9 项及运行/正常卸载范围验收成功。本次仅有 PASS 标题，未提供目录、逐项表、退出码及原始运行日志；用户随后明确回传 V101 同配置 push 生命周期 PASS，按既定 9 项及运行/正常卸载范围验收成功；该次也仅有 PASS 标题，未提供目录、逐项表、退出码及原始运行日志。用户随后明确回传 V102 TP1→TP2 P Prefix/D Eager pull 生命周期 PASS，按既定 9 项及运行/正常卸载范围验收成功；该次仅有 PASS 标题，未提供目录、逐项表、退出码及原始运行日志。用户随后明确回传 V103 同配置 push 生命周期 PASS，按既定 9 项及运行/正常卸载范围验收成功；该次也仅有 PASS 标题，未提供目录、逐项表、退出码及原始运行日志。用户随后明确回传 V104 反向 TP2→TP1 P Prefix pull 生命周期 PASS，按既定 P=GPU1/2 TP2 Eager/Prefix 开启、D=GPU0 TP1 Graph/Prefix 关闭、回传关闭的 9 项及运行/正常卸载范围验收成功；该次仅有 PASS 标题，未提供目录、逐项表、退出码及原始运行日志。用户随后明确回传 V105 同配置 push 生命周期 PASS，按既定 9 项及运行/正常卸载范围验收成功；该次也仅有 PASS 标题，未提供目录、逐项表、退出码及原始运行日志。本机 V72～V105 累计 314 项，E09 四项独立另计，完成不重跑。V106 已由用户回传启动检查失败（20261129T101857Z_pd_v106_tp2_tp1_prefix_eager_pull_fd5f6dc6）：preflight 为 OSError: [Errno 98] Address already in use，process_cleanup PASS，编排报告 2/5，未启动本轮模型服务或执行 9 项生命周期，pull 子报告不存在。随后用户回传只读诊断（20261129T103132Z_pd_v106_port_diag_9c504e17）：原退出码 1，traceback 确认 E08 idle 的普通 bind 失败；原监听快照没有四个测试端口、GPU jobs 为空，cleanup 三项列表为空；当前四端口监听/TCP 状态与 GPU 查询均退出 0 且为空，V105/V106 测试及监护 PID 已不存在或不可读。无法追认当时具体端口或 TIME_WAIT；随后提供原 runner 不变、后台最多等待端口 120 秒后重新完整检查的新目录续验命令。用户随后明确回传“第8步 PD-V106 TP2→TP1 P Prefix/D Eager pull 生命周期: PASS”，按既定 9 项及运行/清理范围验收成功，本机 V72～V106 累计 323 项；本次仅有 PASS 标题，未回传续验目录、逐项表、退出码及原始 runtime/shutdown，不编造原文，原启动失败及退出码 1 保留。用户随后执行 V107 旧启动命令，因选中 V106 原失败目录而在来源核查阶段退出，尚未创建本次 V107 运行目录或启动测试；随后交付限定读取 V106 续验目录并保留报告、退出码、运行/清理及摘要检查的完整更正命令。用户随后明确回传“第8步 PD-V107 TP2→TP1 P Prefix/D Eager push 生命周期: PASS”，按既定 9 项及运行/清理范围验收成功，本机 V72～V107 累计 332 项，E09 独立另计；本次仅有 PASS 标题，未回传运行目录、逐项表、退出码或原始 runtime/shutdown，不编造原文。V106/V107 两方向共 18 项完成，原失败及来源选择错误历史保留，完成不重跑。V108 随后回传失败目录 20261129T105945Z_pd_v108_tp1_dp2_prefix_pull_c7718fdd、总退出码 1：preflight 为 Address already in use，process_cleanup PASS，仅完成 2/5 项编排，15 项生命周期未执行。核对发现此前已交付的 V108/V109 旧启动命令未同步 V106/V107 后补的端口等待；仍立即执行四端口普通 bind 检查，具体占用端口及状态尚未取得。已准备保留原 V108 runner 的新目录续验：后台记录具体端口及 TCP 原始状态，有监听则停止启动，无监听但不可绑定则限时等待，之后仍做完整 preflight；原失败不覆盖。用户随后明确回传“第8步 PD-V108 TP1→DP2×TP1 P Prefix pull 生命周期: PASS”，按既定 15 项及运行/清理范围验收成功，本机 V72～V108 累计 347 项，E09 独立另计；本次仅有 PASS 标题，未回传续验目录、逐项表、退出码或原始运行日志，不编造原文，原失败及退出码 1 保留。V109 更正命令改为读取 V108 retry 并复用相同启动保护；此前执行旧命令选中原失败目录的来源核查退出历史保留。用户随后明确回传“第8步 PD-V109 TP1→DP2×TP1 P Prefix push 生命周期: PASS”，按既定 15 项及运行/清理范围验收成功，本机 V72～V109 累计 362 项，E09 独立另计；本次仅有 PASS 标题，未回传运行目录、逐项表、退出码或原始日志，不编造原文。V108/V109 两方向共 30 项完成，本批已交付用例全部通过，不扩大为第 8 步整体完成；其他 Prefix 配置、并发/在途取消、真实超时仍待展开。E09 回传未单独贴出总退出码、P 卸载及 P/D 退出码原文，按完整 PASS 报告及已贴证据记录，不编造原文。GPU3 不参与跨卡 PD 传输。旧服务器的 UUID、PID、服务快照及 build 缓存不能直接用于新机部署；旧验收与原始证据保留。第 7 步继续暂停，V62/V63 合计 4 个生成 case 待验；2026-11-28 第 8 步 PD-V64/V65 各 7/7 PASS 的约定范围已完成，不重复提交旧命令。新机编译、PD 扩展加载、protocol、GPU0/1/2 三组 IPC 及 TP1↔TP2 基础生命周期约定范围已通过；Attention 反向 Eager 生命周期也已通过；其他执行配置、并发/在途取消与真实超时仍待验。

**PD-V01～PD-V40 的各自约定范围已验收成功；PD-V31 的原始核查脚本 FAIL 保留，PD-V32/V35/V38 仅为非 PD 基线验收，PD-V35～V40 来源为用户明确确认全部 PASS。** PD- 编号行是功能事项；已有通过范围的标记“部分验收”，剩余范围列在“下一步”。
2026-11-28 服务器重装后，四个原生目标重新编译成功（PD-V41）；随后用户确认 protocol 41 个用例全部 PASS（PD-V42），原生扩展已能执行该组检查，具体加载路径与摘要待报告归档。用户回传新环境四卡两两 NV2、P2P 读写全部 OK，旧机器跨组不可达限制不再适用于新环境；环境检查时无服务监听。Attention 副本证据修正的 9 个回归用例已由用户回传全部 PASS、退出码 0（PD-V43）。Attention DP2/EP2、load、Eager、Prefix 关闭的非 PD 基线随后通过：15 个录制用例全部 PASS，双 rank 的 Eager Decode 各增加 70，归档完整，生成与总退出码均为 0（PD-V44）。同配置 Attention DP2/EP2→Attention DP2/EP2 的 pull 对照随后通过（PD-V45）：15/15 exact PASS，两端副本请求数均为 [11,10]，D 的 Eager Decode 增量为 [81,80]，D 拉取 504 批、1271660544 字节；配对、执行与释放核查通过，生成及总退出码均为 0。同配置 push 随后通过（PD-V46）：15/15 exact PASS，两端副本请求数均为 [10,11]，P 的 Eager Decode 增量为 [0,0]、D 为 [80,81]，P 推送 504 批、1271660544 字节；配对、执行与释放核查通过，生成及总退出码均为 0。Attention DP2/EP2、Graph 开启 / Prefix 关闭的非 PD 基线已通过（PD-V47）：15/15 录制 PASS，双 rank 各捕获 +1、回放 +140，归档完整且 P 不变。同配置 pull / D Graph 对照也已通过（PD-V48）：15/15 exact PASS，D 双 rank 捕获各 +1、回放各 +160，两端副本请求数均为 [11,10]，D 拉取 504 批、1271660544 字节，生成及总退出码均为 0；原端口编排失败证据保留。同配置 push / D Graph 对照随后通过（PD-V49）：15/15 exact PASS，两端副本请求数均为 [10,11]；D 双 rank 各复用已有 1 次捕获，新增捕获均为 0、回放各 +161、Eager Decode 增量均为 0；P 推送 504 批、1271660544 字节，生成及总退出码均为 0。Attention DP2/EP2 Graph+Prefix 非 PD 基线（PD-V50）随后通过：15/15 录制 PASS，两个 rank 各捕获 +1、回放 +140、Eager Decode +0，前缀命中增加 [9,7]、复用 Token 增加 [2190,1674]；归档完整、P/PD Router 不变，生成及总退出码均为 0；本项不代表 PD exact 已通过。同配置双端 Prefix 开启的 pull（PD-V51）随后通过：15/15 exact PASS，两端副本请求数均为 [11,10]，P 原生前缀命中增量 [9,6]、复用 Token 增量 [2190,1163]，另列请求级 local_reused [2045,1023]；D 双 rank 捕获各 +1、回放各 +161，D 拉取 504 批、1271660544 字节，生成及总退出码均为 0。此前验收保留为 2026-11-27 环境的结论，不要求因此重跑全部矩阵；当前 Attention DP2/EP2、load、Prefix 关闭的 D Graph 开关 × pull/push 共四种配置已通过，双端 Prefix 开启 / D Graph 的 pull 也已通过；同配置 push（PD-V52）随后通过：15/15 exact PASS，P/D 请求数均为 [10,11]；P 前缀命中增量 [7,8]、原生复用 Token 增量 [2182,2199]、请求级 local_reused 各 1534；D 各复用 1 次已有捕获、回放各 +161，P 推送 504 批、1271660544 字节，生成与总退出码 0、模型服务保持不变。至此 Attention 基础矩阵六种 PD 配置通过。随后 Eager/Prefix 非 PD 基线（PD-V53）回传 15/15 录制 PASS：双 rank 的 Eager Decode 各 +70、捕获/回放增量均 0，前缀命中增加 [9,7]、复用 Token 增加 [2190,1674]；归档完整、P/PD Router 不变，生成及总退出码均 0。随后双端 Eager/Prefix pull（PD-V54）回传 15/15 exact PASS：两端请求数均 [11,10]；P 前缀命中增加 [9,7]、原生复用 Token 增加 [2710,2182]，请求级 local_reused [2045,1534]；D Eager Decode 增量 [81,80]，两端捕获/回放增量 0，D 拉取 504 批、1271660544 字节，P 不重启，生成与总退出码 0。随后同配置 push（PD-V55）由用户回传 15/15 exact PASS：两端请求数均 [10,11]；P 前缀命中增加 [8,8]、原生复用 Token 增加 [2704,2199]，请求级 local_reused [2045,1534]；D Eager Decode 增量 [80,81]，两端捕获/回放增量 0，P 推送 504 批、1271660544 字节，模型服务保持不变，生成与总退出码 0。当前 Attention 基础矩阵 8/8 配置验收成功；普通 TP1→TP2、Eager/Prefix 关闭的 pull（PD-V56）续验随后通过：15/15 exact PASS，双端各 21 次请求，D 两个 rank 的 Eager Decode 各 +161、NCCL 各 +3864，D 拉取 1008 批、1290338304 字节，生成及总退出码均为 0。同配置 push（PD-V57）随后由用户回传 15/15 exact PASS：双端各 21 次请求，P rank 0 的 NCCL +504、Eager Decode +0，D 双 rank 的 NCCL 各 +3864、Eager Decode 各 +161，P 推送 1008 批、1290338304 字节；配对、释放及模型服务不变核查通过，生成与总退出码均 0。反向 TP2→TP1 pull（PD-V58）随后由用户回传续验成功：15/15 exact PASS；P 双 rank 的 NCCL 各 +504，D 的 Eager Decode +161、完整 TP1 对照 +140；三端各 21 次请求，D 拉取 1008 批、1290338304 字节，配对、释放、在线对照配置一致及 Router 不变核查通过，生成与总退出码均为 0。原 GPU 分配错误导致的启动失败保留为历史。同配置反向 push（PD-V59）随后由用户回传 15/15 exact PASS：P 双 rank 的 NCCL 各 +504、Eager Decode 各 +0；D Eager Decode +161、完整 TP1 对照 +140；三端各 21 次请求，P 推送 1008 批、1290338304 字节，配对、合并、释放、在线对照配置一致及模型服务不变核查通过，生成与总退出码均为 0。至此普通 TP1→TP2 与 TP2→TP1、Eager/Prefix 关闭的 pull/push 共四种组合全部验收成功；普通模式与 Attention DP/EP 混合部署及其他配置、规模与策略仍单独待验。
“验证状态”的通过结论只适用于括号中列明的检查或用例。
**测试步骤号沿用[原 13 步计划](../docs/pd_disaggregation/TESTING.md#测试步骤编号)**：第 6 步为生成正确性，第 7 步为并行模式组合，第 8 步为取消与资源释放。`PD-Vxx` 是验收对象编号，不是步骤号；PD-V06/V07、PD-V10/V11、PD-V12/V13 和 PD-V14/V15 对应第 6 步的不同配置，PD-V08/V09 对应第 8 步的两个组合。提前执行第 8 步不代表第 6、7 步的其余范围已经完成。

**执行说明要求（2026-11-29 用户明确）**：后续每次执行测试或给出服务器命令前，先说明“原计划第几步、步骤名称、本轮子项与范围”，并列明对应 PD-V 编号（如已分配）。换机后的基础复验也沿用原步骤号；换机后的真实 GPU IPC 复验属于第 4 步，不能因包含传输取消/释放用例而称为第 8 步。

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| [PD-E07](#pd-e07) | 2026-11-29 新服务器环境、任务与拓扑核查 | 已完成（Python 后台采集，用户服务器回传） | 已通过（仅信息采集；各查询退出码 0，GPU 空闲且 PD 端口未监听；默认 CUDA 13.0 与 SM70 不兼容，Python 依赖缺失已识别） | 验收成功 | 本次快照完成；CUDA 12.6 工具链已确认，GPU0/1/2 三组实际 IPC 已通过 V69～V71；模型运行另验 |
| [PD-E08](#pd-e08) | 第 8 步启动准备：部署前核查 | 已完成（依赖补齐、按产物职责修正检查；用户服务器执行） | 已通过（2026-11-29 用户回传新报告 10/10 PASS，目录及元信息齐；退出码文件未单独贴出） | 验收成功 | 本范围完成，不重跑；启动新机 TP1→TP2 服务后继续第 8 步生命周期，原 FAIL 保留 |
| [PD-E09](#pd-e09) | 第 8 步 V82/V83 收尾：SIGTERM 排空后正常卸载补验 | 已修正（Python PD 入口；已推送 sk） | 已通过（2026-11-29 用户回传续验 4/4 PASS；8 Token，D Graph 捕获 1/回放 8/Eager 0，正常卸载及进程清理通过） | 验收成功 | 本项完成，不重跑；原 Git 检查 FAIL 保留，总退出码与 P 卸载原文本次未单独贴出；其余配置另验 |
| [PD-E10](#pd-e10) | 第 8 步主动断连后的 HTTP 错误日志处理 | 未修改 | 待验证（V82/V83 四条断连后出现 InterruptedError→BrokenPipe 日志；资源释放用例已 PASS） | 未验收 | 单独讨论预期断连的日志处理，本轮不扩大修正范围；不将日志噪声当作 Graph 计算失败 |
| [PD-V66](#pd-v66) | 第 1 步新服务器：四个原生目标编译（2026-11-29） | 复用既有 C++/CUDA 目标 | 已通过（用户回传四目标编译及产物存在性 PASS，阶段 artifacts，退出码 0） | 验收成功 | 构建已结束，不重跑；新产物加载、protocol 及三组 IPC 已通过 V67～V71；模型执行器运行另验 |
| [PD-V67](#pd-v67) | 第 1 步新服务器：V66 原生 PD 扩展加载 | 复用正式 C++ 扩展与 Python 加载入口 | 已通过（2026-11-29 用户回传 native_load PASS；新扩展路径、摘要、ABI 与 CUDA12 Runtime 已核对） | 验收成功 | 本项完成，不重跑；运行目录与退出码文件待归档，不扩展为模型执行器或 GPU 验收 |
| [PD-V68](#pd-v68) | 第 2 步新服务器：protocol 41 个控制与映射用例 | 复用既有正式 C++ 测试入口；Python 标准库编排 | 已通过（2026-11-29 用户回传总汇总 PASS、protocol 41/41 PASS 及全部用例表） | 验收成功 | 本项完成，不重跑；运行目录与退出码文件待归档，继续新机模型服务准备 |
| [PD-V69](#pd-v69) | 第 4 步新服务器：GPU0/1 真实 IPC 24 个用例 | 复用正式 C++ 传输后端与既有 IPC 测试；Python 后台编排 | 已通过（2026-11-29 用户回传总报告 PASS、24/24 全部 PASS） | 验收成功 | 本组完成，不重跑；运行目录与退出码文件待归档；三组卡对均已完成，模型运行另验 |
| [PD-V70](#pd-v70) | 第 4 步新服务器：GPU0/2 真实 IPC 24 个用例 | 复用既有 C++/CUDA 后端与 IPC 测试 | 已通过（2026-11-29 用户回传总报告 PASS、24/24 全部 PASS） | 验收成功 | 本组完成，不重跑；运行目录与退出码文件待归档；三组卡对均已完成，模型运行另验 |
| [PD-V71](#pd-v71) | 第 4 步新服务器：GPU1/2 真实 IPC 24 个用例 | 复用既有 C++/CUDA 后端与 IPC 测试 | 已通过（2026-11-29 用户回传 24/24 PASS，总退出码 0，stderr 为空） | 验收成功 | 本轮三组卡对全部完成，不重跑；准备新机模型服务，再继续第 8 步未覆盖配置 |
| [PD-V72](#pd-v72) | 第 8 步取消与资源释放：普通 TP1→TP2、pull、Eager/Prefix/回传关闭 | 已接入（正式 C++/CUDA 生命周期；Python 编排与核查） | 已通过（2026-11-29 用户回传 pull 7/7 PASS；模型就绪、双 rank 通信、D 拉取及释放核查通过） | 验收成功 | 本组合完成，不重跑；反向 TP2→TP1 已通过 V74/V75，TP1↔DP2×TP1 两方向已通过 V76～V79 |
| [PD-V73](#pd-v73) | 第 8 步取消与资源释放：普通 TP1→TP2、push、Eager/Prefix/回传关闭 | 已接入（正式 C++/CUDA 生命周期；Python 编排与核查） | 已通过（2026-11-29 用户回传 push 7/7 PASS；P 推送、双 rank 通信、释放及本轮进程清理通过，总报告 8/8 PASS） | 验收成功 | 本组合完成，不重跑；反向 TP2→TP1 已通过 V74/V75；此轮退出码文件未单独贴出 |
| [PD-V74](#pd-v74) | 第 8 步取消与资源释放：普通 TP2→TP1、pull、Eager/Prefix/回传关闭 | 已接入（正式 C++/CUDA 生命周期；Python 编排与核查） | 已通过（2026-11-29 用户回传 pull 7/7 PASS、子组退出码 0；P 双 rank NCCL、D 单 rank Eager、D 拉取与释放核查通过） | 验收成功 | 本组合完成，不重跑；与 V75 共用总报告 8/8 PASS，TP1→DP2×TP1 多副本生命周期已通过 V76/V77 |
| [PD-V75](#pd-v75) | 第 8 步取消与资源释放：普通 TP2→TP1、push、Eager/Prefix/回传关闭 | 已接入（正式 C++/CUDA 生命周期；Python 编排与核查） | 已通过（2026-11-29 用户回传 push 7/7 PASS、子组退出码 0；P 推送、双源 rank/单目标 rank 执行、释放及进程清理通过，总报告 8/8 PASS） | 验收成功 | 本组合完成，不重跑；TP1↔TP2 基础四组合共 28 项通过，其他第 8 步范围继续独立待验 |
| [PD-V76](#pd-v76) | 第 8 步取消与资源释放：普通 TP1→DP2×TP1、load、pull、Eager/Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；4 个配对/断连场景均覆盖 D 副本 0/1，非目标副本不变、KV 全归还、D 拉取核查通过） | 验收成功 | 本组合完成，不重跑；反向普通 DP2×TP1→TP1 已通过 V78/V79 |
| [PD-V77](#pd-v77) | 第 8 步取消与资源释放：普通 TP1→DP2×TP1、load、push、Eager/Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；双副本覆盖、非目标副本不变、KV 全归还、P 推送及进程清理通过，总报告 8/8 PASS） | 验收成功 | 与 V76 共 22 项生命周期通过；并发/在途取消、超时等另验，总退出码文件本次未单独贴出 |
| [PD-V78](#pd-v78) | 第 8 步取消与资源释放：普通 DP2×TP1→TP1、load、pull、Eager/Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；四场景覆盖 P 副本 0/1，需计算场景实际 Prefill、未选中 P 不变、KV 全归还和 D 拉取核查通过） | 验收成功 | 本组合完成，不重跑；Attention DP2/EP2→普通 TP1 随后已通过 V80/V81 |
| [PD-V79](#pd-v79) | 第 8 步取消与资源释放：普通 DP2×TP1→TP1、load、push、Eager/Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；双源副本、实际 Prefill、P 推送、KV 释放和进程清理通过，总报告 8/8 PASS） | 验收成功 | 与 V78 共 22 项通过；本机 V72～V79 八组合累计 72 项生命周期通过，其余范围独立待验 |
| [PD-V80](#pd-v80) | 第 8 步取消与资源释放：Attention DP2/EP2→普通 TP1、load、pull、Eager/Prefix/回传关闭 | 已接入（C++/CUDA 正式路径；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；四场景覆盖 P 副本 0/1，实际 Prefill、共享 EP 组身份、请求释放及 D 拉取核查通过） | 验收成功 | 本组合完成，不重跑；D Graph 的 V82/V83 已结合 E09 正常停机补验收尾 |
| [PD-V81](#pd-v81) | 第 8 步取消与资源释放：Attention DP2/EP2→普通 TP1、load、push、Eager/Prefix/回传关闭 | 已接入（C++/CUDA 正式路径；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；P 推送、双源 Prefill、请求释放、EP 正常卸载及本轮进程清理通过，总报告 8/8 PASS） | 验收成功 | 与 V80 共 22 项通过，本机 V72～V81 累计 94 项；总退出码文件与 shutdown 原文本次未单独贴出 |
| [PD-V82](#pd-v82) | 第 8 步取消与资源释放：Attention DP2/EP2→普通 TP1、load、pull、P Eager/D Graph、Prefix/回传关闭 | 已接入（C++/CUDA 正式路径；Python 入口停机修正） | 已通过（原 11/11 生命周期、子组退出码 0、runtime PASS；2026-11-29 E09 同拓扑共同收尾补验 4/4 PASS） | 验收成功 | 原用例与独立正常卸载补验组合收尾；原总 FAIL/退出码 1 保留，未重跑整组；其他配置及并发/在途取消另验 |
| [PD-V83](#pd-v83) | 第 8 步取消与资源释放：Attention DP2/EP2→普通 TP1、load、push、P Eager/D Graph、Prefix/回传关闭 | 已接入（C++/CUDA 正式路径；Python 入口停机修正） | 已通过（原 11/11 生命周期、子组退出码 0、runtime PASS；2026-11-29 E09 同拓扑共同收尾补验 4/4 PASS） | 验收成功 | 原用例与独立正常卸载补验组合收尾；原总 FAIL/退出码 1 保留，未重跑整组；其他配置及并发/在途取消另验 |
| [PD-V84](#pd-v84) | 第 8 步取消与资源释放：普通 TP1→TP1、pull、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 入口与测试编排） | 已通过（2026-11-29 用户回传 7/7 PASS、子组退出码 0；断连 Graph 捕获 1/回放 3/Eager 0，D 拉取/P 未推送、请求释放通过） | 验收成功 | 本组合完成，不重跑；两方向共 14 项、总编排 8/8 PASS；后续 TP1→TP2 D Graph 已由 V86/V87 验收成功 |
| [PD-V85](#pd-v85) | 第 8 步取消与资源释放：普通 TP1→TP1、push、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 入口与测试编排） | 已通过（2026-11-29 用户回传 7/7 PASS、子组退出码 0；断连 Graph 捕获 1/回放 3/Eager 0，P 推送/D 未拉取、正常卸载及进程清理通过） | 验收成功 | 本组合完成，不重跑；两方向共 14 项、总编排 8/8 PASS；后续 TP1→TP2 D Graph 已由 V86/V87 验收成功 |
| [PD-V86](#pd-v86) | 第 8 步取消与资源释放：普通 TP1→TP2、pull、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 7/7 PASS、子组退出码 0；双 rank Graph/NCCL、分片、D 拉取及释放检查通过；断连捕获 1/回放 3/Eager 0） | 验收成功 | 本组合完成，不重跑；P=GPU0、D=GPU1/2；两方向共 14 项、总编排 8/8 PASS，原始 runtime 统计本次未单独贴出 |
| [PD-V87](#pd-v87) | 第 8 步取消与资源释放：普通 TP1→TP2、push、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 7/7 PASS、子组退出码 0；P 推送、双 rank Graph/NCCL、KV 释放及正常卸载检查通过；9 个进程无强杀/残留） | 验收成功 | 本组总编排 8/8 PASS，完成后不重跑；反向 TP2→TP1 D Graph 已由 V88/V89 验收成功；总退出码及 shutdown 原文未单独贴出 |
| [PD-V88](#pd-v88) | 第 8 步取消与资源释放：普通 TP2→TP1、pull、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 7/7 PASS、子组退出码 0；P 双 rank NCCL、源分片、D 拉取及释放检查通过；断连 Graph 捕获 1/回放 3/Eager 0） | 验收成功 | P=GPU1/2、D=GPU0，本组合完成，不重跑；两方向共 14 项、总编排 8/8 PASS；runtime 原始统计未单独贴出 |
| [PD-V89](#pd-v89) | 第 8 步取消与资源释放：普通 TP2→TP1、push、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 7/7 PASS、子组退出码 0；P 推送、双源 rank 释放、D Graph 与正常卸载检查通过；9 个进程无强杀/残留） | 验收成功 | 与 V88 同组，共 14 项生命周期；总退出码及 shutdown 原文未单独贴出；后续进度见 V90/V91 与 PD-28 |
| [PD-V90](#pd-v90) | 第 8 步取消与资源释放：普通 TP1→DP2×TP1、load、pull、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；四个配对/断连场景覆盖 D 副本 0/1，隔离、Graph、释放及 D 拉取检查通过） | 验收成功 | P=GPU0，D=GPU1/2 两个独立 TP1 副本；同组总编排 8/8 PASS，实际 Graph、正常卸载及清理通过；依据用户回传报告登记 |
| [PD-V91](#pd-v91) | 第 8 步取消与资源释放：普通 TP1→DP2×TP1、load、push、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；P 推送、双目标副本 Graph/隔离/释放及正常卸载检查通过；10 个进程无强杀/残留） | 验收成功 | 与 V90 同组，共 22 项生命周期；总退出码及 shutdown 原文未单独贴出；后续进度见 V92/V93 与 PD-28 |
| [PD-V92](#pd-v92) | 第 8 步取消与资源释放：普通 DP2×TP1→TP1、load、pull、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；四个配对/断连场景覆盖 P 副本 0/1，实际 Prefill/隔离、D Graph/释放及 D 拉取检查通过） | 验收成功 | P=GPU1/2 两个独立 TP1 副本，D=GPU0；同组总编排 8/8 PASS；依据用户回传报告登记，本组合完成不重跑 |
| [PD-V93](#pd-v93) | 第 8 步取消与资源释放：普通 DP2×TP1→TP1、load、push、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；P 推送、双源副本覆盖/隔离、D Graph/释放及正常卸载检查通过；10 个进程无强杀/残留） | 验收成功 | 与 V92 同组共 22 项生命周期；总退出码及 shutdown 原文未单独贴出；后续进度见 V94/V95 与 PD-28 |
| [PD-V94](#pd-v94) | 第 8 步取消与资源释放：普通 TP1→Attention DP2/EP2、load、pull、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；双目标覆盖、分页到连续 KV、D 拉取、共享 EP 组 Graph 执行/复用及请求释放通过） | 验收成功 | P=GPU0，D=GPU1/2；共享组 Graph 捕获 +1/回放 +6/Eager +0；同组编排 8/8 PASS，正常卸载见 V95；按用户服务器报告登记，完成不重跑 |
| [PD-V95](#pd-v95) | 第 8 步取消与资源释放：普通 TP1→Attention DP2/EP2、load、push、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；P 推送、双目标覆盖、共享 Graph 复用及正常卸载通过；9 个进程无强杀/残留） | 验收成功 | Graph 捕获 +0/回放 +6/Eager +0；D 两 rank 固定 KV/Graph 正常卸载归零；本机 V72～V95 累计 224 项生命周期，108 项 Graph 扩展批次全部完成；第 8 步其他场景仍待验 |
| [PD-V96](#pd-v96) | 第 8 步取消与资源释放：普通 TP1→TP1、pull、P Eager/Prefix 开启、D Graph/Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户单独确认 V96/V97 总报告 PASS；按既定 pull 9 项与共同收尾范围登记） | 验收成功 | 原目录 20261129T085628Z_pd_v96_v97_tp1_prefix_lifecycle_b0f2100c；依据为用户确认，未回传逐项表、退出码及原始 runtime/shutdown，不编造实测值；完成不重跑 |
| [PD-V97](#pd-v97) | 第 8 步取消与资源释放：普通 TP1→TP1、push、P Eager/Prefix 开启、D Graph/Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确确认同组 PASS；按既定 push 9 项与共同收尾范围登记） | 验收成功 | 与 V96 共 18 项；加上 V98/V99 的 D Eager 两方向 18 项，本机 V72～V99 累计 260 项；依据为用户确认而非代理实跑，完成不重跑 |
| [PD-V98](#pd-v98) | 第 8 步取消与资源释放：普通 TP1→TP1、pull、双端 Eager、P Prefix 开启/D Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传 V98/V99 总报告 PASS 及 PD 验证 PASS；按既定每方向 9 项的范围确认） | 验收成功 | P=GPU1、D=GPU0，固定 257 Token；缓存命中、取消后保留复用、Eager/传输/释放及正常卸载；本次目录、逐项表、退出码及 runtime/shutdown 原文未提供 |
| [PD-V99](#pd-v99) | 第 8 步取消与资源释放：普通 TP1→TP1、push、双端 Eager、P Prefix 开启/D Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确确认同组 PASS；按既定 push 9 项与共同收尾范围登记） | 验收成功 | 与 V98 共 18 项；V96/V97 随后也由用户单独确认，本机 V72～V99 累计 260 项；依据为用户确认而非代理实跑，完成不重跑 |
| [PD-V100](#pd-v100) | 第 8 步取消与资源释放：普通 TP1→TP2、pull、P Eager/Prefix 开启、D Graph 开启/Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传本项总报告 PASS；按既定 9 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU0、D=GPU1/2；本机 V72～V100 累计 269 项，E09 独立另计；未回传目录、逐项表、退出码及原始运行日志；完成不重跑；V101～V105 已确认通过，V106 续验已确认通过；V107 也已确认通过；V108 续验已确认通过；V109 也已确认通过，本批完成 |
| [PD-V101](#pd-v101) | 第 8 步取消与资源释放：普通 TP1→TP2、push、P Eager/Prefix 开启、D Graph 开启/Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传本项总报告 PASS；按既定 9 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU0、D=GPU1/2；V100/V101 两方向共 18 项完成，本机 V72～V101 累计 278 项，E09 独立另计；未回传目录、逐项表、退出码及原始运行日志；完成不重跑；V102～V105 已确认通过，V106 续验已确认通过；V107 也已确认通过；V108 续验已确认通过；V109 也已确认通过，本批完成 |
| [PD-V102](#pd-v102) | 第 8 步取消与资源释放：普通 TP1→TP2、pull、双端 Eager、P Prefix 开启/D Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传本项总报告 PASS；按既定 9 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU0、D=GPU1/2；本机 V72～V102 累计 287 项，E09 独立另计；未回传目录、逐项表、退出码及原始运行日志；完成不重跑；V103～V105 已确认通过，V106 续验已确认通过；V107 也已确认通过；V108 续验已确认通过；V109 也已确认通过，本批完成 |
| [PD-V103](#pd-v103) | 第 8 步取消与资源释放：普通 TP1→TP2、push、双端 Eager、P Prefix 开启/D Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传本项总报告 PASS；按既定 9 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU0、D=GPU1/2；V102/V103 两方向共 18 项完成，本机 V72～V103 累计 296 项，E09 独立另计；未回传目录、逐项表、退出码及原始运行日志；完成不重跑；V104/V105 已确认通过，V106 续验已确认通过；V107 也已确认通过；V108 续验已确认通过；V109 也已确认通过，本批完成 |
| [PD-V104](#pd-v104) | 第 8 步取消与资源释放：普通 TP2→TP1、pull、P Eager/Prefix 开启、D Graph 开启/Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传本项总报告 PASS；按既定 9 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU1/2、D=GPU0；本机 V72～V104 累计 305 项，E09 独立另计；未回传目录、逐项表、退出码及原始运行日志；完成不重跑；V105 已确认通过，V106 续验已确认通过；V107 也已确认通过；V108 续验已确认通过；V109 也已确认通过，本批完成 |
| [PD-V105](#pd-v105) | 第 8 步取消与资源释放：普通 TP2→TP1、push、P Eager/Prefix 开启、D Graph 开启/Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传本项总报告 PASS；按既定 9 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU1/2、D=GPU0；V104/V105 两方向共 18 项完成，本机 V72～V105 累计 314 项，E09 独立另计；随后只读诊断补充目录 20261129T101449Z_pd_v105_tp2_tp1_prefix_push_1dc25fa0、退出码 0；逐项表与原始运行日志未贴出；完成不重跑，V106 续验已确认通过，V107 也已确认通过；V108 续验已确认通过；V109 也已确认通过，本批完成 |
| [PD-V106](#pd-v106) | 第 8 步取消与资源释放：普通 TP2→TP1、pull、双端 Eager、P Prefix 开启/D Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传续验总报告 PASS；按既定 9 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU1/2、D=GPU0；本机 V72～V106 累计 323 项，E09 独立另计；原启动失败及退出码 1 保留；本次未贴续验目录、逐项表、退出码或原始运行日志；完成不重跑；V107 更正来源后也已由用户确认通过，两方向共 18 项完成；V108 续验已确认通过；V109 也已确认通过，本批完成 |
| [PD-V107](#pd-v107) | 第 8 步取消与资源释放：普通 TP2→TP1、push、双端 Eager、P Prefix 开启/D Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传本项总报告 PASS；按既定 9 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU1/2、D=GPU0；V106/V107 两方向共 18 项完成，本机 V72～V107 累计 332 项，E09 独立另计；本次未贴运行目录、逐项表、退出码及原始运行日志；原来源核查退出记录保留，完成不重跑；V108 续验已确认通过；V109 也已确认通过，本批完成 |
| [PD-V108](#pd-v108) | 第 8 步取消与资源释放：普通 TP1→DP2×TP1、load、pull、P Eager/Prefix 开启、D Graph/Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传续验总报告 PASS；按既定 15 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU0、D=GPU1/2 两个独立 TP1 副本；本机 V72～V108 累计 347 项，E09 独立另计；原端口启动失败及退出码 1 保留；本次未贴续验目录、逐项表、退出码及原始运行日志；完成不重跑；V109 同配置 push 也已由用户确认通过，两方向共 30 项完成 |
| [PD-V109](#pd-v109) | 第 8 步取消与资源释放：普通 TP1→DP2×TP1、load、push、P Eager/Prefix 开启、D Graph/Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传本项总报告 PASS；按既定 15 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU0、D=GPU1/2 两个独立 TP1 副本；V108/V109 两方向共 30 项完成，本机 V72～V109 累计 362 项，E09 独立另计；本次未贴运行目录、逐项表、退出码及原始运行日志；来源核查退出历史保留，完成不重跑；本批完成，第 8 步其他范围仍待验 |
| [PD-V41](#pd-v41) | 第 1 步新环境：四个原生目标编译（2026-11-28） | 已实现（C++/CUDA；Python 扩展绑定） | 已通过（用户回传四个目标编译完成及产物列表） | 验收成功 | 新环境 protocol 已通过（PD-V42）、拓扑已核对；模型运行另验 |
| [PD-V42](#pd-v42) | 第 2 步新环境：协议与逻辑映射（protocol，2026-11-28） | 已实现（C++ 核心；Python 测试） | 已通过（用户明确确认 41 个用例全部 PASS；详细报告未回传） | 验收成功 | 拓扑已核对；继续第 7 步 Attention DP/EP 基线，证据修正另列 PD-V43 |
| [PD-V43](#pd-v43) | 第 7 步准备：Attention 副本证据与基线配置回归 | 已修正（C++ 输出副本/组证据；Python 基线适配及 9 个控制用例） | 已通过（用户回传 9/9 PASS、退出码 0；错误 rank/device 拒绝且原生命令提交数为 0，归档区分 TP 与 EP 规模） | 验收成功 | 对应非 PD 基线已通过（PD-V44）；继续真实 PD 模型与传输验证 |
| [PD-V44](#pd-v44) | 第 7 步准备：Attention DP2/EP2 非 PD 离线基线，load、Eager、Prefix 关闭 | 已接入（C++ 调度与 EP 协调、CUDA 模型计算；Python 启动、录制与证据核查） | 已通过（2026-11-28 用户回传 15/15 录制 PASS；双 rank Eager Decode 各增加 70，归档完整，生成及总退出码 0） | 验收成功 | 本基线已用于 PD-V45 pull 与 PD-V46 push 对照；Graph 开启另录同配置基线，基线录制与 PD exact 分别验收 |
| [PD-V45](#pd-v45) | 第 7 步并行组合：Attention DP2/EP2→Attention DP2/EP2、load、pull、Graph/Prefix 关闭 | 已接入（C++ 调度/EP 协调与交接，CUDA 模型/IPC；Python 后台编排及核查命令） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双副本、配对、Eager、释放及 D 拉取增量核查通过；生成及总退出码 0） | 验收成功 | 本组合及同配置 push（PD-V46）均完成；其余配置、回传及性能另验 |
| [PD-V46](#pd-v46) | 第 7 步并行组合：Attention DP2/EP2→Attention DP2/EP2、load、push、Graph/Prefix 关闭 | 已接入（C++ 调度/EP 协调与交接，CUDA 模型/IPC；Python 后台编排及证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双副本、配对、Eager、释放及 P 推送增量核查通过；生成及总退出码 0） | 验收成功 | 本组合及 Graph 非 PD 基线（PD-V47）完成；继续对应 Graph pull/push 对照 |
| [PD-V47](#pd-v47) | 第 7 步准备：Attention DP2/EP2 非 PD 离线基线，load、Graph 开启、Prefix 关闭 | 已接入（C++ 调度/EP 协调、CUDA Graph 模型计算；Python 后台录制与证据核查命令） | 已通过（2026-11-28 用户回传 15/15 录制 PASS；双 rank 各捕获 +1、回放 +140，归档完整、P 不变；生成及总退出码 0） | 验收成功 | 已用于 PD-V48 pull 与 PD-V49 push 对照；Router 旧登记根治仍见 PD-34 |
| [PD-V48](#pd-v48) | 第 7 步并行组合：Attention DP2/EP2→Attention DP2/EP2、load、pull、D Graph 开启、Prefix 关闭 | 已接入（C++ 调度/EP 协调与交接，CUDA 模型/Graph/IPC；Python 后台编排与证据核查命令） | 已通过（2026-11-28 用户回传重试结果：15/15 exact PASS；双副本、配对、Graph、释放及 D 拉取增量核查通过；生成及总退出码 0） | 验收成功 | 原编排 FAIL 保留；同配置 push 已通过（PD-V49）；Prefix 开启及其他组合另验 |
| [PD-V49](#pd-v49) | 第 7 步并行组合：Attention DP2/EP2→Attention DP2/EP2、load、push、D Graph 开启、Prefix 关闭 | 已接入（C++ 调度/EP 协调与交接，CUDA 模型/Graph/IPC；Python 后台编排与证据核查命令） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双副本、配对、Graph 复用/回放、释放及 P 推送增量核查通过；生成及总退出码 0） | 验收成功 | Prefix 关闭的 Eager/Graph × pull/push 四种配置均通过；Prefix 开启、其他并行组合、回传与性能另验 |
| [PD-V50](#pd-v50) | 第 7 步准备：Attention DP2/EP2 非 PD 离线基线，load、Graph/Prefix 均开启 | 已接入（C++ 调度/EP 协调，CUDA Graph 与前缀缓存；Python 后台编排及历史记录核查） | 已通过（2026-11-28 用户回传重试：15/15 录制 PASS；双 rank Graph/前缀复用、归档完整和 P/PD Router 不变核查通过，生成及总退出码 0） | 验收成功 | 首次编排 FAIL 保留；PD-V51 pull 与 PD-V52 push 已使用本基线通过；本基线不替代 PD exact 或既有前缀一致性验收 |
| [PD-V51](#pd-v51) | 第 7 步并行组合：Attention DP2/EP2→Attention DP2/EP2、load、pull、P Eager / D Graph、双端 Prefix 开启 | 已接入（C++ 调度/EP 协调与前缀复用，CUDA Graph/IPC；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双副本复用、D Graph、配对、释放及 D 拉取核查通过，生成及总退出码 0） | 验收成功 | 同配置 push 已单列 PD-V52 通过；本组合不关闭既有 Attention 前缀一致性问题 |
| [PD-V52](#pd-v52) | 第 7 步并行组合：Attention DP2/EP2→Attention DP2/EP2、load、push、P Eager / D Graph、双端 Prefix 开启 | 已接入（C++ 调度/EP 协调与前缀复用，CUDA Graph/IPC；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双副本复用、D Graph、配对、释放、P 推送及模型服务不变核查通过，生成及总退出码 0） | 验收成功 | Eager/Prefix 基线与 pull/push 已分别通过 PD-V53/V54/V55；本组合不关闭既有 Attention 前缀一致性问题 |
| [PD-V53](#pd-v53) | 第 7 步准备：Attention DP2/EP2 非 PD 离线基线，load、Graph 关闭 / Prefix 开启 | 已接入（C++ 调度/EP 协调及前缀缓存，CUDA Eager；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传 15/15 录制 PASS；双 rank Eager/前缀复用、归档及 P/PD Router 不变核查通过，生成及总退出码 0） | 验收成功 | 已用于 PD-V54 pull 与 PD-V55 push 对照通过；本项仅为该配置非 PD 基线验收 |
| [PD-V54](#pd-v54) | 第 7 步并行组合：Attention DP2/EP2→Attention DP2/EP2、load、pull、双端 Eager / Prefix 开启 | 已接入（C++ 调度/EP 协调与前缀复用，CUDA Eager/IPC；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双副本复用、Eager、配对、释放、D 拉取及 P 不重启核查通过，生成及总退出码 0） | 验收成功 | 同配置 PD-V55 push 已通过；当前 Attention 基础矩阵 8/8 配置验收成功，其他并行组合及既有前缀一致性问题独立待验 |
| [PD-V55](#pd-v55) | 第 7 步并行组合：Attention DP2/EP2→Attention DP2/EP2、load、push、双端 Eager / Prefix 开启 | 已接入（C++ 调度/EP 协调与前缀复用，CUDA Eager/IPC；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双副本复用、Eager、配对、释放、P 推送及模型服务不变核查通过，生成及总退出码 0） | 验收成功 | 本配置完成，Attention 基础矩阵 8/8 配置通过；普通 TP1→TP2 pull 已单列 PD-V56 验收，其他并行范围独立待验 |
| [PD-V56](#pd-v56) | 第 7 步并行组合：普通 TP1→TP2、pull、双端 Eager / Prefix 关闭 | 已接入（C++ 调度/分片映射与资源管理，CUDA Eager/IPC；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传续验 15/15 exact PASS；分片配对、D 双 rank Eager/NCCL、释放与实际拉取核查通过，生成及总退出码 0） | 验收成功 | 原冷启动配置 FAIL 保留；同配置 push 已单列 PD-V57 验收成功；反向同配置 pull/push 见 PD-V58/V59，混合部署另验；本次沿用已加载的服务版本 |
| [PD-V57](#pd-v57) | 第 7 步并行组合：普通 TP1→TP2、push、双端 Eager / Prefix 关闭 | 已接入（C++ 调度/分片映射与资源管理，CUDA Eager/IPC；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；分片配对、D 双 rank Eager/NCCL、完成释放、P 推送及模型服务不变核查通过，生成及总退出码 0） | 验收成功 | 本项完成；反向同配置 pull/push 已通过 PD-V58/V59；不包含其他执行配置或混合部署 |
| [PD-V58](#pd-v58) | 第 7 步并行组合：普通 TP2→TP1、pull、双端 Eager / Prefix 关闭 | 已接入（C++ 调度/分片映射与资源管理，CUDA Eager/IPC；Python 编排，设备选择已修正） | 已通过（2026-11-28 用户回传续验 15/15 exact PASS；在线 TP1 对照、双源 rank、分片合并、Eager、释放及 D 拉取核查通过，生成及总退出码 0；原启动失败保留） | 验收成功 | 本项完成；同配置反向 push（PD-V59）也已通过，不扩大为其他配置或第 7 步整体验收 |
| [PD-V59](#pd-v59) | 第 7 步并行组合：普通 TP2→TP1、push、双端 Eager / Prefix 关闭 | 已接入（C++/CUDA 正式路径；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；在线 TP1 对照、双源 rank、分片合并、Eager、释放、P 推送及模型服务不变核查通过，生成及总退出码 0） | 验收成功 | 本项完成；TP1→TP2 与 TP2→TP1 的 Eager/Prefix 关闭 pull/push 四种组合均通过，下一项混合部署 pull 见 PD-V60；其他配置/规模与策略分别待验 |
| [PD-V60](#pd-v60) | 第 7 步混合部署：P Attention DP2/EP2 → D 普通 TP1、pull、Eager / Prefix 关闭 | 已接入（C++ 调度/协议/布局适配、CUDA 计算与 IPC；Python 后台编排及证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双源副本、连续到分页 KV、Eager、完成释放及 D 拉取核查通过，生成及总退出码 0） | 验收成功 | 本项完成；P=[0,2]、D=[3]、完整 TP1=[1]，D/full/8001 不变；同配置 push 另列 PD-V61，其他混合方向/配置待验 |
| [PD-V61](#pd-v61) | 第 7 步混合部署：P Attention DP2/EP2 → D 普通 TP1、push、Eager / Prefix 关闭 | 已接入（C++/CUDA 正式路径；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双源副本、连续到分页 KV、Eager、完成释放、P 推送及模型服务不变核查通过，生成及总退出码 0） | 验收成功 | 本方向 pull/push 均通过；下一项反向普通 TP1 → Attention DP2/EP2 pull/push 见 PD-V62/V63，其他配置/规模待验 |
| [PD-V62](#pd-v62) | 第 7 步混合部署：P 普通 TP1 → D Attention DP2/EP2、pull、Eager / Prefix 关闭 | 已接入（既有 C++/CUDA 正式路径；Python 三级接受规则） | 部分通过（原 13/15 exact PASS；原生贪心对照 Top5 接受见 PD-E02；历史运行核查 6/6 PASS、退出码 0，见 PD-E03） | 未验收 | 按用户要求暂停第 7 步后续测试与补证；已通过的运行核查不重跑；PD-E05 已确认两项未决正式请求的 actual/reference 均无候选证据，不能完成三级判定；保留待验，候选接口及构建扩展已撤回 |
| [PD-E02](#pd-e02) | V62 两条原生贪心候选证据按新规则重判 | 已完成（Python 离线重判，用户回传证据） | 已通过（2/2 Top5 接受；exact WARNING、near-tie SKIP；退出码 0） | 验收成功 | 保留原报告；不替代采样、原 PD 请求候选或 KV/运行核查 |
| [PD-E03](#pd-e03) | V62 原始运行快照的独立运行核查 | 已完成（Python 离线核查，原 C++/CUDA 服务证据） | 已通过（2026-11-28 用户回传 6/6 PASS、退出码 0；21 次交接完成释放，D 副本请求 [11,10]，D 拉取 504 批/1271660544 字节） | 验收成功 | 本范围完成，不重复启动；生成接受、当前服务状态及 KV 内容逐元素一致性另验 |
| [PD-E04](#pd-e04) | 历史候选接口的 Python 回归（相关功能已撤回） | 已撤回（代理纠正超范围实现，仅保留历史证据） | 历史版本 67/67 Python PASS；未编译、未运行 GPU | 已撤回 | 不作为当前功能或验收结论；候选接口、配套检查和后台构建工具已删除 |
| [PD-E05](#pd-e05) | 第 7 步续测前任务、恢复身份与已有证据核查 | 已完成（Python 只读核查；用户服务器回传） | 已通过（2026-11-28 用户回传 6/6 PASS、退出码 0；当时无未结束任务，Router/P/D/full 健康空闲且身份一致） | 验收成功 | 仅本次快照；两项未决正式请求双侧均无候选，生成未验收；不重复执行本次核查 |
| [PD-V63](#pd-v63) | 第 7 步混合部署：P 普通 TP1 → D Attention DP2/EP2、push、Eager / Prefix 关闭 | 已接入（既有 C++/CUDA 正式路径；结果目录内 Python 测试辅助文件） | 部分通过（2026-11-28 用户回传生成 13/15 exact PASS、两项缺候选 FAIL；运行核查 6/6 PASS 见 PD-E06；生成及总退出码 1） | 部分验收 | 按用户要求暂停第 7 步后续测试与补证；本轮已结束，临时进程清理 PASS；采样第 4 个、并发 4 第 7 个 Token 分歧待补证据，不重复启动 |
| [PD-E06](#pd-e06) | V63 push 的独立运行核查 | 已完成（C++/CUDA 服务证据；Python 核查，用户服务器回传） | 已通过（6/6 PASS、退出码 0；21 次请求完成释放，双目标副本 [11,10]，P 推送 504 批/1271660544 字节，D 无拉取增量） | 验收成功 | 仅本轮运行核查范围；不替代生成准确性、KV 逐元素一致性或性能验收；不重跑 |
| [PD-E01](#pd-e01) | 普通 TP 冷启动证据：页池初始化后采集页大小 | 已修正（C++ 采集顺序；Python 冷启动回归） | 已通过（2026-11-28 用户回传 evidence 10/10 PASS、退出码 0；冷启动双 rank 页长 256，首次与后续快照一致） | 验收成功 | 本项控制回归完成；真实模型生成已独立通过 PD-V56；该控制回归不替代服务重启后的冷启动 GPU 验证 |
| [PD-V01](#pd-v01) | C++/CUDA 编译与加载 | 已实现 | 已通过（2026-11-27 用户确认） | 验收成功 | 重装后编译与 protocol 分列 PD-V41/V42，实际加载路径与摘要待归档 |
| [PD-V02](#pd-v02) | 协议与逻辑映射（protocol） | 已实现 | 已通过（配对修复后用户回传 41/41 PASS，退出码 0） | 验收成功 | 本次控制回归完成；真实模型集成见 PD-V29/PD-02 |
| [PD-V03](#pd-v03) | Router 重试边界（router） | 已实现 | 已通过（配对修复后用户回传 20/20 PASS，退出码 0） | 验收成功 | 本次重试边界回归完成；真实服务故障矩阵见 PD-13 |
| [PD-V04](#pd-v04) | 真实 GPU 传输（ipc） | 已实现 | 已通过（24/24） | 验收成功 | 真实模型与 D→P 集成见 PD-22 |
| [PD-V05](#pd-v05) | 非 PD 单请求生成基线（普通 TP1） | 已实现 | 已通过（用户回传 1/1，退出码 0） | 验收成功 | 用同模型、同配置开展 PD exact 对照 |
| [PD-V06](#pd-v06) | 第 6 步生成正确性：pull、TP1→TP1、Graph/Prefix 关闭 | 已接入 | 已通过（用户回传 15/15 exact PASS，退出码 0；P=GPU 3、D=GPU 2） | 验收成功 | 本组合完成；push 单列 PD-V07，其他配置、回传及故障/性能独立验收 |
| [PD-V07](#pd-v07) | 第 6 步生成正确性：push、TP1→TP1、Graph/Prefix 关闭 | 已接入 | 已通过（用户回传 15/15 exact PASS，退出码 0；沿用 P=GPU 3、D=GPU 2 部署） | 验收成功 | 本组合完成；其他配置、回传及故障/性能独立验收 |
| [PD-V08](#pd-v08) | 第 8 步取消与资源释放：push、TP1→TP1、Graph/Prefix 关闭 | 已接入 | 已通过（用户回传 7/7 PASS，退出码 0） | 验收成功 | 本组合完成；pull 单列 PD-V09，其他配置及完整故障矩阵独立验收 |
| [PD-V09](#pd-v09) | 第 8 步取消与资源释放：pull、TP1→TP1、Graph/Prefix 关闭 | 已接入 | 已通过（用户回传 7/7 PASS，退出码 0） | 验收成功 | 本组合完成；其他配置及完整故障矩阵独立验收 |
| [PD-V64](#pd-v64) | 第 8 步取消与资源释放：普通 TP1→Attention DP2/EP2、pull、Eager/Prefix 关闭 | 已接入（C++/CUDA 正式生命周期；Python 编排与核查） | 已通过（2026-11-28 用户回传 7/7 PASS、退出码 0；拒绝、四阶段取消与首输出后断连通过，释放/健康及身份不变核查通过） | 验收成功 | 本组合完成，不重跑；第 7 步未决生成与其他生命周期配置仍独立待验 |
| [PD-V65](#pd-v65) | 第 8 步取消与资源释放：普通 TP1→Attention DP2/EP2、push、Eager/Prefix 关闭 | 已接入（C++/CUDA 正式生命周期；Python 编排与核查） | 已通过（2026-11-28 用户回传 7/7 PASS、退出码 0；释放/健康核查、临时进程清理通过，总退出码 0） | 验收成功 | 本组合完成，不重跑；原 P/D/full 保留，不扩大为全部生命周期、故障或性能验收 |
| [PD-V10](#pd-v10) | 第 6 步生成正确性：pull、TP1→TP1、Graph 开启 / Prefix 关闭 | 已接入 | 已通过（用户回传 15/15 exact PASS；D/对照 Graph 回放核查通过；总退出码 0） | 验收成功 | 本组合完成；同配置 push 单列 PD-V11，Prefix 开启、其他并行组合及性能独立验收 |
| [PD-V11](#pd-v11) | 第 6 步生成正确性：push、TP1→TP1、Graph 开启 / Prefix 关闭 | 已接入 | 已通过（用户回传 15/15 exact PASS；D/对照 Graph 回放核查通过；总退出码 0） | 验收成功 | 本组合完成；Prefix 开启配置见 PD-V12～V15；其他并行组合及性能独立验收 |
| [PD-V12](#pd-v12) | 第 6 步生成正确性：pull、TP1→TP1、Graph/Prefix 开启 | 已接入 | 已通过（用户回传 15/15 exact PASS；Graph 回放与前缀复用核查通过；总退出码 0） | 验收成功 | 本组合完成；同配置 push 单列 PD-V13，其他组合、回传与性能独立验收 |
| [PD-V13](#pd-v13) | 第 6 步生成正确性：push、TP1→TP1、Graph/Prefix 开启 | 已接入 | 已通过（用户回传 15/15 exact PASS；Graph 回放与前缀复用核查通过；总退出码 0） | 验收成功 | 本组合完成；Graph 关闭 / Prefix 开启配置见 PD-V14/V15；其他组合、回传与性能独立验收 |
| [PD-V14](#pd-v14) | 第 6 步生成正确性：pull、TP1→TP1、Graph 关闭 / Prefix 开启 | 已接入 | 已通过（用户回传 15/15 exact PASS；Eager 执行与前缀复用核查通过；总退出码 0） | 验收成功 | 本组合完成；同配置 push 单列 PD-V15，其他并行组合、回传与性能独立验收 |
| [PD-V15](#pd-v15) | 第 6 步生成正确性：push、TP1→TP1、Graph 关闭 / Prefix 开启 | 已接入 | 已通过（用户回传 15/15 exact PASS；Eager 执行与前缀复用核查通过；总退出码 0） | 验收成功 | 本组合完成；进入第 7 步其他并行组合，回传与性能独立验收 |
| [PD-V16](#pd-v16) | 第 7 步准备：非 PD TP2 离线基线，Graph/Prefix 关闭 | 已接入（Python 录制与配置校验） | 已通过（用户回传 15/15 PASS；两个 rank 的 NCCL 调用各增加 3864 次；总退出码 0） | 验收成功 | 完整 TP2 基线已供 PD-V17/V18 使用；更换配置须录制对应基线，基线录制与 PD exact 分别验收 |
| [PD-V17](#pd-v17) | 第 7 步并行组合：pull、TP2→TP2、Graph/Prefix 关闭 | 已接入（离线对照入口） | 已通过（用户回传 15/15 exact PASS；P/D 各 rank 的 NCCL 与 D 端实际 KV 传输核查通过；总退出码 0） | 验收成功 | 本组合完成；保持 P=[0,2]、D=[1,3]，同配置 push 单列 PD-V18；其他配置与规模独立验收 |
| [PD-V18](#pd-v18) | 第 7 步并行组合：push、TP2→TP2、Graph/Prefix 关闭 | 已接入（离线对照入口） | 已通过（用户回传 15/15 exact PASS；P/D 各 rank 的 NCCL 与 P 端本轮推送增量核查通过；总退出码 0） | 验收成功 | 本组合完成；其他执行配置、并行规模、回传及性能独立验收 |
| [PD-V19](#pd-v19) | 第 7 步准备：非 PD TP2 离线基线，Graph 开启 / Prefix 关闭 | 已接入（复用离线录制入口） | 已通过（用户回传录制及总退出码 0；两个 rank 的 Graph 捕获各增加 20 次、回放各增加 140 次、NCCL 各增加 4344 次） | 验收成功 | 本基线已供 PD-V20/V21 pull/push 使用；更换配置须录制对应基线 |
| [PD-V20](#pd-v20) | 第 7 步并行组合：pull、TP2→TP2、D Graph 开启 / Prefix 关闭 | 已接入（离线对照入口；Python 部署编排与证据核查） | 已通过（用户回传 15/15 exact PASS；D 各 rank Graph 捕获增加 21 次、回放增加 161 次；两端 NCCL 和 D 端 KV 拉取核查通过；总退出码 0） | 验收成功 | 本组合完成；同配置 push 见 PD-V21；其他配置、规模及故障/性能独立验收 |
| [PD-V21](#pd-v21) | 第 7 步并行组合：push、TP2→TP2、D Graph 开启 / Prefix 关闭 | 已接入（离线对照入口；Python 证据核查） | 已通过（用户回传 15/15 exact PASS；D 各 rank Graph 捕获增加 21 次、回放增加 161 次；两端 NCCL 和 P 端本轮推送增量核查通过；总退出码 0） | 验收成功 | 本组合完成；Graph/Prefix 开启的对照基线见 PD-V22，对应 pull/push 已通过（PD-V23/V24），Eager/Prefix pull/push 也已通过（PD-V26/V27）；其他规模、回传与故障/性能独立验收 |
| [PD-V22](#pd-v22) | 第 7 步准备：非 PD TP2 离线基线，Graph/Prefix 均开启 | 已接入（离线录制入口；独立 Python 编排命令） | 已通过（用户回传 15/15 PASS；两个 rank 的 Graph/NCCL/前缀复用增量及基线完整性检查通过；录制与总退出码 0） | 验收成功 | 本基线已用于 PD-V23 pull 与 PD-V24 push；保留首次准备失败证据 |
| [PD-V23](#pd-v23) | 第 7 步并行组合：pull、TP2→TP2、P/D Prefix 开启，P Eager / D Graph | 已接入（正式生成入口；独立 Python 编排与证据核查命令） | 已通过（用户回传 15/15 exact PASS；两端 NCCL、D Graph/拉取和 P 实际前缀复用核查通过；生成及总退出码 0） | 验收成功 | 本组合完成；同配置 push 已通过（PD-V24），其他组合与回传/性能分别验收 |
| [PD-V24](#pd-v24) | 第 7 步并行组合：push、TP2→TP2、P/D Prefix 开启，P Eager / D Graph | 已接入（正式生成入口；独立 Python 证据核查命令） | 已通过（用户回传 15/15 exact PASS；两端 NCCL、D Graph、P 前缀复用及 P 端推送增量核查通过；生成及总退出码 0） | 验收成功 | 本组合完成；TP2 Eager/Prefix 基线及 pull/push 已通过（PD-V25/V26/V27）；其他并行模式与回传/性能分别验收 |
| [PD-V25](#pd-v25) | 第 7 步准备：非 PD TP2 离线基线，Graph 关闭 / Prefix 开启 | 已接入（正式录制入口；独立 Python 编排与证据核查命令） | 已通过（用户回传 15/15 PASS；两个 rank 的 Eager/NCCL/前缀复用增量、基线完整性及 P 保持不变核查通过；Graph 捕获/回放增量为 0，录制及总退出码 0） | 验收成功 | 本基线已用于 PD-V26 pull 与 PD-V27 push；更换配置须录制对应基线 |
| [PD-V26](#pd-v26) | 第 7 步并行组合：pull、TP2→TP2、Graph 关闭 / 双端 Prefix 开启 | 已接入（正式生成入口；独立 Python 编排与证据核查命令） | 已通过（用户回传 15/15 exact PASS；D Eager、两端 NCCL、P 前缀复用及 D 拉取增量核查通过；两端 Graph 捕获/回放增量均为 0，生成及总退出码 0） | 验收成功 | 本组合完成；同配置 push 已通过（PD-V27），其他并行模式、回传及性能分别验收 |
| [PD-V27](#pd-v27) | 第 7 步并行组合：push、TP2→TP2、Graph 关闭 / 双端 Prefix 开启 | 已接入（正式生成入口；独立 Python 证据核查命令） | 已通过（用户回传 15/15 exact PASS；D Eager、两端 NCCL、P 前缀复用及 P 端推送增量核查通过；两端 Graph 捕获/回放增量均为 0，生成及总退出码 0） | 验收成功 | 本组合完成；TP2→TP2 和普通 DP2×TP1/load 各自基础八种配置均通过；异构 TP、Attention DP/EP、其他规模与策略及回传/性能分别待验 |
| [PD-V28](#pd-v28) | 第 7 步准备：普通 DP2×TP1 非 PD 离线基线，Graph/Prefix 关闭 | 已接入（正式服务与录制入口；独立 Python 编排与证据核查命令） | 已通过（用户回传 15/15 PASS；两个副本各增加 Eager Decode 70 次，Graph 捕获/回放增量为 0；基线完整性与 P 保持不变核查通过，录制及总退出码 0） | 验收成功 | 本基线已用于 PD-V29 pull 和 PD-V31 push，负载策略全量行为另验 |
| [PD-V29](#pd-v29) | 第 7 步并行组合：普通 DP2×TP1→DP2×TP1、load、pull、Graph/Prefix 关闭 | 已接入（C++ 配对与调度、CUDA IPC；Python 正式入口与证据核查） | 已通过（用户回传 15/15 exact PASS；两端副本各承接 [11,10] 请求，D 实际 Decode 与拉取、两端可达配对核查通过；生成及总退出码 0） | 验收成功 | 本组合完成；普通 DP2×TP1/load 基础八种配置均通过，其他规模、策略及混合部署另验 |
| [PD-V30](#pd-v30) | 第 2 步补充：P/D 副本配对控制回归，35 个 case | 已接入（正式 C++ 控制逻辑；Python 注入拓扑/RPC） | 已通过（用户回传 35/35 PASS、退出码 0；范围限配对控制，首次缺字段失败保留为历史） | 验收成功 | 本项完成；protocol/router 回归及 PD-V29 真实模型 pull 也已通过，push 真实模型配对也已通过（PD-V31） |
| [PD-V31](#pd-v31) | 第 7 步并行组合：普通 DP2×TP1→DP2×TP1、load、push、Graph/Prefix 关闭 | 已接入（C++ 配对与调度、CUDA IPC；Python 核查已按 P/D 职责修正） | 已通过（用户回传生成 15/15 exact PASS、退出码 0；历史快照复核 PASS、退出码 0，配对、双副本执行、双方 21 次交接完成/释放及 P 推送增量均通过；原脚本 FAIL 保留） | 验收成功 | 本组合完成；普通 DP2×TP1/load 基础八种配置均通过，原始误报及复核证据保留；其他规模与策略另验 |
| [PD-V32](#pd-v32) | 第 7 步准备：普通 DP2×TP1 非 PD 离线基线，Graph 开启 / Prefix 关闭 | 已接入（正式完整服务与录制入口；Python 编排与证据核查） | 已通过（用户回传 15/15 录制 PASS；两个副本各新增 Graph 捕获 10 次、回放 70 次；基线完整性与 P 保持不变核查通过，录制及总退出码 0） | 验收成功 | 本基线已用于普通 DP2 pull/push（PD-V33/V34）；本项仅验收基线 |
| [PD-V33](#pd-v33) | 第 7 步并行组合：普通 DP2×TP1→DP2×TP1、load、pull、P Eager / D Graph、Prefix 关闭 | 已接入（正式 C++ 配对/调度、CUDA IPC/Graph；Python 编排与证据核查） | 已通过（用户回传 15/15 exact PASS；两端请求分配 [11,10]，D 捕获增量 [11,10]、回放增量 [81,80]，配对、完成释放及 D 拉取增量核查通过；生成及总退出码 0） | 验收成功 | 本组合完成；普通 DP2×TP1/load 基础八种配置均通过；其他规模与策略、回传及压力/性能另验 |
| [PD-V34](#pd-v34) | 第 7 步并行组合：普通 DP2×TP1→DP2×TP1、load、push、P Eager / D Graph、Prefix 关闭 | 已接入（正式 C++ 配对/调度、CUDA IPC/Graph；Python 编排与证据核查） | 已通过（用户回传 15/15 exact PASS；两端请求分配 [10,11]，D 捕获增量 [10,11]、回放增量 [80,81]，配对、完成释放及 P 推送增量核查通过；生成及总退出码 0） | 验收成功 | 本组合完成；普通 DP2×TP1/load 基础八种配置均通过；其他规模与策略、回传及压力/性能另验 |
| [PD-V35](#pd-v35) | 第 7 步准备：普通 DP2×TP1 非 PD 离线基线，Graph/Prefix 均开启 | 已接入（C++ 调度、CUDA Graph/Prefix；Python 服务切换与录制核查） | 已通过（2026-11-27 用户明确确认“已经全部pass”；范围为 15 个录制用例、双副本 Graph/前缀复用、基线完整性及 P/Router 不变核查；详细目录与计数未回传，本地未代跑） | 验收成功 | 对应普通 DP2 pull/push 已通过（PD-V36/V37）；本基线条目不代表 PD exact 通过 |
| [PD-V36](#pd-v36) | 第 7 步并行组合：普通 DP2×TP1→DP2×TP1、load、pull、P Eager / D Graph、双端 Prefix 开启 | 已接入（正式 C++ 配对/调度/前缀复用、CUDA Graph/IPC；Python 编排与证据核查） | 已通过（2026-11-27 用户明确确认“全部pass”；范围为 15 个 exact 用例及双副本前缀复用、Graph、配对、完成释放和实际拉取核查；详细目录与计数未回传，本地未代跑） | 验收成功 | 本组合完成；同配置 push 及 Eager/Prefix pull/push 均通过（PD-V37/V39/V40）；其他规模与策略另验 |
| [PD-V37](#pd-v37) | 第 7 步并行组合：普通 DP2×TP1→DP2×TP1、load、push、P Eager / D Graph、双端 Prefix 开启 | 已接入（正式 C++ 配对/调度/前缀复用、CUDA Graph/IPC；Python 编排与证据核查） | 已通过（2026-11-27 用户明确确认“全部pass了”；范围为 15 个 exact 用例及双副本前缀复用、D Graph、配对、完成释放、P 端实际推送和服务保持不变核查；详细目录与计数未回传，本地未代跑） | 验收成功 | 本组合完成；Eager/Prefix 基线及对应 pull/push 均通过（PD-V38/V39/V40）；其他规模与策略另验 |
| [PD-V38](#pd-v38) | 第 7 步准备：普通 DP2×TP1 非 PD 离线基线，load、Graph 关闭 / Prefix 开启 | 已接入（正式 C++ 调度/缓存、CUDA Eager；Python 编排与基线录制命令） | 已通过（2026-11-27 用户明确确认“全部pass”；范围为 15 个录制用例及双副本 Eager/前缀复用、Graph 关闭、基线完整性和 P/Router 不变核查；详细目录与计数未回传，本地未代跑） | 验收成功 | 本基线已用于普通 DP Eager/Prefix pull/push（PD-V39/V40）；基线条目不替代对应 PD 验收 |
| [PD-V39](#pd-v39) | 第 7 步并行组合：普通 DP2×TP1→DP2×TP1、load、pull、双端 Eager/Prefix | 已接入（正式 C++ 配对/调度/缓存、CUDA Eager/IPC；Python 编排与证据核查命令） | 已通过（2026-11-27 用户明确确认“全部pass”；范围为 15 个 exact 用例及双副本前缀复用、D Eager、Graph 关闭、配对、完成释放、D 实际拉取和 P/Router 不变核查；详细目录与计数未回传，本地未代跑） | 验收成功 | 本组合与同配置 push（PD-V40）均完成；其他并行模式、回传及压力/性能另验 |
| [PD-V40](#pd-v40) | 第 7 步并行组合：普通 DP2×TP1→DP2×TP1、load、push、双端 Eager/Prefix | 已接入（正式 C++ 配对/调度/缓存、CUDA Eager/IPC；Python 编排与证据核查命令） | 已通过（2026-11-27 用户明确确认“全部pass”；范围为 15 个 exact 用例及双副本前缀复用、D Eager、Graph 关闭、配对、完成释放、P 端实际推送与服务不变核查；详细目录与计数未回传，本地未代跑） | 验收成功 | 本组合完成；普通 DP2×TP1/load 基础八种配置全部通过；其他并行模式、回传及压力/性能仍待验，不代表第 7 步整体结束 |
| [PD-01](#pd-01) | C++/CUDA 核心迁移 | 已接入 | 已通过（构建、三组回归及 TP1 八种配置、TP2 Eager 无前缀 pull/push、D Graph 无前缀 pull/push、D Graph/双端 Prefix pull/push 及 Eager/双端 Prefix pull/push；以及普通 DP2×TP1 load、Eager pull/push、D Graph pull/push 及双端 Prefix 开启的 D Graph pull/push 和 Eager pull/push，见 PD-V06/V07/V10～V27/PD-V29/PD-V31/PD-V33/PD-V34/PD-V36/PD-V37/PD-V39/PD-V40） | 部分验收 | 补其他生成组合、生命周期与压力验收 |
| [PD-02](#pd-02) | 单机 PD 八阶段整体交付 | 部分实现 | 已通过（四项基础验证、非 PD 基线及 TP1 八种配置、TP2 Eager 无前缀 pull/push 和 D Graph 无前缀 pull/push；含 TP2 Graph/Prefix 基线及对应 pull/push，以及 TP2 Eager/Prefix 基线及对应 pull/push，以及普通 DP2 基线（含 Eager/Prefix）和 load、Eager pull/push、D Graph pull/push 和双端 Prefix 开启的 D Graph pull/push 和 Eager pull/push，见 PD-V01～V40 各自范围） | 部分验收 | 补其余部署/配置、压力与性能验收 |
| [PD-03](#pd-03) | MoE KV 使用量 JSON 构建修复 | 已实现 | 已通过（构建检查） | 部分验收 | 核对 KV 使用量响应及真实模型对照 |
| [PD-04](#pd-04) | GGUF 完整版本升级与 AVX 兼容 | 已接入（上游完整组件） | 部分通过（静态完整性） | 未验收 | 服务器构建，复验元数据、量化及正式模型 |
| [PD-05](#pd-05) | GGUF IQK R4 指令集兼容 | 已接入（随完整版本升级） | 部分通过（静态 Review） | 未验收 | 与 PD-04 一并验证 CPU 能力选择及普通点积 |
| [PD-06](#pd-06) | PD 准确性判定规则 | 已调整（现有 Python 比较器逐级接受；不扩展正式推理接口） | 撤回后 18/18 Python 规则回归通过；PD 缺候选的用例仍未完成比较 | 部分验收 | exact → top5 → top5_near_tie 任一通过即接受，未通过单项 WARNING，不运行 numeric；缺证据如实记录 |
| [PD-07](#pd-07) | 普通 DP×TP / Attention DP/EP 四种组合 | 已接入 | 部分通过（普通 TP1→TP1 八种执行配置及 TP2→TP2 Eager 无前缀 pull/push、D Graph 无前缀 pull/push、D Graph/双端 Prefix pull/push 及 Eager/双端 Prefix pull/push；TP2 见 PD-V17/V18/V20/V21/V23/V24/V26/V27；普通 DP2×TP1 load、Eager pull/push、D Graph pull/push 及双端 Prefix 开启的 D Graph pull/push 和 Eager pull/push 见 PD-V29/PD-V31/PD-V33/PD-V34/PD-V36/PD-V37/PD-V39/PD-V40；Attention DP2/EP2→Attention DP2/EP2 load、Eager、Prefix 关闭 pull/push 见 PD-V45/V46，D Graph 开启 / Prefix 关闭 pull/push 见 PD-V48/V49；双端 Prefix 开启 / D Graph pull/push 见 PD-V51/V52，双端 Eager/Prefix pull/push 见 PD-V54/V55；普通 TP1→TP2 Eager/Prefix 关闭的 pull/push 见 PD-V56/V57，反向 TP2→TP1 pull/push 见 PD-V58/V59；混合 P Attention DP2/EP2 → D 普通 TP1、Eager/Prefix 关闭 pull/push 见 PD-V60/V61） | 部分验收 | 按用户要求暂停第 7 步后续测试与补证；本轮反向 pull（PD-V62）原 13/15 exact PASS；原生贪心对照已按 Top5 接受，历史运行核查已通过 PD-E03，正式请求候选证据仍待补；push（PD-V63）运行核查 6/6 PASS（PD-E06）、生成 13/15 exact PASS，两项缺候选未通过；其余配置/规模/策略另列，不扩大收尾矩阵 |
| [PD-08](#pd-08) | Qwen2 MoE 普通进程 DP×TP | 已接入 | 已通过（构建、普通 TP1/TP2 基线，含 TP2 Graph/Prefix 开启及 Eager/Prefix 开启；TP1 PD 生成及 TP2 Eager 无前缀 pull/push、D Graph 无前缀 pull/push、D Graph/双端 Prefix pull/push 及 Eager/双端 Prefix pull/push；普通 DP2×TP1 非 PD 基线及双副本实际执行通过，普通 DP2×TP1 load、Eager pull/push、D Graph pull/push 及双端 Prefix 开启的 D Graph pull/push 和 Eager pull/push 也通过，见 PD-V16～V40；普通 TP1→TP2 Eager/Prefix 关闭 pull/push 已通过 PD-V56/V57，反向 TP2→TP1 pull/push 已通过 PD-V58/V59） | 部分验收 | 补异构 TP 其他执行配置、普通 DP 其他规模与策略及混合部署 |
| [PD-09](#pd-09) | KV 重分片、映射与布局对齐 | 已接入 | 已通过（protocol / IPC 用例；同 TP 的真实模型交接，含 PD-V17/V18 TP2 pull/push；普通 TP1→TP2 Eager/Prefix 关闭 pull/push 的真实分片交接见 PD-V56/V57，TP2→TP1 pull/push 真实分片合并见 PD-V58/V59） | 部分验收 | 其余真实模型重分片、布局互转与副本隔离分别待验 |
| [PD-10](#pd-10) | Router 服务路由、P/D 配对 | 已接入 | 已通过（配对修复后 Router 20/20；新增副本配对控制 35/35，普通 DP2×TP1 load、Eager pull/push、D Graph pull/push 及双端 Prefix 开启的 D Graph pull/push 和 Eager pull/push 真实配对与生成通过，见 PD-V03/PD-V30/PD-V29/PD-V31/PD-V33/PD-V34/PD-V36/PD-V37/PD-V39/PD-V40） | 部分验收 | 第9步约定的 [28 项主要用例](#pd-step9-case-plan) 已全部验收成功（A8、B4、C6、D4、E4、F2）；2026-11-29用户回传C06两端最终PASS，总退出码0、正常清理；PD-34另有15/15控制回归通过，独立于原28项；原FAIL历史保留，其余73项仍暂缓，不代表完整矩阵或性能验收 |
| [PD-11](#pd-11) | 服务注册与健康检查 | 已接入 | 已通过（健康/重启用例；用户确认 full0 实服务就绪；第9步D组P/D正式周期探测的连续3次失败摘除、2次成功恢复四项验收成功） | 部分验收 | 其余健康配置与边界场景待验；C组注册/实例替换状态见对应条目 |
| [PD-12](#pd-12) | 八种服务级 Router 策略 | 已接入 | 已通过（八策略基本用例；第9步 A组8条核心真实分发路径验收成功，7项验D、kv_aware验P，逐项见下行） | 部分验收 | 精简范围中的健康过滤、恢复、会话与配置代表场景已通过（B/D/E/F）；服务管理见C组，其他端与策略边界仍待验，P端kv_aware不代表D端覆盖 |
| [S09-A01_d](#s09-a01-d) | 第9步：D round_robin 实际分发，1P+2D、TP1、pull、Eager、Prefix 关闭 | 已接入（正式 C++ Router/服务；Python 观测与核查） | 用户回传本项 PASS，4 请求、32 Token，选路、请求完成和释放核查通过；整批停止于下一项，后续日志确认服务正常卸载、无强杀/残留 | 验收成功 | 保留本项通过，不重复执行 |
| [S09-A02_d](#s09-a02-d) | 第9步：D random 实际分发，同 A01 部署 | 已接入（正式 C++ Router/服务；Python 观测与核查） | 用户确认“第9步 A组剩余七策略续验: PASS”，含本项合法健康目标、实际请求及释放核查 | 验收成功 | 本项完成，不要求少量请求均匀分布；保留首次启动超时FAIL，续验通过不证明原超时根因已定位 |
| [S09-A03_d](#s09-a03-d) | 第9步：D power_of_two 实际分发，同 A01 部署 | 已接入（正式 C++ Router/服务；Python 观测与核查） | 用户确认七项续验PASS；真实后台生成形成负载差，按有效负载选较低者，核查实际请求和释放 | 验收成功 | 本项完成，不扩大为压力或性能验收 |
| [S09-A05_d](#s09-a05-d) | 第9步：D cache_aware 实际分发，同 A01 部署 | 已接入（正式 C++ Router/服务；Python 观测与核查） | 用户确认七项续验PASS；根据请求历史优先选择唯一高前缀匹配目标，核查实际请求和释放 | 验收成功 | 本项完成；本策略历史匹配不等于D端真实KV缓存命中 |
| [S09-A13_d](#s09-a13-d) | 第9步：D consistent_hash 实际分发，同 A01 部署 | 已接入（正式 C++ Router/服务；Python 观测与核查） | 用户确认七项续验PASS；固定会话键覆盖两服务，核对哈希目标与重复稳定性、实际请求和释放 | 验收成功 | 本项完成；服务增减与身份变更另验 |
| [S09-A14_d](#s09-a14-d) | 第9步：D rendezvous_hash 实际分发，同 A01 部署 | 已接入（正式 C++ Router/服务；Python 观测与核查） | 用户确认七项续验PASS；固定会话键覆盖两服务，核对哈希目标与重复稳定性、实际请求和释放 | 验收成功 | 本项完成；服务增减与身份变更另验 |
| [S09-A15_d](#s09-a15-d) | 第9步：D sticky_least_loaded 实际分发，同 A01 部署 | 已接入（正式 C++ Router/服务；Python 观测与核查） | 用户确认七项续验PASS；新会话按活跃会话数选择，实际形成计数差，核查请求与释放 | 验收成功 | 本项完成；不健康旧绑定过滤与会话失效/迁移另验 |
| [S09-A11_p](#s09-a11-p) | 第9步：P kv_aware 实际分发，2P+1D、TP1、pull、Eager、仅P Prefix开启 | 已接入（正式 C++ Router/服务；Python 观测与核查） | 用户确认七项续验PASS；核对P原生缓存页、真实发布记录及唯一高前缀匹配选路、请求与释放 | 验收成功 | 本项完成；仅验P，不扩大为D端kv_aware正向缓存选择通过 |
| [S09-B01_d](#s09-b01-d) | 第9步：D round_robin 排除不健康服务，1P+2D、TP1、pull、Eager、Prefix关闭 | 正式 C++ Router/服务；Python 故障编排与观测 | 已通过（2026-11-29 用户确认B组PASS；非代理运行） | 验收成功 | 先正常轮询双D，再停止本轮一个D，保持登记并由周期探测标为不健康，4个新请求只选择健康D；本项共6请求 |
| [S09-B07_d](#s09-b07-d) | 第9步：D sticky_least_loaded 排除不健康绑定目标，同 B01_d 部署 | 正式 C++ Router/服务；Python 故障编排与观测 | 已通过（2026-11-29 用户确认B组PASS；非代理运行） | 验收成功 | 保存真实旧绑定，目标D停止后，旧会话及新会话只选择健康D；本项共6请求 |
| [S09-B01_p](#s09-b01-p) | 第9步：P round_robin 排除不健康服务，2P+1D、TP1、pull、Eager、Prefix关闭 | 正式 C++ Router/服务；Python 故障编排与观测 | 已通过（2026-11-29 用户确认B组PASS；非代理运行） | 验收成功 | 先正常轮询双P，再停止本轮一个P，保持登记并由周期探测标为不健康，4个新请求只选择健康P；本项共6请求 |
| [S09-B07_p](#s09-b07-p) | 第9步：P sticky_least_loaded 排除不健康绑定目标，同 B01_p 部署 | 正式 C++ Router/服务；Python 故障编排与观测 | 已通过（2026-11-29 用户确认B组PASS；非代理运行） | 验收成功 | 保存真实旧绑定，目标P停止后，旧会话及新会话只选择健康P；本项共6请求 |
| [S09-C01_d](#s09-c01-d) | 第9步：D新注册服务可选，1P+2D、TP1、pull、Eager、Prefix关闭 | 正式 C++ 管理/路由；Python测试编排与观测 | 已通过（用户回传最终报告，本项PASS，5请求/40 Token，整组正常清理） | 验收成功 | 本项完成，不重复执行；保留整组因两项实例替换失败而退出1的原报告 |
| [S09-C03_d](#s09-c03-d) | 第9步：D注销停止分流，同 C01_d 部署 | 正式 C++ 管理/路由；Python测试编排与观测 | 已通过（用户回传最终报告，本项PASS，6请求/48 Token，整组正常清理） | 验收成功 | 旧服务在线时注销停止分流及关联记录清理通过；不代表非空KV缓存清理 |
| [S09-C06_d](#s09-c06-d) | 第9步：D同URL更换实例清理旧身份，同 C01_d 部署 | 正式 C++ 管理/路由；PD-34修复后续验 | 已通过（2026-11-29用户回传最终PASS，6请求/48 Token；整批2/2，总/C06退出码均0） | 验收成功 | 身份清理、实际请求及正常清理通过，无强杀/残留；原FAIL保留；不代表非空KV目录、生成准确性或性能验收 |
| [S09-C01_p](#s09-c01-p) | 第9步：P新注册服务可选，2P+1D、TP1、pull、Eager、Prefix关闭 | 正式 C++ 管理/路由；Python测试编排与观测 | 已通过（用户回传最终报告，本项PASS，5请求/40 Token，整组正常清理） | 验收成功 | 本项注册及实际分流完成，不重复执行；非代理本地运行 |
| [S09-C03_p](#s09-c03-p) | 第9步：P注销停止分流，同 C01_p 部署 | 正式 C++ 管理/路由；Python测试编排与观测 | 已通过（用户回传最终报告，本项PASS，6请求/48 Token，整组正常清理） | 验收成功 | 旧服务在线时注销停止分流及关联记录清理通过；不代表非空KV缓存清理 |
| [S09-C06_p](#s09-c06-p) | 第9步：P同URL更换实例清理旧身份，同 C01_p 部署 | 正式 C++ 管理/路由；PD-34修复后续验 | 已通过（2026-11-29用户回传最终PASS，6请求/48 Token；整批2/2，总/C06退出码均0） | 验收成功 | 身份清理、实际请求及正常清理通过，无强杀/残留；原残留p0的FAIL保留；不代表非空KV目录、生成准确性或性能验收 |
| [S09-D04_d](#s09-d04-d) | 第9步：D连续失败达到阈值摘除，1P+2D、TP1、pull、Eager、Prefix关闭 | 正式 C++ 健康探测/注册表；Python故障编排和只读观测 | 已通过（2026-11-29 用户确认D组PASS；非代理运行） | 验收成功 | 同实例暂停HTTP父进程，连续失败1/2次仍健康，第3次摘除；随后真实请求仅去健康D |
| [S09-D05_d](#s09-d05-d) | 第9步：D连续成功达到阈值恢复，同D04_d部署与实例 | 正式 C++ 健康探测/注册表；Python故障编排和只读观测 | 已通过（2026-11-29 用户确认D组PASS；非代理运行） | 验收成功 | 摘除后继续探测；恢复同一进程，首个成功仍不接单，第2个成功恢复并实际接单，核查释放及正常卸载 |
| [S09-D04_p](#s09-d04-p) | 第9步：P连续失败达到阈值摘除，2P+1D、TP1、pull、Eager、Prefix关闭 | 正式 C++ 健康探测/注册表；Python故障编排和只读观测 | 已通过（2026-11-29 用户确认D组PASS；非代理运行） | 验收成功 | 同实例暂停HTTP父进程，连续失败1/2次仍健康，第3次摘除；随后真实请求仅去健康P |
| [S09-D05_p](#s09-d05-p) | 第9步：P连续成功达到阈值恢复，同D04_p部署与实例 | 正式 C++ 健康探测/注册表；Python故障编排和只读观测 | 已通过（2026-11-29 用户确认D组PASS；非代理运行） | 验收成功 | 摘除后继续探测；恢复同一进程，首个成功仍不接单，第2个成功恢复并实际接单，核查释放及正常卸载 |
| [S09-E02_d](#s09-e02-d) | 第9步：D闲置会话TTL到期后重新选择，1P+2D、TP1、pull、Eager、Prefix关闭 | 正式 C++ sticky路由；Python编排和只读绑定观测 | 已通过（2026-11-29 用户确认E组PASS；非代理运行） | 验收成功 | 配置TTL30秒，真实等待到期，同会话重选并建立新绑定；4请求 |
| [S09-E04_d](#s09-e04-d) | 第9步：D故障改绑后原服务恢复不强制迁回，同E02_d部署 | 正式 C++ sticky路由/健康探测；Python故障编排 | 已通过（2026-11-29 用户确认E组PASS；非代理运行） | 验收成功 | TTL7200秒，暂停/恢复本轮空闲HTTP父进程并保持实例，旧会话留在改绑目标，新会话能选恢复服务；7请求 |
| [S09-E02_p](#s09-e02-p) | 第9步：P闲置会话TTL到期后重新选择，2P+1D、TP1、pull、Eager、Prefix关闭 | 正式 C++ sticky路由；Python编排和只读绑定观测 | 已通过（2026-11-29 用户确认E组PASS；非代理运行） | 验收成功 | 配置TTL30秒，真实等待到期，同会话重选并建立新绑定；4请求 |
| [S09-E04_p](#s09-e04-p) | 第9步：P故障改绑后原服务恢复不强制迁回，同E02_p部署 | 正式 C++ sticky路由/健康探测；Python故障编排 | 已通过（2026-11-29 用户确认E组PASS；非代理运行） | 验收成功 | TTL7200秒，暂停/恢复本轮空闲HTTP父进程并保持实例，旧会话留在改绑目标，新会话能选恢复服务；7请求 |
| [S09-F01](#s09-f01) | 第9步：正式CLI未指定策略时P/D默认cache_aware，2P+1D、TP1、pull、Eager、Prefix关闭 | 正式Python CLI配置入口及C++ Registry/Router；只读观测 | 已通过（2026-11-29 用户确认F组PASS；非代理运行） | 验收成功 | 核对省略策略参数、解析默认值及实际生效策略；4次请求验证P选择唯一高前缀匹配目标、D正常完成及释放 |
| [S09-F05](#s09-f05) | 第9步：公共random被P round_robin/D cache_aware分别覆盖，同F01部署 | 正式Python CLI配置入口及C++ Registry/Router；只读观测 | 已通过（2026-11-29 用户确认F组PASS；非代理运行） | 验收成功 | 核对参数传递与实际策略；4次请求验证P双服务轮询、D接单及释放；D多候选策略行为由A05独立覆盖 |
| [PD-13](#pd-13) | 有条件的请求级重试 | 已接入 | 已通过Router 20/20及S12-06真实故障有界重试；S12-02/04流式输出后不重试拼接通过（2026-12-01用户回传） | 部分验收 | 本次TP1/Eager范围见S12条目；其他超时、重试与截止时间边界另验 |
| [PD-14](#pd-14) | P/D 容量背压与排队 | 部分实现 | 已通过S11-01～06及08：容量等待/恢复、显式预算、D等待取消、P等待超时、P侧LRU回收及压力下在途KV保护（用户回传） | 部分验收 | 第11步[8项核心用例](#pd-step11-core-plan)已通过7/8；2026-12-01用户回传08 PASS/exact，07保留FAIL并按用户要求停止复验；不扩大为完整压力或性能验收 |
| [PD-15](#pd-15) | D 端增长预算、抢占与恢复 | 部分实现 | 已通过增长预算单元用例、S11-01默认512及S11-03显式128真实准入/生成（用户回传） | 部分验收 | 01/03保留相同257输入/640输出与容量条件，按exact/top5接受；S11-07抢占/本地重算仍待验，不扩大为完整功能通过 |
| [S11-01](#s11-01) | 第11步：D容量不足时等待并恢复（默认增长预算） | 正式C++服务/原生KV与IPC；C++协调器采集候选，Python测试编排/比较 | 已通过（2026-11-30用户回传退出码0、1/1 PASS、exact/top5；非代理运行） | 验收成功 | 保留默认512预算、257输入/640输出及真实容量压力；预热与目标逐请求接受，合计1408输出Token含对照；历史FAIL与exact WARNING保留，不代表输出全部一致或性能验收 |
| [S11-02](#s11-02) | 第11步：P待交接KV积压形成背压并恢复 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传七项续验报告：PASS、exact；非代理运行） | 验收成功 | 待交接KV占用、容量等待及释放后恢复通过；130输出Token含实际生成及对照；不因同批S11-05失败撤回本项结论 |
| [S11-03](#s11-03) | 第11步：D显式增长预算改变准入结果 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传七项续验报告：PASS、exact/top5；非代理运行） | 验收成功 | 显式预算128与S11-01默认512证据对照，保留257输入/640输出，1408输出Token含对照；保留exact WARNING，不代表所有输出完全一致 |
| [S11-04](#s11-04) | 第11步：D容量等待期间取消 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传七项续验报告：PASS、exact；非代理运行） | 验收成功 | 等待后取消、释放及后续恢复通过；成功请求144输出Token含对照；不扩大为P等待取消或真实故障隔离 |
| [S11-05](#s11-05) | 第11步：P容量等待期间超时 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传103902Z续验PASS、exact；非代理运行） | 验收成功 | 12秒截止、真实容量不足、取消释放、恢复与输出对照按约定范围通过；18输出Token含占用/恢复及冷对照；历史FAIL保留，不因同批06失败撤回本项结论 |
| [S11-06](#s11-06) | 第11步：P压力下回收无引用前缀缓存 | 公共C++分页LRU已修复；Python测试编排/观测 | 已通过（2026-11-30用户回传133845Z续验PASS、exact；非代理运行） | 验收成功 | 原压力/LRU/释放/输出断言通过，48输出Token含对照；保留历史FAIL，不因同批07失败撤回本项结论，不扩大为D侧缓存或性能验收 |
| [S11-07](#s11-07) | 第11步：D生成中抢占、本地重算及继续输出 | C++协调器已补采样分数；Python比较已对齐vLLM完整返回集合 | 151305Z服务器单项复验FAIL；2026-12-01用户要求不再测试本项 | 未验收（停止复验） | 保留原FAIL与分歧证据；本轮不继续诊断或复验07，转为独立测试08；跳过不代表验收成功，完整返回集合与0.1规则保持 |
| [S11-08](#s11-08) | 第11步：容量压力下保护P→D在途KV | 正式C++服务/原生KV与IPC；Python测试编排/观测，CUDA辅助库保持末层拷贝在途 | 已通过（2026-12-01用户回传005941Z单项1/1 PASS、exact、execution_complete=true；非代理运行） | 验收成功 | GPU0 P/GPU2 D，TP1/Eager/pull；真实在途与P容量竞争、KV/读者保护、完成释放及等待恢复通过，130输出Token含对照；不代表性能验收，07仍停止复验 |
| [PD-16](#pd-16) | 多轮历史、本地 KV 优先复用 | 已接入 | 已通过（2026-11-30用户回传S10-01～S10-06 PASS、exact） | 部分验收 | 回传开关、三轮复用、本地优先、换P、修改历史和到期重算已按对应核心范围验收成功；其余配置与隔离范围待验 |
| [PD-17](#pd-17) | D→P 回传与 480 秒保留 | 已接入 | 已通过（2026-11-30用户回传S10-02～S10-08真实服务PASS、exact；非代理运行） | 部分验收 | 第10步约定的真实回传、默认480秒到期重算、在途到期保护及取消释放已验收成功；保留首次观测失败历史，其他并行/Graph配置与压力故障范围另行待验 |
| [S10-01](#s10-01) | 第10步：回传关闭时三轮对话及重算对照 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传PASS、exact；非代理运行） | 验收成功 | 完整历史随请求发送，远端复用为0；关闭P本地Prefix建立冷计算对照，每轮独立保存输入/输出 |
| [S10-02](#s10-02) | 第10步：回传开启后三轮真实D→P拉取 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传PASS、exact；非代理运行） | 验收成功 | P本地Prefix关闭；后两轮远端复用量大于0，与源KV有效范围及实际拷贝证据一致；未产生KV的输出Token不能计入复用 |
| [S10-03](#s10-03) | 第10步：本地前缀优先、仅拉取远端缺失部分 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传PASS、exact；非代理运行） | 验收成功 | 开启P本地Prefix，构造本地与远端均有有效复用的输入；两部分范围不重叠，余下输入正常计算 |
| [S10-04](#s10-04) | 第10步：下一轮切换P后继续复用上一轮D的KV | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传PASS、exact；非代理运行） | 验收成功 | 2P+1D，下一轮选另一冷P，旧D来源/会话匹配，真实拉取、生成及释放通过 |
| [S10-05](#s10-05) | 第10步：同会话修改历史后仅复用匹配前缀 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传PASS、exact；非代理运行） | 验收成功 | 保留会话ID、修改历史中段；复用不得越过首次不匹配位置，修改处及其后重算，输出与相同输入对照一致 |
| [S10-06](#s10-06) | 第10步：默认480秒到期后拒绝旧KV读取并重算 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传PASS、exact；非代理运行） | 验收成功 | 从D解码完成起记录实际时间；核查保留到期、不被心跳续期，关闭P本地Prefix验证到期后远端复用为0且正常重算 |
| [S10-07](#s10-07) | 第10步：D→P读取期间到期保护 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传复验PASS、exact；非代理运行） | 验收成功 | 前序层排空后在末层真实CUDA等待期间触发到期；拒绝新读取，源/目标保持占用，完成后安全解除；原观测失败保留 |
| [S10-08](#s10-08) | 第10步：D→P拉取期间取消与安全释放 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传复验PASS、exact；非代理运行） | 验收成功 | 末层真实CUDA未完成时取消，未完成数据不记复用且取消请求不输出Token；排空后安全释放，后续请求与冷对照通过；原观测失败保留 |
| [S12-01](#s12-01) | 第12步：P原生worker异常退出 | 已接入；Python故障编排/核查，正式C++执行 | 已通过（2026-12-01用户回传PASS、exact；非代理运行） | 验收成功 | TP1/Eager/pull；真实Prefill期间worker退出、受影响请求有界失败、健康P副本继续服务通过；保留此前三次启动FAIL，不重跑 |
| [S12-02](#s12-02) | 第12步：D原生worker异常退出 | 已接入；Python故障编排/核查，正式C++执行 | 已通过（2026-12-01用户回传PASS、exact；非代理运行） | 验收成功 | TP1/Eager/pull；流式输出开始后worker退出，保留两次重试预算下明确失败且不拼接，健康D副本继续服务通过 |
| [S12-03](#s12-03) | 第12步：P服务带请求崩溃后同址重启 | 已接入；Python故障编排/核查，正式C++执行 | 已通过（2026-12-01用户回传PASS、exact；非代理运行） | 验收成功 | TP1/Eager/pull；旧请求终止、健康副本服务、新boot同址重建及新请求完成通过；旧配对/句柄不沿用 |
| [S12-04](#s12-04) | 第12步：D服务带请求崩溃后同址重启 | 已接入；Python故障编排/核查，正式C++执行 | 已通过（2026-12-01用户回传PASS、exact；非代理运行） | 验收成功 | TP1/Eager/pull；旧解码终止且不重试拼接、健康副本服务、新boot重建及新请求完成通过 |
| [S12-05](#s12-05) | 第12步：旧boot交接消息迟到 | 已接入；Python故障编排/核查，正式C++执行 | 已通过（2026-12-01用户回传PASS、exact；非代理运行） | 验收成功 | TP1/Eager/pull；重启后旧实例交接消息被正式身份检查拒绝，新任务状态与KV不被修改，恢复请求通过 |
| [S12-06](#s12-06) | 第12步：旧重试尝试完成通知迟到 | 已接入；Python故障编排/核查，正式C++执行 | 已通过（2026-12-01用户回传PASS、exact；非代理运行） | 验收成功 | TP1/Eager/push；响应开始前真实故障有界重试、重放旧完成通知不污染新尝试、客户端单次结果通过 |
| [S12-07](#s12-07) | 第12步：pull真实传输中断 | 已接入；Python故障编排/核查，正式C++/CUDA执行 | 已通过（2026-12-01用户回传PASS、exact；非代理运行） | 验收成功 | TP1/Eager/pull；末层真实拷贝未完成时终止D传输所有者，不完整KV不进入Decode，整对隔离重建及恢复通过；不代表双PD组持续服务 |
| [S12-08](#s12-08) | 第12步：push真实传输中断 | 已接入；Python故障编排/核查，正式C++/CUDA执行 | 已通过（2026-12-01用户回传PASS、exact；非代理运行） | 验收成功 | TP1/Eager/push；末层真实拷贝未完成时终止P传输所有者，不完整KV不进入Decode，整对隔离重建及恢复通过；不代表双PD组持续服务 |
| [S13-P01](#s13-performance) | 第13步：128输入/64输出，并发1端到端性能 | 可见性修正续验命令已准备；正式C++/CUDA路径 | 2026-12-01用户回传FAIL：输出异常、缺失或长度错误；尚无性能验收结果 | 未通过 | 已确认上一条命令错误限制单卡可见；原响应待核对。条件守卫通过后新目录恢复三卡可见、保持TP1与原断言；未收到续验结果 |
| [S13-P02](#s13-performance) | 第13步：128输入/64输出，并发4端到端性能 | 明文命令已准备；Python测量，正式C++/CUDA路径 | 未执行（首项FAIL后停止） | 未验收 | 每批4个相同请求；包含正式排队/调度，不将并发数当作实际原生batch |
| [S13-P03](#s13-performance) | 第13步：512输入/64输出，并发1端到端性能 | 明文命令已准备；Python测量，正式C++/CUDA路径 | 未执行（首项FAIL后停止） | 未验收 | 同一部署/语义，5轮；报告延迟、TTFT、ITL、吞吐与波动 |
| [S13-P04](#s13-performance) | 第13步：512输入/64输出，并发4端到端性能 | 明文命令已准备；Python测量，正式C++/CUDA路径 | 未执行（首项FAIL后停止） | 未验收 | 每端5轮，逐请求核查输出，记录整批完成耗时 |
| [S13-P05](#s13-performance) | 第13步：1024输入/64输出，并发1端到端性能 | 明文命令已准备；Python测量，正式C++/CUDA路径 | 未执行（首项FAIL后停止） | 未验收 | 不凭端到端延迟或异步API认定逐层GPU重叠 |
| [S13-P06](#s13-performance) | 第13步：1024输入/64输出，并发4端到端性能 | 明文命令已准备；Python测量，正式C++/CUDA路径 | 未执行（首项FAIL后停止） | 未验收 | PD GPU0+2对完整服务GPU1；倍率为部署延迟比，不能解释为等GPU数量收益 |
| [S13-T01](#s13-performance) | 第13步：逐层传输与计算的GPU时间线重叠证据 | 待准备独立时间线采集 | 未执行 | 未验收 | 与六项端到端性能分开；实际GPU区间相交、依赖和收益证据不能用异步调用替代 |
| [PD-18](#pd-18) | P 只交 KV，D 生成首 Token | 已接入 | 部分通过（TP1 首 Token / 输出 exact，含 Graph pull/push；见 PD-V06/V07/V10/V11/V12/V13/V14/V15） | 部分验收 | 补其他组合、EOS 停止及异常恢复输出 |
| [PD-19](#pd-19) | JSON 元数据、身份及布局握手 | 已接入 | 已通过（身份/元数据用例） | 部分验收 | 核对正式三条交接路径与布局复用 |
| [PD-20](#pd-20) | 独立 KV 交接模块与统一 API | 已接入 | 已通过（protocol / IPC 用例） | 部分验收 | 补两类执行后端的正式模型交接 |
| [PD-21](#pd-21) | 异步传输任务与通知 | 已接入 | 已通过（protocol / IPC 用例） | 部分验收 | 补真实服务多 rank 汇总与异常收尾 |
| [PD-22](#pd-22) | CUDA IPC 与 GPU 异步拷贝 | 已接入 | 已通过（IPC 24/24） | 部分验收 | 补真实模型交接与 D→P 集成验收 |
| [PD-23](#pd-23) | CPU 内存中转兜底 | 未实现 | 待验证 | 未验收 | 后续讨论启用策略与缓冲方案 |
| [PD-24](#pd-24) | 短 Prompt 推送与拉取时序 | 已接入 | 已通过（IPC push / pull 用例） | 部分验收 | 验服务级就绪顺序及容量等待 |
| [PD-25](#pd-25) | 长 Prompt 逐层传输 | 已接入 | 待验证 | 未验收 | 验阈值、Graph 同步及真实重叠 |
| [PD-26](#pd-26) | 推送与拉取的完成判断 | 已接入 | 已通过（缺层/完成用例） | 部分验收 | 补多 rank 通知与首 Token 联动验收 |
| [PD-27](#pd-27) | 统一入口、输出顺序与断连 | 已接入 | 已通过（Router 20/20；PD-V06/V07/V10/V11/V12/V13/V14/V15 输出 exact；PD-V08/V09 普通 TP1 与 PD-V64/V65 混合部署 push/pull 首输出后断连、释放且 retries=0） | 部分验收 | 补其他组合及重复消息 |
| [PD-28](#pd-28) | 交接状态机与 KV 占用管理 | 已接入 | 已通过（PD-V08/V09 普通 TP1、PD-V64/V65 混合部署；本机 V72～V75 普通 TP1↔TP2 共 28 项、V76～V79 普通 TP1↔DP2×TP1 共 44 项、V80/V81 Attention DP2/EP2→普通 TP1 共 22 项生命周期） | 部分验收 | V82/V83 各 11 项生命周期与 Graph 运行、E09 正常卸载补验均已通过；V84/V85 普通 TP1→TP1、V86/V87 TP1→TP2、V88/V89 TP2→TP1 D Graph 各 7 项，V90/V91 TP1→普通 DP2×TP1、V92/V93 普通 DP2×TP1→TP1、V94/V95 TP1→Attention DP2/EP2 D Graph 各 11 项均已通过；V96/V97 仅 P Prefix 开启、D Graph 与 V98/V99 仅 P Prefix 开启、双端 Eager 的 pull/push 各 9 项均由用户确认通过，四组合共 36 项；V100/V101 TP1→TP2、P Prefix/D Graph pull/push 各 9 项随后也由用户分别确认通过，V102/V103 同拓扑 P Prefix/D Eager pull/push 各 9 项也由用户分别确认通过，V104/V105 反向 TP2→TP1 P Prefix/D Graph pull/push 各 9 项也由用户分别确认通过，V106 同拓扑 P Prefix/D Eager pull 续验及 V107 push 各 9 项与运行/清理也已由用户分别明确确认通过，本机 V72～V107 累计 332 项；原 V106 启动失败与 V107 来源核查退出历史保留，完成不重跑；V108 TP1→DP2×TP1、P Prefix/D Graph pull 续验及 V109 同配置 push 各 15 项与运行/清理均已由用户明确确认通过，两方向共 30 项完成，本机 V72～V109 累计 362 项；原端口启动失败及退出码 1、来源核查退出历史保留；本批已交付用例完成；108 项 Graph 扩展批次全部完成（剩余 0 项）；其他 Prefix 配置、并发/在途取消、真实超时待展开，硬件受限组合留待后续 |
| [PD-29](#pd-29) | FlashInfer/CCCL 在 CUDA 12.6 的依赖构建 | 已接入（固定完整依赖） | 待验证（仅静态检查） | 未验收 | V100 服务器前台重新配置并构建四个目标 |
| [PD-30](#pd-30) | FT Marlin MoE 的 SM70 编译保护 | 已接入（调用处架构保护） | 待验证（仅静态检查） | 未验收 | V100 服务器继续构建四个原生目标 |
| [PD-31](#pd-31) | 连续 KV 的 CUDA 设备 UUID 查询兼容 | 已接入（复用设备属性查询） | 待验证（仅静态检查） | 未验收 | CUDA 12.6 服务器继续构建四个原生目标 |
| [PD-32](#pd-32) | 原生模型加载的固定权重配额修正 | 已接入（C++ 默认配额与诊断） | 部分通过（用户确认 TP1 完整服务已就绪） | 部分验收 | 补 EP 加载、显式配额拒绝；单请求输出见 PD-V05 |
| [PD-33](#pd-33) | Pull 长短 Prompt 接收流程统一 | 待讨论（未实施改造） | 未验证 | 未验收 | 讨论一次转交请求与来源 meta、按 KV 就绪拉取的统一流程 |
| [PD-34](#pd-34) | Router 同一服务 URL 更换实例身份时清理旧登记 | 已修复（正式C++ Router） | 已通过（2026-11-29用户回传15/15控制回归及C06_d/C06_p 2/2 PASS；总/C06退出码均0，无强杀/残留） | 验收成功 | 新PD核心产物复验目录20261129T154539Z_pd34_c06_retest_3fd9de53；真实请求共12次/96 Token，约定身份清理范围通过；原FAIL保留，不扩大为非空KV目录、生成准确性或性能验收 |
| [PD-34 控制回归](#pd-34-control) | 身份更名/重启、重复探测、冲突、迟到响应、注销、非法快照与迟到完成事件，共15项 | 正式C++ Router/Registry；Python HTTP测试桩 | 已通过（2026-11-29用户回传15/15 PASS报告；非代理执行） | 验收成功 | 仅控制及HTTP桩范围，不代表模型/KV验收；独立于第9步原28项，不重复执行 |
| [PD-35](#pd-35) | Pull 完整性校验与映射计算前移至读取占用之前 | 待实现（C++ 服务交接流程） | 未验证 | 未验收 | 拆分纯校验与任务提交；验证非法 meta 不申请占用、成功占用后才提交，以及失败回收与重复请求边界 |
| [PD-36](#pd-36) | P→D 前缀命中免重复传输（push/pull） | 已接入分层开启时的 D 本地复用和后缀传输 | [第二十三批](#kv-06d) 513 Token 双端四组合，48/48 exact | 部分通过 | D 命中 GPU 或 CPU 后实传一个 Token。全命中、边界、逐层及异常等按详情另验 |
| [PD-37](#pd-37) | Mooncake KV 传输后端接入 | 待实现（C++ 适配 Mooncake Transfer Engine；CUDA C++ 就绪同步） | 未验证 | 未验收 | 接入统一交接 API，保留 CUDA IPC 后端；分别核验 P→D push/pull、D→P pull 的支持能力及真实数据传输 |
| [PD-38](#pd-38) | Mooncake 传输级重试与失败收尾 | 待实现（Mooncake 底层重试；C++ 完成与资源管理） | 未验证 | 未验收 | 验证 RDMA 失败片段重试、次数/超时耗尽、取消及在途资源保护；与 PD-13 请求级重试分开验收 |
| [PD-39](#pd-39) | PD 单副本多请求连续批处理 | 待实现（C++ 批次调度/逐请求状态；CUDA C++ 批计算；Python 入口与测试） | 未验证 | 未验收 | 接入 P Prefill 与 D Decode 合批，验证同副本实际多请求计算、动态加入退出、输出及资源隔离；按后端/配置分别验收 |
| [PD-40](#pd-40) | 连续批处理下的 load 多请求统计与评分 | 待实现（C++ 状态计数与评分） | 未验证 | 未验收 | 基础分计入真实等待数和运行数，保留 KV 附加分；核验状态转换与副本选择，不能仅使用忙闲 0/1 |
| [PD-41](#pd-41) | 普通 TP 副本 KV 容量、准入与释放统一管理 | 待实现（C++ 副本预算/整组协调；CUDA C++ 完成同步） | 未验证 | 未验收 | 统一容量与请求记账，补整组分配失败回滚、释放确认及状态分歧拒绝；按普通 DP×TP、push/pull 分别验收 |
| [PD-42](#pd-42) | Router 请求模型名 HTTP 入口校验 | 已实现（Python 接口字段校验及错误响应） | 已通过（2026-12-01 代理本地 HTTP 适配回归 40/40，退出码 0；分词/生成/重试预算为替身） | 验收成功 | 本项仅验收入口模型字段及响应，不扩大为 C++ 路由、GPU 模型生成或多模型支持 |
| [PD-43](#pd-43) | P 源 KV 释放：登记核对前移 | 待实现（C++ 登记校验与释放控制） | 未验证 | 未验收 | 拆分纯校验与实际释放，按“先核对 KV 登记 → 检查释放条件 → 真正执行释放”执行；验证身份错误拒绝、在途保护及幂等释放 |

### TP

<a id="tp-checklist"></a>

详细范围见 [TP 功能实现清单](../docs/tp/IMPLEMENTATION_CHECKLIST.md)。
本节是当前状态的唯一入口。交付范围覆盖[设计文档](../docs/tp/QWEN35_PROCESS_MIGRATION.md#design-overview)全部已确认功能，单卡首轮只验收其对应范围。全项目迁移顺序与首轮开发分工见[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md)。

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| <a id="tp-01"></a>[TP-01](../docs/tp/IMPLEMENTATION_CHECKLIST.md#tp-01) | Embedding 词表分片、查表与合并 | [分片查表与 SUM 已编码](../docs/tp/IMPLEMENTATION_PLAN.md#tp-embedding-lookup)，模型入口仍限单卡 | 待验证 | 未验收 | 验证局部查表、非本卡填零及 AllReduce SUM。覆盖不均分和对齐填充，确保查表只访问有效行 |
| [TP-01a](#tp-01a) | 查表及合并参考与故障识别 | Python 夹具 | 25 项通过，含预期数值告警 | 验收成功 | 限检查器和合成记录 |
| [TP-01b](#tp-01b) | TP1 FP16 查表 | 已接正式前向和独立设备检查 | 待编译及 GPU 验证 | 未验收 | 核对对齐与非对齐宽度、非法 ID 和单卡输出 |
| [TP-01c](#tp-01c) | TP2 查表与原地 SUM | 已接 NCCL 检查 | 待编译及双卡验证 | 未验收 | 核对词表不均分、整卡无命中和非法填充行 |
| [TP-01d](#tp-01d) | TP4 查表与原地 SUM | 已接 NCCL 检查 | 待编译及四卡验证 | 未验收 | 核对 1001 行紧凑和对齐布局、多个余数与单行分片 |
| <a id="tp-02"></a>[TP-02](../docs/tp/IMPLEMENTATION_CHECKLIST.md#tp-02) | 分片 Embedding 正式生成与 Graph 兼容 | 已接稠密 TP1 Eager，TP 多卡生成和 Graph 待接入 | 待验证 | 未验收 | TP-01 接入后，按后端对照完整词表路径验证生成与生命周期 |
| <a id="tp-03"></a>[TP-03](../docs/tp/IMPLEMENTATION_CHECKLIST.md#tp-03) | 分片 Embedding 显存与性能 | 待测量 | 待验证 | 未验收 | 功能通过后，对比显存、查表加通信及端到端性能 |
| [TP-04](#tp-04) | [20.6 全项目移除旧线程推理后端](../docs/tp/QWEN35_PROCESS_MIGRATION.md#backend-retirement) | 迁移开发中，默认入口未切换 | 待验证 | 未验收 | 从 Qwen3.5 开始迁移。全部保留能力验证通过并完成[默认切换](#tp-04j)后，保留[回滚版本](#tp-04au1)再移除。验收见 [TP-04AU1](#tp-04au1)～[TP-04AU14](#tp-04au14) |
| [TP-04A](#tp-04a) | 线程后端依赖清单 | 已列首轮入口依赖，仍需逐平台盘点 | 待核对 | 未验收 | 按模型、格式、平台、设备与入口登记进程替代路径，保留范围待确认 |
| [TP-04A1](#tp-04a1) | 进程迁移主机侧构建 | 已接构建目标 | 未编译 | 未验收 | 构建控制工具与执行器契约检查程序 |
| [TP-04A2](#tp-04a2) | 稠密 Qwen3.5 单卡 CUDA 构建 | 已接构建目标 | 未编译 | 未验收 | 核对协调器、Worker 和独立对照程序链接 |
| [TP-04B](#tp-04b) | 普通进程 TP 的统一模型执行接口 | 已接 Qwen3 普通 TP 兼容路径与 Qwen3.5 稠密 TP 公共执行路径，后者支持多请求批次。包括[七个接口的职责](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-roles)、[执行器的创建、注册与选择](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-selection)、[批次输入输出及异常反馈](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-batch-io)和[11.4 接口参数、返回值与错误码](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-signatures) | 待回归 | 未验收 | 用现有 Qwen3 核对七项操作及异常处理，回归期间可继续接入 Qwen3.5 |
| [TP-04B1](#tp-04b1) | [11.1 请求上下文初始化与缓存恢复](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-roles) | 已分离初始化，Qwen3 沿用原有前缀恢复，Qwen3.5 稠密执行器已接整页与混合状态恢复 | 待验证 | 未验收 | 核对缓存未命中和部分命中时的实际恢复进度，初始化期间不执行模型前向或采样 |
| [TP-04B2](#tp-04b2) | [11.1 统一批次计算入口](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-roles) | 已接单项批次与稠密 Qwen3.5 多请求混排 | 待验证 | 未验收 | 核对首次及后续 Prefill 分块、Decode 和混合批次统一按计划执行，首块只计算一次。混排结果见 [TP-04L26](#tp-04l26) |
| [TP-04B3](#tp-04b3) | [11.2 模型执行器注册与选择](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-selection) | 已确认共用 C++ 注册表和工厂，已接 C++ 工厂和精确注册键 | 待验证 | 未验收 | 核对各架构版本的稠密模型与 MoE 模型分别注册创建函数，Worker 按加载指令中的模型类型选择，无需在公共流程添加专属分支 |
| [TP-04B4](#tp-04b4) | [11.2 本卡执行器的创建与复用](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-executor-selection) | 已接各卡独立创建、常驻复用与卸载后重建 | 待验证 | 未验收 | 核对各卡独立创建，连续及并发请求复用各自卡上的实例。请求上下文隔离见 [TP-04L3b](#tp-04l3b) |
| [TP-04B5](#tp-04b5) | [11.2 卸载时销毁执行器](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-selection) | 已接空闲销毁与原进程重载检查 | 待验证 | 未验收 | 核对安全卸载后实例已销毁，重新加载时创建新实例。卸载指令和 Worker 存活见 [TP-04Q3](#tp-04q3) |
| [TP-04B5a](#tp-04b5a) | 原进程两次加载与请求隔离 | 已补 TP1、TP2 设备专项 | 未编译 | 未验收 | 重用请求键，检查第二次加载后无旧状态，逐步核对真实采样 |
| [TP-04B6](#tp-04b6) | [11.2 未注册模型的加载错误](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-selection) | 已接未注册终止错误与真实单卡检查入口 | 待验证 | 未验收 | 核对错误指明模型类型，不创建其他类型的执行器，故障组不得报告就绪或接单 |
| [TP-04B7](#tp-04b7) | [11.3 执行器的本卡批次输入](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-batch-io) | 已接本卡多请求的输入映射与采样槽位 | 待验证 | 未验收 | 逐请求核对实际 Token、位置、KV 页映射、上下文与采样位置，防止批次换序后错用其他请求的输入 |
| [TP-04B8](#tp-04b8) | [11.3 采样位置与 GPU 端 Logits](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-executor-batch-io) | 已接各卡有效词表分片和按行采样 | 待验证 | 未验收 | 核对中间 Prefill 分块无采样输出，需要生成的末块和 Decode 步分别提供对应的词表分片 |
| [TP-04B9](#tp-04b9) | [11.3 执行器逐请求反馈进度](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-batch-io) | 已按完成回执核对逐请求进度，保留提交时的映射 | 待验证 | 未验收 | 对照计划与实际完成范围，核对 Worker 收到的进度和必要资源变化，未完成部分不得计入 |
| [TP-04B10](#tp-04b10) | [11.3 执行器异常反馈](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-batch-io) | 已接本地分类、跨进程终止错误与故障隔离，单卡输入预检可保留其他行，其他局部错误待补 | 待验证 | 未验收 | 核对错误原因、受影响的请求、批次或通信组及结果有效性，禁止使用不完整的分数采样 |
| [TP-04B10a](#tp-04b10a) | 真实进程执行终止错误 | 已接工作进程和协调器 | 待进程验证 | 未验收 | 核对来源、交错归还序号、异步异常和故障隔离 |
| [TP-04B10b](#tp-04b10b) | 单卡批内拒绝合成帧 | 已提供独立证据检查 | 合成 24/24 | 验收成功 | 仅覆盖合成消息，原生另验 |
| [TP-04B10c](#tp-04b10c) | 单卡拒绝行的完成与编解码 | 已接正式处理与主机检查 | 待编译及主机验证 | 未验收 | 核对紧凑行映射、原有占用及异常隔离 |
| [TP-04B10d](#tp-04b10d) | 连续调度处理单项拒绝 | 已接控制线程和收尾 | 待主机验证 | 未验收 | 核实独立归还、交付及错误占用拒绝 |
| [TP-04B10e](#tp-04b10e) | 稠密单卡批次越界后的续算 | 已接执行器预检及正式进程用例 | 待设备验证 | 未验收 | 同一 Worker 上确认另两项继续生成及正常卸载 |
| [TP-04B10f](#tp-04b10f) | [MoE 单卡拒绝回执与采样证据判读](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-rejection) | 已补独立模拟证据 | 19/19 模拟通过 | 验收成功 | 仅检查判读及缺失、错位和占用变化 |
| [TP-04B10g](#tp-04b10g) | [MoE 单卡批内越界后的续算](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-rejection) | 已接执行器预检和正式进程用例 | 待编译及 GPU 验证 | 未验收 | 6 种计划下逐请求核对进度、页、续算和卸载 |
| [TP-04B11](#tp-04b11) | [11.4 异步完成句柄](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-executor-completion) | 公共 Worker 已接初始化、批次、抢占及普通归还跟踪，稠密前向末段已接非阻塞完成查询 | 待验证 | 未验收 | 核对初始化、批次计算和请求回收的立即完成、延迟完成与失败分支，最终结果只消费一次 |
| [TP-04B11a](#tp-04b11a) | 本卡提交与完成的事件序列 | 已补独立 Python 合成检查 | 20/20 通过 | 验收成功 | 仅涵盖事件顺序和错误证据 |
| [TP-04B11b](#tp-04b11b) | 初始化完成与槽位发布 | 已补 C++ 主机检查 | 未编译 | 未验收 | 核对立即、延迟、失败、重入、换代和占槽 |
| [TP-04B11c](#tp-04b11c) | 批次完成与采样行归属 | 已补 C++ 主机检查 | 未编译 | 未验收 | 核对映射生命周期及失效行拦截 |
| [TP-04B11d](#tp-04b11d) | 抢占完成与资源核销 | 已补 C++ 主机检查 | 未编译 | 未验收 | 核对确认前保留占用，异常回执不能归还 |
| [TP-04B11e](#tp-04b11e) | 在途期间的连接与本地事件 | 已补 C++ 主机连接检查 | 未编译 | 未验收 | 无新消息及只有半帧时继续推进，断连时隔离 |
| [TP-04B11f](#tp-04b11f) | 逐卡末段回执识别 | 已补 Python 合成证据检查 | 15/15 通过 | 验收成功 | 仅验证记录完整性、顺序与延迟标识 |
| [TP-04B11g](#tp-04b11g) | 混合缓存提交与确认边界 | 已接 C++ 两阶段进度及主机检查 | 未编译 | 未验收 | 覆盖恢复、连续段、失败、重复及错位确认 |
| [TP-04B11h](#tp-04b11h) | 稠密 TP1 批次末段完成 | 已接原线程流查询及设备用例 | 待单卡 | 未验收 | 两次加载后逐步核对输出和确认位置 |
| [TP-04B11i](#tp-04b11i) | 稠密 TP2 批次末段完成 | 已接原线程流查询及设备用例 | 待双卡 | 未验收 | 逐卡检查回执，允许不同卡完成顺序不同 |
| [TP-04B11j](#tp-04b11j) | 末段实际延迟完成 | 已记录每次是否遇到设备未就绪 | 待设备证据 | 未验收 | 立即完成不能代替延迟分支 |
| [TP-04B12](#tp-04b12) | [11.4 公共执行错误码](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-errors) | 已接 17 码跨进程映射及部分操作分类，待核对各执行器触发条件 | 待验证 | 未验收 | 对照各错误条件核对错误码、影响范围与关联信息，各模型按相同语义反馈 |
| [TP-04B12a](#tp-04b12a) | 公共执行错误报文合成检查 | Python 独立构造与解析 | 25/25 通过 | 验收成功 | 仅覆盖合成报文 |
| [TP-04B12b](#tp-04b12b) | 公共执行错误主机编解码 | 已补 C++ 主机检查器与后台入口 | 待编译运行 | 未验收 | 对照逐字段往返及拒绝原因 |
| [TP-04B13](#tp-04b13) | [模型架构版本独立实现](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-version-isolation) | 已分别实现稠密 Qwen3 和 Qwen3.5 执行器 | 待验证 | 未验收 | 核对各版本适配器和执行器无跨版本专有代码依赖，公共层不按版本切换模型逻辑 |
| [TP-04B14](#tp-04b14) | [同一架构不同规模的配置加载](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-version-isolation) | 设计已确认，已按配置解析文本层，其他规模待覆盖 | 待验证 | 未验收 | 核对同版本、同类型且仅参数规模不同的模型可使用同一套实现，各次加载的配置、权重和运行状态相互独立 |
| [TP-04B15](#tp-04b15) | [同版本稠密模型与 MoE 模型独立实现](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-model-isolation) | 已接单卡 MoE 专有执行器及 C++、Python 显式进程入口 | 待验证 | 未验收 | 核对两类模型各有专用适配器和执行器，无相互依赖，不在共用执行器中按类型切换模型逻辑 |
| [TP-04B15a](#tp-04b15a) | [MoE 层序及状态编号判读](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-layers) | Python 合成证据 | 29/29 模拟通过 | 验收成功 | 仅覆盖绑定记录及路由审计，含重复层序、错层、错状态和错误前馈分支 |
| [TP-04B15b](#tp-04b15b) | [MoE 本卡模型与逐层设备绑定](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-layers) | 已接专用 C++ 层计划和设备视图 | 待编译及 GPU 验证 | 未验收 | 核对真实设备权重、词表别名、各层绑定和每类状态下标 |
| [TP-04B15c](#tp-04b15c) | [MoE 全注意力参考值和记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-full) | Python 标量参考与损坏证据 | 17/17 模拟通过 | 验收成功 | 仅验证请求隔离的参考计算、完整性检查与张量告警 |
| [TP-04B15d](#tp-04b15d) | [MoE 单层分页全注意力](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-full) | 已接 C++ 位置表、CUDA C++ 计算和 cuBLAS 投影 | 待编译及 GPU 验证 | 未验收 | 核对各轮输出和完整有效 KV，覆盖跨页、分块、换序、逐步追加和位置缩放 |
| [TP-04B15e](#tp-04b15e) | [MoE 线性注意力参考和状态判读](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-linear) | Python 独立递归与窗口对照 | 17/17 模拟通过 | 验收成功 | 仅验证标量参考、证据完整性和张量告警 |
| [TP-04B15f](#tp-04b15f) | [MoE 单层线性注意力](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-linear) | 已接 CUDA C++ 卷积、门控递归及 cuBLAS 投影 | 待编译及 GPU 验证 | 未验收 | 核对每轮输出、完整窗口与递归矩阵，含零键、不同稳定项及分块换序 |
| [TP-04B15g](#tp-04b15g) | [MoE 混合前向记录与独立参考](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-forward) | Python 逐请求参考和异常注入 | 17/17 模拟通过 | 验收成功 | 检查每轮有效行、分数记录、空闲卡和缓存进度的判读 |
| [TP-04B15h](#tp-04b15h) | [MoE 多轮混合模型前向](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-forward) | 已接 CUDA C++ 层执行、cuBLAS 投影、NCCL 专家通信 | 待编译及 GPU 验证 | 未验收 | 核对每轮词表分数、缓存占用、无分数的分块与 EP1、EP2、EP4 空闲卡参与 |
| [TP-04B15i](#tp-04b15i) | [MoE 执行器记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-executor) | Python 独立重算与异常注入 | 13/13 模拟通过 | 验收成功 | 仅核对回执、四行词表分数和数值告警分级 |
| [TP-04B15j](#tp-04b15j) | [MoE 单卡执行器与抢占重入](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-executor) | 已接 C++ 工厂、独立执行器和设备完成事件 | 待编译及 GPU 验证 | 未验收 | 检查实际预热、两请求混排、换序、旧代次回执、重算和资源归还 |
| [TP-04B15k](#tp-04b15k) | [MoE 进程生成报告判读](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-native) | Python 路径与故障记录 | 16/16 模拟通过 | 验收成功 | 仅检查生成证据、三级接受规则和收尾报告 |
| [TP-04B15l](#tp-04b15l) | [MoE 单卡权重加载回执](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-native) | 已接 C++ 协调器和主机检查器 | 待编译和主机验证 | 未验收 | 核对各层完整区间和错误回执触发单次卸载 |
| [TP-04B15m](#tp-04b15m) | [MoE 单卡进程命令行生成](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-native) | 已接正式 C++ 进程生成入口 | 待编译及 GPU 验证 | 未验收 | 四种小模型布局分块计算，逐步核对生成与收尾 |
| [TP-04B15n](#tp-04b15n) | [MoE 单卡 Python 显式入口与协议](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-entry) | Python 入口、会话和服务已接入 | 22/22 模拟通过 | 验收成功 | 仅验收 Python 参数、原生握手与模拟子进程收尾 |
| [TP-04B15o](#tp-04b15o) | [MoE 单卡 Python 原生联调](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-entry) | 已有 4 个设备用例 | 待编译及 GPU 验证 | 未验收 | 单次与常驻生成、服务健康回执、显式调度配置 |
| [TP-04B16](#tp-04b16) | Qwen3 请求初始化与首次 Prefill 分离 | 已拆分 Worker 内调用，保留原协议 | 未编译 | 未验收 | 核对前缀恢复、首个输出、重复执行拒绝和取消清理 |
| [TP-04B17](#tp-04b17) | Qwen3 接入统一执行接口 | 普通 TP Worker 已接入七项操作，保留原协议和采样路径 | 未编译 | 未验收 | 用正式 Worker 核对各卡分片、前缀恢复、取消收尾、清理及重载 |
| [TP-04B18](#tp-04b18) | Qwen3 使用公共协调流程 | 普通 TP 单次命令和常驻会话已接入，保留原控制帧和 CPU 采样 | 未编译 | 未验收 | 回归正式入口生成、采样、取消、收尾及故障反馈 |
| [TP-04B19](#tp-04b19) | Qwen2 MoE 兼容性回归 · 普通 TP 生成 | 已编写 TP1、TP2 双版本用例 | 待 GPU 回归 | 未验收 | 同配置逐请求比对 9 对输出，核对图回放和前缀复用 |
| [TP-04B19a](#tp-04b19a) | Qwen2 MoE Attention DP/EP 生成 | 已编写双卡轮转用例 | 待 GPU 回归 | 未验收 | 核对 6 对输出、实际副本、各卡回放和活动页归还 |
| [TP-04B19b](#tp-04b19b) | Qwen2 MoE 专家层操作 | 已接入原有 C++ 专家层检查器 | 待 GPU 回归 | 未验收 | 核对 3 对专家输出、权重归属、路由、通信及卸载重载 |
| [TP-04B19c](#tp-04b19c) | Qwen2 MoE 拒绝稠密接口误用 | 已编写双版本异常对照 | 待 GPU 回归 | 未验收 | 两版均须明确拒绝并回收全部 Worker |
| [TP-04C](#tp-04c) | Qwen3.5-4B 单卡进程权重加载 | 已接公共权重加载和同版单卡预热 | 待验证 | 未验收 | 根据[模型配置解析结果](#tp-04c1)核对逐层权重、精度和本地布局，缺失或不兼容的权重须在接单前拒绝 |
| [TP-04C1](#tp-04c1) | [14.1 Qwen3.5 进程后端模型配置解析](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-config-parsing) | C++ 已接公共配置读取、稠密适配器与本卡分片计划 | 30 份输入已检查，待编译并运行 C++ 用例 | 未验收 | 对照原始配置和文件头核对文本参数、RoPE、层序、前缀、绑定和本卡范围，异常须明确拒绝 |
| [TP-04C1a](#tp-04c1a) | Qwen3.5 稠密文本服务入口配置 | Python 共用文本配置和请求检查 | 8/8 通过 | 验收成功 | 固定分词结果，验证 EOS 来源、越界和架构误用拒绝，不含真实分词、C++ 加载或 GPU 生成 |
| [TP-04C1b](#tp-04c1b) | 稠密投影分片与缓存尺寸参考 | 已编写 TP2、TP4 独立参考 | 12/12 本地夹具通过 | 验收成功 | 逐卡核对原文件位置、融合形状和缓存尺寸，仅限 Python 参考 |
| [TP-04C1c](#tp-04c1c) | 稠密分片加载计划与本卡缓存预算 | 已接 C++ 主机检查 | 待编译运行 12 例 | 未验收 | 对照逐卡分片、读取范围、目标字节和本卡 KV、卷积、递归状态容量 |
| [TP-04C1d](#tp-04c1d) | 稠密分片归属异常 | 已补五类故障注入 | 待编译运行 5 例 | 未验收 | 逐一改错 Q、KV、线性 K、线性 V、MLP 区间起点，检查具体错误和零写入 |
| [TP-04C1e](#tp-04c1e) | 稠密模型按本卡尺寸初始化 | 已接本卡头数和中间层宽度 | 待编译及 GPU 检查 | 未验收 | TP2、TP4 逐卡核对初始化参数及设备加载后的形状和完整字节 |
| [TP-04C2](#tp-04c2) | [15.2 普通 TP 的全注意力层权重切分](../docs/tp/QWEN35_PROCESS_MIGRATION.md#full-attention-layout) | 已接本卡 Q 和 KV 头数、门控行与 O 列 | 待验证 | 未验收 | 对照原始权重核对 Q、K、V 和门控的行范围及 O 的输入列，覆盖卡数超过 KV 头数的情况 |
| [TP-04C2a](#tp-04c2a) | [15.2 全注意力输出合并](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-full-attention-layout) | 已接 O 投影的进程 TP 求和与残差 | 待多卡整层对照 | 未验收 | 用相同输入对照单卡完整 O 投影，核对组内各卡合并后的输出，复制 KV 头时不得重复累加 |
| [TP-04C2a1](#tp-04c2a1) | 输出投影求和与残差参考 | 已编写三种输出投影参考及故障注入 | 21/21 本地夹具通过 | 验收成功 | 仅核对独立矩阵参考、逐卡证据和告警判定 |
| [TP-04C2a2](#tp-04c2a2) | 普通 TP 的 FP16 输出投影与残差算子 | 已接正式算子和检查入口 | 待编译及 GPU 检查 | 未验收 | 逐卡对照完整矩阵乘和残差，覆盖 TP2 与 TP4 不等宽输入、单步与多位置 |
| [TP-04C3](#tp-04c3) | [15.3 普通 TP 的线性注意力层权重切分](../docs/tp/QWEN35_PROCESS_MIGRATION.md#linear-attention-layout) | 已按本卡 K、V 分组读取投影并计算卷积和递归容量 | 待验证 | 未验收 | 组内卡数不超过 K 头数时，核对投影、门控、卷积通道、递归参数、归一化副本和输出投影列 |
| [TP-04C3a](#tp-04c3a) | [15.3 线性注意力输出合并](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-linear-attention-layout) | 已接线性输出的进程 TP 求和与残差 | 待多卡整层对照 | 未验收 | 相同输入和初始状态下，将各卡合并后的输出与单卡完整输出投影对照 |
| [TP-04C3b](#tp-04c3b) | [15.3 线性注意力的 TP 规模与分片检查](../docs/tp/QWEN35_PROCESS_MIGRATION.md#linear-attention-tp-limit) | 已接正式预读、加载前检查与回执核对 | 待编译及验证 | 未验收 | 检查合法分片能通过，组内卡数超过 K 头数或分片无效时在加载权重前拒绝并说明原因 |
| [TP-04C3b1](#tp-04c3b1) | [加载拒绝诊断判定](../docs/tp/IMPLEMENTATION_PLAN.md#linear-limit) | Python 构造冲突配置与错误回执 | 24/24 通过 | 验收成功 | 仅验证合成证据和判定逻辑 |
| [TP-04C3b2](#tp-04c3b2) | [权重索引解析前的分片检查](../docs/tp/IMPLEMENTATION_PLAN.md#linear-limit) | 已接主机普通读取与启动预读 | 待 C++ 检查 | 未验收 | 两个 Rank 均优先报告分片错误，正常与变异分片另由投影专项核对 |
| [TP-04C3b3](#tp-04c3b3) | [正式双卡入口拒绝非法线性分组](../docs/tp/IMPLEMENTATION_PLAN.md#linear-limit) | 已接两种失败配置 | 待 TP2 设备检查 | 未验收 | 核对组内身份、错误原因、禁止发布、权重未读和失败退出 |
| [TP-04C3c](#tp-04c3c) | [线性注意力支持 TP 规模超过 K 头数](../docs/tp/QWEN35_PROCESS_MIGRATION.md#linear-attention-large-tp) | 后续独立优化，待讨论 | 待确定验证方案 | 未验收 | 评估更大 TP 规模下的头分配与计算方式，单独验证正确性和开销 |
| [TP-04C4](#tp-04c4) | [15.4 普通 TP 的稠密 MLP 权重切分](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mlp-layout) | 已接 Gate、Up 配对行、Down 列和本卡中间层宽度 | 待验证 | 未验收 | 对照原始权重核对 Gate、Up 输出行与 Down 输入列同卡同序，所有通道完整覆盖且无重叠 |
| [TP-04C4a](#tp-04c4a) | [15.4 本卡 Gate、Up 融合计算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mlp-layout) | 已接本卡输入校验、融合与分步路径记录 | 待编译及设备验证 | 未验收 | 核实实际执行融合路径，逐通道对照独立投影与门控计算结果 |
| [TP-04C4a1](#tp-04c4a1) | [稠密 Gate/Up 独立对照与证据检查](../docs/tp/IMPLEMENTATION_PLAN.md#dense-gate-up) | Python 合成输入、权重及分片记录 | 20/20 通过 | 验收成功 | 仅合成证据，含不等宽、错误路径及单项告警 |
| [TP-04C4a2](#tp-04c4a2) | [实际融合路径与门控输出](../docs/tp/IMPLEMENTATION_PLAN.md#dense-gate-up) | 已接双卡正式生成专项 | 待 TP2 验证 | 未验收 | 7、8、9 个位置及后续单步 Decode，核对每层每卡路径与独立投影 |
| [TP-04C4a3](#tp-04c4a3) | [稠密门控非法布局拒绝](../docs/tp/IMPLEMENTATION_PLAN.md#dense-gate-up) | 已接七项设备负向用例 | 待单卡验证 | 未验收 | 错误维度、精度、偏置、步长、输入或工作区别名均在提交前拒绝 |
| [TP-04C4b](#tp-04c4b) | [15.4 稠密 MLP 输出合并](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mlp-layout) | 已接 Down 投影、合并与残差的逐层记录及单卡对照 | 待多卡整层对照 | 未验收 | 固定输入，核对各卡合并后的输出与单卡完整 MLP 输出，检查同步边界 |
| [TP-04C4b1](#tp-04c4b1) | [稠密输出与残差证据检查](../docs/tp/IMPLEMENTATION_PLAN.md#dense-output) | Python 合成归约和残差 | 20/20 通过 | 验收成功 | 仅检查合成证据与对照方法，不含 GPU 计算 |
| [TP-04C4b2](#tp-04c4b2) | [进程双卡 MLP 与单卡完整计算对照](../docs/tp/IMPLEMENTATION_PLAN.md#dense-output) | 已接逐层同输入对照 | 待 TP2 设备验证 | 未验收 | 核对本卡贡献、各卡归约结果、全宽参考和残差只加一次 |
| [TP-04C4c](#tp-04c4c) | [15.9 Qwen3.5 MoE 路由专家权重分配](../docs/tp/QWEN35_PROCESS_MIGRATION.md#parallel-weight-layout) | 已接读取、传输和 EP 回执核对及多卡进程组，已接 C++ 生成与 Python 入口 | 待验证 | 未验收 | 逐层核对各组内 Rank 实际加载的专家编号及完整权重，路由专家无遗漏、无重复 |
| [TP-04C4c1](#tp-04c4c1) | [MoE 逐卡权重审计夹具](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-shards) | Python 原始区间与损坏证据核对 | 16/16 模拟通过 | 验收成功 | 覆盖打包、分离、非整除和空专家卡，识别错卡、错行、缺失和多读 |
| [TP-04C4c2](#tp-04c4c2) | [MoE 主机读取及错误拒绝](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-shards) | 已实现独立 C++ 读取器和检查入口 | 待编译验证 | 未验收 | 逐卡核对专家和复制权重的源区间及完整字节，非法布局或超出单张量预算须拒绝 |
| [TP-04C4c3](#tp-04c4c3) | [MoE 设备权重回读判定](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-device-weights) | Python 合成设备记录 | 16/16 模拟通过 | 验收成功 | 仅验证目标内容、布局、计费和绑定证据判读 |
| [TP-04C4c4](#tp-04c4c4) | [MoE 单卡设备权重加载与卸载](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-device-weights) | 已接 C++ 设备权重库和 CUDA 回读检查 | 待编译及 GPU 验证 | 未验收 | 按 EP 身份逐一回读，核对完整设备矩阵、失败清理、释放及精确预算重载 |
| [TP-04C4c5](#tp-04c4c5) | [EP 专家回执展开与源区间核验](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-receipt) | Python 独立判读 | 15/15 模拟通过 | 验收成功 | 按原始张量比对，覆盖非整除分配、空专家卡与错误记录 |
| [TP-04C4c6](#tp-04c4c6) | [EP 权重回执编解码与失败处置](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-receipt) | 已接 C++ 协调器及主机检查器 | 待编译及主机验证 | 未验收 | 按连接核对本卡专家和复制权重，完整加载失败只卸载一次，部分加载隔离 |
| [TP-04C4d](#tp-04c4d) | [15.9 MoE Token 路由与结果回传](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-ep-weights) | 已接入整模型前向，待正式服务验证 | 待验证 | 未验收 | 核对本地及跨卡专家选择、路由信息和返回结果与原请求、Token 一一对应，合并结果与参考一致 |
| [TP-04C4d1](#tp-04c4d1) | [专家回传记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-routes) | Python 合成证据 | 24/24 模拟通过 | 验收成功 | 仅验证位置、填充、故障判定和张量告警 |
| [TP-04C4d2](#tp-04c4d2) | [单层专家路由与多进程回传](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-routes) | 已接 C++、CUDA C++、NCCL 单层实现和独立进程检查 | 待编译及 GPU 验证 | 未验收 | 核对 EP1、EP2、EP4 下本地与远端贡献、空闲卡、共享分支及数值故障 |
| [TP-04C4e](#tp-04c4e) | [15.9 专家计算期间的请求与缓存归属](../docs/tp/QWEN35_PROCESS_MIGRATION.md#parallel-weight-layout) | 已接本卡缓存、前向及逐卡进程组，已接 C++ 生成与 Python 入口 | 待验证 | 未验收 | 核对跨卡专家计算期间请求上下文、KV、卷积历史和递归状态均保留在归属卡 |
| [TP-04C4e1](#tp-04c4e1) | [MoE 归属记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-cache) | Python 合成记录 | 35/35 模拟通过 | 验收成功 | 仅核对缓存、层绑定和专家路由证据，含 6 种缓存损坏记录 |
| [TP-04C4e2](#tp-04c4e2) | [MoE 本卡分配和专家通信前后缓存隔离](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-cache) | 已接 C++ 页池与状态槽、CUDA 事件和设备检查 | 待编译及 GPU 验证 | 未验收 | 检查请求换序、跨页、失败冻结、旧代次拒绝和原卡回收 |
| [TP-04C4e3](#tp-04c4e3) | [多卡 MoE 执行器结果判读](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-executor) | Python 逐卡核对 | 16/16 模拟通过 | 验收成功 | 仅验证五轮证据、空闲卡行数、资源归还和非首卡故障判定 |
| [TP-04C4e4](#tp-04c4e4) | [多卡 MoE 执行器的空闲参与和续算](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-executor) | 已接统一模型执行接口与 EP 组 | 待编译及 GPU 验证 | 未验收 | 按卡检查混排、空闲参与后续算、抢占重建、重复回执和卸载 |
| [TP-04C4e5](#tp-04c4e5) | [按卡生成和空闲轮判读](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-group) | Python 逐请求对比 | 17/17 模拟通过 | 验收成功 | 仅覆盖逐卡分数记录、输出归属、结束证据和分级比较判读 |
| [TP-04C4e6](#tp-04c4e6) | [专家组批次协议](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-group) | 已接 C++ 编解码及主机检查器 | 待编译及主机验证 | 未验收 | 校验多行、空闲卡、错误连接、错代、重复归属及定向拒绝 |
| [TP-04C4e7](#tp-04c4e7) | [专家组逐卡控制与生成](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-group) | 已接 C++ 进程组、Worker 和本地采样 | 待编译及 GPU 验证 | 未验收 | EP2、EP4 逐卡验证真实生成、交错解码、归还和停机 |
| [TP-04C4e8](#tp-04c4e8) | [专家组生成报告判读](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-generation) | 已补 Python 逐项故障注入 | 22/22 模拟通过 | 验收成功 | 只验组身份、逐卡能力、退出和生成结果判读 |
| [TP-04C4e9](#tp-04c4e9) | [专家组入口参数拒绝](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-generation) | 已补 C++ 正式入口与主机用例 | 待编译及主机验证 | 未验收 | 非法 EP、普通多卡误用和不支持模式均在拉起进程前拒绝 |
| [TP-04C4e10](#tp-04c4e10) | [专家组公共生成流程](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-generation) | 已接 C++ 生成、按卡分发及回收 | 待编译及 GPU 验证 | 未验收 | EP2、EP4 逐请求对照贪心输出，核对归属、逐卡资源与停机 |
| [TP-04C4e11](#tp-04c4e11) | [专家组逐卡准入预算](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-budget) | 已接 C++ 按卡选取、增长和回收 | 待编译及 GPU 验证 | 未验收 | 按归属卡独立预算，验证异构容量、增长、抢占与回收 |
| [TP-04C4e12](#tp-04c4e12) | [专家组 Python 入口与协议](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-entry) | 已接正式工厂、调度配置、握手校验 | 21/21 模拟通过 | 验收成功 | 模拟设备与原生应答，核对公开入口、组身份、路由及逐卡负载 |
| [TP-04C4e13](#tp-04c4e13) | [专家组命令行文本生成](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-entry) | 已接 run、chat 入口 | 待编译及 GPU 验证 | 未验收 | 核对 EP2、EP4 下的正式子进程、实际生成记录和 CLI 文本 |
| [TP-04C4e14](#tp-04c4e14) | [专家组服务启动及退出](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-entry) | 已接 serve、server 入口 | 待编译及 GPU 验证 | 未验收 | 逐卡加载、服务直接提交能力、路由和关停确认，不含 HTTP 并发 |
| [TP-04C4e15](#tp-04c4e15) | [专家组独立页池负载判读](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-budget) | 已补每卡独立上限检查 | 25/25 模拟通过 | 验收成功 | 只验 Python 入口及逐卡报告，包含各卡同时满载和单卡超限 |
| [TP-04C4e16](#tp-04c4e16) | [逐卡预算主机调度](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-budget) | 已补 C++ 预算及双请求调度用例 | 待编译及主机验证 | 未验收 | 核对独立限额、增长保护、撤回、分块、归属回执及两轮生成 |
| [TP-04C4e17](#tp-04c4e17) | [同一协调器的并发文本提交](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-concurrency) | Python 已拆分分词和生成等待 | 12/12 模拟通过 | 验收成功 | 单卡稠密、MoE 专家组 EP2 和 EP4，同步、流式、混合提交及逆序输出 |
| [TP-04C4e18](#tp-04c4e18) | [专家组 HTTP 并发与独立取消](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-concurrency) | Python 已接真实本机 HTTP 服务和模拟进程 | 8/8 模拟通过 | 验收成功 | EP2、EP4 直接提交、SSE、限流、取消、逐卡负载及乱序收尾 |
| [TP-04C4e19](#tp-04c4e19) | [专家组实际并发组批与状态归属](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-native) | 已接 C++ 逐卡记录，已补四组设备用例 | 待编译及 GPU 验证 | 未验收 | 同一常驻组并发生成，核对按卡绑定、组批、逐请求结果和回收 |
| [TP-04C4e20](#tp-04c4e20) | [专家组按卡生成证据判读](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-ep-native) | 已接独立请求与逐轮、逐卡校验 | 28/28 模拟通过 | 验收成功 | 核对归属、空闲卡、通信行数、采样步、释放、准确性逐级接受和证据缺失 |
| [TP-04C5](#tp-04c5) | [15.5 普通 TP 的归一化层权重布局](../docs/tp/QWEN35_PROCESS_MIGRATION.md#normalization-layout) | 已接双卡实际权重与原始向量对照 | 待 TP2 设备验证 | 未验收 | 逐层核对每卡五类归一化权重的形状和数值，区分 Q、K 各自的权重 |
| [TP-04C5a](#tp-04c5a) | [15.5 本卡归一化计算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-normalization-layout) | 完整隐藏向量和逐头计算已接逐卡对照 | 待设备验证 | 未验收 | 固定输入，对照单卡输出，按头计算时只核对本卡负责的头 |
| [TP-04C5a1](#tp-04c5a1) | [本卡归一化证据检查](../docs/tp/IMPLEMENTATION_PLAN.md#dense-norm) | Python 合成向量与归约记录 | 26/26 通过 | 验收成功 | 仅验合成数据对照和拒绝规则 |
| [TP-04C5a2](#tp-04c5a2) | [双卡完整隐藏向量归一化](../docs/tp/IMPLEMENTATION_PLAN.md#dense-norm) | 已接三处同输入单卡参考计算 | 待 TP2 设备验证 | 未验收 | 逐层检查注意力前、MLP 前及最终输出层前的实际位置 |
| [TP-04C5a3](#tp-04c5a3) | [逐头证据与全局头号检查](../docs/tp/IMPLEMENTATION_PLAN.md#head-norm) | Python 合成两类头布局与 K 页 | 28/28 通过 | 验收成功 | 仅验等分、非均分、复制头和错误证据处理 |
| [TP-04C5a4](#tp-04c5a4) | [TP2 逐头旋转与线性门控](../docs/tp/IMPLEMENTATION_PLAN.md#head-norm) | 已接正式前向与独立单卡对照 | 待设备验证 | 未验收 | 按全局头号核对 Q、实际写页 K 和门控后的 V |
| [TP-04C5a5](#tp-04c5a5) | [TP2 复制 K 头单独验证](../docs/tp/IMPLEMENTATION_PLAN.md#head-norm) | 已接相同 K 头的双卡对照 | 待单 KV 头模型验证 | 未验收 | 同一全局 K 头须保留两卡各自的投影、写页和比较记录 |
| [TP-04C5b](#tp-04c5b) | [15.5 归一化的同步边界](../docs/tp/QWEN35_PROCESS_MIGRATION.md#normalization-layout) | 已接各层输入依赖和归约次数核对 | 待 TP2 设备验证 | 未验收 | 核对上游数据就绪后各卡独立推进，保留前后投影的必要通信 |
| [TP-04C6](#tp-04c6) | [15.6 输入 Embedding 与 LM Head 的本卡存储](../docs/tp/QWEN35_PROCESS_MIGRATION.md#lm-head-layout) | 已接无独立输出头时的绑定别名，待核对显存 | 待验证 | 未验收 | 核对实际显存分配，绑定且兼容时共用一份分片，未绑定时独立加载和管理 |
| [TP-04C6a](#tp-04c6a) | [15.6 输入输出词表分片边界](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-tied-vocab) | 输入输出共用行映射，加载紧凑分片，填充路径待验证 | 待验证 | 未验收 | 核对输入输出的全局起点和有效行数，填充行不占用 Token ID |
| [TP-04C7](#tp-04c7) | [15.7 进程后端公共权重加载框架](../docs/tp/QWEN35_PROCESS_MIGRATION.md#weight-loading) | C++ 公共读取、转换与复制已接两版执行器 | 待编译及正式入口回归 | 未验收 | 核对 Qwen3 和 Qwen3.5 由各自执行器制定计划，复用同一套文件读取和显存加载逻辑，协调器只传加载信息和接收结果 |
| [TP-04C7a](#tp-04c7a) | [15.7 本卡权重分片按需读取](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-weight-loading) | 已接本卡读取与区间记录 | 待核对主机与设备分片 | 未验收 | 对照原始文件核对 TP2 的实际读取区间和本卡权重，覆盖按行、按列切分和完整复制 |
| [TP-04C7b](#tp-04c7b) | [15.7 Qwen3.5 多线程读取正确性](../docs/tp/QWEN35_PROCESS_MIGRATION.md#weight-loading) | 已接多线程读取和单目标独占写入 | 待核对 1 与 3 线程结果 | 未验收 | 同一加载计划下，对照单线程与多线程读取后的各卡权重，确认并发读取路径实际生效 |
| [TP-04C7c](#tp-04c7c) | [15.7 线性注意力三维卷积权重读取](../docs/tp/QWEN35_PROCESS_MIGRATION.md#weight-loading) | 已按 Q、K、V 通道读取完整卷积核 | 待核对各卡实际数据 | 未验收 | 逐卡对照源张量，核对本卡通道顺序及每个通道的完整卷积核 |
| [TP-04C7d](#tp-04c7d) | Qwen3.5 权重分片测试输入及独立参考 | Python 生成非零、混合精度的单文件及多文件夹具 | 7/7 通过 | 验收成功 | 仅核对文件区间、元素选取和参考字节数，不含 C++ 读取与设备结果 |
| [TP-04C7e](#tp-04c7e) | Qwen3.5 读取线程数入口校验 | Python 复用进程读取线程参数 | 6/6 通过 | 验收成功 | 核对默认值、正整数、上限和非法配置拒绝，Worker 实际线程另验 |
| [TP-04C8](#tp-04c8) | [15.8 Qwen3.5 进程后端的公共加载检查](../docs/tp/QWEN35_PROCESS_MIGRATION.md#weight-validation) | 已接加载拒绝与容量检查，实际显存不足待验证 | 待验证 | 未验收 | 覆盖文件缺失或截断、数据区间越界、类型不支持和显存不足 |
| [TP-04C8h](#tp-04c8h) | Qwen3.5 权重文件与布局的主机侧检查 | 已写 8 个单文件和分片用例 | 未运行 | 未验收 | 执行正式加载前检查，验证合法计划和指定拒绝原因 |
| [TP-04C8a](#tp-04c8a) | [15.8 Qwen3.5 本卡权重校验](../docs/tp/QWEN35_PROCESS_MIGRATION.md#weight-validation) | 已接本卡形状、精度、融合顺序、分片区间及绑定校验 | 待验证 | 未验收 | 按层类型核对必需权重的名称、形状、精度、切分和布局，不增加逐层同步 |
| [TP-04C8b](#tp-04c8b) | [15.8 普通 TP 分片一致性](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-weight-validation) | 已接 TP1 协调器复核，TP2/TP4 先用主机模拟回执 | 待验证 | 未验收 | 拒绝分片遗漏、越界和非预期重复，允许计划内复制 |
| [TP-04C8c](#tp-04c8c) | [15.8 加载错误反馈](../docs/tp/QWEN35_PROCESS_MIGRATION.md#weight-validation) | 已补加载错误范围、设备号、分片预期与实际区间、显存字节数 | 待验证 | 未验收 | 核对失败原因、影响范围及适用的 GPU 编号、权重名称、预期值与实际值 |
| [TP-04C8d](#tp-04c8d) | [15.8 TP 组加载失败后的资源清理](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-weight-validation) | 已接校验失败卸载和故障隔离，实际多卡清理待联调 | 待验证 | 未验收 | 核对各卡回收本次新增资源，共享存储只释放一次，访问状态不明的资源隔离 |
| [TP-04C8e](#tp-04c8e) | Qwen3.5 权重校验用例的输入文件 | Python 独立检查有效结构与指定损坏位置 | 10/10 通过 | 验收成功 | 仅限文件构造与检查，不含 C++ 加载 |
| [TP-04C8f](#tp-04c8f) | Qwen3.5 主机分片回执与异常处理 | 已写 25 个主机用例 | 未运行 | 未验收 | 核对 TP1、TP2、TP4 模拟回执、加载异常与卸载回调 |
| [TP-04C8g](#tp-04c8g) | Qwen3.5 单卡 Worker 加载拒绝 | 已写 7 个进程用例 | 未运行 | 未验收 | 实际进程拒绝坏文件后组内无残余 Worker |
| [TP-04D](#tp-04d) | Qwen3.5-4B 单卡进程文本生成 | 已接 TP1 贪心生成，已写独立对照用例 | 待验证 | 未验收 | FP16、Eager、单请求，固定输入逐请求对照 |
| [TP-04D1](#tp-04d1) | [14.2 加载时生成逐层执行计划](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-attention-execution) | 已接 TP1 预热前一次性绑定层序与本卡投影，已写正反层序用例 | 待编译及设备验证 | 未验收 | 对照配置和本卡权重逐层核对类型与顺序，确认层序由配置决定，连续请求复用同一计划 |
| [TP-04D2](#tp-04d2) | [14.2 Prefill 与 Decode 的逐层执行顺序](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-hybrid-attention-execution) | 已接共享层计划与逐轮分派记录，已写常驻进程对照 | 待编译及设备验证 | 未验收 | 核对每个 Prefill 分块和每步 Decode 的实际层序及注意力类型与计划一致，允许阶段专用算子 |
| [TP-04D2a](#tp-04d2a) | [逐轮层序日志判定](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-layer-plan) | Python 独立校验显式层序、间隔配置及异常记录 | 16/16 通过 | 验收成功 | 仅限合成日志，未执行 C++ 或 GPU 前向 |
| [TP-04D3](#tp-04d3) | [16.1 全注意力 KV 分页布局](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-cache-layout) | 已接 TP1 布局校验和边界读回，已写分块 Prefill 与 Decode 对照 | 待编译及设备验证 | 未验收 | 核对实际各层 K、V 的本卡头布局及位置 126、127、128 的数据 |
| [TP-04D3a](#tp-04d3a) | [分页 KV 边界记录判定](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-kv-boundary) | Python 校验正常记录、数值告警与损坏记录 | 13/13 通过 | 验收成功 | 仅限合成记录，真实设备读写见 TP-04D3 |
| [TP-04D4](#tp-04d4) | [16.1 线性注意力卷积历史布局](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-cache-layout) | 已接 TP1 固定窗口校验、短首块和跨块更新及线程对照 | 待编译及设备验证 | 未验收 | 核对各层实际通道和时间顺序、活动窗口占用及相同前缀的线程结果 |
| [TP-04D4a](#tp-04d4a) | [卷积历史记录判定](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-conv-history) | Python 独立还原窗口并识别损坏记录和数值差异 | 19/19 通过 | 验收成功 | 仅限合成记录，真实设备检查见 TP-04D4 |
| [TP-04D5](#tp-04d5) | [16.1 线性注意力递归矩阵布局](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-cache-layout) | 已接 TP1 递归矩阵校验、融合单步布局复用与线程对照 | 待编译及设备验证 | 未验收 | 按相同逻辑坐标核对各层内容、转置前后位模式和连续融合单步的转换次数 |
| [TP-04D5a](#tp-04d5a) | [递归矩阵记录判定](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-recurrent-layout) | Python 核对布局、正反向转换、数值告警与损坏记录 | 25/25 通过 | 验收成功 | 仅限合成记录，实际设备读写见 TP-04D5 |
| [TP-04D6](#tp-04d6) | [16.1 请求级缓存索引](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-hybrid-cache-layout) | 已接 TP1 多请求索引、逐项前向、换序与按代次回收 | 待编译及设备验证 | 未验收 | 同一 Worker 交替执行两请求，核对三类缓存、跨页及代次隔离。共享前缀另见 TP-04S26B |
| [TP-04D6a](#tp-04d6a) | [请求级索引记录判定](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-request-index) | Python 核对请求归属、槽位、页表及采样输入 | 18/18 通过 | 验收成功 | 仅合成记录，不含原生协议和设备执行 |
| [TP-04D6b](#tp-04d6b) | [多项批次控制帧](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-request-index) | C++ 主机协议用例已补充 | 待编译及运行 | 未验收 | 单项兼容、批次换序、重复 UUID、应答错配与残缺帧 |
| [TP-04D7](#tp-04d7) | [16.2 三类缓存的有效计算进度](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-cache-progress) | 已接逐层写入检查、段末确认及同前缀对照 | 待编译及设备验证 | 未验收 | 稠密 TP1 对照整段 Prefill、不同长度的分块和连续 Decode 的有效 KV 前缀、卷积窗口与递归矩阵 |
| [TP-04D7a](#tp-04d7a) | [三类缓存进度记录判定](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-cache-progress) | Python 核对七段输入、层级证据及数值告警 | 24/24 通过 | 验收成功 | 仅合成记录，包含错误归属、跨页历史改写和不完整证据 |
| [TP-04D7b](#tp-04d7b) | [逐层写入顺序与长度](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-cache-progress) | 已补充 C++ 主机检查 | 待编译及运行 | 未验收 | 核对单步与分块的写入顺序、缺失、重复和长度错误 |
| [TP-04D8](#tp-04d8) | [16.2 计划、计算与生成进度分开计数](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-cache-progress) | 已接公共生命周期计数和 TP1 事件对照 | 待编译及设备验证 | 未验收 | 对照分块 Prefill、连续 Decode 和下一请求的计数与本卡实际消费的 ID |
| [TP-04D8a](#tp-04d8a) | [请求进度事件判定](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-generation-counts) | Python 核对提交、前向、采样与实际输入的关联 | 18/18 通过 | 验收成功 | 仅合成记录，覆盖错代、提前计数、遗漏、重复和跨请求归属 |
| [TP-04D8b](#tp-04d8b) | [请求生命周期计数契约](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-generation-counts) | 已补充 C++ 主机用例 | 待编译及运行 | 未验收 | 核对提前一轮、重复、取消、恢复起点、非法范围及同步分块生成 |
| [TP-04D9](#tp-04d9) | [16.2 计算失败后的缓存保护](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-hybrid-cache-progress) | 已接稠密 TP1 缓存失效和 Worker 隔离，已写三组故障注入 | 待编译及设备验证 | 未验收 | 首块、第二块 Prefill 和首次 Decode 部分写入失败后不确认、不重试、不导出失败段。跨请求前缀快照尚未启用 |
| [TP-04D9a](#tp-04d9a) | [部分写入故障记录判定](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-cache-failure) | Python 核对故障位置、执行进度、输入和隔离证据 | 24/24 通过 | 验收成功 | 仅合成记录，含三组预期故障和 21 组错误证据 |
| [TP-04D9b](#tp-04d9b) | [缓存失效与续算保护](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-cache-failure) | 已补充五组 C++ 主机用例 | 待编译及运行 | 未验收 | 写入前拒绝不损坏原状态，写入中断后不得用旧进度重试 |
| [TP-04E](#tp-04e) | [Qwen3.5 单卡请求状态隔离与回收](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-request-release) | 已接销毁前后归属核对、常驻会话及取消后复用检查 | 待编译及设备验证 | 未验收 | 核对 A/B/A、取消、EOS 和卸载的逐请求归还记录。执行故障隔离见 [TP-04D9](#tp-04d9) |
| [TP-04Ea](#tp-04ea) | 单卡请求归还与状态记录判定 | Python 核对合成记录及故障判定 | 36/36 通过 | 验收成功 | 仅合成证据，含取消时在途前向和三组预期张量告警 |
| [TP-04Eb](#tp-04eb) | 单卡独占 KV 页归属检查 | 已写 12 组 C++ 主机用例 | 待编译及运行 | 未验收 | 核对活动、部分归还、空池、重复归属、遗漏、非法页号和错误引用数 |
| [TP-04Ec](#tp-04ec) | 连续请求首段缓存对照 | 已接常驻进程首段采集和逐层 FP16 对照 | 待编译及设备验证 | 未验收 | 比较同输入在长请求、取消和复用前后的有效 KV、卷积窗口和递归矩阵 |
| [TP-04E1](#tp-04e1) | [16.3 批次换序与增减后的请求状态归属](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-hybrid-request-isolation) | 已接[批次映射与整批回填](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-batch-ownership)及单卡混排对照 | 待编译及设备验证 | 未验收 | 按请求核对混排和独立运行的进度、缓存归属与生成结果。真实异步迟到结果单列 [TP-04E1c](#tp-04e1c) |
| [TP-04E1a](#tp-04e1a) | 批次映射及逐请求对照的记录判定 | Python 合成证据与故障注入 | 28/28 通过 | 验收成功 | 仅验证证据判定，含三级生成对照、不同历史跳过和张量告警 |
| [TP-04E1b](#tp-04e1b) | Worker 主机回填与旧结果保护 | 已写 21 组 C++ 主机用例 | 待编译及运行 | 未验收 | 验证换序、紧凑采样、零 ID、重复回填、迟到结果、末项错误时无部分提交 |
| [TP-04E1c](#tp-04e1c) | 异步批次完成后的结果归属 | 已接[在途映射与迟到结果校验](#tp-04b11)，实际设备跨批重叠待覆盖 | 待实现及验证 | 未验收 | 旧结果实际延迟到新批次提交后返回，核对原请求与新请求均无错误推进 |
| [TP-04E2](#tp-04e2) | [16.3 同批请求退出后其他请求续算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-request-isolation) | 已接提交前错误定位及[独占页续算对照](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-peer-exit) | 待编译及设备验证 | 未验收 | 在两次提交间分别结束、取消或拒绝 A，核对 B 进度、三类缓存及后续生成。共享页见 [TP-04E2c](#tp-04e2c) |
| [TP-04E2a](#tp-04e2a) | 同批退出记录判定 | Python 合成前向、回收与独立对照记录 | 22/22 通过 | 验收成功 | 仅合成证据，核对三种退出原因、回收时序、错误归属、缓存异常和数值告警 |
| [TP-04E2b](#tp-04e2b) | 提交前的错误归属 | 已写 10 组 C++ 主机用例 | 待编译及运行 | 未验收 | 仅单项且身份唯一时返回请求键，多项非法、身份歧义或诊断模式错误时整批拒绝 |
| [TP-04E2c](#tp-04e2c) | 同批退出后的共享前缀引用 | 已接 TP1 [共享引用与退出续算对照](../docs/tp/IMPLEMENTATION_PLAN.md#tp-shared-prefix) | 待编译及 GPU 验证 | 未验收 | A 退出及清除索引后，B 保留活动页和私有状态，能继续生成 |
| [TP-04E2d](#tp-04e2d) | 共享前缀退出记录判定 | Python 合成页号、逐层快照、回收和继续生成记录 | 21/21 通过 | 验收成功 | 仅验证合成证据，含未共享、可写尾页重叠、状态串写、退出顺序异常与漏回收 |
| [TP-04F](#tp-04f) | [Qwen3.5 稠密 TP1 显式进程入口](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-entry-identity) | C++ 协调器已报告模型类型与 PID，Python 入口已接进程组和身份校验 | 待编译及设备验证 | 未验收 | 用实际加载的模型核对单次调用与 CLI 的执行后端、进程身份及退出回收。服务入口见 [TP-04Fb](#tp-04fb) |
| [TP-04Fa](#tp-04fa) | 进程入口选择与错误握手判定 | Python 子进程模拟与非法应答检查 | 31/31 通过 | 验收成功 | 仅验证 Python 入口与回收，覆盖不支持的组合、错误 PID、代替协调器的 Worker 及进程组不符 |
| [TP-04Fb](#tp-04fb) | HTTP 监听前的 TP1 身份核对 | 已接正式模型工厂、服务创建和健康状态检查 | 待编译及设备验证 | 未验收 | 使用原生产物检查服务启动、Worker 身份、加载次数和停止回收，不含网络请求 |
| [TP-04G](#tp-04g) | Qwen3.5-4B 双卡进程文本生成 | 已接[显式单次生成入口](../docs/tp/IMPLEMENTATION_PLAN.md#tp-dense-generate)和 TP1 对照 | 待编译及设备验证 | 未验收 | 核对两类注意力分片，取得单卡基准后比对 TP2 输出 |
| [TP-04Ga](#tp-04ga) | 多卡单次生成的启动身份与退出回执 | Python 子进程模拟及异常回执 | 21/21 通过 | 验收成功 | 仅覆盖入口判定，逐卡核对顺序、进程身份、容量、重试及回收 |
| [TP-04Gb](#tp-04gb) | Qwen3.5-4B 四卡进程文本生成 | 已接显式单次生成和 TP1 对照 | 待编译及 TP4 验证 | 未验收 | 短输入和分块输入各生成 16 个 Token，保留三级判定和原始输出 |
| [TP-04Gc](#tp-04gc) | 常驻多卡会话及服务提交 | 已接模型工厂与服务，模拟子进程 | 13/13 通过 | 验收成功 | 限入口模拟。核对截止时间、UUID、逆序反馈、容量拒绝、会话复用及异常隔离 |
| [TP-04Gd](#tp-04gd) | Qwen3.5-4B 双卡常驻生成 | 已接模型工厂和流式对照 | 待编译及 TP2 验证 | 未验收 | 同一组复用两次，逐请求核对 TP1 基准、流式输出及退出 |
| [TP-04Ge](#tp-04ge) | Qwen3.5-4B 四卡常驻生成 | 已接模型工厂和流式对照 | 待编译及 TP4 验证 | 未验收 | 核对四卡身份、短输入和分块输入、逐次生成对照及退出 |
| [TP-04G1](#tp-04g1) | [16.4 TP 各卡的缓存分片归属](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-multi-gpu) | 已接按本卡分片确定三类缓存布局 | 待编译及设备验证 | 未验收 | 按层对照各卡分片计划，核对 KV 头、卷积通道和递归矩阵对应的 V 头，覆盖全注意力 KV 头按需复制 |
| [TP-04G2](#tp-04g2) | [16.4 TP 请求的公共计算进度](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-multi-gpu) | 已接逐卡批次回执汇总 | 待编译及乱序验证 | 未验收 | 核对所需结果未齐时不确认该段，乱序或重复反馈不重复累计 Token 数 |
| [TP-04G2a](#tp-04g2a) | 多卡混排和定向查询的证据判定 | Python 合成报告 | 18/18 通过 | 验收成功 | 仅覆盖两种卡数的有效记录及 16 种错误证据 |
| [TP-04G2b](#tp-04g2b) | 多卡进程组混排、定向查询和归还 | 已接 C++ 进程组及设备检查器 | 待编译及 TP2、TP4 验证 | 未验收 | 核对逐卡进度与占用、查询未命中、贪心采样、单请求归还后续算及整组退出 |
| [TP-04H](#tp-04h) | [稠密单卡混合前缀恢复](../docs/tp/IMPLEMENTATION_PLAN.md#tp-dense-prefix) | 已接 FP16 Eager 常驻入口及设备对照 | 待编译及 GPU 验证 | 未验收 | 实际恢复位置符合预期且通过清缓存后同输入的生成对照 |
| [TP-04Ha](#tp-04ha) | 单卡前缀参数及会话回执 | 已接模型工厂、启动与收尾检查 | 17/17 模拟通过 | 验收成功 | 只验 Python 会话及模拟应答，不覆盖实际缓存 |
| [TP-04Hb](#tp-04hb) | 混合前缀主机契约 | 已补 C++ 检查器 | 待编译及主机执行 | 未验收 | 核对间隔、引用、页预算和协议拒绝 |
| [TP-04I](#tp-04i) | [16.4 Qwen3.5 多卡前缀恢复位置协商](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-hybrid-common-position) | 已接[普通 TP 组内逐位置求交集](../docs/tp/IMPLEMENTATION_PLAN.md#tp-common-prefix)和[五组独立淘汰设备用例](../docs/tp/IMPLEMENTATION_PLAN.md#tp-prefix-eviction) | 待编译及 GPU 验证 | 未验收 | 核对 TP2 离散快照交集、请求边界和空交集，确认选取位置无需经协调器往返。关联 [KV-17A](#kv-17a) |
| [TP-04Ia](#tp-04ia) | 多卡前缀会话配置与回执 | 已接 TP2、TP4 模拟会话 | 9/9 通过 | 验收成功 | 只验证 Python 入口和模拟收发，未执行 NCCL 或模型计算 |
| [TP-04Ib](#tp-04ib) | 多卡离散候选与回执判定 | 已补 C++ 主机检查器 | 待编译及主机执行 | 未验收 | 核对逐位置求交集、空集合、通信异常传播及不完整或矛盾的恢复回执 |
| [TP-04Ic](#tp-04ic) | TP2 缓存冷热生成对照 | 已接常驻设备入口 | 待编译及 GPU 验证 | 未验收 | 真实命中、部分命中、清空、淘汰及 Decode 保存后，对照同组冷请求生成 |
| [TP-04Id](#tp-04id) | 两卡独立淘汰后的恢复记录判定 | 已补 Python 合成逐卡记录 | 22/22 模拟通过 | 验收成功 | 仅验证淘汰回执、候选交集、续算位置和逐层索引的判定，设备执行归 TP-04I |
| [TP-04J](#tp-04j) | [20.5 全项目默认入口切换至进程后端](../docs/tp/QWEN35_PROCESS_MIGRATION.md#default-backend) | 已确认，待实现 | 待验证 | 未验收 | 按[依赖清单](#tp-04a)逐入口核对全部保留组合的实际默认路径，移除旧线程后端由 [TP-04](#tp-04) 单独验收 |
| [TP-04J1](#tp-04j1) | [20.5 默认后端分批切换](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-default-backend) | 已确认，待实现 | 待验证 | 未验收 | 仅切换已验证的模型、设备及功能组合，未切换组合沿用原选择规则 |
| [TP-04J2](#tp-04j2) | [20.5 单卡默认进程路径](../docs/tp/QWEN35_PROCESS_MIGRATION.md#default-backend) | 已确认，待实现 | 待验证 | 未验收 | 省略后端配置时，TP1 由 C++ 协调进程和一个 GPU Worker 完成推理 |
| [TP-04J3](#tp-04j3) | [20.5 多卡默认进程路径](../docs/tp/QWEN35_PROCESS_MIGRATION.md#default-backend) | 已确认，待实现 | 待验证 | 未验收 | 省略后端配置时，普通多卡 TP 由副本内的协调进程管理每卡一个 GPU Worker |
| [TP-04J4](#tp-04j4) | [20.5 进程后端失败时禁止自动回退到线程](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-default-backend) | 已确认，待实现 | 待验证 | 未验收 | 显式选择不支持的进程组合时说明原因，进程启动或运行故障时明确上报，均不自动改用线程后端 |
| [TP-04J5](#tp-04j5) | [20.5 迁移期间保留线程后端对照](../docs/tp/QWEN35_PROCESS_MIGRATION.md#default-backend) | 已确认，待实现 | 待验证 | 未验收 | 旧线程后端可独立对照，不影响已切换组合的默认选择 |
| [TP-04K](#tp-04k) | 全项目共用一套请求调度框架 | 已确认[调度器与协调器同处一个 C++ 进程](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-scheduler)，待实现 | 待验证 | 未验收 | 核对各模型是否复用公共调度流程，以及每个副本内两个模块的进程身份 |
| [TP-04L](#tp-04l) | [连续批处理、线程设计与预期收益](../docs/tp/QWEN35_PROCESS_MIGRATION.md#batching-and-threads) | 已确认[调度器的五个模块](../docs/tp/QWEN35_PROCESS_MIGRATION.md#scheduler-modules)、[准入与组批共用预算](#tp-04l13e)、[连续批处理](#tp-04l4)、[入口限流与转发](#tp-04l5a)、[副本统一排队](#tp-04l5b)、[准入顺序](#tp-04l6)、[动态分块](#tp-04l2d)、[按需分配](#tp-04l16)、[入队前容量检查](#tp-04l24)、[资源准入六项原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#admission-proposal)、[同批混排](#tp-04l26)、[Decode 优先分配预算](#tp-04l26a)和[跨轮公平性四条规则](#tp-04l26b)，待实现 | 待确定评估方案 | 未验收 | 已确认[启动预算下限](#tp-04l26c)与[协调进程三线程分工](#tp-04l27)。已确认[五处等待](#tp-04l3)的处理方案及[调度与 GPU 计算重叠](#tp-04l28)的复核规则。性能见 [TP-04L28d](#tp-04l28d) |
| [TP-04L1](#tp-04l1) | [Qwen3.5 分块 Prefill 的执行阶段](../docs/tp/QWEN35_PROCESS_MIGRATION.md#chunked-prefill) | 稠密单卡常驻会话已接分块、动态缩块与逐轮续算 | 待验证 | 未验收 | 核对中间块完成后不切回 `NONE`，最后一块完成且需要继续生成时才转入 `DECODE` |
| [TP-04L2](#tp-04l2) | [分块调度与跨轮续算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#chunked-prefill-policy) | 稠密单卡常驻会话已接分块、动态缩块与逐轮续算 | 待验证 | 未验收 | 核对长输入的两个分块之间可以调度其他请求，续算正确性见 [TP-04L2c](#tp-04l2c) |
| [TP-04L2a](#tp-04l2a) | [进程后端默认启用分块 Prefill](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-overflow) | 稠密单卡常驻会话已接分块、动态缩块与逐轮续算 | 待验证 | 未验收 | 不指定分块参数时，超过单轮预算的合法长输入能分轮完成 |
| [TP-04L2b](#tp-04l2b) | [复用 Prefill 分块大小参数](../docs/tp/QWEN35_PROCESS_MIGRATION.md#chunked-prefill-policy) | 稠密单卡常驻会话已接分块、动态缩块与逐轮续算 | 待验证 | 未验收 | 核对分块大小与副本每轮 Token 预算可独立配置 |
| [TP-04L2c](#tp-04l2c) | [Qwen3.5 跨轮续算正确性](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-chunked-prefill-scheduling) | 稠密单卡常驻会话已接分块、动态缩块与逐轮续算 | 待验证 | 未验收 | 核对块间跳过调度时进度不变，恢复调度后各卡从同一有效位置续算，无遗漏或重复计算 |
| [TP-04L2d](#tp-04l2d) | [Prefill 动态分块](../docs/tp/QWEN35_PROCESS_MIGRATION.md#dynamic-prefill) | 稠密单卡常驻会话已接分块、动态缩块与逐轮续算 | 待验证 | 未验收 | 核对实际块长随本轮余量变化，按实际安排量扣减预算且不改变单块上限 |
| [TP-04L2e](#tp-04l2e) | [剩余额度不足最小合法分块时延后](../docs/tp/QWEN35_PROCESS_MIGRATION.md#dynamic-prefill) | 准入、续算及预排均按实际最小步长判断 | 待编译及进程验证 | 未验收 | 核对延后时不扣减预算、不推进进度，下一轮重新评估 |
| [TP-04L2f](#tp-04l2f) | [最小合法分块与中间块对齐](../docs/tp/QWEN35_PROCESS_MIGRATION.md#prefill-chunk-limits) | 已接加载上报、TP 约束合并与结束位置对齐 | 待编译及进程验证 | 未验收 | 普通文本无额外限制时最小为 1 个 Token。执行器上报限制，C++ 调度器选最大合法中间块。[启动预算下限](#tp-04l26c)单独校验 |
| [TP-04L2g](#tp-04l2g) | [Prefill 短尾块处理](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-prefill-chunk-selection) | 已接尾块下限、避免非法余量和恢复长度限制 | 待编译及进程验证 | 未验收 | 剩余输入短于常规中间块最小长度时，按尾块限制和预算判断能否完成，核对最终进度和实际生成结果 |
| [TP-04L2g1](#tp-04l2g1) | 分块限制与预算轨迹判定 | 已接 Python 模拟与异常证据 | 31/31 通过 | 验收成功 | 仅核对合法位置枚举与损坏记录拒绝 |
| [TP-04L2g2](#tp-04l2g2) | 分块约束的主机调度回归 | 已接 C++ 加载、选档和跨轮调度 | 待编译及主机验证 | 未验收 | 逐项核对 19 个场景的实际返回、命令次序和额度 |
| [TP-04L3](#tp-04l3) | [连续批处理下的五处等待](../docs/tp/QWEN35_PROCESS_MIGRATION.md#batching-waits) | 已调整普通 TP 生成前后的查询及跨卡收包，其他分项继续迁移 | 分项验证 | 未验收 | 分别核对[多请求准入](#tp-04l3a)、[应答乱序接收](#tp-04l3e)、[进程组加锁范围](#tp-04l3k)、[正常收尾取消额外全组 KV 查询](#tp-04l3n)和[常驻会话并发收发](#tp-04l3r) |
| [TP-04L3a](#tp-04l3a) | [正常准入前取消全组同步状态查询](../docs/tp/QWEN35_PROCESS_MIGRATION.md#multi-request-admission) | 稠密单卡已接多请求上下文及本卡准入检查 | 待验证 | 未验收 | 核对 C++ 调度器按已维护的状态和资源预算准入，无需逐请求查询全组是否空闲 |
| [TP-04L3b](#tp-04l3b) | [同一副本的多请求执行上下文](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-multi-request-admission) | 稠密单卡已接多请求上下文及本卡准入检查 | 待验证 | 未验收 | Worker 按请求独立维护状态。并发上限为 1 时仍沿用同一框架 |
| [TP-04L3c](#tp-04l3c) | [Worker 本卡准入安全检查](../docs/tp/QWEN35_PROCESS_MIGRATION.md#multi-request-admission) | 稠密单卡已接多请求上下文及本卡准入检查 | 待验证 | 未验收 | 防止重复创建、覆盖其他请求状态和使用[未经确认的资源](#tp-04ab1) |
| [TP-04L3d](#tp-04l3d) | [按需查询 Worker 状态](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-executor) | [稠密单卡已核对多请求的进度和占用](../docs/tp/IMPLEMENTATION_PLAN.md#request-query-tp1)，目标缺失或代次不符只反馈给查询方 | 待编译及设备验证 | 未验收 | 对照同批退出与抢占重入，核验未命中后其他请求和新代次仍可续算 |
| [TP-04L3d1](#tp-04l3d1) | 按需查询的主机协议检查 | 已补 12 个 C++ 主机用例 | 待编译及运行 | 未验收 | 检查命中、查无记录、代次不符、账目冲突、错误范围和畸形帧 |
| [TP-04L3d2](#tp-04l3d2) | 同批查询记录判定 | Python 合成检查 | 3/3 通过 | 验收成功 | 只覆盖查询证据缺失、请求归属和续算位置错误的识别 |
| [TP-04L3e](#tp-04l3e) | [跨 Worker 乱序接收应答](../docs/tp/QWEN35_PROCESS_MIGRATION.md#worker-replies) | 已确认非阻塞接收，已接多卡控制事务分连接收帧，已写半帧用例 | 待验证 | 未验收 | 一条连接延迟或消息未读完时，其他就绪连接仍可接收完整应答 |
| [TP-04L3f](#tp-04l3f) | [Worker 应答归属](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-reply-correlation) | 已接指令、连接、逐行代次核对、[提前一轮交错接收](#tp-04l3f1)、[普通批次](#tp-04l3f2)与[归还期间定向查询](#tp-04l3f4) | 待验证 | 未验收 | 核对会话、指令序号和来源 Worker，按需核对请求 UUID、生成步和资源代次。允许乱序，防止重复生效，无法匹配时记录异常且不更新请求状态 |
| [TP-04L3f1](#tp-04l3f1) | [首轮与提前续算的乱序应答](../docs/tp/IMPLEMENTATION_PLAN.md#tp-paired-receipts) | 已接普通 TP 通信线程和主机用例 | 待编译和主机运行 0/4 | 未验收 | 检查无续算封口、首卡先到后续发、同卡跨轮倒序与重复尾帧。禁止提前提交公共结果 |
| [TP-04L3f2](#tp-04l3f2) | [普通多卡批次中的定向只读查询](../docs/tp/IMPLEMENTATION_PLAN.md#batch-target-query) | 已接 C++ 通信线程和双卡对端 | 待编译和主机运行 0/4 | 未验收 | 交换快慢卡，核对查询先返回和查询半帧晚于整批的结果与通知 |
| [TP-04L3f3](#tp-04l3f3) | [定向查询对端协议模拟](../docs/tp/IMPLEMENTATION_PLAN.md#batch-target-query) | Python 双进程 | 4/4 通过 | 验收成功 | 仅验证对端的逐卡时序和证据，不覆盖 C++ 交接 |
| [TP-04L3f4](#tp-04l3f4) | [归还、独立计算与定向查询的应答归属](../docs/tp/IMPLEMENTATION_PLAN.md#release-target-query) | C++ 已接普通 TP 归还、抢占和独立批次 | 待编译和主机运行 0/14 | 未验收 | 核对迟到的补发、预留序号、查询未命中和故障隔离 |
| [TP-04L3f5](#tp-04l3f5) | [归还期间的定向查询对端模拟](../docs/tp/IMPLEMENTATION_PLAN.md#release-target-query) | Python 双卡控制帧 | 14/14 通过 | 验收成功 | 只核对对端帧和先后条件，不代表主机或设备通过 |
| [TP-04L3g](#tp-04l3g) | [独立应答的及时转交](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-worker-replies) | 已接归还、抢占、独立续算、早到计算进度及组故障通知 | 待编译及主机、进程验证 | 未验收 | 本卡确认和异常事件校验后立即转交调度与控制线程，无需等待无关 Worker |
| [TP-04L3g1](#tp-04l3g1) | 归还和独立批次交错的报告判定 | Python 合成检查 | 28/28 通过 | 验收成功 | 只验证交付顺序、部分确认数、预算与失败归属的报告判定 |
| [TP-04L3g2](#tp-04l3g2) | 逐卡归还的主机交接 | 已写 C++ 套接字与调度用例 | 待编译及运行 | 未验收 | TP2 仅终态可登记，TP4 控制线程登记第一卡后才允许其余卡确认，另测末卡超时 |
| [TP-04L3g3](#tp-04l3g3) | 事务等待中的进程组隔离 | 已接 C++ 故障通知与新请求暂存，已写主机用例 | 待编译及运行 | 未验收 | 隔离唤醒不代替原回执，取消仍有效，只有新组接收后续生成 |
| [TP-04L3h](#tp-04l3h) | [多卡结果的汇总条件](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-worker-replies) | 已接整组批次核对及归还期间的独立续算 | 待编译及多卡验证 | 未验收 | 必要分片缺失或无效时禁止使用部分结果，无关任务仍可推进 |
| [TP-04L3i](#tp-04l3i) | [应答乱序下的计算语义与顺序](../docs/tp/QWEN35_PROCESS_MIGRATION.md#worker-replies) | 已确认保持原有语义，已保留按 Rank 排列的结果 | 待验证 | 未验收 | 变更应答到达顺序，核对集合通信顺序、分片拼接顺序及输出 |
| [TP-04L3j](#tp-04l3j) | [Worker 控制连接独占收发](../docs/tp/QWEN35_PROCESS_MIGRATION.md#worker-connection-ownership) | 已接[单线程收发](../docs/tp/IMPLEMENTATION_PLAN.md#worker-io-owner)，调用线程只提交任务 | 待编译及验证 | 未验收 | 核对只有通信线程直接收发心跳、查询和计算指令，其他线程通过消息提交任务 |
| [TP-04L3k](#tp-04l3k) | [进程组通信锁的持有范围](../docs/tp/QWEN35_PROCESS_MIGRATION.md#worker-connection-ownership) | 已移除跨计算和通信等待的大锁，普通批次已接[定向查询](#tp-04l3f2)与[逐卡心跳](#tp-04l3k1) | 待编译及验证 | 未验收 | 核对计算及等待应答期间不持续持有进程组通信锁，其他就绪连接仍可处理 |
| [TP-04L3k1](#tp-04l3k1) | [普通多卡计算期间的显式与自动心跳](../docs/tp/IMPLEMENTATION_PLAN.md#batch-heartbeat) | C++ 已接普通批次及抢占归还 | 待编译及主机运行 0/20 | 未验收 | 一张卡保持计算，另一张卡先探测。核对自动触发、查询顺序、跨批次半帧和故障隔离 |
| [TP-04L3k2](#tp-04l3k2) | [双进程心跳对端与异常帧](../docs/tp/IMPLEMENTATION_PLAN.md#batch-heartbeat) | Python 协议模拟 | 20/20 通过 | 验收成功 | 只验对端和传输证据，自动触发时刻及通信线程另验 |
| [TP-04L3l](#tp-04l3l) | [线程间消息交接的同步保护](../docs/tp/QWEN35_PROCESS_MIGRATION.md#worker-connection-ownership) | 已接有序队列、独立结果和异常通知 | 待编译及验证 | 未验收 | 核对并发交接期间共享消息内容完整，未发生丢失或重复交付 |
| [TP-04L3m](#tp-04l3m) | [进程生命周期与连接关闭的同步保护](../docs/tp/QWEN35_PROCESS_MIGRATION.md#worker-connection-ownership) | 已接停止拒收、在途收尾和故障回收 | 待编译及验证 | 未验收 | 核对启停和故障清理期间无关闭后读写或重复回收 |
| [TP-04L3m1](#tp-04l3m1) | Worker 慢响应与故障夹具 | Python 双进程应答顺序、放行与故障注入 | 3/3 通过 | 验收成功 | 只核对控制协议夹具，未运行 C++ 进程组 |
| [TP-04L3m2](#tp-04l3m2) | 正式进程组的通信交接与退出 | 已接 4 项 C++ 主机用例 | 待编译及验证 | 未验收 | 核对慢卡期间提交与快照、并发交接、在途停止、故障清理及重启 |
| [TP-04L3n](#tp-04l3n) | [正常收尾取消额外全组同步查询](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-kv-cleanup) | Qwen3 普通 TP 的 KV 和 Graph 报告已复用收尾回执 | 未编译 | 未验收 | 核对正常生成后的 KV 检查和 Graph 报告均无需再向全组同步查询请求状态 |
| [TP-04L3o](#tp-04l3o) | [并发请求的 KV 引用隔离](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-kv-cleanup) | 稠密执行器已按活动引用归还，已补 TP1、TP2、TP4 进程检查 | 待设备验证 | 未验收 | A 收尾时只解除 A 的引用，B 的共享前缀和独占 KV 页继续有效 |
| [TP-04L3p](#tp-04l3p) | [按需检查请求 KV 泄漏](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-kv-cleanup) | 已接显式逐卡查询、活动表交叉核实及共享页池检查 | 待验证 | 未验收 | 区分 A 未解除的引用、B 正常占用和公共缓存保留的页 |
| [TP-04L3p1](#tp-04l3p1) | 逐卡请求持有状态合成报文 | 已提供独立消息体检查 | 合成 19/19 | 验收成功 | 仅验合成证据 |
| [TP-04L3p2](#tp-04l3p2) | 逐卡诊断原生协议 | 已接正式 C++ 编解码 | 待主机验证 | 未验收 | 逐字节回编码，拒绝缺失、迟到及错代次 |
| [TP-04L3p3](#tp-04l3p3) | 共享页池引用残留 | 已接按代次归属核对 | 待主机验证 | 未验收 | 核对合法保留、额外引用和错误淘汰 |
| [TP-04L3p4](#tp-04l3p4) | 单卡与多卡共享前缀的按需诊断 | 已补进程组入口用例 | 待设备验证 | 未验收 | TP1、TP2、TP4 各卡分别报告请求持有、换代及退出 |
| [TP-04L3q](#tp-04l3q) | [常驻进程与模型权重复用](../docs/tp/QWEN35_PROCESS_MIGRATION.md#session-concurrency) | 已确认保留，待验证进程端迁移 | 待验证 | 未验收 | 同一副本连续处理请求，核对协调进程与各 Worker 身份不变，普通请求结束后无需重新加载权重 |
| [TP-04L3r](#tp-04l3r) | [Python 会话并发提交](../docs/tp/QWEN35_PROCESS_MIGRATION.md#session-concurrency) | 已接常驻会话与普通 TP HTTP 并发提交 | 待联调及设备验证 | 未验收 | A 尚未结束时，Python 已通过同一会话向 C++ 提交 B，分别核对名额充足和已满两种情况 |
| [TP-04L3s](#tp-04l3s) | [同一会话按请求分发响应](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-session-concurrency) | 已接序号与 UUID 校验、逐请求事件分发 | 待联调及设备验证 | 未验收 | 核对交错返回的 Token、最终结果和错误均按内部 UUID 交给对应调用方，单个请求内 Token 顺序正确 |
| [TP-04L4](#tp-04l4) | [8.1 WeaveInfer 默认采用连续批处理](../docs/tp/QWEN35_PROCESS_MIGRATION.md#continuous-batching) | 稠密单卡已接[逐轮调度](../docs/tp/IMPLEMENTATION_PLAN.md#generation-rounds)、FCFS 与抢占重排 | 待验证 | 未验收 | 使用默认调度配置，核对同一副本能在原批次仍有请求运行时准入新请求并动态组批 |
| [TP-04L5](#tp-04l5) | [8.2.1 每个副本的请求队列与运行集合](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-queues) | 稠密单卡已接[逐轮调度](../docs/tp/IMPLEMENTATION_PLAN.md#generation-rounds)、FCFS 与抢占重排 | 待验证 | 未验收 | 按副本逐轮核对等待队列、运行集合和计算批次的成员关系，区分跳过本轮与正式抢占 |
| [TP-04L5a](#tp-04l5a) | [8.2.1 Python 服务入口限流与转发](../docs/tp/QWEN35_PROCESS_MIGRATION.md#entry-queue-boundary) | 普通 TP 并发协议已直送，副本池与旧会话保留兼容队列 | 待原生联调 | 未验收 | 校验或限流未通过时不提交，通过后直接转发，Python 不再维护推理等待队列。见[总数上限](#tp-04l5a1)与[名额归还](#tp-04l5a2) |
| [TP-04L5a1](#tp-04l5a1) | [入口未结束请求总数上限与过载响应](../docs/tp/QWEN35_PROCESS_MIGRATION.md#entry-request-limit) | 已按服务进程共用上限，默认不限，满额返回 503 | 待真实副本验证 | 未验收 | 每个 Python 服务进程合计所服务的各副本，默认不限，可配置上限。满额时新推理请求返回 HTTP 503，取消仍可受理 |
| [TP-04L5a2](#tp-04l5a2) | [单次提交的入口名额占用与归还](../docs/tp/QWEN35_PROCESS_MIGRATION.md#entry-request-limit) | 已实现 UUID 登记、提交失败撤销与最终应答归还 | 待抢占及原生收尾验证 | 未验收 | 同一 UUID 只计一次，抢占重新入队不重计，收尾中仍计入。确认结束或提交前明确失败时只归还一次 |
| [TP-04L5a3](#tp-04l5a3) | HTTP 入口并发与限流模拟 | 正式 Python HTTP 服务对接模拟执行端 | 20/20 通过 | 验收成功 | 仅核对 HTTP、会话和参数适配，不含真实 C++ 排队、GPU 或 DP 调度 |
| [TP-04L5b](#tp-04l5b) | [8.2.1 C++ 调度器统一管理副本排队](../docs/tp/QWEN35_PROCESS_MIGRATION.md#entry-queue-boundary) | 稠密单卡已接[逐轮调度](../docs/tp/IMPLEMENTATION_PLAN.md#generation-rounds)、FCFS 与抢占重排 | 待验证 | 未验收 | 每个副本仅一条推理等待队列。运行名额已满时新请求可通过容量检查入队，抢占后由原副本重新排队 |
| [TP-04L5b1](#tp-04l5b1) | [单卡生成等待队列主机协议](../docs/tp/IMPLEMENTATION_PLAN.md#generation-queue) | C++ 会话接入及 6 项主机用例已编写 | 待编译与主机运行 | 未验收 | 检查排队次序、等待与运行取消、非法输入隔离及管理命令边界，核对模拟 Worker 实收指令 |
| [TP-04L6](#tp-04l6) | [8.2.2 等待请求默认按 FCFS 准入](../docs/tp/QWEN35_PROCESS_MIGRATION.md#default-scheduling-policy) | 稠密单卡已接[逐轮调度](../docs/tp/IMPLEMENTATION_PLAN.md#generation-rounds)、FCFS 与抢占重排 | 待验证 | 未验收 | 同一副本使用默认配置，多个等待请求均满足条件且只剩一个名额时，核对先入队的请求先获准执行 |
| [TP-04L6a](#tp-04l6a) | [正式抢占后保留首次入队序号](../docs/tp/QWEN35_PROCESS_MIGRATION.md#preemption-requeue) | 稠密单卡已接[逐轮调度](../docs/tp/IMPLEMENTATION_PLAN.md#generation-rounds)、FCFS 与抢占重排 | 待验证 | 未验收 | 核对各副本独立分配递增序号，反复抢占仍沿用原序号。FCFS 按原序号排序，优先级模式同级按原序号排序 |
| [TP-04L7a](#tp-04l7a) | [8.2.3 服务启动时选择调度策略](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-priority) | 单卡常驻入口已接[调度策略与启动回执](../docs/tp/IMPLEMENTATION_PLAN.md#admission-policy) | 参数模拟通过，待原生确认 | 未验收 | 核对省略参数、显式 fcfs 和 priority 时各副本实际采用的策略 |
| [TP-04L7b](#tp-04l7b) | [8.2.3 请求优先级字段与授权](../docs/tp/QWEN35_PROCESS_MIGRATION.md#priority-validation) | HTTP 已校验并向稠密单卡会话传递整数，原生排序待联调 | 入口与消息模拟通过 | 未验收 | 两种模式均接受省略字段和整数 0，优先级模式下授权客户端的非零整数原样传给 C++ 调度器 |
| [TP-04L7b1](#tp-04l7b1) | [优先级参数错误的 HTTP 400 响应](../docs/tp/QWEN35_PROCESS_MIGRATION.md#priority-validation) | 正式 HTTP 入口已在登记前拒绝非法优先级 | 回环 HTTP 400，模拟接收端零提交 | 验收成功 | 字段类型非法或 FCFS 收到非零整数时，Python 服务返回 400，请求不入队 |
| [TP-04L7b2](#tp-04l7b2) | [优先级权限不足的 HTTP 403 响应](../docs/tp/QWEN35_PROCESS_MIGRATION.md#priority-validation) | 非零优先级需要服务端授权 | 回环 HTTP 403，模拟接收端零提交 | 验收成功 | 优先级模式下，无相应权限的客户端指定非零整数时，Python 服务返回 403，请求不入队 |
| [TP-04L7c](#tp-04l7c) | [8.2.3 优先级模式的准入顺序](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-priority) | 已接单卡按数值与首次入队序号稳定排序 | 待编译与原生联调 | 未验收 | 核对同一副本内数值小的请求优先，同值按 FCFS 准入 |
| [TP-04L7d](#tp-04l7d) | [服务策略与常驻会话模拟](../docs/tp/IMPLEMENTATION_PLAN.md#admission-policy) | 已接正式 Python 适配与模拟协调器 | 30/30 通过 | 验收成功 | 校验参数、HTTP、授权、整数传递、能力回执与交错返回 |
| [TP-04L7e](#tp-04l7e) | [单卡准入与抢占主机检查](../docs/tp/IMPLEMENTATION_PLAN.md#admission-policy) | 已编写 20 项 C++ 用例 | 待编译与主机运行 | 未验收 | 核对排序、搜索、时间、预留与抢占重算 |
| [TP-04L8a](#tp-04l8a) | [8.2.4 队首请求的跳过与复查](../docs/tp/QWEN35_PROCESS_MIGRATION.md#head-of-line) | 已接单卡有限搜索，异构页需求另有主机用例 | 待主机验证与差异化资源联调 | 未验收 | 分别核对 FCFS 和优先级模式下的准入顺序、被跳过请求的排队位置及下一轮复查 |
| [TP-04L8b](#tp-04l8b) | [8.2.4 每轮向后搜索的请求数上限](../docs/tp/QWEN35_PROCESS_MIGRATION.md#head-of-line) | 已接单卡有限搜索，异构页需求另有主机用例 | 待主机验证与差异化资源联调 | 未验收 | 核对受阻队首之后第 8 和第 9 个请求的检查边界、逐轮计数及关闭跳过时的准入行为 |
| [TP-04L8c](#tp-04l8c) | [8.2.4 搜索上限性能对比](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-head-of-line) | 已确认对比 0、8、16、32，待实现后评估 | 待实测 | 未验收 | 固定请求到达顺序及资源条件，对比调度耗时、吞吐量和排队延迟，单独观察队首长请求的等待时间 |
| [TP-04L9a](#tp-04l9a) | [8.2.5 等待保护的触发条件](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-starvation) | 已接单卡累计等待和单对象保护，默认 5000 毫秒 | 待编译与原生联调 | 未验收 | 在 FCFS 和优先级模式下核对默认及自定义阈值的候选资格边界，跳过本轮不重置计时 |
| [TP-04L9b](#tp-04l9b) | [8.2.5 每个副本的保护对象选择](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-starvation) | 已接单卡累计等待和单对象保护，默认 5000 毫秒 | 待编译与原生联调 | 未验收 | 多个请求达到阈值时选择等待最久者，保持原优先级和 WAITING 状态 |
| [TP-04L9c](#tp-04l9c) | [8.2.5 逻辑预留与资源使用边界](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-starvation) | 已接单卡逻辑预留、准入和取消解除，故障路径待验 | 待编译与原生联调 | 未验收 | 核对仅限制竞争预留额度的新请求，已有任务正常增长，独立资源及余量仍可使用 |
| [TP-04L9d](#tp-04l9d) | [8.2.5 解除等待保护和预留](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-starvation) | 已接单卡逻辑预留、准入和取消解除，故障路径待验 | 待编译与原生联调 | 未验收 | 核对准入、取消、超时和异常结束后无残留保护或重复记账 |
| [TP-04L9e](#tp-04l9e) | [8.2.5 超出副本最大可用容量的请求](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-starvation) | 稠密单卡已接 KV 静态上限检查，其他资源待接 | 待验证 | 未验收 | 最低需求超过副本容量时不进入等待保护。最低需求见 [TP-04L22a](#tp-04l22a)，副本容量见 [TP-04L23](#tp-04l23)，检查时机见 [TP-04L24](#tp-04l24) |
| [TP-04L10a](#tp-04l10a) | [8.3.1 自动计算并发上限](../docs/tp/QWEN35_PROCESS_MIGRATION.md#max-batch) | 稠密单卡已接自动和显式预算，常驻会话最多 16 槽 | 待验证 | 未验收 | 省略参数与显式指定 `-1` 时，核对各副本根据可用资源计算的并发上限 |
| [TP-04L10b](#tp-04l10b) | [8.3.1 每个副本的显式并发上限](../docs/tp/QWEN35_PROCESS_MIGRATION.md#max-batch) | 稠密单卡已接自动和显式预算，常驻会话最多 16 槽 | 待验证 | 未验收 | 指定正整数 N，核对每个副本独立限制最多 N 个运行请求，资源不足时允许少于 N 个 |
| [TP-04L10c](#tp-04l10c) | [8.3.1 运行集合的并发计数](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-max-batch) | 稠密单卡按轮复核，未选中的运行请求仍占名额 | 待验证 | 未验收 | 本轮跳过的运行请求仍占名额，等待请求不占名额，腾出名额后仍检查资源可用性 |
| [TP-04L10d](#tp-04l10d) | [单卡多槽会话与参数回执模拟](../docs/tp/IMPLEMENTATION_PLAN.md#generation-rounds) | 正式 Python 入口对接模拟协调器 | 22/22 通过 | 验收成功 | 仅覆盖并发应答关联、预算及重试校验 |
| [TP-04L10e](#tp-04l10e) | [单卡调度器主机控制流](../docs/tp/IMPLEMENTATION_PLAN.md#generation-rounds) | C++ 调度及 21 项主机用例已编写 | 待编译与主机运行 | 未验收 | 核对调度计划、抢占重算、故障隔离和收尾 |
| [TP-04L10f](#tp-04l10f) | [单卡常驻会话混排及并发 Decode 生成](../docs/tp/IMPLEMENTATION_PLAN.md#generation-rounds) | 已编写 2 项正式入口用例 | 待编译及 GPU 验证 | 未验收 | 对照逐请求独立生成，检查实际批次与原始采样行 |
| [TP-04L11](#tp-04l11) | [8.3.2 每轮 Token 上限的取值与计算时机](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-limit) | 稠密单卡已接自动和显式预算，常驻会话最多 16 槽 | 待验证 | 未验收 | 核对启动时确定上限，运行时每轮在该上限内重新分配预算。参数选择规则见 [TP-04AE5](#tp-04ae5) |
| [TP-04L12a](#tp-04l12a) | [8.3.2 Prefill 与 Decode 共用每轮预算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-counting) | 稠密单卡按实际计算位置共用每轮预算 | 待验证 | 未验收 | 核对本轮所有请求的计算量合计受同一上限约束 |
| [TP-04L12b](#tp-04l12b) | [8.3.2 普通 Prefill 计数](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-counting) | 稠密单卡按实际计算位置共用每轮预算 | 待验证 | 未验收 | 按本轮实际安排的输入 Token 数计入 |
| [TP-04L12c](#tp-04l12c) | [8.3.2 分块 Prefill 计数](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-counting) | 稠密单卡按实际计算位置共用每轮预算 | 待验证 | 未验收 | 只计入本轮分块长度 |
| [TP-04L12d](#tp-04l12d) | [8.3.2 普通 Decode 计数](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-counting) | 稠密单卡按实际计算位置共用每轮预算 | 待验证 | 未验收 | 普通解码每个请求每步通常计 1 个 Token |
| [TP-04L12e](#tp-04l12e) | [8.3.2 Prefix Cache 命中计数](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-counting) | 已接实际恢复位置与计算区间核对 | 待主机验证 | 未验收 | 排除完整复用且无需重算的位置 |
| [TP-04L12e1](#tp-04l12e1) | 前缀命中与组内预算合成记录 | 已补预算证据核对 | 合成 25/25 | 验收成功 | 仅核对判定器和异常证据 |
| [TP-04L12e2](#tp-04l12e2) | 单卡恢复后扣减 | 已补实际发布和命中用例 | 待设备验证 | 未验收 | TP1 检查首块、采样输出及活动页归零 |
| [TP-04L12f](#tp-04l12f) | [8.3.2 抢占后重算计数](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-counting) | 稠密单卡按实际计算位置共用每轮预算 | 待验证 | 未验收 | 重算位置在重新计算的轮次计入一次 |
| [TP-04L12g](#tp-04l12g) | [8.3.2 MTP 计数](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-counting) | 已按[方案 C](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-budget)扣账，待模型联调 | 待验证 | 未验收 | 主模型按实际参与验证的候选数 K 加 1 计数。核对基本位置只计一次，验证后拒绝候选不退还预算 |
| [TP-04L13a](#tp-04l13a) | [8.3.2 每副本独立预算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-constraints) | 稠密单卡按实际计算位置共用每轮预算 | 待验证 | 未验收 | 核对各副本独立扣减本轮额度，互不借用 |
| [TP-04L13b](#tp-04l13b) | [8.3.2 跨轮额度](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-constraints) | 稠密单卡按实际计算位置共用每轮预算 | 待验证 | 未验收 | 核对本轮未用额度不累积到下一轮 |
| [TP-04L13c](#tp-04l13c) | [8.3.2 TP 组内计数](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-constraints) | 已接副本内单次扣减和逐卡回执检查 | 待主机验证 | 未验收 | 核对同一次计算只按请求安排的 Token 数扣减一次 |
| [TP-04L13c1](#tp-04l13c1) | 多卡命中后的组内预算 | 已补 TP2、TP4 进程用例 | 待设备验证 | 未验收 | 按实际页池容量核对剩余页数和一份计算用量 |
| [TP-04L13d](#tp-04l13d) | [8.3.2 执行计划的四类约束](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-round-token-constraints) | 已接单卡独立四维检查，已编写各维单独受限用例 | 待验证 | 未验收 | 核对计划同时满足并发、Token、KV Cache 和模型特有资源限制 |
| [TP-04L13e](#tp-04l13e) | [8.3 准入与组批共用资源预算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#scheduler-shared-budget) | 稠密单卡已接[单轮共享预算](../docs/tp/IMPLEMENTATION_PLAN.md#generation-budget)及提交前撤回 | 待验证 | 未验收 | 核对新请求从准入到编入批次时首块用量只计一次，后续候选使用更新后的余量 |
| [TP-04L13f](#tp-04l13f) | [共享预算诊断工具](../docs/tp/IMPLEMENTATION_PLAN.md#generation-budget) | Python 解析预算轨迹并比对批次回执 | 22/22 通过 | 验收成功 | 仅覆盖模拟日志的接受与拒绝 |
| [TP-04L13g](#tp-04l13g) | [共享预算主机控制流](../docs/tp/IMPLEMENTATION_PLAN.md#generation-budget) | 10 项 C++ 主机用例已编写 | 待编译与运行 | 未验收 | 核对各维不足、首块仅扣一次、撤回与实际生成 |
| [TP-04L13h](#tp-04l13h) | [单卡提交预算与实际批次一致](../docs/tp/IMPLEMENTATION_PLAN.md#generation-budget) | 已接混排及并发 Decode 生成回归 | 待编译及 GPU 验证 | 未验收 | 对照提交前余量和已确认的多请求帧 |
| [TP-04L14](#tp-04l14) | [8.3.2 每轮 Token 预算配置入口](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-option) | 稠密单卡已接自动和显式预算，常驻会话最多 16 槽 | 待验证 | 未验收 | 核对启动参数独立传入调度器，不覆盖并发上限或 Prefill 分块大小 |
| [TP-04L15a](#tp-04l15a) | [8.5.1 进程端新增 KV 页数计算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-page-demand) | 调度和 Worker 已共用[完整历史追加规则](../docs/tp/IMPLEMENTATION_PLAN.md#tp-kv-demand) | 待验证 | 未验收 | 按本轮追加量和独占尾页可写余量核对页数，覆盖首次计算、跨页和分块缩小 |
| [TP-04L15b](#tp-04l15b) | [8.5.1 进程端逐池汇总需求](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-page-demand) | 已接稠密同页号池和 [MoE 独立页表](#tp-04l15b4)预检，仅同页长 | 待验证 | 未验收 | 按卡、层及 K/V 页池分别汇总逐请求取整后的需求 |
| [TP-04L15b1](#tp-04l15b1) | KV 追加与回载模拟报告 | Python | 26/26 | 验收成功 | 仅覆盖合成记录判定 |
| [TP-04L15b2](#tp-04l15b2) | 本卡追加预检与主机需求核算 | C++ 检查器已接 | 待编译运行 | 未验收 | 16 项，核对实际页池余量及异常路径 |
| [TP-04L15b3](#tp-04l15b3) | [独立 K/V 页号及预检回执判读](../docs/tp/IMPLEMENTATION_PLAN.md#kv-independent) | Python 已补正常与损坏证据 | 模拟 27/27 | 验收成功 | 仅覆盖主机报告判定，检查各池实领页号、顺序及剩余页数 |
| [TP-04L15b4](#tp-04l15b4) | [MoE 独立页表领页前的全批核对](../docs/tp/IMPLEMENTATION_PLAN.md#kv-independent) | C++ 已接预热与正式路径 | 待编译及主机运行 0/15 | 未验收 | 单个池缺页或有传输保护时不能部分领取，检查页号和归属异常，设备验证见 [TP-04C4e2](#tp-04c4e2) |
| [TP-04L15c](#tp-04l15c) | [8.5.1 进程端前缀页需求计数](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-page-demand) | 已接显存复用、主机回载与后续追加计数，实际传输待验 | 待验证 | 未验收 | 已驻留且直接复用的完整页不重复计入，回载新占的目标页只计一次 |
| [TP-04L16](#tp-04l16) | [8.5.2 KV 页分配策略 · Prefill 逐轮分配](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-page-allocation) | 已接单卡独占页预算及下一步跨页预留，共享页另计 | 待验证 | 未验收 | 核对仅按本轮实际分块补页，保留已有有效页，不提前占齐整个输入所需页 |
| [TP-04L16a](#tp-04l16a) | [8.5.2 Decode 按需补页](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-page-allocation) | 已接单卡独占页预算及下一步跨页预留，共享页另计 | 待验证 | 未验收 | 核对尾页余量足够时不取新页，跨页时只补足缺口 |
| [TP-04L16b](#tp-04l16b) | [运行中请求的 KV 增长预留量](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-growth-reservation) | 已接单卡独占页预算及下一步跨页预留，共享页另计 | 待验证 | 未验收 | 按下一次计算的实际缺口逐池预留，核对跨页、重算、解除和转为实际占用时不重复扣减 |
| [TP-04L16c](#tp-04l16c) | [分配失败后调度器恢复资源额度](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-resource-admission) | 已接前缀恢复回滚及[首次私有申请零占用](#tp-04s4k)及[无前缀首次部分成功回滚](#tp-04s4o)、[前缀空交集撤回](#tp-04s4w) | 待验证 | 未验收 | 区分撤销计划和归还资源，按卡确认实际归还后只恢复一次，未知资源保持隔离 |
| [TP-04L17a](#tp-04l17a) | [8.5.3 KV 页立即可用容量](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-page-capacity) | 已接批末及归还时逐卡反馈本卡最小空闲量 | 待编译及 GPU 验证 | 未验收 | 逐池核对仅计入可直接分配的空闲页 |
| [TP-04L17b](#tp-04l17b) | [8.5.3 KV 页回收后可用容量](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-page-capacity) | 已接[逐池统计和跨卡回执](../docs/tp/IMPLEMENTATION_PLAN.md#tp-kv-safe)，待设备验证 | 待编译及 GPU 验证 | 未验收 | 核对空闲页与可安全回收的缓存页合计，排除受保护的页和重复引用 |
| [TP-04L17b1](#tp-04l17b1) | 本卡页池计数证据判定 | 已接 Python 合成证据 | 26/26 通过 | 验收成功 | 核对 12 组计数和 14 组负例，仅限报告判定 |
| [TP-04L17b2](#tp-04l17b2) | 页池试算、确认与实际领页 | 已补 12 项 C++ 主机用例 | 待编译及主机执行 | 未验收 | 复用物理页管理器与本卡前缀索引，不含 CUDA 写入 |
| [TP-04L17b3](#tp-04l17b3) | 回收容量和调度报告判定 | Python 合成记录 | 28/28 通过 | 验收成功 | 仅含模拟报告及异常证据识别 |
| [TP-04L17b4](#tp-04l17b4) | 本卡双指标与追加预检的一致性 | 已写 5 项 C++ 主机用例 | 待编译及运行 | 未验收 | 两池瓶颈不同、传输、活动引用和逻辑上限 |
| [TP-04L17c](#tp-04l17c) | [8.5.3 回收确认与容量更新](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-page-capacity) | 已接确认后更新及历史回执保护 | 待编译及 GPU 验证 | 未验收 | 归入空闲池后才允许分配，回收前后同一页不重复计数 |
| [TP-04L17d](#tp-04l17d) | [8.5.3 逻辑预留对准入容量的影响](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-page-capacity) | 已接空闲量、本轮追加、增长预留和等待保护 | 待编译及 GPU 验证 | 未验收 | 核对准入时排除当前请求无权使用的额度，物理页统计不因预留改变 |
| [TP-04L18a](#tp-04l18a) | [8.5.4 GPU 前缀页只读引用](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-prefix-budget) | 已接 Qwen3.5 稠密完整页共享及逐卡来源核对 | 待编译及 GPU 验证 | 未验收 | 核对引用计数、物理页复用和后续追加页的写入范围 |
| [TP-04L18b](#tp-04l18b) | [8.5.4 前缀回载的 GPU 页预算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-prefix-budget) | 已接逐卡空闲量和 CPU 回载，磁盘路径单列 | 待编译及设备验证 | 未验收 | 分别从 CPU、磁盘回载，逐池核对新增目标页只计一次 |
| [TP-04L18b1](#tp-04l18b1) | [CPU 前缀配置与逐卡记录判定](../docs/tp/IMPLEMENTATION_PLAN.md#tp-host-prefix) | 已接 Python 入口模拟及记录检查 | 30 例后台通过 | 验收成功 | 仅覆盖配置传递、拒绝与合成证据，未执行设备传输 |
| [TP-04L18b2](#tp-04l18b2) | 本卡两级候选与跨卡位置协商 | 已接 5 项 C++ 主机检查 | 待编译及主机执行 | 未验收 | 一次取交集、同位置显存优先、无命中和非法位置 |
| [TP-04L18b3](#tp-04l18b3) | Qwen3.5 稠密 TP2 主机副本回载 | 已接 C++ 写穿与恢复、6 个设备用例 | 待编译及 GPU 验证 | 未验收 | 逐卡核对回载缺口、私有状态、清空和真实续算输出 |
| [TP-04L18b4](#tp-04l18b4) | [磁盘前缀回载与目标页预算](../docs/tp/IMPLEMENTATION_PLAN.md#tp-disk-prefix) | 已接稠密 Qwen3.5 写穿、回载及 3 个 TP2 用例 | 待编译及 GPU 验证 | 未验收 | 完整、部分及各卡驻留不同，核实磁盘来源、目标页、模型状态和生成 |
| [TP-04L18b4a](#tp-04l18b4a) | 磁盘配置与来源回执判定 | Python 模拟配置和逐卡回执 | 28/28 通过 | 验收成功 | 限入口、配置拒绝及证据判读 |
| [TP-04L18b4b](#tp-04l18b4b) | 临时磁盘文件与主机中转 | 已写 16 项 C++ 主机检查 | 待编译及运行 | 未验收 | 核实缺页、覆盖、损坏、额度及槽位归还 |
| [TP-04L18c](#tp-04l18c) | [8.5.4 前缀引用与可回收容量](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-prefix-budget) | 已接常驻请求[领取和归还记账](../docs/tp/IMPLEMENTATION_PLAN.md#tp-prefix-references)，分层回载另验 | 待编译及 GPU 验证 | 未验收 | 核对共享页被引用时立即排除且不重复扣减，持有期间禁止淘汰 |
| [TP-04L18c1](#tp-04l18c1) | 共享前缀来源与逐卡引用记录 | 已接 14 项 C++ 主机检查 | 待编译及主机执行 | 未验收 | 核对共享来源、活动代次、连续范围、解除顺序及错误帧拒绝 |
| [TP-04L18d](#tp-04l18d) | [8.5.4 缓存失效或恢复失败后的预算重算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-prefix-budget) | 已接[常驻前缀撤销与缩短重试](../docs/tp/IMPLEMENTATION_PLAN.md#tp-prefix-retry) | 待编译及 GPU 验证 | 未验收 | 安全清理后按有效前缀重算本轮 KV 页和 Token 预算，重新检查准入 |
| [TP-04L18d1](#tp-04l18d1) | 失效回退逐卡记录判定 | 已接 Python 合成证据 | 17/17 通过 | 验收成功 | 仅核对记录和异常判定，不含真实通信或设备执行 |
| [TP-04L18d2](#tp-04l18d2) | 撤销协议与预算重算 | 已接 19 项 C++ 主机用例 | 待编译及主机执行 | 未验收 | 核对单卡、TP、错误帧、缩短与从头重算、增长预留 |
| [TP-04L18d3](#tp-04l18d3) | TP2 领取前失效与安全清理 | 已补 5 组正式设备对照 | 待编译及 GPU 验证 | 未验收 | 核对撤销证据、逐卡页和续算进度，对照冷请求生成 |
| [TP-04L19a](#tp-04l19a) | [8.6.1 KV 页不足时优先缩小 Prefill 分块](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-prefill-shrink) | 已接[驻留前缀下的逐卡空闲量与缩块](../docs/tp/IMPLEMENTATION_PLAN.md#tp-kv-prefill) | 待编译及 GPU 验证 | 未验收 | 核对最大合法块长，能缩块执行时保留缓存 |
| [TP-04L19a1](#tp-04l19a1) | 逐轮缩块记录判定 | 已接 Python 合成证据 | 32/32 通过 | 验收成功 | 仅含预期长度、预算和异常记录判定 |
| [TP-04L19a2](#tp-04l19a2) | 缩块、空闲量回执及提交顺序 | 已补 18 项 C++ 主机用例 | 待编译及主机执行 | 未验收 | 核对正式生成调度、四卡模拟回执、旧帧、非法证据与图 42 |
| [TP-04L19a3](#tp-04l19a3) | 两卡页池压力记录判定 | 已接 Python 合成证据 | 24/24 通过 | 验收成功 | 核对 6 组逐层记录与 18 组损坏证据，不代表实际回收 |
| [TP-04L19a4](#tp-04l19a4) | TP2 缩块、尾页与真实淘汰 | 已接 6 项常驻进程用例 | 待编译及 GPU 验证 | 未验收 | 逐卡逐层核对实际页号、空闲量、淘汰计数和 Decode 输入，对照清缓存后的生成 |
| [TP-04L19b](#tp-04l19b) | [8.6.1 缩块后的 KV 页与 Token 预算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-prefill-shrink) | 已接缩块计费、撤回和 CPU 回载后空闲量，磁盘路径另验 | 待编译及 GPU 验证 | 未验收 | 按实际块长重算追加页数和计算量，保留必要回载页的预算 |
| [TP-04L19c](#tp-04l19c) | [8.6.1 最小合法分块与淘汰评估边界](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-prefill-shrink) | 已接普通文本最小一步，其他执行限制待接 | 待编译及 GPU 验证 | 未验收 | 区分 KV 页不足和 Token 预算不足，核对何时进入淘汰评估 |
| [TP-04L19d](#tp-04l19d) | [8.6.1 普通 Decode 跳过缩块](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-prefill-shrink) | 已接普通 Decode 单步计费与空闲量更新 | 待编译及 GPU 验证 | 未验收 | 本步缺页时不进入 Prefill 缩块流程 |
| [TP-04L20](#tp-04l20) | [8.6.2 KV 页不足时的淘汰触发条件](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-demand-eviction) | 已接按阶段缩块、缺页回收与[分层回载逐池复核](#tp-04l20f) | 待编译及 GPU 验证 | 未验收 | 区分 Prefill、普通 Decode 和回载的实际缺页，排除仅受 Token 预算或并发名额限制的情况 |
| [TP-04L20a](#tp-04l20a) | [8.6.2 最小执行需求与目标回收页数](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-demand-eviction) | 已接普通文本最小一步与单页回收 | 待编译及 GPU 验证 | 未验收 | 只补本轮最低需求的缺口，核对按整条目回收时的实际页数 |
| [TP-04L20b](#tp-04l20b) | [8.6.2 淘汰候选页的安全检查](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-demand-eviction) | 已接驻留页引用、传输及索引检查，待真实传输验证 | 待编译及 GPU 验证 | 未验收 | 排除本轮计划复用、请求持有、在途访问、回收中和状态未知的页 |
| [TP-04L20c](#tp-04l20c) | [8.6.2 避免无效淘汰](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-demand-eviction) | 已接[调度侧逐卡预算](../docs/tp/IMPLEMENTATION_PLAN.md#tp-kv-safe)及本卡全池预检 | 待编译及 GPU 验证 | 未验收 | 已知回收后仍有必需页池不能满足最低需求时，不为该请求淘汰缓存 |
| [TP-04L20c1](#tp-04l20c1) | 回收后容量的回执与调度 | 已写 11 项 C++ 主机用例 | 待编译及运行 | 未验收 | 四卡模拟、预算交接和故障拒绝 |
| [TP-04L20d](#tp-04l20d) | [8.6.2 各 GPU Worker 独立回收](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-demand-eviction) | 已接本卡独立预检及回收，待核对多卡差异 | 待编译及 GPU 验证 | 未验收 | 逐卡逐池核对不同缺口和回收动作，检查无额外全组同步屏障 |
| [TP-04L20e](#tp-04l20e) | [回载与最小追加容量的模拟判读](../docs/tp/IMPLEMENTATION_PLAN.md#kv-reload-room) | 已补容量边界与证据错误 | Python 模拟 21/21 | 验收成功 | 仅验证页数、淘汰量和持有量的模拟记录 |
| [TP-04L20f](#tp-04l20f) | [回载前逐池复核及引用解除](../docs/tp/IMPLEMENTATION_PLAN.md#kv-reload-room) | 已接实际主机目录及 K、V 页池 | 待编译和主机运行 0/13 | 未验收 | 回载和最小追加同时可行才领取，不提前淘汰追加页，拒绝时原引用不泄漏 |
| [TP-04L21](#tp-04l21) | [8.6.3 KV 页不足时的延迟执行](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-delay) | 已确认[新请求延后](#tp-04l21a)和[运行中请求暂缓调度](#tp-04l21c)共用处理规则，采用[逐轮复查](#tp-04l21f)、[条件变量等待](#tp-04l21g)、[事件通知](#tp-04l21h)、[定时唤醒](#tp-04l21i1)和[无法推进时的处理规则](#tp-04l21j)，待实现 | 待验证 | 未验收 | 分项验证延迟执行。正式抢占策略见 [TP-04X](#tp-04x) |
| [TP-04L21a](#tp-04l21a) | [8.6.3 新请求延后时的排队状态](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-new-request-delay) | 稠密单卡按轮复核，未选中的运行请求仍占名额 | 待验证 | 未验收 | 留在原等待队列，保持 WAITING 和原排队顺序，执行阶段无效，等待时间连续累计 |
| [TP-04L21b](#tp-04l21b) | [8.6.3 未准入请求的资源占用](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-new-request-delay) | 稠密单卡按轮复核，未选中的运行请求仍占名额 | 待验证 | 未验收 | 不占并发名额，不扣本轮计算 Token 预算，不提前分配物理页 |
| [TP-04L21c](#tp-04l21c) | [8.6.3 暂缓调度时的运行资格](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-running-delay) | 稠密单卡按轮复核，未选中的运行请求仍占名额 | 待验证 | 未验收 | 保持 RUNNING 和并发名额，留在运行集合，无需重新排队 |
| [TP-04L21d](#tp-04l21d) | [8.6.3 执行阶段和请求资源保留](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-running-delay) | 稠密单卡按轮复核，未选中的运行请求仍占名额 | 待验证 | 未验收 | 核对原阶段、已有 KV 页、模型特有状态和推理进度连续 |
| [TP-04L21e](#tp-04l21e) | [8.2.1 暂缓请求与本轮批次选择](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-queues) | 稠密单卡按轮复核，未选中的运行请求仍占名额 | 待验证 | 未验收 | 两类请求共用暂缓逻辑，未选中请求不扣计算 Token 预算，其他可执行请求正常推进 |
| [TP-04L21f](#tp-04l21f) | [8.6.3 正常调度期间逐轮复查](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-reschedule) | 稠密单卡按轮复核，未选中的运行请求仍占名额 | 待验证 | 未验收 | 按最新资源和预算检查暂缓请求，遵循既有准入顺序和有限跳过规则 |
| [TP-04L21g](#tp-04l21g) | [8.6.3 调度器空闲等待](../docs/tp/QWEN35_PROCESS_MIGRATION.md#scheduler-wakeup) | 稠密单卡常驻控制线程已接副本条件变量，空闲行为待实测 | 待编译及验证 | 未验收 | 各副本独立使用 C++ 条件变量，仅调度与控制线程等待，避免持续轮询。全部缺页时先[检查推进条件](#tp-04l21j) |
| [TP-04L21h](#tp-04l21h) | [8.6.3 调度事件唤醒与复查](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-reschedule) | 稠密单卡已接提交、取消、计算及归还事件，见[主机检查](#tp-04l21h1) | 待编译及验证 | 未验收 | 新请求、取消、计算完成及资源归还先记录再通知。核对等待前后不漏事件，虚假唤醒不触发错误调度 |
| [TP-04L21h1](#tp-04l21h1) | [单卡调度唤醒主机检查](../docs/tp/IMPLEMENTATION_PLAN.md#scheduler-wake-tp1) | 已接 12 项 C++ 用例 | 待编译及验证 | 未验收 | 验证通知归属、计时、在途交接、抢占期间取消和归还失败，模拟回执不作设备验收 |
| [TP-04L21i](#tp-04l21i) | [8.6.3 等待保护计时到期唤醒](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-reschedule) | 已按累计等待期限唤醒并复查，准入时核算逻辑预留 | 待编译及验证 | 未验收 | 无其他事件时也能复查保护资格，继续按原规则预留并检查准入 |
| [TP-04L21i1](#tp-04l21i1) | [8.6.3 请求时限到达时唤醒](../docs/tp/QWEN35_PROCESS_MIGRATION.md#scheduler-wakeup) | 稠密单卡常驻已接原始时限和到期裁决，见[协议模拟](#tp-04l21i2)和[主机检查](#tp-04l21i3) | 待编译及验证 | 未验收 | 按最近有效期限等待，检查更早的请求时限能生效且不被无关通知推迟 |
| [TP-04L21i2](#tp-04l21i2) | [服务请求时限协议模拟](../docs/tp/IMPLEMENTATION_PLAN.md#request-deadline-tp1) | Python 正式入口与模拟协调器 | 20/20 通过 | 验收成功 | 仅验收 HTTP 与会话的时限传递、错误处理及连接复用 |
| [TP-04L21i3](#tp-04l21i3) | [请求时限主机调度检查](../docs/tp/IMPLEMENTATION_PLAN.md#request-deadline-tp1) | 已接 10 项 C++ 主机用例 | 待编译及验证 | 未验收 | 检查最近期限、取消后的唤醒、在途结果归属、诊断拆帧和归还失败隔离 |
| [TP-04L21j](#tp-04l21j) | [8.6.3 副本能否继续执行的判断](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-progress) | 已接普通 TP 运行集合与各卡最小追加判断 | 待编译及主机和设备验证 | 未验收 | 区分副本空闲、仍有可执行请求和所有运行中请求均缺页 |
| [TP-04L21k](#tp-04l21k) | [8.6.3 等待资源归还的超时保护](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-progress) | 常驻同布局页池已按独占尾页判断，复用归还事务时限，异构池及独立等待时长待补 | 待编译及验证 | 未验收 | 对照有效归还、无关页池和等待超时，禁止无限等待、空转或提前复用 |
| [TP-04L21k1](#tp-04l21k1) | 归还期间的续算报告校验 | Python 合成检查 | 32/32 通过 | 验收成功 | 仅验证预算、交错执行、清理超时和缺失证据的判定 |
| [TP-04L21k2](#tp-04l21k2) | 常驻页归还期间的调度判断 | 已写 18 项 C++ 主机用例 | 待编译及运行 | 未验收 | 同池尾页、跨页追加、已占预算、同伴续算和超时 |
| [TP-04L21l](#tp-04l21l) | [8.6.3 等待归还期间的事件响应](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-progress) | 已接常驻服务事件、逐卡归还和[首批确认后的动态追加](#tp-04s1e) | 待编译及验证 | 未验收 | 继续处理新请求、取消、超时和资源变化，不阻塞独立任务 |
| [TP-04L21m](#tp-04l21m) | [8.6.3 进入抢占评估的条件](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-progress) | 已接常驻页试算及[主机回载检查](#tp-04x1c)，[初始化期间不重入组批](../docs/tp/IMPLEMENTATION_PLAN.md#prefix-reentry-failure) | 待编译及主机与设备验证 | 未验收 | 正常归还和安全淘汰均不能恢复执行时进入评估，评估本身不改变请求状态 |
| [TP-04L21n](#tp-04l21n) | [8.6.3 抢占无效时的原因检查](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-progress) | 已接[常驻页增长诊断](../docs/tp/IMPLEMENTATION_PLAN.md#kv-progress-check)及请求级收尾，异构池待补 | 待编译及主机和设备验证 | 未验收 | 区分暂时缺页、最低需求超过副本容量及资源异常 |
| [TP-04L21n1](#tp-04l21n1) | 常驻页增长失败的会话回执 | Python 正式会话与模拟协调器 | 15/15 通过 | 验收成功 | 仅覆盖回执核实、流式进度、会话复用及错误隔离，不含 C++ 判定与 GPU 生成 |
| [TP-04L22a](#tp-04l22a) | [8.7.1 最低 KV 驻留量](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-minimum-pages) | 已接稠密路径入队前判定及 TP2 输入、输出边界检查 | 待编译及验证 | 未验收 | 按完成 Prefill 并得到首个输出所需的页数核算，不计入全部最大生成量 |
| [TP-04L22b](#tp-04l22b) | [8.7.1 分块 Prefill 的累计页需求](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-minimum-pages) | 已接 TP2 两种分块大小及逐卡累计页表检查 | 待编译及验证 | 未验收 | 调整分块大小只改变每轮追加量，完整历史常驻时按完整输入核算 |
| [TP-04L22c](#tp-04l22c) | [8.7.1 共享前缀页的驻留量](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-minimum-pages) | 已接 TP2 驻留命中与清空后重算对照 | 待编译及验证 | 未验收 | 已驻留的共享前缀计入请求所需容量，不重复申请 |
| [TP-04L22d](#tp-04l22d) | [8.7.1 执行方式对最低驻留量的影响](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-minimum-pages) | 已接完整历史回载路径及 TP2 主机、磁盘来源检查 | 待编译及验证 | 未验收 | 分层存储不降低完整驻留量，滑动窗口及分层计算仅在支持时另核 |
| [TP-04L22d1](#tp-04l22d1) | [最低驻留量判定与页表增长的证据判读](../docs/tp/IMPLEMENTATION_PLAN.md#kv-residency) | Python 合成入队记录、增长及回载证据 | 34/34 通过 | 验收成功 | 仅覆盖模拟证据及损坏拒绝 |
| [TP-04L22e](#tp-04l22e) | [8.7.1 逐卡逐池核算最低需求](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-minimum-pages) | 稠密 TP 已按卡、层和 K/V 池分别比较，异构页长待接 | 待验证 | 未验收 | 各 GPU 的各层 K、V 页池分别计算，不能跨池抵扣 |
| [TP-04L22f](#tp-04l22f) | [8.7.1 模型特有状态单独核算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-minimum-pages) | 稠密单卡单独核算模型状态槽及各池 KV 页 | 待验证 | 未验收 | 卷积历史与递归状态单独计入模型特有资源预算 |
| [TP-04L22g](#tp-04l22g) | [8.7.1 上下文长度独立校验](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-minimum-pages) | 稠密单卡单独检查服务上下文，待验证 | 待验证 | 未验收 | 最低 KV 页检查与上下文长度限制分别生效 |
| [TP-04L23](#tp-04l23) | [8.7.2 副本最大可用 KV 页容量](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-maximum-pages) | [稠密 TP](#tp-04l23j) 和 [MoE](#tp-04l23m) 已接逐层快照，多卡待验 | 待验证 | 未验收 | 分别维护立即可用容量、回收后可用容量与单个请求可使用的上限 |
| [TP-04L23a](#tp-04l23a) | [8.7.2 固定不可用页的扣除](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-maximum-pages) | 已接[同规格池核对](../docs/tp/IMPLEMENTATION_PLAN.md#tp-kv-inventory)，稠密池内固定页为零 | 待验证 | 未验收 | 按实际初始化容量扣除固定不可用页，避免重复扣减 |
| [TP-04L23a1](#tp-04l23a1) | 启动页池容量模拟报告 | Python | 22/22 | 验收成功 | 仅覆盖合成报告及异常记录判定 |
| [TP-04L23a2](#tp-04l23a2) | 主机逐层核对与逐卡准入 | C++ 检查器已接 | 待编译运行 | 未验收 | 13 项，含非零固定页、缺失和重复池 |
| [TP-04L23b](#tp-04l23b) | [8.7.2 临时占用与容量上限](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-maximum-pages) | 同规格池已分开加载上限和运行期占用、预留及可回收量 | 待验证 | 未验收 | 运行中请求、可淘汰缓存、回收中页面和逻辑预留不降低上限 |
| [TP-04L23c](#tp-04l23c) | [8.7.2 GPU Worker 上报本卡页池上限](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-capacity-report) | [稠密](#tp-04l23j) 和 [MoE](#tp-04l23m) 已接本卡各层 K、V 明细，保留兼容上限 | 待验证 | 未验收 | 各卡在页池初始化后独立上报各层 K、V 页池上限 |
| [TP-04L23d](#tp-04l23d) | [8.7.2 调度器逐池比较](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-maximum-pages) | 同页长已接稠密 TP 和 [EP 归属卡](#tp-04l23o) 逐池比较，异构页长待接 | 待验证 | 未验收 | 复用各卡上报的容量，逐卡逐池检查，不增加逐请求全组查询或同步 |
| [TP-04L23e](#tp-04l23e) | [8.7.2 容量信息更新](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-capacity-report) | 已接加载、卸载和整组重建，同组在线扩缩容待接 | 待验证 | 未验收 | 模型重载后重建，扩缩容或配置改变实际容量时更新 |
| [TP-04L23f](#tp-04l23f) | [8.7.2 最低需求与上限的比较边界](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-maximum-pages) | 普通 TP 入口已接逐卡逐池核对，等于放行、超过拒绝 | 待验证 | 未验收 | 等于上限时通过，仅在必需页池确定超限时判定该副本无法承载 |
| [TP-04L23g](#tp-04l23g) | 副本逐卡容量与预热失败回执 | [已接 8 个 C++ 主机用例](../docs/tp/IMPLEMENTATION_PLAN.md#tp-load-capacity) | 待编译及运行 | 未验收 | TP2、TP4 核对容量来源、需求边界、预热不足与协议或分片错误的处理 |
| [TP-04L23h](#tp-04l23h) | 预热槽位裁决报告检查 | Python 合成记录 | 28/28 通过 | 验收成功 | 仅检查逐卡报告及异常识别 |
| [TP-04L23i](#tp-04l23i) | 多槽位预热前的组内容量确认 | [已接执行器与 NCCL 裁决](../docs/tp/IMPLEMENTATION_PLAN.md#tp-warmup-slots) | 待编译及 GPU 验证 | 未验收 | TP1、TP2、TP4 共 22 种分布。逐卡核对首个槽位不足编号，只有全组可用才执行下一次归约 |
| [TP-04L23j](#tp-04l23j) | [稠密逐池加载回执和入队边界](../docs/tp/IMPLEMENTATION_PLAN.md#kv-layer-report) | C++ 已接入加载、协议、控制线程和逐池检查 | 待编译和主机运行 0/15 | 未验收 | 覆盖 TP1、TP2、TP4，分别使 K、V 池成为瓶颈，验证等于可入队、超限不占位置及畸形回执触发卸载 |
| [TP-04L23k](#tp-04l23k) | [逐池容量扩展模拟](../docs/tp/IMPLEMENTATION_PLAN.md#kv-layer-report) | Python 独立核对小型权重的层计划和模拟容量帧 | 15/15 通过 | 验收成功 | 只覆盖模拟布局和回执证据判读 |
| [TP-04L23l](#tp-04l23l) | [稠密模型重载时逐卡重建容量](../docs/tp/IMPLEMENTATION_PLAN.md#kv-layer-report) | 已接 C++ 进程重载检查 | 待编译和 GPU 运行 0/2 | 未验收 | TP1、TP2 在同一组进程重载两次，均核对每卡明细和共同上限 |
| [TP-04L23m](#tp-04l23m) | [MoE 单卡及 EP 逐池加载回执](../docs/tp/IMPLEMENTATION_PLAN.md#moe-pool-report) | C++ 已接入预热后的容量快照和分组校验 | 待编译与主机运行 0/15 | 未验收 | 单卡 4 组、EP 5 组正常布局和 6 组损坏回执，核对按连接归属与卸载条件 |
| [TP-04L23n](#tp-04l23n) | [MoE 损坏容量帧判读](../docs/tp/IMPLEMENTATION_PLAN.md#moe-pool-report) | Python 模拟逐卡解码 | 6/6 通过 | 验收成功 | 只覆盖部分卡缺报、层型错误、额外层、K 或 V 超限及预热不足伴随错层 |
| [TP-04L23o](#tp-04l23o) | [EP 归属卡容量与推进边界](../docs/tp/IMPLEMENTATION_PLAN.md#moe-pool-report) | C++ 使用加载快照核对归属卡 | 待编译与主机运行 0/5 | 未验收 | 核对可写、暂时满、自身超限、正确选卡及错误归属阻断 |
| [TP-04L23p](#tp-04l23p) | [MoE 预热扩池后的容量明细](../docs/tp/IMPLEMENTATION_PLAN.md#moe-pool-report) | C++ 检查器已接单卡与 EP 执行器 | 待编译与 GPU 验证 0/8 | 未验收 | 检查 16 页扩展到 32 页后两池实际容量，覆盖单卡和 EP2、EP4 |
| [TP-04L23q](#tp-04l23q) | [EP 进程组加载容量与归属](../docs/tp/IMPLEMENTATION_PLAN.md#moe-pool-report) | C++ GPU 进程组检查器已接 | 待编译与 GPU 验证 0/4 | 未验收 | 正式加载后核对每卡回执、路由和生成结果 |
| [TP-04L24](#tp-04l24) | [8.7.3 拒绝检查时机](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-rejection-timing) | 已接首次入队和重建后复查，同组在线变化待接 | 待验证 | 未验收 | 由目标副本的 C++ 公共调度器使用已上报的有效上限检查，主状态仍由生命周期管理模块更新 |
| [TP-04L24a](#tp-04l24a) | [8.7.3 入队前超限处理](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-rejection-timing) | 单卡超限时由生命周期模块按错误收尾，待验证 | 待验证 | 未验收 | 确认超限时直接从 CREATED 进入 FINISHING，不入队、不占用运行名额 |
| [TP-04L24b](#tp-04l24b) | [8.7.3 正常排队期间的检查次数](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-rejection-timing) | 稠密单卡入队时检查，取出队首不重复检查 | 待验证 | 未验收 | 上限不变时仅在首次入队前检查一次 |
| [TP-04L24c](#tp-04l24c) | [8.7.3 排队期间容量变化复查](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-rejection-timing) | 已接重建后等待复查和原序保留 | 待主机验证 | 未验收 | 上限变化时复查，仍满足则保留原排队位置，确认超限则移出队列收尾 |
| [TP-04L24c1](#tp-04l24c1) | 进程组重建后容量和拒绝证据 | 已接 Python 会话与模拟协调器 | 模拟 15/15 | 验收成功 | 只验协议、负载、历史应答和错误内容 |
| [TP-04L24c2](#tp-04l24c2) | 新组加载后的实际容量交接 | 已接逐卡数据和负载复核 | 待设备验证 | 未验收 | 同一连接核实新容量及正常恢复生成 |
| [TP-04L24d](#tp-04l24d) | [8.7.3 逐轮资源检查](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-rejection-timing) | 稠密单卡按确认进度逐轮核算，无额外全组查询 | 待验证 | 未验收 | 每轮核对实际可用资源和预算，无需重复向全部 Worker 查询上限 |
| [TP-04L25](#tp-04l25) | [8.7.4 请求拒绝后的错误反馈](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-rejection-next) | 已接入队前和重建复查的统一超限应答 | 待验证 | 未验收 | 确认 KV 容量超限时返回 HTTP 400 和 `kv_cache_capacity_exceeded`，说明需求、上限、缩短输入的建议和重试条件 |
| [TP-04L25a](#tp-04l25a) | [单卡 KV 拒绝反馈的 HTTP 模拟](../docs/tp/IMPLEMENTATION_PLAN.md#kv-admission) | 正式 Python 会话和 HTTP 入口对接模拟协调器 | 13/13 通过 | 验收成功 | 覆盖 JSON、首个 SSE 事件前拒绝、等值放行、旧协议、上下文限制和错误证据隔离 |
| [TP-04L25b](#tp-04l25b) | [单卡入队前 KV 上限的主机检查](../docs/tp/IMPLEMENTATION_PLAN.md#kv-admission) | C++ 路径及 8 项主机用例已编写 | 待编译与主机运行 | 未验收 | 核对需求、上限、排队序号、资源申请次数和正式拒绝回执 |
| [TP-04L26](#tp-04l26) | [8.8 Prefill 与 Decode 同批混排](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mixed-batch) | 稠密单卡已接 Decode 优先、Prefill 轮转及混排提交 | 待验证 | 未验收 | 检查同一批次中的 Decode 步和动态 Prefill 分块，核对各卡计划和逐请求结果 |
| [TP-04L26a](#tp-04l26a) | [8.8 混合批次的预算分配](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mixed-batch-budget) | 稠密单卡已接 Decode 优先、Prefill 轮转及混排提交 | 待验证 | 未验收 | 普通 Decode 优先，Prefill 动态使用余量，不设固定比例。核对预算竞争、只有 Prefill 及余量不足时的计划用量 |
| [TP-04L26b](#tp-04l26b) | [8.8 运行中的 Prefill 请求跨轮轮转](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-prefill-rotation) | 稠密单卡已接 Decode 优先、Prefill 轮转及混排提交 | 待验证 | 未验收 | 多个已准入的 Prefill 请求竞争余量时轮换优先顺序，核对各请求实际推进的进度 |
| [TP-04L26c](#tp-04l26c) | [8.8 普通 Decode 的启动预算下限](../docs/tp/QWEN35_PROCESS_MIGRATION.md#running-prefill-gap) | 已接加载后复核最小步长、自动重选及显式冲突拒绝 | 待编译及进程验证 | 未验收 | 显式和自动配置均按有效值校验，每轮 Token 上限 ≥ 最大并发数 − 1 + L。L 取副本支持的各类请求最小合法块长的最大值 |
| [TP-04L26d](#tp-04l26d) | [8.8 Prefill 续算与新请求首块的顺序](../docs/tp/QWEN35_PROCESS_MIGRATION.md#running-fairness) | 稠密单卡已接 Decode 优先、Prefill 轮转及混排提交 | 待验证 | 未验收 | 优先安排可执行的续算分块，再用余量评估新请求首块 |
| [TP-04L26e](#tp-04l26e) | [8.8 运行集合内的轮转条件](../docs/tp/QWEN35_PROCESS_MIGRATION.md#running-fairness) | 已确认暂不新增计时或跳过次数统计 | 待验证 | 未验收 | 核对轮转不依赖请求等待时长或跳过次数，保留等待队列原有计时保护 |
| [TP-04L26f](#tp-04l26f) | [8.8 普通 Decode 后的 Prefill 可用预算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#running-prefill-gap) | 稠密单卡已接 Decode 优先、Prefill 轮转及混排提交 | 待验证 | 未验收 | 按实际 Decode 用量分配余量，核对最小分块能推进且不固定预留 Token。MTP 另见 [TP-04L12g](#tp-04l12g) |
| [TP-04L27](#tp-04l27) | [每个 C++ 推理协调进程的核心工作线程数](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-coordinator-threads) | 稠密单卡常驻会话已接服务、调度与 Worker 通信三线程 | 待编译及验证 | 未验收 | 核对不同模型、TP1、TP2、TP4 及不同并发量下均复用三线程分工 |
| [TP-04L27a](#tp-04l27a) | [服务通信线程](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-thread-events) | 已接 C++ 独立服务线程与新旧取消通道 | 待联调及设备验证 | 未验收 | GPU 计算期间可接收新请求和取消事件，向 Python 回送对应请求的 Token、结束或错误信息 |
| [TP-04L27a1](#tp-04l27a1) | Python 常驻会话并发协议 | 正式客户端连接模拟协调器 | 12/12 通过 | 验收成功 | 仅覆盖交错应答、慢回调、取消、拒绝、故障隔离与回收 |
| [TP-04L27a2](#tp-04l27a2) | C++ 服务通信线程收发 | 已接 8 项主机用例 | 待编译及验证 | 未验收 | 核对帧收发、写背压、取消归属、协议故障和描述符回收 |
| [TP-04L27b](#tp-04l27b) | [调度与控制线程](../docs/tp/QWEN35_PROCESS_MIGRATION.md#coordinator-threads) | 稠密单卡常驻会话已接服务、调度与 Worker 通信三线程 | 待联调及设备验证 | 未验收 | 生命周期管理、调度器和协调器控制逻辑同线程运行，核对事件处理与[公共状态修改权限](#tp-04v) |
| [TP-04L27c](#tp-04l27c) | [GPU Worker 通信线程](../docs/tp/QWEN35_PROCESS_MIGRATION.md#coordinator-threads) | 已接逐卡在途、归还及[计算进度交接](../docs/tp/IMPLEMENTATION_PLAN.md#tp-rank-progress) | 待编译及验证 | 未验收 | 一个线程管理本副本所有 Worker 连接，核对指令发送、异步应答和异常传递 |
| [TP-04L27c1](#tp-04l27c1) | [早到计算进度与全组交付时序](../docs/tp/IMPLEMENTATION_PLAN.md#tp-rank-progress) | 已接 C++ 双卡续算、四卡交错回收用例 | 待编译及主机验证 | 未验收 | 其他卡暂不应答时控制线程仍可核对进度，整组汇总前不交付 Token |
| [TP-04L27c2](#tp-04l27c2) | 交错批次中早到卡的数量判读 | Python 模拟 | 28/28 通过 | 验收成功 | 仅验证报告，未测试 C++ 传递时序 |
| [TP-04L28](#tp-04l28) | [调度与 GPU 计算的重叠](../docs/tp/QWEN35_PROCESS_MIGRATION.md#scheduling-overlap) | [稠密普通 TP 已接在途续算试排和回执后复核](../docs/tp/IMPLEMENTATION_PLAN.md#continuation-draft)，提前下发见 [TP-04O2](#tp-04o2) | 待编译及设备时间线验证 | 未验收 | 用同一时间线核对第 N 轮 GPU 计算期间 CPU 已在准备下一轮候选计划，且提交前完成复核 |
| [TP-04L28e](#tp-04l28e) | 续算候选的主机调度检查 | 已接 8 个 C++ 延迟回执用例 | 待编译及运行 | 未验收 | 检查候选准备、复核、作废及实际生成记录 |
| [TP-04L28f](#tp-04l28f) | 续算候选记录判定 | Python 合成证据 | 8/8 通过 | 验收成功 | 仅核对计划归属、顺序及非法记录的识别 |
| [TP-04L28a](#tp-04l28a) | [请求资格与 Decode 输入检查](../docs/tp/QWEN35_PROCESS_MIGRATION.md#scheduling-overlap) | 稠密普通 TP 已接提前排队、本卡检查和执行行交集 | 待验证 | 未验收 | 提交前排除已知失效的请求并复核输入来源，Worker 在真实 Token 就绪前不得执行依赖它的 Decode |
| [TP-04L28b](#tp-04l28b) | [下发前复核资源预算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-scheduling-overlap) | 已接普通 TP 逐卡资源复核和副本预算试算 | 待验证 | 未验收 | 核对重排后的预算与实际计划一致，未确认归还的资源不能提前复用 |
| [TP-04L28c](#tp-04l28c) | [Worker 故障时撤销受影响的候选安排](../docs/tp/QWEN35_PROCESS_MIGRATION.md#scheduling-overlap) | 已接单个 TP 组回执异常后清除候选，多副本待验证 | 待验证 | 未验收 | 下发前发现故障时不向受影响的进程组继续派发计算，健康的独立副本可继续 |
| [TP-04L28d](#tp-04l28d) | [调度与 GPU 计算重叠的性能评估](../docs/tp/QWEN35_PROCESS_MIGRATION.md#scheduling-overlap) | 待实现后测量 | 待测量 | 未验收 | 对照串行准备、仅提前准备和提前提交一轮的 GPU 空闲间隔、排队时间、首 Token 延迟、逐 Token 延迟和吞吐量 |
| [TP-04M](#tp-04m) | 推理协调器与具体模型解耦 | 已确认共用 [C++ 推理协调器](../docs/tp/QWEN35_PROCESS_MIGRATION.md#inference-coordinator)，复用[现有 GPU 工作进程管理机制](../docs/tp/QWEN35_PROCESS_MIGRATION.md#gpu-worker-lifecycle)，Qwen3 普通 TP 和 Qwen3.5 稠密 TP1 已共用计划及收尾，其他路径待迁移 | 待验证 | 未验收 | 对照 Qwen3 与 Qwen3.5 的正式入口，核对公共协调流程是否独立于具体模型 |
| [TP-04M1](#tp-04m1) | [GPU Worker 启动时独立准备本卡权重](../docs/tp/QWEN35_PROCESS_MIGRATION.md#worker-local-load) | Qwen3.5 稠密已接独立预读和 TP4 延迟启动入口 | 待编译及 TP4 实机验证 | 未验收 | 延迟一张卡的初始化，核对其他卡可提前读取本卡权重，跨卡传输遵守通信依赖，全组就绪后才接单 |
| [TP-04M1a](#tp-04m1a) | [启动预读时序证据判定](../docs/tp/IMPLEMENTATION_PLAN.md#startup-weights) | Python 模拟 | 10/10 通过 | 验收成功 | 只验延迟放行条件和合成轨迹 |
| [TP-04M1b](#tp-04m1b) | [本卡分片预读与正式加载交接](../docs/tp/IMPLEMENTATION_PLAN.md#startup-weights) | C++ 主机检查已接 | 待编译及主机验证 | 未验收 | 逐字节核对 TP1、TP2，身份不符或快照失效时拒绝 |
| [TP-04M2](#tp-04m2) | [协调器按任务下发计划，Worker 自行推进各层计算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#coordinator-execution-scope) | 已接按指令核验本卡前向和归约 | 待编译和设备验证 | 未验收 | 核对一次前向中的指令与通信顺序。各卡直接执行必要的集合通信，协调器按需等待相关结果，不得在层间增加全组确认或逐层发令 |
| [TP-04M2a](#tp-04m2a) | [指令与本卡前向的关联检查](../docs/tp/IMPLEMENTATION_PLAN.md#forward-plan) | Python 合成记录 | 26/26 通过 | 验收成功 | 仅验证检查器对合法和错误记录的判定 |
| [TP-04M2b](#tp-04m2b) | [Qwen3 稠密双卡前向边界](../docs/tp/IMPLEMENTATION_PLAN.md#forward-plan) | 已接兼容指令和逐层记录 | 待 TP2 Eager 验证 | 未验收 | 一次 Prefill、两次 Decode 的区间、层序及各卡归约 |
| [TP-04M2c](#tp-04m2c) | [Qwen3.5 稠密双卡前向边界](../docs/tp/IMPLEMENTATION_PLAN.md#forward-plan) | 已接公共批次与混合层序 | 待 TP2 Eager 验证 | 未验收 | 每个计算区间各卡均按配置执行完整层序，不逐层发令 |
| [TP-04N](#tp-04n) | 采样与具体模型解耦 | 已抽取 [C++ 公共 CPU 规则](../docs/tp/IMPLEMENTATION_PLAN.md#sampling-cpu-reference)，普通 TP、MoE 及两条 PD 路径已接入，稠密 TP1 已接公共 GPU 采样器 | 待验证 | 未验收 | 核对各模型的公共采样入口、采样语义和请求间状态隔离 |
| [TP-04O](#tp-04o) | [12.1 默认 GPU 采样](../docs/tp/QWEN35_PROCESS_MIGRATION.md#sampling-placement) | 已接[稠密单卡贪心和随机采样](../docs/tp/IMPLEMENTATION_PLAN.md#sampling-device-random)，多卡待接 | 待验证 | 未验收 | 核对 C++ 协调器管理采样参数并接收结果，普通生成在设备端选出 Token |
| [TP-04Oa](#tp-04oa) | [CPU 参考采样](../docs/tp/QWEN35_PROCESS_MIGRATION.md#sampling-placement) | 已接公共参考模块和单卡贪心、随机采样的同输入诊断 | 待验证 | 未验收 | 在相同输入、采样参数和随机数条件下核对 GPU 与 CPU 结果 |
| [TP-04Oa1](#tp-04oa1) | CPU 参考记录判定 | Python 合成记录 | 7/7 预期拒绝通过，复验 14/14 映射用例 | 验收成功 | 仅验证参考记录的身份、步号、代次、完整性和输出判定 |
| [TP-04Oa2](#tp-04oa2) | 公共 CPU 参考采样边界 | 已将原 24 项主机黄金用例接到公共 C++ 接口 | 待编译及运行 | 未验收 | 逐项核对同分、温度、Top-K、Top-P、抽样边界和非法输入 |
| [TP-04Oa3](#tp-04oa3) | 稠密单卡贪心与 CPU 同输入对照 | 已接 Worker 显式诊断和 Python 证据检查 | 待编译及 GPU 验证 | 未验收 | 混排及独立执行中每步 CPU 参考与 GPU 实际采样 ID 完全相同 |
| [TP-04Ob](#tp-04ob) | [普通 TP 各卡一致性 GPU 采样](../docs/tp/QWEN35_PROCESS_MIGRATION.md#tp-sampling) | 已接[独立采样检查路径](../docs/tp/IMPLEMENTATION_PLAN.md#tp-sampling-group)，正式部署待一致性验证 | 待验证 | 未验收 | TP2、TP4 逐请求逐步核对各卡独立采样及实际续算的 Token ID 完全一致，采样后无额外 Token 广播 |
| [TP-04Ob1](#tp-04ob1) | [AllGather 汇总全词表 Logits](../docs/tp/QWEN35_PROCESS_MIGRATION.md#tp-sampling) | [公共 Worker 与稠密分片已接](../docs/tp/IMPLEMENTATION_PLAN.md#tp-vocabulary-logits)，多卡生成待接 | 待验证 | 未验收 | 各卡按全局 Token ID 获得相同的完整分数，跨分片候选和填充项处理符合全词表语义 |
| [TP-04Ob1a](#tp-04ob1a) | 全词表分片参考与证据判定 | Python 夹具 | 26/26 通过 | 验收成功 | 仅核对参考、分片、贪心和固定抽样证据及故障检出 |
| [TP-04Ob1b](#tp-04ob1b) | 单卡和普通 TP 的设备分数汇总与候选选择 | C++ 检查器已接正式汇总和 CUDA 采样 | 待编译及运行 | 未验收 | 逐卡逐位核对有效分数和选取的全局 ID，拒绝短行和容量不足 |
| [TP-04Ob2](#tp-04ob2) | [请求级随机数状态隔离](../docs/tp/QWEN35_PROCESS_MIGRATION.md#tp-sampling) | 已接[普通 TP 主机及稠密 PD 随机流](../docs/tp/IMPLEMENTATION_PLAN.md#sampling-request-stream)，稠密单卡 Worker 已接，普通 TP 已接组内抽样职责，正式多卡生成待接 | 待验证 | 未验收 | 核对相同请求、生成步和抽样序号的随机数跨卡一致，不受批次重排、请求进出或暂缓调度影响 |
| [TP-04Ob2a](#tp-04ob2a) | 主机采样报告判定 | Python 合成记录 | 15/15 通过 | 验收成功 | 核对黄金 ID、异常原因、请求步号、抽样整数、条目数和进程失败 |
| [TP-04Ob2b](#tp-04ob2b) | 普通 TP 请求随机流主机验证 | 已接 10 个 C++ 用例 | 待编译及运行 | 未验收 | 检查既有序列、步内序号、请求交错、重建、零步号、重复和跳步 |
| [TP-04Ob3](#tp-04ob3) | [Rank 0 采样并广播](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-tp-sampling) | [公共采样器已接](../docs/tp/IMPLEMENTATION_PLAN.md#tp-sampling-group)，正式多卡生成待接 | 待验证 | 未验收 | 整组选择备选路径，仅组内 Rank 0 执行采样，各卡用同一广播结果续算 |
| [TP-04Ob3a](#tp-04ob3a) | 组内采样角色与抽样记录判定 | Python 合成证据 | 26/26 通过 | 验收成功 | 仅验证执行卡、抽样位置和设备输出的判定逻辑 |
| [TP-04Ob3b](#tp-04ob3b) | TP2、TP4 设备采样与 ID 广播 | 正式采样与 NCCL 接入设备检查器 | 待编译及运行 | 未验收 | 逐卡核对贪心、随机及重入后的设备结果，独立采样作对照 |
| [TP-04Oc](#tp-04oc) | [采样通信与性能评估](../docs/tp/QWEN35_PROCESS_MIGRATION.md#sampling-payload) | 待实现后测量 | 待测量 | 未验收 | 对照各卡一致性采样、Rank 0 广播和 CPU 参考路径，分别记录回传量、跨卡通信、逐 Token 延迟和吞吐量 |
| [TP-04O1](#tp-04o1) | [12.3 Token 占位与设备端输入映射](../docs/tp/QWEN35_PROCESS_MIGRATION.md#sampling-async) | 已接[稠密单卡设备结果槽](../docs/tp/IMPLEMENTATION_PLAN.md#device-decode-token)，多卡待接 | 待编译及 GPU 验证 | 未验收 | 核对批次重排、暂缓及恢复后各请求使用的 Token 来源和生成步，禁止将占位值送入模型 |
| [TP-04O1a](#tp-04o1a) | 单卡采样槽主机映射 | 已接 12 项 C++ 主机用例 | 待编译及运行 | 未验收 | 核对换序、暂缓、重入及无效槽位、生成步和资源代次的拒绝 |
| [TP-04O1b](#tp-04o1b) | 设备结果映射记录判定 | Python 合成输入、槽号和采样证据 | 14/14 通过 | 验收成功 | 只覆盖证据判定，含冲突、错代、错误输入、记录截断和缺失 |
| [TP-04O1c](#tp-04o1c) | 稠密单卡设备结果续算 | 已接正式进程组和诊断入口 | 待编译及 GPU 验证 | 未验收 | 逐步核对真实槽位、嵌入输入、采样与独立生成结果，复验抢占重入 |
| [TP-04O2](#tp-04o2) | [12.3 下一轮计算任务的提前提交](../docs/tp/QWEN35_PROCESS_MIGRATION.md#sampling-async) | 已接[单卡](../docs/tp/IMPLEMENTATION_PLAN.md#ahead-decode)与[普通 TP](../docs/tp/IMPLEMENTATION_PLAN.md#tp-ahead-window) 提前一轮 Decode | 待验证 | 未验收 | 核对 Worker 可在第 N 轮采样完成前收到第 N+1 轮计划，且第 N+1 轮开始前不提交第 N+2 轮 |
| [TP-04O2b](#tp-04o2b) | 提前计划收发与撤销协议 | 已接 7 个 C++ 主机用例 | 待编译及运行 | 未验收 | 验证同一连接两轮序号、半帧、封口、初始与后续撤销及停止边界 |
| [TP-04O2c](#tp-04o2c) | 提前续算的调度与收尾 | 已接 9 个 C++ 主机用例 | 待编译及运行 | 未验收 | 逐请求核对输出、跳过、取消、错代、迟到结果与归还顺序 |
| [TP-04O2d](#tp-04o2d) | 提前接收记录判定 | Python 合成日志 | 15/15 通过 | 验收成功 | 仅覆盖日志的顺序、深度、批次匹配及证据缺失判定 |
| [TP-04O2e](#tp-04o2e) | 稠密单卡常驻会话提前续算 | 已接正式设备对照入口 | 待编译及 GPU 验证 | 未验收 | 核对采样前接收多请求计划、逐步采样回执和独立生成对照 |
| [TP-04O2a](#tp-04o2a) | [采样结果异步回传](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-scheduling-overlap) | 已接[单卡非阻塞回传](../docs/tp/IMPLEMENTATION_PLAN.md#async-worker-reply)，已接[普通 TP 回执协议](../docs/tp/IMPLEMENTATION_PLAN.md#tp-group-replies)，多卡续算已接，设备拷贝重叠待验证 | 待验证 | 未验收 | 两条 GPU 路径均按请求和生成步只回报一次，延迟回报时设备端仍可按已提交的计划续算 |
| [TP-04O2a1](#tp-04o2a1) | 回执短写与双向收发 | 已接 7 个 C++ 主机用例 | 待编译及运行 | 未验收 | 检查短写续传、反向收帧、错误终止及有序交付 |
| [TP-04O2a2](#tp-04o2a2) | 首帧受阻日志判定 | Python 合成日志 | 6/6 通过 | 验收成功 | 仅覆盖暂存、续算完成和首帧写完的依赖判定 |
| [TP-04O2a3](#tp-04o2a3) | 稠密单卡回传受阻时的续算 | 已接正式会话独立压力用例 | 待编译及 GPU 验证 | 未验收 | 实际延迟首帧写入，核对续算完成先于首帧写完且结果有序 |
| [TP-04O2a4](#tp-04o2a4) | 小回执触发实际写端压力 | 已接 C++ 主机小帧用例 | 待编译及运行 | 未验收 | 核对内核返回暂不可写以及两帧内容完整 |
| [TP-04O2a5](#tp-04o2a5) | 写端受阻与提前计划关联判定 | Python 合成日志 | 3/3 通过 | 验收成功 | 仅核对正确关联、缺少内核受阻证据和错误序号 |
| [TP-04O2a6](#tp-04o2a6) | 普通 TP 回执布局与异常样例 | Python 独立构造逐卡帧 | 24/24 通过 | 验收成功 | 仅验证单卡、根卡及非根卡回执样例 |
| [TP-04O2a7](#tp-04o2a7) | 普通 TP 批次回执编解码与汇总 | C++ 主机检查器已接 | 待编译及运行 | 未验收 | 逐字节比对编码，检查采样唯一来源、各卡进度与独立用量、错误拒绝 |
| [TP-04O2f](#tp-04o2f) | [普通 TP 提前续算主机协议](../docs/tp/IMPLEMENTATION_PLAN.md#tp-ahead-window) | 已接 C++ 协议和双连接检查 | 待编译及运行 0/19 | 未验收 | 复核提交时机、进度汇总、原行撤销和错误拒绝 |
| [TP-04O2g](#tp-04o2g) | [普通 TP 提前续算记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#tp-ahead-window) | 已完成 | 模拟 21/21 | 验收成功 | 仅检查逐卡排队和执行记录的判读 |
| [TP-04O2h](#tp-04o2h) | [普通 TP 提前续算设备对照](../docs/tp/IMPLEMENTATION_PLAN.md#tp-ahead-window) | 已接常驻会话 | 待运行 0/4 | 未验收 | TP2、TP4 下定长生成与单行 EOS |
| [TP-04O2i](#tp-04o2i) | [普通 TP 带停止条件的请求初始化](../docs/tp/IMPLEMENTATION_PLAN.md#tp-guarded-begin) | 已修正进程组入口并补测试 | 待编译和 GPU 运行 0/2 | 未验收 | TP2、TP4 拒绝非法 EOS 后原请求能继续生成，未指定卡的跨卡查询仍拒绝 |
| [TP-04O3](#tp-04o3) | [12.4 失效任务及结果处理，排队任务撤销](../docs/tp/QWEN35_PROCESS_MIGRATION.md#sampling-invalidated) | 已接普通 TP 初始撤销、增量通知与多卡有效行交集 | 待验证 | 未验收 | 核对结束或取消后，可安全撤销的续算被移除或跳过，同批有效请求的输入映射正确 |
| [TP-04O3a](#tp-04o3a) | [12.4 在途任务安全收尾](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-sampling-invalidated) | 已接续算在途行完成后核对全组用量并独立收尾 | 待验证 | 未验收 | 在健康 TP 组的共享批次中取消 A，核对各卡保持必要的通信顺序，B 可继续执行，无需等待 A 的资源归还确认 |
| [TP-04O3b](#tp-04o3b) | [12.4 失效生成结果过滤](../docs/tp/QWEN35_PROCESS_MIGRATION.md#sampling-invalidated) | 普通 TP 已接迟到结果过滤和逐卡占用核对 | 待验证 | 未验收 | 核对失效 Token 不输出、不推进生成、不供续算，已确定的结束原因保持不变，仍处理资源确认和故障报告 |
| [TP-04O3c](#tp-04o3c) | 稠密单卡提前续算中的单行 EOS | 已接[常驻设备对照](../docs/tp/IMPLEMENTATION_PLAN.md#ahead-stop) | 待编译及 GPU 验证 | 未验收 | 复核 A 首步停止后不再执行，B、C 同轮继续，逐请求核对全部输出 |
| [TP-04O3d](#tp-04o3d) | 单行 EOS、同伴及设备槽的证据判定 | Python 合成记录 | 30/30 通过 | 验收成功 | 仅验证回执、进度、掩码、预算、槽位及校准记录的检查逻辑 |
| [TP-04O3e](#tp-04o3e) | 首步 EOS 专项与定长生成比对兼容性 | Python 比对回归 | 18/18 通过 | 验收成功 | 检查首步停止专项和原定长比对的证据要求与三级接受规则 |
| [TP-04O3f](#tp-04o3f) | [连续批处理取消应答](../docs/tp/IMPLEMENTATION_PLAN.md#cancel-receipt-tp1) | Python 客户端与模拟进程 | 28/28 通过 | 验收成功 | 仅验收取消归属、有效前缀、旧应答兼容与连接隔离 |
| [TP-04O3g](#tp-04o3g) | [续算迟到证据判定](../docs/tp/IMPLEMENTATION_PLAN.md#ahead-late) | Python 合成记录 | 35/35 通过 | 验收成功 | 仅验收计算与撤销次序、行号、进度、设备槽和归还记录的判定 |
| [TP-04O3h](#tp-04o3h) | 续算迟到时限与坏回执隔离 | 已接 3 项 C++ 主机检查 | 待编译及验证 | 未验收 | 在首帧与末帧之间到期，取消后仍识别位置错误和 KV 页数错误 |
| [TP-04O3i](#tp-04o3i) | 稠密单卡续算完成后取消 | 已接常驻会话对照 | 待编译及 GPU 验证 | 未验收 | 首步已交付，第二步已计算，在收到第二步回执前取消，核对同批有效输出和资源归还 |
| [TP-04O3j](#tp-04o3j) | 稠密单卡续算完成后到期 | 已接常驻会话对照 | 待编译及 GPU 验证 | 未验收 | 第二步已计算，在收到回执前到期，校验原时限、结束原因和同批有效结果 |
| [TP-04O4a](#tp-04o4a) | 单卡采样参数与证据判定 | Python 入口和合成记录 | 32/32 通过 | 验收成功 | 8 项入口、9 项预算、15 项逐步记录，仅覆盖判定逻辑 |
| [TP-04O4b](#tp-04o4b) | 公共采样工作区主机预算 | 已接 4 项 C++ 预算检查 | 待编译及运行 | 未验收 | 单槽、叠加批次、差一字节和大小溢出 |
| [TP-04O4c](#tp-04o4c) | 单卡 GPU 随机采样与 CPU 同输入对照 | 已接设备采样、参考计算和 Python 复算 | 待编译及 GPU 验证 | 未验收 | 逐行核对请求、步号、参数、随机数、设备 ID、CPU ID 和续算槽 |
| [TP-04O4d](#tp-04o4d) | 单卡随机采样混排自由生成 | 已接 3 组常驻会话对照 | 待编译及 GPU 验证 | 未验收 | 按请求独立比较单独生成与三请求同批 Decode |
| [TP-04O4e](#tp-04o4e) | 单卡采样显存实测 | 已接启动预算与快照核对 | 待编译及 GPU 验证 | 未验收 | 按词表长度、排序临时空间和结果槽复算预热、扩容及余额 |
| [TP-04O4f](#tp-04o4f) | 采样重入记录判定 | Python 合成记录 | 新增 11/11 通过 | 验收成功 | 即使输出 ID 相同也能识别错代、取数重置、同卡请求错位及重算中间段额外采样 |
| [TP-04O4g](#tp-04o4g) | [稠密单卡随机采样抢占重入](../docs/tp/IMPLEMENTATION_PLAN.md#sampling-device-reentry) | 已接进程组及独立抽样对照 | 待编译及 GPU 验证 | 未验收 | 检查抢占重算与同卡暂缓后各三步真实输出、连续随机数、槽位及采样参数 |
| [TP-04P](#tp-04p) | 进程通信协议与具体模型解耦 | 已确认[全项目共用进程通信协议](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-protocol)，已接单卡执行指令，存量链路待迁移 | 待验证 | 未验收 | 核对不同模型的正式推理路径是否复用公共协议 |
| [TP-04Q](#tp-04q) | [进程通信协议的具体设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-design) | 第 10 章设计讨论已完成，已确认[公共指令集与消息格式](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-commands)、[扩展方式](#tp-04q10)、[能力上报](#tp-04q11)、[必要能力缺失时的错误反馈](#tp-04q12)、[两条链路的编码格式](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-encoding)和[GPU 集合通信的管理边界](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-collectives) | 待分项验证 | 未验收 | Worker 内统一模型执行接口见 [TP-04B](#tp-04b)。重试参数和记录保留期见 [TP-04Q9](#tp-04q9)、[TP-04S17](#tp-04s17) |
| [TP-04Q1](#tp-04q1) | [10.1 协调器与 GPU Worker 的公共指令集](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-commands) | 已确认七条公共指令，已接 TP1 七条公共指令 | 待验证 | 未验收 | 核对七条指令的发送和分派，同一条 `ExecuteBatch` 可下发多个请求的 Prefill 和 Decode 任务。混排执行结果见 [TP-04L26](#tp-04l26) |
| [TP-04Q2](#tp-04q2) | [10.1.1 协调器与 GPU Worker 的公共消息头](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-message-format) | 已确认各模型沿用现有六个字段，待接入公共指令 | 待验证 | 未验收 | 核对同批请求共用消息头，UUID、生成步和资源代次按请求放入消息体。通过已校验的连接识别 Worker，乱序应答归属见 [TP-04L3f](#tp-04l3f) |
| [TP-04Q3](#tp-04q3) | [10.1.3 独立卸载当前模型](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-unload) | 已接空消息体、忙碌拒绝和卸载后存活检查 | 待验证 | 未验收 | 核对成功卸载后释放模型资源、Worker 仍存活，失败应答带原因。关闭进程另发 `Shutdown` |
| [TP-04Q3a](#tp-04q3a) | 独立卸载的合成证据 | 已补 Python 报文模型与重载记录检查 | 27/27 通过 | 验收成功 | 只覆盖合成边界和异常证据识别 |
| [TP-04Q3b](#tp-04q3b) | 主机卸载控制帧和忙碌拒绝 | 已补 C++ 协议检查 | 未编译 | 未验收 | 验证线上零字节正文、冗余参数与异常回执 |
| [TP-04Q3c](#tp-04q3c) | 模型忙碌拒绝后续算 | 已补 TP1、TP2 设备专项 | 未编译 | 未验收 | 核对重复加载、活动中卸载均明确拒绝，原请求继续生成 |
| [TP-04Q4](#tp-04q4) | [10.1.3 按需查询指定 Worker 或请求](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-query-state) | 已接[单卡和多卡定向查询](../docs/tp/IMPLEMENTATION_PLAN.md#tp-dense-group)、[批次](#tp-04l3f2)及[归还期间定向查询](#tp-04l3f4)和未命中反馈 | 待验证 | 未验收 | 核对查询目标与应答范围，正常推理不主动查询，定向查询不引入全组同步等待。执行器只读行为见 [TP-04L3d](#tp-04l3d) |
| [TP-04Q5](#tp-04q5) | [10.1.3 批次执行计划的下发内容](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-execute-batch) | 已确认 `ExecuteBatch` 六项下发信息，已接单项批次 | 待验证 | 未验收 | 对照调度计划核对 Worker 解析出的请求列表、执行阶段、计算范围、输入来源、生成步和资源代次。执行反馈见 [TP-04Q7](#tp-04q7) |
| [TP-04Q6](#tp-04q6) | [10.1.3 七条公共指令的消息体定义](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-payload-roles) | 已确认六条设计原则和各指令的下发与应答职责，已接 TP1 消息子集 | 待验证 | 未验收 | 核对各模型共用同一套定义，每条指令独立描述所需信息。初始化传递固定参数，后续批次优先引用 GPU 已持有的数据 |
| [TP-04Q6a](#tp-04q6a) | 采样初始化帧对照工具 | Python 合成输出 | 10/10 通过 | 验收成功 | 检查固定参数、历史、停止条件、错误原因和程序退出状态的判定逻辑 |
| [TP-04Q6b](#tp-04q6b) | [固定采样参数的初始化协议](../docs/tp/IMPLEMENTATION_PLAN.md#sampling-begin-frame) | 已接单次和常驻计划、重入及编解码检查 | 待编译及运行 | 未验收 | 31 个主机用例核对原帧兼容、字段精度、错误值、批次限制及 1 MiB 边界 |
| [TP-04Q6c](#tp-04q6c) | [本卡请求采样参数归属](../docs/tp/IMPLEMENTATION_PLAN.md#sampling-owner) | 已接 Worker 逐步诊断和两组单卡对照 | 待编译及 GPU 验证 | 未验收 | 混排和独立运行对照 16 行，抢占重入和同卡请求暂缓后续算对照 6 行。核对参数原值和贪心输出 |
| [TP-04Q6d](#tp-04q6d) | 采样参数归属记录判定 | Python 合成记录 | 新增 14/14 预期拒绝通过 | 验收成功 | 仅核对错请求、错代次、参数串用、精度丢失、记录异常和重复采样的判定 |
| [TP-04Q7](#tp-04q7) | [10.1.3 批次执行反馈](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-batch-reply) | 已确认各卡独立反馈，普通 TP 仅由 Rank 0 异步回报采样结果，已接单卡同步进度，多卡异步上报待补 | 待验证 | 未验收 | 按批内请求核对实际进度、必要的资源变化和异常。采样结果按请求和生成步只回报一次，未产生输出的分块无需等待采样结果 |
| [TP-04Q8](#tp-04q8) | [10.1.5 公共指令的自动重试条件](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-timeout-retry) | 已接[按连接补发及迟到确认处理](../docs/tp/IMPLEMENTATION_PLAN.md#tp-control-retry)，已接[进行中反馈](../docs/tp/IMPLEMENTATION_PLAN.md#tp-release-progress)，独立事务交错下发待接 | 待验证 | 未验收 | 核对七条指令的重试条件，仅向未确认的 Worker 安全重试。新指令序号仍对应原操作，回收防重见 [TP-04S15](#tp-04s15) |
| [TP-04Q9](#tp-04q9) | [10.1.5 资源归还的重试次数与总时限](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-retry-candidates) | 已接显式间隔、次数和总时限，默认参数未定 | 首版候选参数待验证 | 未验收 | 核对回收进行中不重复发送，重试不延长总时限，已确认故障立即转入恢复。不得因超时恢复资源额度或阻塞独立任务 |
| [TP-04Q9a](#tp-04q9a) | 重试报告判定 | 已接 Python 合成报告核对 | 20 例后台通过 | 验收成功 | 仅验证逐卡次数、目标范围、时间和错误证据的判断 |
| [TP-04Q9b](#tp-04q9b) | 重发条件与原始应答复用 | 已接 C++ 策略和 Worker 回执检查 | 待编译及运行 | 未验收 | 11 例核对禁止重发的五种操作、配置边界及跨会话、代次和原因冲突 |
| [TP-04Q9c](#tp-04q9c) | 独立连接重发、截止时刻与故障 | 已接 C++ 主机流式连接检查 | 待编译及运行 | 未验收 | 16 例核对指定卡、迟到应答、半帧、断连和总超时 |
| [TP-04Q9d](#tp-04q9d) | 稠密多卡启用重试协议 | 已接多卡查询和归还验证 | 待 GPU 验证 | 未验收 | TP2、TP4 正常操作和未命中结果。实际丢包故障另验 |
| [TP-04Q9e](#tp-04q9e) | 双连接归还进行中与最终确认 | C++ 主机套接字检查已编写 | 11 例待编译运行 | 未验收 | 仅明确报告进行中的卡停止补发，其他卡的新增序号不能用于该卡 |
| [TP-04Q9f](#tp-04q9f) | 回收进度报告判定 | Python 合成报告 | 18/18 后台通过 | 验收成功 | 只验轮数、时间、状态和路径判定 |
| [TP-04Q10](#tp-04q10) | [10.2 公共协议的扩展方式](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-ipc-extensions) | 已确认优先使用可选字段，待落实 | 待验证 | 未验收 | 核对七条指令职责稳定，按功能共用扩展。仅独立操作考虑新增指令，模型内部计算留在执行器 |
| [TP-04Q11](#tp-04q11) | [10.2 模型加载时的能力上报](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-extensions) | 已接 Qwen3.5 稠密与 MoE 加载回执、逐卡约束和交集，其他模型待接 | 待验证 | 未验收 | 核对各 Worker 上报的能力与当前模型和运行配置实际支持的能力一致 |
| [TP-04Q11a](#tp-04q11a) | [加载能力的会话核对](../docs/tp/IMPLEMENTATION_PLAN.md#tp-model-features) | Python 模拟协调器 | 20 例后台通过 | 验收成功 | 核对逐卡能力、顺序、汇总、畸形报告及卸载快照 |
| [TP-04Q11b](#tp-04q11b) | 公共协议的能力帧与汇总 | 已接 C++ 编解码与主机检查 | 待编译及运行 | 未验收 | 20 例检查单卡、多卡交集、缺报、重复、截断、磁盘依赖及失败回滚 |
| [TP-04Q11c](#tp-04q11c) | Qwen3.5 稠密进程实际能力 | 已接多卡加载与主机前缀检查 | 待 GPU 验证 | 未验收 | 逐卡对照工作区、前缀配置和实际执行结果 |
| [TP-04Q11d](#tp-04q11d) | [稠密与 MoE 单卡能力误报](../docs/tp/IMPLEMENTATION_PLAN.md#family-features) | Python 正式入口接模拟协调器 | 5 个新增反例后台通过 | 验收成功 | 组内交集正确时仍逐卡拒绝错误的专家、释放或缓存能力，明确逻辑 Rank |
| [TP-04Q11e](#tp-04q11e) | [稠密模型误报专家并行](../docs/tp/IMPLEMENTATION_PLAN.md#family-features) | 已补 C++ TP2 主机检查 | 待编译及运行 0/1 | 未验收 | 拒绝错误身份并核对整组卸载次数 |
| [TP-04Q11f](#tp-04q11f) | [容量不足与缓存配置矛盾同时出现](../docs/tp/IMPLEMENTATION_PLAN.md#family-features) | 已补 C++ TP4 主机检查 | 待编译及运行 0/2 | 未验收 | 首卡容量不足时，已加载卡的主机或磁盘前缀能力冲突必须阻止降档重试 |
| [TP-04Q12](#tp-04q12) | [10.2 必要能力缺失时的错误反馈](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-extensions) | 已接文本入口和稠密进程采样准入，其他模型待接 | 待验证 | 未验收 | 核对不支持请求所需能力时明确返回错误，禁止静默忽略。未使用该能力的请求仍按原语义处理 |
| [TP-04Q12a](#tp-04q12a) | [文本入口拒绝图文输入](../docs/tp/IMPLEMENTATION_PLAN.md#tp-model-features) | 已接 Python 请求准备和 HTTP 校验 | 7 例后台通过 | 验收成功 | 仅检查模板调用前的拒绝及纯文本对照 |
| [TP-04Q12b](#tp-04q12b) | 随机采样能力不足的单请求拒绝 | 已接 C++ 生成准入 | 待编译及运行 | 未验收 | 主机检查有无随机采样能力时的准入、序号、取消和卸载 |
| [TP-04Q13](#tp-04q13) | [10.3 Python 服务与 C++ 协调器的请求和结果编码](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-encoding) | 已确认沿用 JSON，待接入公共协议 | 待验证 | 未验收 | 核对各模型的请求、流式结果、最终结果和错误均可正确解析并关联原请求，保留后续切换二进制编码的能力 |
| [TP-04Q14](#tp-04q14) | [10.3 C++ 协调器与 GPU Worker 的指令和应答编码](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-encoding) | 已确认沿用二进制编码，待接入公共协议 | 待验证 | 未验收 | 核对各模型共用编解码逻辑，收发双方对指令、请求归属及应答内容的解释一致 |
| [TP-04Q15](#tp-04q15) | [10.3 大规模数据的引用传递](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-encoding) | 已确认优先复用已有数据，待落实 | 待验证 | 未验收 | 核对接收方能按引用或位置映射读取正确数据，避免逐轮重复序列化 |
| [TP-04Q16](#tp-04q16) | [10.4 公共 GPU 集合通信模块](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-collectives) | 普通 TP 稠密层内归约已接公共通信模块 | 待编译及原生链路验证 | 未验收 | 核对各模型执行器按依赖调用同一套公共通信接口，卡间中间张量无需协调器转发。层间执行顺序见 [TP-04M2](#tp-04m2) |
| [TP-04Q16a](#tp-04q16a) | [归约张量与布局证据判定](../docs/tp/IMPLEMENTATION_PLAN.md#worker-sum) | Python 合成双卡记录 | 16/16 通过 | 验收成功 | 含错序、错误路径、缺帧和张量告警，不含设备执行 |
| [TP-04Q16b](#tp-04q16b) | [Qwen3 稠密 TP2 的 FP32 归约](../docs/tp/IMPLEMENTATION_PLAN.md#worker-sum) | 已接生产路径与诊断 | 待编译及设备验证 | 未验收 | 逐卡复算每层两次 SUM，核对最终生成 |
| [TP-04Q16c](#tp-04q16c) | [Qwen3.5 稠密 TP2 的 FP16 归约](../docs/tp/IMPLEMENTATION_PLAN.md#worker-sum) | 已接生产路径与诊断 | 待编译及设备验证 | 未验收 | 逐卡复算查表及每层两次 SUM，核对最终生成 |
| [TP-04Q17](#tp-04q17) | [10.4 GPU 通信组初始化](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-collectives) | 已接异步握手核验和本卡 NCCL 成员检查 | 待编译及 TP4 实机验证 | 未验收 | 核对参与成员及各卡就绪情况，所需通信不可用时该组不得接单。权重准备时序见 [TP-04M1](#tp-04m1) |
| [TP-04Q17a](#tp-04q17a) | [通信组启动协议夹具与成员判定](../docs/tp/IMPLEMENTATION_PLAN.md#communicator-startup) | Python 模拟 | 17/17 通过 | 验收成功 | 双进程故障帧和合成成员记录，不含原生控制端 |
| [TP-04Q17b](#tp-04q17b) | [慢卡半帧期间的启动失败反馈](../docs/tp/IMPLEMENTATION_PLAN.md#communicator-startup) | 复用 C++ 进程组主机检查 | 待编译及主机验证 | 未验收 | 有效错误立即中止，错误归属正确，已启动的进程全部回收 |
| [TP-04Q17c](#tp-04q17c) | [TP4 单卡绑定失败时禁止整组接单](../docs/tp/IMPLEMENTATION_PLAN.md#communicator-startup) | 已补设备故障入口 | 待实机验证 | 未验收 | 其他三卡完成预读，目标卡绑定失败，确认整组未发布且完成清理 |
| [TP-04Q18](#tp-04q18) | [10.4 GPU 通信组正常销毁](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-collectives) | 已接关闭回执、执行器解绑定及通信句柄释放 | 待编译及 TP2 NCCL 在途规约验证 | 未验收 | 核对停止新提交、在途访问结束与本卡通信资源释放的顺序。故障中止见 [TP-04S8](#tp-04s8) |
| [TP-04Q18a](#tp-04q18a) | [关闭协议夹具与释放顺序判定](../docs/tp/IMPLEMENTATION_PLAN.md#communicator-shutdown) | Python 模拟 | 27/27 通过 | 验收成功 | 双进程关闭报文、同伴退出检查与合成证据，未运行 C++ |
| [TP-04Q18b](#tp-04q18b) | [停止接单和回执异常处理](../docs/tp/IMPLEMENTATION_PLAN.md#communicator-shutdown) | 已补原生主机测试 | 待编译及主机验证 | 未验收 | 队列撤销、慢卡半帧、错误归属、异常退出及重复关闭 |
| [TP-04Q18c](#tp-04q18c) | [TP2 共享显存规约关闭](../docs/tp/IMPLEMENTATION_PLAN.md#communicator-shutdown) | 已补在途规约设备入口 | 待编译及双卡验证 | 未验收 | 确认实际使用 IPC 映射，关闭导入后才释放导出资源 |
| [TP-04Q18d](#tp-04q18d) | [TP4 生成结束后逐卡释放通信资源](../docs/tp/IMPLEMENTATION_PLAN.md#communicator-shutdown) | 已接模型验收入口 | 待编译及 TP4 验证 | 未验收 | 分别核对常规启动与延迟启动的成员身份和销毁顺序 |
| [TP-04R](#tp-04r) | 全项目共用一套请求生命周期管理框架 | 已确认[请求生命周期管理与调度器、协调器同进程部署](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-lifecycle)，已接稠密 TP1 请求记录，其他路径待接入 | 待验证 | 未验收 | 核对各模型是否复用公共框架，且每个副本的三个模块均在其 C++ 推理协调进程中运行 |
| [TP-04S](#tp-04s) | [请求生命周期管理的具体设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-lifecycle-design) | [7.1 请求 ID](#tp-04t)、[7.2 请求状态定义](#tp-04u)、[7.3 状态修改权限](#tp-04v)、[7.4 主状态转换](#tp-04y)、[7.5 执行阶段转换](#tp-04z) 已确认。7.6 已确认[写入时机](#tp-04aa)、[不可修改规则](#tp-04aa1)和[事件优先级](#tp-04aa2)。7.7 已确认[正常转换](#tp-04ab)、[异常转换](#tp-04ab1)和[资源代次](#tp-04ab2)。7.8 已确认[主状态与执行阶段](#tp-04z1)、[主状态与结束原因](#tp-04z2)、[主状态与资源回收状态](#tp-04z3)和[执行阶段与资源回收状态](#tp-04z4)。7.9 已确认[断连取消](#tp-04s2)、[主动取消的目标匹配](#tp-04s3)、[旧入口兼容](#tp-04s3a)、[异步受理](#tp-04s3b)、[重复取消](#tp-04s3c)、[已结束](#tp-04s3d)和[未找到](#tp-04s3e)的响应。已确认[故障影响范围最小化](../docs/tp/QWEN35_PROCESS_MIGRATION.md#lifecycle-stop-scope)和[事件传递与中止协调的职责](#tp-04s11)。请求结束与资源回收已确认[收尾期间继续处理独立任务](#tp-04s1)、[七条资源所有权原则](#tp-04s12)、[幂等回收机制](#tp-04s15)、[请求对象销毁条件](#tp-04s16)和[回收记录保留原则](#tp-04s17)。13.3 已确认[模型特有资源分配](#tp-04s18)和[分配失败回滚](#tp-04s19)。13.4.1 已确认[回收通知机制](#tp-04s20)。13.4.2 已确认[回收结果反馈](#tp-04s21)和[未完成回收的跟踪方式](#tp-04s22)。13.4.3 已确认[请求结束与快照保留](#tp-04s23)、[共享快照只读](#tp-04s24)和[存储回收条件](#tp-04s25)。13.5 已确认[六项缓存讨论范围和优先复用原则](#tp-04s26)、[13.5.1 缓存管理职责](#tp-04s26a)、[13.5.2 缓存保存方式](#tp-04s26b)、[13.5.3 缓存保存时机](#tp-04s26c)、[13.5.4 缓存一致性](#tp-04s26d)、[13.5.5 缓存恢复机制](#tp-04s26e)和[13.5.6 缓存淘汰机制](#tp-04s26f)。已确认[13.6 模型计算工作区的并发复用](#tp-04s27)和[13.7 CUDA Graph 固定缓冲区的生命周期](#tp-04s28) | 待确定验证方案 | 未验收 | [取消接口](../docs/tp/QWEN35_PROCESS_MIGRATION.md#cancel-interface-details)实现时细化唯一标识的字段与交付方式。[回收记录保留期](#tp-04s17)覆盖重试窗口和在途消息处理时间，候选时长待验证。调度设计与等待评审见 [TP-04L](#tp-04l) |
| [TP-04S1](#tp-04s1) | [请求收尾期间继续处理独立任务](../docs/tp/QWEN35_PROCESS_MIGRATION.md#nonblocking-cleanup) | 已接[首批独立续算](../docs/tp/IMPLEMENTATION_PLAN.md#tp-release-batch)和[后续逐批推进](#tp-04s1e)，含取消与超时 | 待验证 | 未验收 | 延迟一张卡归还 A 的资源，核对 A 保持 `FINISHING` 时 B 可使用独立资源执行，不得提前复用 A 的资源或跳过集合通信依赖 |
| [TP-04S1a](#tp-04s1a) | 主机归还与独立批次交错 | C++ 常驻调度与 Unix 流式连接 | 16 例待编译运行 | 未验收 | 不借用待归还资源，分别核对输出、归还、超时及先后顺序 |
| [TP-04S1b](#tp-04s1b) | 独立续算的报告判定 | Python 合成证据 | 27/27 后台通过 | 验收成功 | 仅验证提交、交付、故障归属和结果计数 |
| [TP-04S1c](#tp-04s1c) | 取消和超时后的占用核算与续算 | C++ 常驻调度，按实际执行回执保留占用 | 6 例待编译运行 | 未验收 | 迟到结果丢弃但仍占页，满池不预支，轮间事件、满员排队与多人退出不导致重复执行 |
| [TP-04S1d](#tp-04s1d) | 满池取消后的报告判定 | Python 模拟提前使用未归还页 | 1/1 后台通过 | 验收成功 | 一次错误提前提交须被识别 |
| [TP-04S1e](#tp-04s1e) | [在途归还期间连续追加独立计算](../docs/tp/IMPLEMENTATION_PLAN.md#release-stream) | C++ 已接常驻调度与普通 TP 通信线程 | 待编译和主机运行 0/7 | 未验收 | 核对单卡、双卡、四卡、各卡末帧次序、归还先到、取消和追加帧错误 |
| [TP-04S1f](#tp-04s1f) | [连续续算报告校验](../docs/tp/IMPLEMENTATION_PLAN.md#release-stream) | Python 合成证据 | 24/24 通过 | 验收成功 | 只覆盖 7 份正常报告与 17 份错误证据的判定 |
| [TP-04S2](#tp-04s2) | [普通聊天断连取消](../docs/tp/QWEN35_PROCESS_MIGRATION.md#cancel-interface) | HTTP 断连按原对象处理，普通 TP 并发会话传递内部 UUID | [入口回归](#tp-04s3f)通过，待联调 | 未验收 | 流式和非流式请求断连仅取消原提交，旧回调不得取消复用同一外部 ID 的新请求 |
| [TP-04S3](#tp-04s3) | [主动取消的目标匹配](../docs/tp/QWEN35_PROCESS_MIGRATION.md#cancel-interface) | 按外部 ID 和服务端提交标识核对 | [入口回归](#tp-04s3f)通过，待联调 | 未验收 | 核对外部 ID 与唯一标识指向同一次提交，失配时不得退回到按外部 ID 取消 |
| [TP-04S3a](#tp-04s3a) | [旧客户端取消与 HTTP 409](../docs/tp/QWEN35_PROCESS_MIGRATION.md#cancel-interface-details) | 单实例按复用历史判断歧义 | [入口回归](#tp-04s3f)通过，待联调 | 未验收 | 保留 DELETE 入口，只有外部 ID 时须能唯一定位，歧义时返回 409 且不发出取消指令 |
| [TP-04S3b](#tp-04s3b) | [异步受理取消与 HTTP 202](../docs/tp/QWEN35_PROCESS_MIGRATION.md#cancel-interface-details) | 排队或执行期间受理，不提前归还执行中名额 | [入口回归](#tp-04s3f)通过，待联调 | 未验收 | 受理后返回 202，响应无需等待 GPU 资源归还 |
| [TP-04S3c](#tp-04s3c) | [同一提交重复取消的幂等性](../docs/tp/QWEN35_PROCESS_MIGRATION.md#cancel-interface-details) | 同一活动提交只通知一次 | [入口回归](#tp-04s3f)通过，待联调 | 未验收 | 已受理且尚未结束时重复取消仍返回 202，不重复执行中止或回收 |
| [TP-04S3d](#tp-04s3d) | [已结束请求的 HTTP 200 响应](../docs/tp/QWEN35_PROCESS_MIGRATION.md#cancel-interface-details) | 保留近期结束记录，禁止覆盖原结果 | [入口回归](#tp-04s3f)通过，待联调 | 未验收 | 唯一匹配已结束记录时返回 200，保留原结束原因 |
| [TP-04S3e](#tp-04s3e) | [找不到提交记录的 HTTP 404 响应](../docs/tp/QWEN35_PROCESS_MIGRATION.md#cancel-interface-details) | 精确失配禁止退回同名请求 | [入口回归](#tp-04s3f)通过，待联调 | 未验收 | 查无匹配记录时返回 404，不影响复用外部 ID 的新请求 |
| [TP-04S3f](#tp-04s3f) | [HTTP 取消定位与回执](../docs/tp/IMPLEMENTATION_PLAN.md#http-cancellation) | Python 回环 HTTP 与模拟执行端 | 27/27 后台通过 | 验收成功 | 验证排队、生成、断连、历史淘汰、外部 ID 复用、并发重复和目标失配，不代表设备验收 |
| [TP-04S3g](#tp-04s3g) | 旧版 HTTP 与 SSE 兼容回归 | 正式 HTTP 入口与模拟常驻会话 | 30/30 后台通过 | 验收成功 | 覆盖既有聊天、取消、断连、错误和超时用例，结束后取消按新约定返回 200 |
| [TP-04S4](#tp-04s4) | [请求级故障隔离](../docs/tp/QWEN35_PROCESS_MIGRATION.md#lifecycle-stop-scope) | 已接取消、时限、输入检查、槽位暂缓和[初次私有分配失败](#tp-04s4j)及[无前缀首次定向回滚](#tp-04s4o)、[前缀空交集撤回](#tp-04s4w) | 待编译及验证 | 未验收 | 核对取消、断连、请求超时、非法参数和独占资源分配失败只影响目标请求 |
| [TP-04S4a](#tp-04s4a) | 首次初始化拒绝的合成回执 | 已补独立 Python 证据 | 16/16 通过 | 验收成功 | 仅覆盖逐卡合成判断 |
| [TP-04S4b](#tp-04s4b) | 首次初始化拒绝的主机协议 | 已补 C++ 正式协议专项 | 待编译运行 | 未验收 | 核对缺卡、错代、成功与拒绝混合及异常字段 |
| [TP-04S4c](#tp-04s4c) | 首次初始化拒绝的主机调度 | 已接同步、异步拒绝和取消交错 | 待编译运行 | 未验收 | 核对相邻请求、实际提交和归还身份 |
| [TP-04S4d](#tp-04s4d) | 进程首次初始化拒绝后续算 | 已补 TP1、TP2 真实入口 | 待设备验证 | 未验收 | 核对旧请求进度、设备采样、进程存活及最终释放 |
| [TP-04S4e](#tp-04s4e) | 首次请求槽位暂满的回执识别 | 已补全组无占用的 Python 合成证据 | 17/17 通过 | 验收成功 | 包含既有 16 项，仅覆盖证据识别 |
| [TP-04S4f](#tp-04s4f) | 首次请求暂缓后重新准入 | 已接 C++ 调度及主机协议检查 | 未编译 | 未验收 | 核对实际归还、等待顺序、取消、无持有者异常 |
| [TP-04S4g](#tp-04s4g) | TP1 单槽续算与复用 | 已补进程设备检查 | 待单卡 | 未验收 | 原请求续算后再接纳被暂缓请求 |
| [TP-04S4h](#tp-04s4h) | TP2 单槽续算与复用 | 已补进程设备检查 | 待双卡 | 未验收 | 核对两卡拒绝原因、原进程及实际采样 |
| [TP-04S4i](#tp-04s4i) | [独占分配失败的零占用证据](../docs/tp/IMPLEMENTATION_PLAN.md#begin-allocation) | Python 逐卡合成记录 | 17/17 通过 | 验收成功 | 只核对证据判读，覆盖单卡、TP4、EP 指定归属卡及不可信回执 |
| [TP-04S4j](#tp-04s4j) | [首次独占分配失败的主机协议](../docs/tp/IMPLEMENTATION_PLAN.md#begin-allocation) | C++ 已接立即完成与拒绝帧校验 | 待编译与主机运行 0/17 | 未验收 | 逐卡核对分配失败身份、占用、未提交、全组一致性和故障隔离 |
| [TP-04S4k](#tp-04s4k) | [零占用拒绝后的请求调度](../docs/tp/IMPLEMENTATION_PLAN.md#begin-allocation) | C++ 同步与异步调度检查已接 | 待编译与主机运行 0/5 | 未验收 | A、C 正常采样归还，B 失败或已取消，无重复释放和 Token 扣费 |
| [TP-04S4l](#tp-04s4l) | [稠密模型私有描述符失败后复用](../docs/tp/IMPLEMENTATION_PLAN.md#begin-allocation) | 已接诊断和独立 GPU 进程入口 | 待编译与 GPU 验证 0/2 | 未验收 | TP1、TP2 在 A 未归还时让 C 复用 B 撤销的槽，核对 A 的真实采样和进度 |
| [TP-04S4m](#tp-04s4m) | [MoE 本卡登记失败时撤回槽位](../docs/tp/IMPLEMENTATION_PLAN.md#begin-allocation) | C++ 已接回滚和逐槽归属核对 | [单卡](#tp-04s4s)及[专家组](#tp-04s4t)待编译和 GPU 运行 | 未验收 | 核对从领取槽到登记完成期间的失败、归属卡旧请求不变和立即复用 |
| [TP-04S4n](#tp-04s4n) | [双卡定向归还的模拟协议](../docs/tp/IMPLEMENTATION_PLAN.md#begin-partial) | Python 两个独立协议对端已接 | 22/22 模拟通过 | 验收成功 | 仅核对成功卡与拒绝卡互换、进行中、重试及错误注入 |
| [TP-04S4o](#tp-04s4o) | [普通 TP 首次申请部分成功的通信回滚](../docs/tp/IMPLEMENTATION_PLAN.md#begin-partial) | C++ 已接通信线程及按卡回滚 | 待编译与主机运行 0/22 | 未验收 | 实际收发范围、归还凭据、重试尾帧和异常隔离 |
| [TP-04S4p](#tp-04s4p) | [首次申请回滚后的调度与取消](../docs/tp/IMPLEMENTATION_PLAN.md#begin-partial) | C++ 已接按卡生命周期和单请求、组批入口 | 待编译与主机运行 0/4 | 未验收 | A、C 同轮执行，B 只结束一次且保留先裁定的取消 |
| [TP-04S4q](#tp-04s4q) | [稠密模型部分成功后复用槽位](../docs/tp/IMPLEMENTATION_PLAN.md#begin-partial) | 已补 TP2 和 TP4 设备用例 | 待编译与 GPU 运行 0/2 | 未验收 | 核对原 PID 和旧请求进度、各卡归还、替代请求及后续采样 |
| [TP-04S4r](#tp-04s4r) | [MoE 登记回滚的模拟判读](../docs/tp/IMPLEMENTATION_PLAN.md#moe-registration) | 已补原请求证据和复用判读 | 20/20 模拟通过 | 验收成功 | 仅覆盖证据格式、进程身份、页与槽位、归属卡和输出比较 |
| [TP-04S4s](#tp-04s4s) | [MoE 单卡登记前后故障](../docs/tp/IMPLEMENTATION_PLAN.md#moe-registration) | 已补指定卡单次故障注入 | 待编译与 GPU 运行 0/2 | 未验收 | 取得槽位后、活动表发布前后均保留 A，C 可接用空位并归还 |
| [TP-04S4t](#tp-04s4t) | [MoE 专家组归属卡登记回滚](../docs/tp/IMPLEMENTATION_PLAN.md#moe-registration) | 已补 EP2 两个归属卡和 EP4 末卡 | 待编译与 GPU 运行 0/6 | 未验收 | B 只在目标卡失败，不建立错误归属，原进程和所有其他请求继续推进 |
| [TP-04S4u](#tp-04s4u) | [前缀申请部分失败的协议模拟](../docs/tp/IMPLEMENTATION_PLAN.md#prefix-participation) | 已补双向持有卡和异常帧 | Python 模拟 16/16 | 验收成功 | 检查初始化和归还的原始帧、目标卡、空占用及双容量证据 |
| [TP-04S4v](#tp-04s4v) | [前缀协商次数及空候选](../docs/tp/IMPLEMENTATION_PLAN.md#prefix-participation) | 已接正常和明确拒绝路径 | 待编译及主机运行 0/8 | 未验收 | 单次求交，拒绝前置空，异常不重入，单卡和无前缀跳过 |
| [TP-04S4w](#tp-04s4w) | [带前缀的定向归还与容量核对](../docs/tp/IMPLEMENTATION_PLAN.md#prefix-participation) | 已接 C++ 通信线程 | 待编译及主机运行 0/16 | 未验收 | 仅回收空上下文，已命中、失效、残留和容量证据异常均隔离 |
| [TP-04S4x](#tp-04s4x) | [TP2、TP4 混合拒绝后的快照复用](../docs/tp/IMPLEMENTATION_PLAN.md#prefix-participation) | 已补稠密 Worker 和逐卡证据判读 | 待编译与 GPU 运行 0/2 | 未验收 | 健康卡让出命中，未分配卡不接收归还，下一请求命中原页且旧请求继续生成 |
| [TP-04S4y](#tp-04s4y) | [重入或缩短前缀时的申请失败](../docs/tp/IMPLEMENTATION_PLAN.md#prefix-reentry-failure) | C++ 同步提交及延迟完成已接保护 | 待编译及主机运行 0/8 | 未验收 | 只在求交前的本地申请错误补交一次空候选，原异常不得改写为成功 |
| [TP-04S4z](#tp-04s4z) | [多卡重入拒绝后的通信退出](../docs/tp/IMPLEMENTATION_PLAN.md#prefix-reentry-failure) | 已补 Worker 失败保护 | 待 TP2 与 TP4 实机验证 | 未验收 | 故障卡保留原始错误，其他卡不领取未确认前缀，求交失败不重发，按已有故障范围隔离 |
| [TP-04S5](#tp-04s5) | [在途批次中取消单个请求](../docs/tp/QWEN35_PROCESS_MIGRATION.md#lifecycle-stop-scope) | 已接稠密普通 TP 整批身份核对、迟到输出丢弃和逐卡实际占用诊断 | 待编译及 TP2、TP4 验证 | 未验收 | 在途取消一行，各卡完成本轮，其他两行与独立生成逐请求对照 |
| [TP-04S5a](#tp-04s5a) | 取消行和同批输出的证据判定 | Python 合成记录 | 32/32 通过 | 验收成功 | 覆盖漏卡、代次和占页错误、提前交付、迟到输出与同伴采样错配 |
| [TP-04S5b](#tp-04s5b) | 多卡回执期间取消的主机控制流 | 已写 C++ 调度和逐卡协议用例 | 待编译及运行 | 未验收 | 首、中、末行取消，缺卡或末卡占页错误时拒绝整批 |
| [TP-04S6](#tp-04s6) | [批次级故障隔离](../docs/tp/QWEN35_PROCESS_MIGRATION.md#lifecycle-stop-scope) | 已接普通多请求批次的非有限分数隔离 | 待设备验证 | 未验收 | 全卡同步确认后整批不交付，其他独立批次仍可执行。共享状态不明确时隔离进程组 |
| [TP-04S6a](#tp-04s6a) | 批次采样故障证据判定 | Python 独立二进制样例 | 25/25 通过 | 验收成功 | TP1、TP2、TP4 与错行、错代次、漏卡、占用及边界错误 |
| [TP-04S6b](#tp-04s6b) | 批次隔离与下一请求续算的主机路径 | 已写 C++ 检查器 | 待编译及运行 | 未验收 | 核对部分采样、故障行、逐卡占用及按代次归还 |
| [TP-04S6c](#tp-04s6c) | 非有限分数与新请求的采样证据判定 | Python 模拟 | 30/30 通过 | 验收成功 | 末卡非法分数、漏卡、随机流、结果槽和逐位分数布局 |
| [TP-04S6d](#tp-04s6d) | 非有限分数广播与下一独立请求采样 | 已写 C++ 设备检查器 | 待编译及设备验证 | 未验收 | TP1、TP2、TP4 各六个固定输入，检查专用异常和同组复用 |
| [TP-04S7](#tp-04s7) | [Worker 崩溃时停止受影响 TP 组](../docs/tp/QWEN35_PROCESS_MIGRATION.md#lifecycle-stop-scope) | 已接进程组隔离和半帧退出诊断 | 待编译及多卡验证 | 未验收 | 停止故障组接单、提交和使用不完整的分片结果 |
| [TP-04S7a](#tp-04s7a) | 部分返回时双进程对端报文与退出行为 | Python 子进程模拟 | 14/14 通过 | 验收成功 | 两个故障方向分别核对报文、断帧和退出码 |
| [TP-04S7b](#tp-04s7b) | TP2 在途失败、排队撤销和进程回收 | 已写 C++ 主机检查器 | 待编译运行 | 未验收 | 不交付部分批次，保留原始退出或故障证据 |
| [TP-04S8](#tp-04s8) | [NCCL 故障时中止受影响的通信](../docs/tp/QWEN35_PROCESS_MIGRATION.md#lifecycle-stop-scope) | 已接批次交付前的本卡通信检查及故障组隔离 | 待编译及多卡故障注入 | 未验收 | 确认各卡终止记录、故障组不再使用部分结果和健康副本续算 |
| [TP-04S8a](#tp-04s8a) | 本卡通信检查与批次进度提交的先后顺序 | 已写 C++ 主机检查器 | 待编译运行 | 未验收 | 7 个用例覆盖纯前向、正常采样和非有限分数 |
| [TP-04S8b](#tp-04s8b) | 故障组退出证据的判定 | Python 子进程与合成日志 | 7 个恢复场景及 12 个反例通过 | 验收成功 | 仅核对逐卡退出证据，不替代通信故障验收 |
| [TP-04S8c](#tp-04s8c) | 强制回收快照与真实 waitpid 状态 | 已接 C++ 主机进程组 | 待编译运行 | 未验收 | 正常关组无强制记录，故障关组保留逐卡状态 |
| [TP-04S8d](#tp-04s8d) | 设备工作组重建前的逐卡退出记录 | 已接常驻入口和恢复专项 | 待多卡验证 | 未验收 | 空闲、Prefill、Decode 及独立副本的原生退出证据 |
| [TP-04S9](#tp-04s9) | [不可恢复的 CUDA 上下文故障](../docs/tp/QWEN35_PROCESS_MIGRATION.md#lifecycle-stop-scope) | 已接本卡流状态检查、首错保留和故障组隔离 | 待编译及设备故障验证 | 未验收 | 核对故障进程组隔离、重建及重新接单条件 |
| [TP-04S9a](#tp-04s9a) | 原生错误与清理结果的协议交付 | 已写 C++ 主机检查器 | 待编译运行 | 未验收 | 7 个用例核对原生码、影响范围和代次 |
| [TP-04S10](#tp-04s10) | [健康独立副本持续服务](../docs/tp/QWEN35_PROCESS_MIGRATION.md#lifecycle-stop-scope) | 普通 DP 已接失联隔离及重建后恢复，待实机验证 | [模拟通过](#tp-04s10a) | 未验收 | 故障组停止和恢复期间，独立副本无需停机或等待 |
| [TP-04S10a](#tp-04s10a) | [普通 DP 故障隔离和请求去向](../docs/tp/IMPLEMENTATION_PLAN.md#dp-isolation) | Python 监督及服务反馈已接入 | 22/22 后台模拟通过 | 验收成功 | 协调器与 Worker 均为 Python 模拟进程，含 JSON 和 SSE |
| [TP-04S10b](#tp-04s10b) | [普通 DP 故障改造兼容性](../docs/tp/IMPLEMENTATION_PLAN.md#dp-isolation) | 入口、路由和会话回归 | 148/148 后台模拟通过 | 验收成功 | 仅身份、取消、准入、时限和既有 DP 适配，不含 GPU |
| [TP-04S11](#tp-04s11) | [事件传递与中止协调](../docs/tp/QWEN35_PROCESS_MIGRATION.md#stop-coordination) | 稠密进程路径已接在途取消、时限、组故障及逐卡反馈 | 待编译及验证 | 未验收 | 核对取消、超时及故障事件从上报、裁决到停止调度和提交的路径，以及逐卡回收反馈的归属 |
| [TP-04S11a](#tp-04s11a) | 在途事务同时收到组隔离与终止事件 | 已写 C++ 主机检查器 | 待编译运行 | 未验收 | 6 个用例核对首次裁决、独立等待项、旧代收尾和原事务异常 |
| [TP-04S12](#tp-04s12) | [资源所有权与最终回收责任](../docs/tp/QWEN35_PROCESS_MIGRATION.md#resource-ownership) | 已接公共 Worker 归属核对和稠密模型独立收尾 | 待编译及连续请求验证 | 未验收 | 逐项核对唯一回收主体、使用权和本卡管理边界，普通请求结束后保留模型常驻资源 |
| [TP-04S12a](#tp-04s12a) | 本卡上下文持有与归还清单 | 已写 C++ 主机检查器 | 10 例待编译运行 | 未验收 | 区分跨池同号、抢用、重试、回执重复与跨请求误归还 |
| [TP-04S13](#tp-04s13) | [请求独占资源归还](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-resource-ownership) | 已接稠密本卡上下文与独占页的归还清单 | 待编译及设备复用验证 | 未验收 | 设备访问结束后才可归还，重复消息不得让同一页再次入池或撤销新使用者的分配 |
| [TP-04S14](#tp-04s14) | [请求共享引用解除](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-resource-ownership) | 已接稠密只读前缀解除清单及剩余持有者核对 | 待编译及设备续算验证 | 未验收 | A 收尾只解除 A 的引用，重复消息不得扣减 B 的引用，B 可继续使用共享前缀 |
| [TP-04S14a](#tp-04s14a) | 逐卡独占与共享页归还证据判定 | Python 合成记录 | 20/20 通过 | 验收成功 | 仅验证判定器，按卡检查旧代、重扣、错页、覆盖同伴和输入错配 |
| [TP-04S14b](#tp-04s14b) | 旧归还重发后两条存活请求的生成 | 已写 TP1、TP2、TP4 独立对照 | 待编译及设备验证 | 未验收 | B 沿用共享前缀，C 复用原独占页，均执行两步并分别核对 |
| [TP-04S15](#tp-04s15) | [资源归还确认与重复回收防护](../docs/tp/QWEN35_PROCESS_MIGRATION.md#release-idempotency) | 已接[本卡上下文归还校验](../docs/tp/IMPLEMENTATION_PLAN.md#context-receipt)和[普通 TP 整代归还核对](../docs/tp/IMPLEMENTATION_PLAN.md#tp-group-control)，已接[按卡补发和迟到确认核对](../docs/tp/IMPLEMENTATION_PLAN.md#tp-control-retry)，已接按卡跟踪进行中的普通归还 | 待编译及验证 | 未验收 | 各卡独立维护回收记录，协调器异步跟踪。核对进行中重试、确认丢失、重复反馈和旧代次迟到时，同一份资源只归还一次 |
| [TP-04S16](#tp-04s16) | [公共请求对象销毁](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-retention) | [公共生成会话与服务交付](../docs/tp/IMPLEMENTATION_PLAN.md#tp-request-delivery)已接入 | 待编译与真实会话验证 | 未验收 | 进入终态、通知已移交、无回调借用后销毁，缺少资源确认时保留隔离信息 |
| [TP-04S16a](#tp-04s16a) | 双卡内存回执与终态交付 | C++ 主机检查和 Python 报告核对已编写 | 12 例待编译运行 | 未验收 | 覆盖原请求在回调期间的持有、同步入口、未准入取消、缺卡及移交失败 |
| [TP-04S17](#tp-04s17) | [本卡回收记录保留与清理](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-retention) | [Qwen3 和 Qwen3.5 稠密执行器](../docs/tp/IMPLEMENTATION_PLAN.md#tp-release-history)已接入，其他执行器随各自迁移 | 待编译及逐卡验证 | 未验收 | 设备检查覆盖页换主、迟到归还、未知状态隔离和无关请求独立推进 |
| [TP-04S17a](#tp-04s17a) | 回执保留期报告判定 | Python 模拟报告 | 10/10 通过 | 验收成功 | 仅覆盖时间边界和错误证据，不含真实计时 |
| [TP-04S17b](#tp-04s17b) | 回执索引、借用与旧代保护 | C++ 主机检查已编写 | 待编译运行 10 例 | 未验收 | 含多读者、同键重载和独立实例 |
| [TP-04S17c](#tp-04s17c) | [候选保留期 60 秒](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-retry-candidates) | C++ 主机计时检查已编写 | 待编译运行 1 例 | 未验收 | 30 秒时可读，重放不续期，到期后空闲自动清理 |
| [TP-04S18](#tp-04s18) | [模型特有资源的分配](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-resource-allocation) | 已接[本卡专用状态槽](../docs/tp/IMPLEMENTATION_PLAN.md#dense-state-slots) | 待验证 | 未验收 | 稠密执行器按本卡容量领取成对状态，逐层核对两类字节。待验证单卡延迟时其他卡推进无关计算 |
| [TP-04S18a](#tp-04s18a) | 状态槽报告判定 | Python | 34/34，含 14 个新增反例 | 验收成功 | 仅核对模拟记录中的归属、进度、容量及重复归还后复用 |
| [TP-04S18b](#tp-04s18b) | TP1、TP2、TP4 本卡双槽交替 | 已接正式进程检查 | 待编译运行 | 未验收 | 逐卡确认共享前缀、独占状态复用及旧回执重放后两条请求继续生成 |
| [TP-04S19](#tp-04s19) | [模型特有资源分配失败时的回滚](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-model-resource-allocation) | 已接[前缀回滚](../docs/tp/IMPLEMENTATION_PLAN.md#tp-restore-rollback)及初次[稠密](#tp-04s4l)、[MoE](#tp-04s4m) 私有登记撤销，普通前向另验 | 待验证 | 未验收 | 部分分配失败时只回滚本次新增的分配并反馈结果。无法确认安全时隔离相关资源，保护其他请求及既有分配 |
| [TP-04S19a](#tp-04s19a) | TP2 恢复分配失败模拟报告 | Python | 6/6 新用例 | 验收成功 | 仅覆盖三种逐卡回滚记录及三种错误证据 |
| [TP-04S19b](#tp-04s19b) | TP2 显存前缀恢复分配故障 | 已接诊断与正式入口 | 待编译运行 | 未验收 | 逐卡检查失败时的资源归还和后续生成 |
| [TP-04S19c](#tp-04s19c) | CPU 前缀回载前的私有状态分配故障 | 已接[五项 TP2 设备场景](../docs/tp/IMPLEMENTATION_PLAN.md#host-restore-rollback) | 待编译运行 | 未验收 | 回载未发起，撤销目标页并保护既有请求 |
| [TP-04S19d](#tp-04s19d) | CPU 回载前失败模拟记录 | Python | 19/19 | 验收成功 | 仅核对逐卡来源、目标页、传输及续算证据 |
| [TP-04S20](#tp-04s20) | [模型特有资源的回收通知](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-release-notification) | 已确认进程内直接调用 `EndRequest`，已接单卡进程内通知 | 待验证 | 未验收 | 核对 Worker 向本卡执行器传入内部请求 UUID、资源代次和结束原因。通知不提前触发资源复用，重复或迟到的通知不影响新分配 |
| [TP-04S21](#tp-04s21) | [模型执行器的回收结果反馈](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-release-feedback) | 已接[稠密执行器设备事件及完成句柄](../docs/tp/IMPLEMENTATION_PLAN.md#tp-release-progress) | 待验证 | 未验收 | 核对回收完成、进行中和失败三条路径，失败时提供原因。仅模型特有资源已回收时不得提前确认本卡全部归还 |
| [TP-04S21a](#tp-04s21a) | 完成句柄与活动记录核销 | C++ 主机检查已编写 | 4 例待编译运行 | 未验收 | 两次未完成后分别返回正常、错误上下文、错代或回收故障 |
| [TP-04S22](#tp-04s22) | [GPU Worker 跟踪未完成的回收](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-model-release-feedback) | 已接控制线程空闲检查、逐卡进度与[独立批次下发](#tp-04s1) | 待验证 | 未验收 | Worker 后续检查原回收任务，既不重复归还也不阻塞独立任务。无新请求时仍能取得最终结果 |
| [TP-04S22a](#tp-04s22a) | 归还期间控制帧增量接收 | 已接 Worker 正式收包路径 | 9 例主机检查待编译运行 | 未验收 | 半帧期间能完成原归还，消息不串帧，大消息持续读取，断连和损坏按故障处理 |
| [TP-04S22b](#tp-04s22b) | 增量接收报告判定 | Python 合成报告 | 8/8 后台通过 | 验收成功 | 仅核对字节数、回收确认、轮询和错误证据 |
| [TP-04S23](#tp-04s23) | [请求结束与前缀快照保留](../docs/tp/QWEN35_PROCESS_MIGRATION.md#prefix-cache-ownership) | 已接 TP1 请求退出后保留索引和快照 | 待编译及 GPU 验证 | 未验收 | A 仅归还自身使用权和引用，满足结束条件后无需等待缓存淘汰。缓存管理器和 B 的引用仍有效 |
| [TP-04S24](#tp-04s24) | [共享前缀快照只读](../docs/tp/QWEN35_PROCESS_MIGRATION.md#prefix-cache-ownership) | 已接 TP1 只读完整页和私有线性状态 | 待编译及 GPU 验证 | 未验收 | 不同请求从同一前缀继续生成时，各自的写入不得改变共享快照中的 KV、卷积历史和递归状态 |
| [TP-04S25](#tp-04s25) | [前缀快照底层存储回收](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-prefix-cache-ownership) | 已接 TP1 页引用及同步复制后淘汰 | 待编译及 GPU 验证 | 未验收 | 只有条目已淘汰、全部引用已解除且相关设备访问已结束，本卡才能回收快照存储 |
| [TP-04S26](#tp-04s26) | [模型特有资源的缓存](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-state-caching) | 已接稠密单卡和普通 TP 的 GPU 路径，分层另验。涵盖[管理职责](#tp-04s26a)、[保存方式](#tp-04s26b)、[保存时机](#tp-04s26c)、[一致性](#tp-04s26d)、[恢复](#tp-04s26e)和[淘汰](#tp-04s26f) | 待验证 | 未验收 | [写时复制](#tp-04s26b1)另行讨论。单卡和跨进程恢复分别见 [TP-04H](#tp-04h)、[TP-04I](#tp-04i) |
| [TP-04S26A](#tp-04s26a) | [13.5.1 缓存管理职责](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-roles) | 已接本卡管理和校验，组内协商见 TP-04I | 待编译及 GPU 验证 | 未验收 | 核对缓存管理器维护索引、引用和淘汰，执行器校验快照，Worker [自行协商位置](#tp-04i)，协调器核对实际恢复结果 |
| [TP-04S26B](#tp-04s26b) | [13.5.2 缓存保存方式](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-storage) | 已接稠密单卡和普通 TP 完整页引用及两类状态独立复制 | 待编译及 GPU 验证 | 未验收 | 命中本卡已有完整 KV 页时共享引用。卷积历史和递归状态分别复制快照，恢复到请求独立的可写状态 |
| [TP-04S26B1](#tp-04s26b1) | [线性状态的写时复制优化](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-cow) | 后续待讨论 | 待确定验证方案 | 未验收 | 评估卷积历史和递归状态是否适合写时复制。当前迁移沿用独立复制快照 |
| [TP-04S26C](#tp-04s26c) | [13.5.3 快照间隔单位与页对齐](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-timing) | 已接稠密单卡和普通 TP Token 及按页参数校验 | 待编译及 GPU 验证 | 未验收 | 按实际 KV 页长校验，核对两种单位换算和未对齐输入 |
| [TP-04S26C1](#tp-04s26c1) | [13.5.3 Prefill 定期保存](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-timing-rules) | 已接稠密单卡和普通 TP 在绝对位置切分并发布 | 待编译及 GPU 验证 | 未验收 | 核对分块、命中前缀后仍按原序列位置计数 |
| [TP-04S26C2](#tp-04s26c2) | [13.5.3 Prefill 结束时的快照](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-timing-rules) | 已接稠密单卡和普通 TP 无额外末尾快照 | 待编译及 GPU 验证 | 未验收 | 显式 Token 间隔下，末尾在间隔倍数时只保存一次，其余位置不补存 |
| [TP-04S26C3](#tp-04s26c3) | [13.5.3 Decode 期间的快照](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-timing-rules) | 已接稠密单卡和普通 TP 按实际写入计数 | 待编译及 GPU 验证 | 未验收 | 仅计入已完成 KV 计算的 Token，独立核对 CPU 卸载范围 |
| [TP-04S26C4](#tp-04s26c4) | [13.5.3 间隔配置与默认值](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-timing-rules) | 已接稠密单卡和普通 TP 默认 16 页及显式 Token 间隔 | 待编译及 GPU 验证 | 未验收 | 省略 Token 参数时保留按页配置和首次快照规则，未指定页数时默认 16 页 |
| [TP-04S26D](#tp-04s26d) | [13.5.4 缓存一致性](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-consistency) | 已接稠密单卡和普通 TP 各层页和快照一致性检查 | 待编译及 GPU 验证 | 未验收 | 仅复用各参与卡均能完整恢复的同一前缀。校验失败时回退到更短的有效前缀，无可用前缀则从头计算 |
| [TP-04S26E](#tp-04s26e) | [13.5.5 缓存恢复机制](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-restore) | 已接稠密单卡和普通 TP 失效回退与设备故障隔离 | 待编译及 GPU 验证 | 未验收 | 禁止使用部分恢复结果，安全清理本次恢复产生的状态后再回退或重算 |
| [TP-04S26F](#tp-04s26f) | [13.5.6 缓存淘汰机制](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-eviction) | 已接稠密单卡和普通 TP 页池淘汰和失效索引清理 | 待编译及 GPU 验证 | 未验收 | 更新本卡索引，保留可完整恢复的位置，禁止命中失效位置。存储回收见 [TP-04S25](#tp-04s25) |
| [TP-04S27](#tp-04s27) | [13.6 模型计算工作区的并发复用](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-workspace) | 已接[本卡多行分数工作区](../docs/tp/IMPLEMENTATION_PLAN.md#batch-workspace) | 待验证 | 未验收 | 真实并发写入与在途保护待设备验收，保留现有单批前向约束 |
| [TP-04S27a](#tp-04s27a) | 工作区诊断记录判定 | Python | 10/10 | 验收成功 | 仅核对混排复用证据及反例 |
| [TP-04S27b](#tp-04s27b) | 本卡工作区租约与容量 | C++ 主机检查已编写 | 待编译运行 10 例 | 未验收 | 核对末段、输出借用、区域隔离和扩容 |
| [TP-04S27c](#tp-04s27c) | 单卡混排工作区复用与输出 | 已接单卡进程用例 | 待编译运行 | 未验收 | 两次多行拼接复用已确认的设备区域，各请求与单独执行对照 |
| [TP-04S28](#tp-04s28) | [13.7 CUDA Graph 固定缓冲区的生命周期](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-buffers) | 已接[回放和输出持有保护](../docs/tp/IMPLEMENTATION_PLAN.md#worker-graph) | 待验证 | 未验收 | Qwen3.5 跨请求固定地址、重建和并发回放隔离待接入验证 |
| [TP-04T](#tp-04t) | [全项目统一请求 ID](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-id) | 已接稠密 TP1 和普通 DP 选择副本前的 UUID 交接，旧协议仍需核对 | 待验证 | 未验收 | 核对同一请求从入口到各卡再到资源回收始终使用同一内部 ID，外部 ID 复用后新旧请求互不影响 |
| [TP-04Ta](#tp-04ta) | [普通 DP 预约到会话的身份传递](../docs/tp/IMPLEMENTATION_PLAN.md#dp-identity) | 入口、选卡、排队与并发会话已接入 | 20/20 后台模拟通过 | 验收成功 | Python 正式工厂及套接字模拟，含撤销、取消、外部 ID 复用和日志，不含设备 |
| [TP-04Tb](#tp-04tb) | 普通 DP 空闲副本与路由兼容 | 轮转和前缀优先空闲，保留负载评分 | 51 个测试方法后台通过 | 验收成功 | 仅原有普通副本池的 Python 工厂、队列、路由回归，后续故障隔离另行验收 |
| [TP-04U](#tp-04u) | [全项目统一请求状态定义](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-state) | 已接 C++ 四维记录与抢占重入，实际调度触发待接入 | 待编译及验证 | 未验收 | 核对同一请求的主状态、执行阶段、结束原因及各卡资源回收状态能否同时准确表达 |
| [TP-04V](#tp-04v) | [公共请求状态修改权限](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-state-authority) | 已确认仅请求生命周期管理模块可修改公共请求状态，已接单卡生命周期模块 | 待验证 | 未验收 | 核对四个维度的更新是否都由该模块执行，其他模块仅报告事件或结果 |
| [TP-04W](#tp-04w) | [正式抢占与重新准入的主状态转换](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-preemption) | 已接安全暂停、原序排队、逐卡确认后重入及输出交付 | 待编译及主机与设备验证 | 未验收 | 对照跳过一轮和正式抢占，核对请求 ID、已生成 Token 和恢复后输出的连续性 |
| [TP-04W1](#tp-04w1) | [抢占后重新准入时各卡独立准备与计算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#readmission-sync) | 已接本卡就绪检查及[从零重算的逐卡下发](../docs/tp/IMPLEMENTATION_PLAN.md#tp-recompute-first)，需要前缀协商时仍走共同确认 | 待编译及 GPU 验证 | 未验收 | 延迟一张卡的资源准备，核对其余卡能先分配资源、回载并执行已满足依赖的本地计算，禁止提前使用未就绪的数据 |
| [TP-04W1a](#tp-04w1a) | 四卡重算报告判定 | Python 合成证据 | 32/32 模拟通过 | 验收成功 | 只验证重算与异常证据的接收和拒绝，不代替 C++ 调度或多卡运行 |
| [TP-04W1b](#tp-04w1b) | 四卡重算首块的实际下发顺序 | 已接六项 C++ 套接字用例 | 待编译及主机执行 | 未验收 | 核对逐卡下发、早到进度、历史续算、同批独立任务、撤销、预算和过期回执 |
| [TP-04W1c](#tp-04w1c) | 重算指令和完成进度的保护 | 已接五项 C++ 主机用例 | 待编译及主机执行 | 未验收 | 非法命令在发帧前拒绝，资源占用未齐时不能确认整组进度 |
| [TP-04W2](#tp-04w2) | [重新准入后多卡恢复状态的共同启用](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-common-restore) | 已接逐卡核对、[服务事件交接](../docs/tp/IMPLEMENTATION_PLAN.md#tp-restore-handoff)和[分卡下发独立批次](../docs/tp/IMPLEMENTATION_PLAN.md#tp-restore-peers) | 待编译及 GPU 验证 | 未验收 | 核对各卡独立恢复到同一位置。任一卡未确认成功时禁止使用该状态，全部确认后才允许依赖该状态的计算 |
| [TP-04W2a](#tp-04w2a) | 四卡重新准入回执的报告判定 | Python 合成证据 | 10/10 模拟通过 | 验收成功 | 只核对报告中的结束原因、恢复位置及异常归属，不代替实际调度 |
| [TP-04W2b](#tp-04w2b) | 四卡重新准入期间的事件交接与预算 | 已接五项 C++ 主机用例 | 待编译及主机执行 | 未验收 | 验证排队变化、原时限、取消、迟到的占用确认、续算和异常隔离 |
| [TP-04W2c](#tp-04w2c) | 四卡恢复期间的独立批次收发 | 已接五项 C++ 套接字用例 | 待编译及主机执行 | 未验收 | 验证分卡下发与进度接收、提交和记账唯一性、取消及异常回执隔离 |
| [TP-04W2d](#tp-04w2d) | 四卡恢复重试与独立批次的报告判定 | 已接 Python 合成记录 | 32/32 通过 | 验收成功 | 仅核对错误隔离、缩短进度、独立任务和预算证据 |
| [TP-04W2e](#tp-04w2e) | 四卡恢复重试与独立批次的交接 | 已接八项 C++ 主机套接字用例 | 待编译及主机执行 | 未验收 | 核对重试序号、早到进度、已提交批次不重放、同批来源、错误隔离及实际预算 |
| [TP-04X](#tp-04x) | [8.6.4 请求抢占](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-preemption) | 已接[普通 TP 常驻页抢占试算与执行](../docs/tp/IMPLEMENTATION_PLAN.md#tp-preemption-plan)，异构池待补 | 待编译及主机与设备验证 | 未验收 | 区分进入评估和正式抢占，主状态转换见 [TP-04W](#tp-04w) |
| [TP-04X1](#tp-04x1) | [抢占后默认重算（Recompute）](../docs/tp/QWEN35_PROCESS_MIGRATION.md#preemption-resume) | 已接独占、共享前缀及[分层重入核对](#tp-04x1b)，磁盘层待验证 | 待编译及主机与设备验证 | 未验收 | 对照最长共同有效前缀核对实际计算范围。无可用前缀时从头计算，不重新采样或重复发送已有输出 |
| [TP-04X1a](#tp-04x1a) | [抢占时整请求换出换入（Swap）](../docs/tp/QWEN35_PROCESS_MIGRATION.md#preemption-swap) | 后续独立扩展，待讨论 | 待确定验证方案 | 未验收 | 评估完整推理状态的备份与回载成本、适用场景和失败回退，首版重算不依赖此能力 |
| [TP-04X1b](#tp-04x1b) | [抢占重入的历史和恢复边界](../docs/tp/IMPLEMENTATION_PLAN.md#tier-reentry) | 已接两种初始化路径和 TP2 合成回执 | 待编译及主机运行 0/4 | 未验收 | 从 0、128、896、1024 四个位置恢复，精确核对重算区间和第二个输出 |
| [TP-04X1c](#tp-04x1c) | [稠密 TP2 抢占后逐卡回载](../docs/tp/IMPLEMENTATION_PLAN.md#tier-reentry) | 已补双卡正式检查入口 | 待设备验证 0/3 | 未验收 | 无主机备份、双卡各回载一页、仅一张卡回载一页分别核对旧代归还与新代交付 |
| [TP-04X1d](#tp-04x1d) | [抢占重入报告判定器](../docs/tp/IMPLEMENTATION_PLAN.md#tier-reentry) | 已补正常及损坏证据模拟 | Python 模拟 31/31 | 验收成功 | 仅覆盖报告校验，拒绝错误代次、历史、占用、回载来源和重复交付 |
| [TP-04X2](#tp-04x2) | [8.6.4 正式抢占的触发条件](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-preemption-trigger) | 已接同一保留请求逐卡需求复核 | 待编译及主机与设备验证 | 未验收 | 各副本独立判断，全部运行中请求缺页且常规手段无效时，抢占必须能让至少一个其他运行中请求继续执行 |
| [TP-04X2a](#tp-04x2a) | [8.6.4 抢占前的安全暂停与恢复条件](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-preemption-trigger) | 已接各卡在用、在途计划、代次与历史校验 | 待编译及主机与设备验证 | 未验收 | 不抢占无法安全暂停或恢复的请求，预计回收量不能提前用于分配 |
| [TP-04X2b](#tp-04x2b) | [8.2.3 新请求到达时的抢占限制](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-priority) | 已接运行集合优先，等待请求不触发抢占 | 待编译及主机与设备验证 | 未验收 | FCFS 和优先级模式下，新请求到达均不触发抢占，包括高优先级请求 |
| [TP-04X3](#tp-04x3) | [8.6.4 抢占候选范围](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-preemption-selection) | 已接可重算及缺页贡献筛选 | 待编译及主机与设备验证 | 未验收 | 只考虑能安全暂停、能恢复且可归还当前受限页池所需 KV 页的运行中请求 |
| [TP-04X3a](#tp-04x3a) | [8.6.4 FCFS 模式下的抢占顺序](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-preemption-selection) | 已接按最近一次实际准入顺序选择 | 待编译及主机与设备验证 | 未验收 | 优先抢占最晚进入运行集合的候选请求 |
| [TP-04X3b](#tp-04x3b) | [8.6.4 优先级模式下的抢占顺序](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-preemption-selection) | 已接按原始优先级选择 | 待编译及主机与设备验证 | 未验收 | 优先抢占优先级最低的候选请求，即优先级数值最大的请求 |
| [TP-04X3c](#tp-04x3c) | [8.6.4 同优先级候选的抢占顺序](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-preemption-selection) | 已接同优先级按实际准入顺序选择 | 待编译及主机与设备验证 | 未验收 | 在同为最低优先级的候选中优先抢占最晚准入者 |
| [TP-04X4](#tp-04x4) | [8.6.4 动态确定抢占数量](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-preemption-count) | 已接[逐池名单试算](../docs/tp/IMPLEMENTATION_PLAN.md#tp-preemption-plan)，当前普通路径最小追加一个位置 | 待编译及主机与设备验证 | 未验收 | 按既定顺序逐个评估候选，核对不同缺口下的拟抢占名单 |
| [TP-04X4a](#tp-04x4a) | [8.6.4 逐卡逐池估算归还量](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-preemption-count) | 已接逐卡共享引用去重，同卡等价池合并检查 | 待编译及主机与设备验证 | 未验收 | 共享物理页去重，排除仍被引用或无法确认可归还的页 |
| [TP-04X4b](#tp-04x4b) | [8.6.4 停止增加抢占对象的条件](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-preemption-count) | 已接同一请求全部需求满足即停止 | 待编译及主机与设备验证 | 未验收 | 首次能满足同一个剩余请求的全部页池需求时停止 |
| [TP-04X4c](#tp-04x4c) | [8.6.4 放弃无效抢占方案](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-preemption-count) | 已接无解保留原分配，实际事务失败仍隔离 | 待编译及主机与设备验证 | 未验收 | 不得抢占全部运行中请求，无可行方案时不改变请求状态或释放资源 |
| [TP-04X4d](#tp-04x4d) | [8.6.4 抢占后的页复用](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-preemption-count) | 已接每次整组确认后重建预算并重新评估 | 待编译及主机与设备验证 | 未验收 | 评估时不提前释放资源，执行后按确认归还的实际页数重新调度 |
| [TP-04Y](#tp-04y) | [请求主状态转换规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-state-transitions) | C++ 已接七种主状态转换，调度器抢占与异步清理待接入 | 待编译及验证 | 未验收 | 核对七种转换及其触发条件，验证无法跳过收尾、从收尾恢复执行或重新激活已结束的请求 |
| [TP-04Z](#tp-04z) | [执行阶段转换规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#execution-phase-transitions) | 已接[普通生成阶段检查](../docs/tp/IMPLEMENTATION_PLAN.md#lifecycle-phase)及重入计划，设备恢复待接入 | 待编译及验证 | 未验收 | 核对首次执行、重新准入后重算或直接解码的阶段顺序，禁止 `DECODE` 直接转到 `PREFILL` |
| [TP-04Z1](#tp-04z1) | [主状态与执行阶段的约束](../docs/tp/QWEN35_PROCESS_MIGRATION.md#phase-validity) | 已接准入、分块、提前计划与抢占及收尾阶段失效 | 待编译及验证 | 未验收 | 核对排队、抢占和收尾时阶段不适用，取消后仍按卡跟踪在途访问，禁止提前复用资源 |
| [TP-04Z2](#tp-04z2) | [主状态与结束原因的一致性约束](../docs/tp/QWEN35_PROCESS_MIGRATION.md#finish-reason-consistency) | C++ 同步写入状态与原因，归还失败独立报告，跨线程读取待接入 | 待编译及验证 | 未验收 | 核对各主状态下结束原因的取值。进入 `FINISHING` 时其他模块只能读到更新前或更新后的完整组合。清理故障单独记录，原结束原因不变 |
| [TP-04Z3](#tp-04z3) | [主状态与资源回收状态的一致性约束](../docs/tp/QWEN35_PROCESS_MIGRATION.md#state-resource-consistency) | 已接分配待确认、暂停与再准入检查、未知状态隔离及结束条件 | 待编译及验证 | 未验收 | 逐卡核对组合和准入条件。任一卡为 `UNKNOWN` 时请求进入或保持 `FINISHING` 并隔离相关资源。所有参与卡均未分配或已归还资源，且其他清理完成后才可结束 |
| [TP-04Z4](#tp-04z4) | [执行阶段与资源回收状态的一致性约束](../docs/tp/QWEN35_PROCESS_MIGRATION.md#phase-resource-consistency) | 已接本卡资源就绪检查，多卡通信及独立推进待验证 | 待编译及验证 | 未验收 | 核对请求阶段与本卡资源状态的六种组合。延迟一张卡的分配，其他卡可先执行独立计算，未就绪卡不得提前访问资源。核对计算前无额外全局屏障、集合通信顺序一致 |
| [TP-04AA](#tp-04aa) | [结束原因的确定时机](../docs/tp/QWEN35_PROCESS_MIGRATION.md#finish-reason) | 已接[收尾裁决](../docs/tp/IMPLEMENTATION_PLAN.md#lifecycle-finish)，抢占保留空原因，调度入口待联调 | 待编译及验证 | 未验收 | 核对从创建、等待和运行进入收尾的三条路径，进入 `FINISHED` 时保留原因，正式抢占不设置结束原因 |
| [TP-04AA1](#tp-04aa1) | [结束原因一经确定不可修改](../docs/tp/QWEN35_PROCESS_MIGRATION.md#finish-reason-update) | 已接只写一次、清理异常保留与隔离，服务判定见 [TP-04AA1a](#tp-04aa1a) | 待编译及验证 | 未验收 | 核对迟到事件及清理故障均无法覆盖或重置原结束原因，清理故障单独记录并上报 |
| [TP-04AA1a](#tp-04aa1a) | 常驻会话归还故障应答判定 | Python 进程模拟及错误注入 | 11/11 通过 | 验收成功 | 仅验证服务端保留主错误与清理故障、拒绝非法报告及禁止复用故障会话 |
| [TP-04AA2](#tp-04aa2) | [首次写入前的结束事件优先级](../docs/tp/QWEN35_PROCESS_MIGRATION.md#finish-reason-priority) | C++ 已接六类候选排序，实际超时与停止条件事件待接入 | 待编译及验证 | 未验收 | 核对同一请求同一次裁决的候选排序、单一候选无需等待、取消引起的正常中止及迟到故障处理 |
| [TP-04AB](#tp-04ab) | [正常情况下的资源回收状态转换](../docs/tp/QWEN35_PROCESS_MIGRATION.md#resource-state-transitions) | 已接[逐卡回收记录](../docs/tp/IMPLEMENTATION_PLAN.md#lifecycle-resources)及[在途状态异步交接](../docs/tp/IMPLEMENTATION_PLAN.md#tp-rank-draining) | 待编译及验证 | 未验收 | 按卡核对有无在途访问的两条路径。可跳过 `DRAINING`，归还前必须确认 `QUIESCENT`，同一次分配结束后不能重新进入 `IN_USE` |
| [TP-04ABa](#tp-04aba) | [在途回收与最终归还的交接](../docs/tp/IMPLEMENTATION_PLAN.md#tp-rank-draining) | C++ 主机用例已接正式协议与控制线程 | 待编译及验证 | 未验收 | 普通与交错回收、补发、故障和预算隔离 |
| [TP-04ABb](#tp-04abb) | 单卡在途通知与独立归还报告判读 | Python 模拟 | 54/54 通过 | 验收成功 | 仅验证回收进度和交错批次合成报告 |
| [TP-04AB1](#tp-04ab1) | [异常情况下的资源回收状态转换](../docs/tp/QWEN35_PROCESS_MIGRATION.md#resource-state-unknown) | 已接故障隔离及核实后的状态转换，故障恢复查询待接入 | 待编译及验证 | 未验收 | 核对进入 `UNKNOWN` 的条件及核实后的三种转换。无法确认安全时隔离资源，禁止仅凭超时或恢复通信判定已归还 |
| [TP-04AB2](#tp-04ab2) | [抢占后重新分配与资源代次](../docs/tp/QWEN35_PROCESS_MIGRATION.md#resource-generation) | 已接[原代保留及整代重分配](../docs/tp/IMPLEMENTATION_PLAN.md#lifecycle-reentry)及[单卡抢占释放](../docs/tp/IMPLEMENTATION_PLAN.md#lifecycle-preempt-release)，已接[多卡控制回执](../docs/tp/IMPLEMENTATION_PLAN.md#tp-group-control)，多卡实机接入待完成 | 待编译及验证 | 未验收 | 核对保留原资源时代次不变，归还后重新分配时代次递增。旧代次的迟到确认不得改变当前代次的资源状态或触发重复归还 |
| [TP-04AB2a](#tp-04ab2a) | 单卡抢占重入记录判定 | Python 合成记录 | 5/5 通过 | 验收成功 | 仅覆盖记录判定，含重算步骤、漏行及错误采样注入 |
| [TP-04AB2b](#tp-04ab2b) | 抢占释放指令与应答关联 | 已接 C++ 协议和 12 项主机用例 | 待编译及验证 | 未验收 | 核对释放前置条件、帧边界、归还进度、零占用与代次 |
| [TP-04AB2c](#tp-04ab2c) | Qwen3.5 稠密单卡抢占释放及重入 | 已接 C++ 执行器与双请求进程组用例 | 待编译及 GPU 验证 | 未验收 | 核对释放单次分配、同卡另一请求推进、重算采样步及重复旧代释放 |
| [TP-04AB2d](#tp-04ab2d) | 多卡控制回执报告判定 | Python 合成记录 | 13/13 通过 | 验收成功 | 仅覆盖报告判定，含故障卡、故障原因、归还次数及代次 |
| [TP-04AB2e](#tp-04ab2e) | 普通 TP 请求控制与抢占重入 | 已接 C++ 调度与 TP2、TP4 共 34 项主机用例 | 待编译及验证 | 未验收 | 逐卡核对初始化、混排、重算、取消、归还和异常隔离，不含 GPU 推理 |
| [TP-04AC](#tp-04ac) | [GPU Worker 独立执行与最小必要同步](../docs/tp/QWEN35_PROCESS_MIGRATION.md#minimal-sync) | 已确认全项目进程推理架构的七条顶层原则，待落实 | 待验证 | 未验收 | 逐项核对跨卡等待的对象、原因和解除条件，确认仅限制有依赖的操作，独立任务可以继续 |
| [TP-04AD](#tp-04ad) | [C++ 公共显存管理器的本卡实例](../docs/tp/QWEN35_PROCESS_MIGRATION.md#unified-gpu-memory-manager) | 已确认设计，已接 TP1 本卡实例，先托管采样缓冲区 | 待验证 | 未验收 | 核对每个 GPU Worker 独立持有本卡实例，分配无需额外的跨卡同步 |
| [TP-04AD1](#tp-04ad1) | [本卡显存申请与释放](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-worker-memory-manager) | 已确认设计，已接采样存储的申请和释放 | 待验证 | 未验收 | 核对公共接口和原有直接分配路径可并存，保留各专用池与原有资源所有权 |
| [TP-04AD2](#tp-04ad2) | [本卡显存用量统计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#unified-gpu-memory-manager) | 已接[单卡托管用量、KV 池及活动线性状态](../docs/tp/IMPLEMENTATION_PLAN.md#worker-memory-stats)，已接[常驻线性状态池](../docs/tp/IMPLEMENTATION_PLAN.md#dense-resident-slots)与[模型卸载核对](../docs/tp/IMPLEMENTATION_PLAN.md#dense-cache-unload) | 待验证 | 未验收 | 分别核对池内槽位复用和底层显存释放，防止用量重复计算或提前扣减 |
| [TP-04AD2a](#tp-04ad2a) | 本卡显存统计记录判定 | Python 合成数据与布局核对 | 18/18 通过 | 验收成功 | 仅验证统计记录检查，含重复计费、过早扣减和容量错误 |
| [TP-04AD2b](#tp-04ad2b) | 本卡显存查询协议 | 已接 C++ 可选扩展与 11 项主机用例 | 待编译及验证 | 未验收 | 核对查询范围、原帧兼容、字段顺序、长度及容量边界 |
| [TP-04AD2c](#tp-04ad2c) | Qwen3.5 稠密单卡实际显存统计 | 已接 C++ 读数、双请求用例与 Python 核对 | 待编译及 GPU 验证 | 未验收 | 分别核对设备、托管额度、各层 KV 池和活动线性状态的变化 |
| [TP-04AD2d](#tp-04ad2d) | [MTP 快照统计判读](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-memory) | Python 合成证据 | 30/30 通过 | 验收成功 | 仅覆盖读数、槽位、路径及卸载的判读 |
| [TP-04AD2e](#tp-04ad2e) | [工作区实际存储遍历](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-memory) | 已接 C++ 只读核对 | 待编译和运行 0/2 | 未验收 | 空闲和借出区各计一次，异常时停止遍历 |
| [TP-04AD2f](#tp-04ad2f) | [单卡 MTP 验证槽显存统计](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-memory) | 已接执行器及检查器 | 待编译和 GPU 运行 0/2 | 未验收 | 逐次核对 Eager 按需增长、图共享、缩短候选、请求归还和模型卸载 |
| [TP-04AD2g](#tp-04ad2g) | [常驻线性状态槽记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#dense-resident-slots) | 已更新真实记录的核对方式与合成用例 | 27/27 通过 | 验收成功 | 仅核对共享前缀、槽位复用、显存和输出证据的判读 |
| [TP-04AD2h](#tp-04ad2h) | [共享前缀下的实际线性槽复用](../docs/tp/IMPLEMENTATION_PLAN.md#dense-resident-slots) | 已接稠密执行器和单卡回归 | 待编译和 GPU 运行 0/3 | 未验收 | 长度结束、取消及错误退出后复用原地址，逐层验证前缀和独立生成结果 |
| [TP-04AD2i](#tp-04ad2i) | [模型卸载记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#dense-cache-unload) | Python 逐卡合成证据 | 21/21 通过 | 验收成功 | 仅核对两轮卸载的记录完整性、卡号、分配数和分类字节 |
| [TP-04AD2j](#tp-04ad2j) | [设备缓存归还登记](../docs/tp/IMPLEMENTATION_PLAN.md#dense-cache-unload) | 已接 C++ 主机检查器 | 待编译和运行 0/15 | 未验收 | 逐地址核对重复、遗漏、设备与途径不符、释放失败或容量不足 |
| [TP-04AD2k](#tp-04ad2k) | [稠密模型实际缓存卸载与重载](../docs/tp/IMPLEMENTATION_PLAN.md#dense-cache-unload) | 已接 C++ 执行器、CUDA C++ 释放通知及 TP1、TP2 回归 | 待编译和 GPU 运行 0/2 | 未验收 | 两次加载、生成、卸载时逐卡核对归还明细和原进程身份 |
| [TP-04AD3](#tp-04ad3) | [本卡显存预算管理接口](../docs/tp/QWEN35_PROCESS_MIGRATION.md#unified-gpu-memory-manager) | 已接[单卡托管申请双重检查](../docs/tp/IMPLEMENTATION_PLAN.md#worker-allocation-budget)与[多卡启动预留](../docs/tp/IMPLEMENTATION_PLAN.md#worker-tp-reservation) | 待编译及 GPU 验证 | 未验收 | 按本卡给定预算核对用量与余量，启动时自动计算资源上限见 [TP-04AE](#tp-04ae) |
| [TP-04AD3a](#tp-04ad3a) | 本卡托管显存的预算与释放规则 | 已接 C++ 管理器和 11 项主机用例 | 待编译及验证 | 未验收 | 核对每卡独立预算、驱动余量变化、分配失败及释放结果不明时的处理 |
| [TP-04AD3b](#tp-04ad3b) | [多卡启动预算记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#worker-tp-reservation) | Python 逐卡合成和错配检查 | 34/34 通过 | 验收成功 | 仅验证非均分头数与词表、预热记录、余额和运行中快照的核对 |
| [TP-04AD3c](#tp-04ad3c) | [逐笔托管分配的预留保护](../docs/tp/IMPLEMENTATION_PLAN.md#worker-tp-reservation) | 已接 C++ 管理器和主机检查器 | 待编译和运行 0/9 | 未验收 | 覆盖申请前、中途和发布前的一字节不足，另验精确边界与本卡隔离 |
| [TP-04AD3d](#tp-04ad3d) | [双请求多卡托管显存与状态预留](../docs/tp/IMPLEMENTATION_PLAN.md#worker-tp-reservation) | 已接稠密 TP2、TP4 实际进程组用例 | 待编译和 GPU 运行 0/2 | 未验收 | 按卡核对 FP16 Eager 双槽启动、混排中的分配量、实际输出及退出 |
| [TP-04AD4](#tp-04ad4) | [混合注意力统一缓存池](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-cache-pool) | 后续独立优化，待讨论 | 待确定验证方案 | 未验收 | 评估全注意力 KV 页与线性注意力状态动态共享容量的收益、隔离和回收安全性 |
| [TP-04AE](#tp-04ae) | [启动时联合规划副本资源上限](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-memory-plan) | 已接单卡加载前后核算，联合规划待补 | 待验证 | 未验收 | 核对 C++ 公共框架在启动时联合评估[并发上限](#tp-04l10a)、[每轮 Token 上限](#tp-04l11)及缓存容量，运行时只在已验证的上限内调度 |
| [TP-04AE1](#tp-04ae1) | [各卡启动显存核算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-memory-utilization) | 已接[单卡加载前后核算](../docs/tp/IMPLEMENTATION_PLAN.md#worker-startup-memory)及[稠密 TP 预留核对](#tp-04ad3d)，其他工作区待验证 | 待编译及 GPU 验证 | 未验收 | 逐卡核对引擎剩余预算和实际空闲显存，常驻资源和预算外安全余量均只扣一次 |
| [TP-04AE1a](#tp-04ae1a) | 启动显存记录判定 | Python 合成记录交叉核对 | 3/3 通过 | 验收成功 | 只验收外部占用、重复扣减及启动记录与首次快照不符的判定 |
| [TP-04AE1b](#tp-04ae1b) | 本卡启动预算核算 | 已接 C++ 管理器与 6 项主机用例 | 待编译及验证 | 未验收 | 核对默认比例、外部占用、下限、异常数据、预热超额和重新加载 |
| [TP-04AE1c](#tp-04ae1c) | 单卡加载与预热后实测显存 | 已接 Qwen3.5 稠密执行器与设备检查 | 待编译及 GPU 验证 | 未验收 | 对照目标权重回读、启动统计与首个托管显存快照 |
| [TP-04AE2](#tp-04ae2) | [TP 组共同支持的参数组合](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-startup-memory-plan) | 已接副本硬件选档、组内预热和最小分块重算 | 合成回执通过，待编译及实机对照 | 未验收 | 各卡容量不同时逐卡核对同一组合可行，独立副本互不限制，运行时不新增逐轮全组查询 |
| [TP-04AE2a](#tp-04ae2a) | 副本初值、显式配置和容量收缩 | 已接 C++ 选择器与 17 项主机用例 | 待编译及验证 | 未验收 | 覆盖混合型号、独立副本、预热失败和最低预算冲突 |
| [TP-04AE2b](#tp-04ae2b) | 副本启动调整回执判定 | Python 调用服务端正式校验 | 29/29 通过 | 验收成功 | 只验收合成应答的逐轮约束、组成员和拒绝路径 |
| [TP-04AE2c](#tp-04ae2c) | 多卡启动后实际资源与入口 | 已接 4 项 TP2/TP4 在线和离线用例 | 待编译及 GPU 验证 | 未验收 | 逐卡检查显存、槽位和共同页数，核对离线生成与在线就绪 |
| [TP-04AE3](#tp-04ae3) | [显式上限与自动项的配置冲突](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-memory-options) | 已接[单卡配置与预算下限](../docs/tp/IMPLEMENTATION_PLAN.md#worker-schedule-limits)，资源联合评估待补 | 待编译及 GPU 验证 | 未验收 | 覆盖两项自动、任一项显式、两项显式。无法满足时核对启动错误、冲突原因及建议值 |
| [TP-04AE3a](#tp-04ae3a) | 调度上限传参与应答判定 | Python 模拟、命令行与配置文件 | 25/25 通过 | 验收成功 | 仅验收参数传递、启动限制及异常应答判定 |
| [TP-04AE3b](#tp-04ae3b) | 并发与 Token 预算下限计算 | 已接 C++ 公共函数与 20 项主机用例 | 待编译及验证 | 未验收 | 核对四种显式与自动组合、最小合法块、数值边界和错误建议 |
| [TP-04AE3c](#tp-04ae3c) | 单卡每轮预算限制实际 Prefill | 已接正式生成入口与 3 项设备用例 | 待编译及 GPU 验证 | 未验收 | 核对分块与预算谁先限制计算范围，以及末块的唯一采样 |
| [TP-04AE4](#tp-04ae4) | [候选组合的预热验证与容量不足处理](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-startup-memory-plan) | 已接[单卡多槽与预热降档](../docs/tp/IMPLEMENTATION_PLAN.md#generation-rounds)，多卡联合调整待补 | 待编译及 GPU 验证 | 未验收 | 核对实测显存峰值与计划缓存容量能同时满足预算。确认容量不足时仅调低自动项并重新预热，无可行组合或其他故障时报告失败 |
| [TP-04AE4a](#tp-04ae4a) | 预热分块记录判定 | Python 合成预热与容量记录 | 15/15 通过 | 验收成功 | 只核对预热分块、上下文、页长与记录顺序的判定 |
| [TP-04AE4b](#tp-04ae4b) | 预热块长加载协议 | 已接 C++ 帧及 16 项主机用例 | 待编译及验证 | 未验收 | 核对旧帧、自定义比例、槽位和块长组合，拒绝畸形帧及非加载指令 |
| [TP-04AE4c](#tp-04ae4c) | 稠密 TP1 预热实际块长 | 已接正式单卡入口与 6 项设备用例 | 待编译及 GPU 验证 | 未验收 | 核对 1、1921 和 2048 个位置等预热形状，检查前向、容量与生成输出 |
| [TP-04AE4d](#tp-04ae4d) | 预热显存记录判定 | Python 合成显存、扩容与发布记录 | 26/26 通过 | 验收成功 | 只覆盖记录顺序、边界、重复扣减、错误扩容与余额判定 |
| [TP-04AE4e](#tp-04ae4e) | 本卡预热显存上限与托管预算 | 已接 C++ 预算与 17 项主机用例 | 待编译及验证 | 未验收 | 验证容量恰好满足、少一字节、已有缓存与额外槽位、重复采样和最终余额 |
| [TP-04AE4f](#tp-04ae4f) | 稠密 TP1 Eager 预热显存观测 | 已接正式单卡入口与 3 项设备用例 | 待编译及 GPU 验证 | 未验收 | 核对受检分配和前向采样、页池容量、托管余额及实际生成 |
| [TP-04AE5](#tp-04ae5) | [多个可行组合的选择规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-parameter-selection) | 已接单槽首个可行组合，真实多槽与多卡待补 | 待编译及 GPU 验证 | 未验收 | 分别核对初始组合直接通过和调整后通过两种情况。通过后停止尝试，不再预热或评分其他组合 |
| [TP-04AE5a](#tp-04ae5a) | [启动时的缓存容量保障标准](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-cache-capacity) | 已接[稠密 TP1 逐池下限](../docs/tp/IMPLEMENTATION_PLAN.md#worker-startup-kv)，多卡待接 | 待编译及 GPU 验证 | 未验收 | 逐卡逐池核对单个请求达到部署承诺长度的驻留需求，覆盖恰好满足和单池少一页，不按并发数倍增 KV 下限 |
| [TP-04AE5a1](#tp-04ae5a1) | 启动页池与末页记录判定 | Python 合成日志及索引 | 16/16 通过 | 验收成功 | 只验收逐池下限、缺失或重复记录、K/V 及层间页序和末次 Decode 输入的判定 |
| [TP-04AE5a2](#tp-04ae5a2) | 完整历史 KV 池下限计算 | 已接 C++ 计算和 13 项主机用例 | 待编译及验证 | 未验收 | 核对整页与尾页、单池不足、不可用页、字节容量和溢出 |
| [TP-04AE5a3](#tp-04ae5a3) | 单卡最长请求实际占页 | 已接正式 Worker 和设备用例 | 待编译及 GPU 验证 | 未验收 | 核对启动逐池容量、首次快照和第 2048 个前向位置的真实页表 |
| [TP-04AE5b](#tp-04ae5b) | [启动时的模型状态池容量](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-cache-capacity) | 已接[稠密 TP1 状态预算](../docs/tp/IMPLEMENTATION_PLAN.md#worker-startup-state)、[常驻池](#tp-04ad2h)、[MTP 快照](#tp-04ad2f)、[普通 TP 核对](#tp-04ad3d)及[工作区转常驻](#tp-04ae5b5)，组合预算待验证 | 待编译及 GPU 验证 | 未验收 | 核对执行器上报的单请求需求、候选并发上限和必要临时状态，分别验证卷积历史和递归状态池 |
| [TP-04AE5b1](#tp-04ae5b1) | 模型状态启动记录判定 | Python 合成日志 | 9/9 通过 | 验收成功 | 只核对槽数、单槽需求、池间隔离、临时量及剩余额度的判定 |
| [TP-04AE5b2](#tp-04ae5b2) | 各池状态容量与预留计算 | 已接 C++ 预算及 11 项主机用例 | 待编译及验证 | 未验收 | 核对临时量只计一次、已建池抵扣、各池独立缺口、溢出与双重预算 |
| [TP-04AE5b3](#tp-04ae5b3) | 稠密 TP1 实际状态需求 | 已接单槽与双槽设备核对 | 待编译及 GPU 验证 | 未验收 | 从配置推导各层 FP16 存储，对照 Worker 槽数、预留量、活动请求实际占用及收尾 |
| [TP-04AE5b4](#tp-04ae5b4) | [MTP 工作区预留与常驻记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-workspace-charge) | Python 合成记录 | 8/8 通过 | 验收成功 | 仅覆盖两种分配时机、漏计、重复扣费、缺失、重复及错误卡号判读 |
| [TP-04AE5b5](#tp-04ae5b5) | [工作区从待分配转为常驻的预算核算](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-workspace-charge) | 已接 C++ 启动计划 | 待编译和主机运行 0/8 | 未验收 | 核对绝对量重复确认、驱动增量偏小、刚好容纳、少一字节、缩减与越界 |
| [TP-04AE5b6](#tp-04ae5b6) | [MTP 验证工作区逐项实测](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-workspace-charge) | 已接单卡双槽 Eager 和 Graph | 待编译和 GPU 运行 0/2 | 未验收 | 按模型配置独立核算固定区、待申请量及首次查询余额 |
| [TP-04AE5c](#tp-04ae5c) | [剩余显存分配给 KV 页池](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-cache-capacity) | 已接[稠密 TP1 整页规划](../docs/tp/IMPLEMENTATION_PLAN.md#worker-kv-budget)与[多卡 Eager 逐卡页数核对](#tp-04ad3d)，实机验证待做 | 待编译及 GPU 验证 | 未验收 | 按预算及实际空闲量取整，超过下限的整页仍用于 KV，不再乘 80% |
| [TP-04AE5c1](#tp-04ae5c1) | 共享池扩容记录判定 | Python 合成日志与回执 | 17/17 通过 | 验收成功 | 仅验收整页取整、设备和页规格、校准顺序、回执与物理存储核对 |
| [TP-04AE5c2](#tp-04ae5c2) | 预算余量及页数回执 | 已接 20 项 C++ 主机用例 | 待编译及验证 | 未验收 | 核对显存上下限、重复记账、整页边界、旧回执、损坏帧和多槽合计 |
| [TP-04AE5c3](#tp-04ae5c3) | 双请求共用扩容后的 KV 池 | 已接稠密 TP1 正式进程组设备用例 | 待编译及 GPU 验证 | 未验收 | 核对从 16 页增加到 18 页、逐请求归还及两步贪心结果 |
| [TP-04AE6](#tp-04ae6) | [进程后端显存使用比例配置](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-memory-utilization) | 已接[稠密 TP1 配置与逐卡核算](../docs/tp/IMPLEMENTATION_PLAN.md#process-gpu-utilization)与[普通 TP 逐卡核对](../docs/tp/IMPLEMENTATION_PLAN.md#tp-gpu-utilization) | 待编译及 GPU 验证 | 未验收 | 核对省略和显式设置 `--gpu-memory-utilization` 时各 Worker 收到的比例与本卡预算上限 |
| [TP-04AE6a](#tp-04ae6a) | 显存比例参数与应答判定 | Python 入口与进程模拟 | 10/10 通过 | 验收成功 | 仅验证默认、自定义、两种拼写、非法值和自定义比例缺失 |
| [TP-04AE6b](#tp-04ae6b) | 显存比例加载协议 | 已接 C++ 可选扩展与 12 项主机用例 | 待编译及验证 | 未验收 | 校验帧兼容、组合字段、取值范围、损坏帧及按总量计算 |
| [TP-04AE6c](#tp-04ae6c) | 单卡启动比例实机核对 | 已接命令行、服务和单次入口的设备用例 | 待编译及 GPU 验证 | 未验收 | 对照协调器应答与本卡日志的总显存、预算上限和设备编号 |
| [TP-04AE6d](#tp-04ae6d) | [多卡显存比例传递和记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#tp-gpu-utilization) | Python 正式入口模拟与合成记录 | 21/21 通过 | 验收成功 | TP2、TP4 的省略、显式默认、自定义、旧拼写、单次入口及每卡上限判读 |
| [TP-04AE6e](#tp-04ae6e) | [本卡预算整数边界](../docs/tp/IMPLEMENTATION_PLAN.md#tp-gpu-utilization) | 已接 C++ 生产计算与主机检查器 | 待编译和运行 0/4 | 未验收 | 精确向下取整、极小值、接近 1 和不同总容量的加载帧 |
| [TP-04AE6f](#tp-04ae6f) | [多卡显存比例实机核对](../docs/tp/IMPLEMENTATION_PLAN.md#tp-gpu-utilization) | 已接 Python 进程入口和逐卡核对 | 待编译和 GPU 运行 0/5 | 未验收 | 命令行、服务及单次生成，逐卡对照总显存和实际预算，检查生成或健康应答及退出 |
| [TP-04AE7](#tp-04ae7) | [动态显存安全余量](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-memory-utilization) | 后续独立优化，待讨论 | 待确定验证方案 | 未验收 | 对照首版固定比例，评估按实测峰值调整余量对缓存容量及显存溢出风险的影响 |
| [TP-04AE8](#tp-04ae8) | [在线与离线调度参数初始档位](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-batch-defaults) | 已接[稠密 TP1 自动选档](../docs/tp/IMPLEMENTATION_PLAN.md#worker-schedule-profile)，多卡待接 | 待编译及 GPU 验证 | 未验收 | 仅评估初始候选，实际可用上限另行验证 |
| [TP-04AE8a](#tp-04ae8a) | 使用场景与初值应答判定 | Python 合成应答及入口模拟 | 13/13 和 5 个入口通过 | 验收成功 | 只验收场景传递、字段校验和离线兼容，不含设备选档 |
| [TP-04AE8b](#tp-04ae8b) | 单卡硬件选档与握手扩展 | 已接 29 项 C++ 主机用例 | 待编译及验证 | 未验收 | 70 和 160 GiB 两侧及边界，A100、GB10 例外和损坏帧 |
| [TP-04AE8c](#tp-04ae8c) | 正式入口实机初值核对 | 已接 CLI 与服务设备检查 | 待编译及 GPU 验证 | 未验收 | 核对单卡总量、型号、在线与离线场景及启动和退出时的候选 |
| [TP-04AE9](#tp-04ae9) | [按实际资源调整自动项](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-startup-memory-plan) | 已接[单卡多槽与预热降档](../docs/tp/IMPLEMENTATION_PLAN.md#generation-rounds)，多卡联合调整待补 | 待编译及 GPU 验证 | 未验收 | 区分工作区和状态池不足，按占用来源调整自动项，保留显式值。核对各卡下限与预热后生效值 |
| [TP-04AE9a](#tp-04ae9a) | 启动尝试记录判定 | Python 模拟应答及常驻会话 | 25/25 通过 | 验收成功 | 只验证应答形状、重试原因、显式值、最终 Worker 身份和会话收尾 |
| [TP-04AE9b](#tp-04ae9b) | 资源上限、容量帧和选择顺序 | 已接 C++ 选择器及 23 项主机用例 | 待编译及验证 | 未验收 | 验证非档位值、首个可行组合、畸形回执及禁止重试路径 |
| [TP-04AE9c](#tp-04ae9c) | 稠密 TP1 预热后选择单槽预算 | 已接单卡正式加载及 2 项设备用例 | 待编译及 GPU 验证 | 未验收 | 分别检查首次通过和实际容量不足后换 Worker 重试，核对真实块长、进程退出及最终执行 |
| [TP-04AE10](#tp-04ae10) | [WeaveInfer 初始档位性能评估](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-batch-defaults) | 已确认后续独立优化 | 待确定验证方案 | 未验收 | 在相同硬件、模型和请求负载下，比较初始档位调整前后的启动耗时、吞吐量与延迟 |
| [TP-04AE11](#tp-04ae11) | [根据实测性能自动选择参数组合](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-parameter-selection) | 后续独立优化，首版不启用 | 待确定验证方案 | 未验收 | 以首个通过的组合为基线，评估自动调优对启动耗时、吞吐量、首 Token 延迟和逐 Token 延迟的影响 |
| [TP-04AF](#tp-04af) | [普通进程 TP 的 LM Head 词表切分](../docs/tp/QWEN35_PROCESS_MIGRATION.md#vocab-layout) | Qwen3.5 稠密版已接分片加载、分数汇总与逐列核对 | 待编译及 GPU 验证 | 未验收 | 在 TP2、TP4 核对各卡输出层权重的有效行范围与全局 Token ID 一一对应，完整覆盖词表 |
| [TP-04AF1](#tp-04af1) | [本地分数与全局列号的证据判读](../docs/tp/IMPLEMENTATION_PLAN.md#tp-lm-head) | Python 模拟 TP2、TP4 | 41/41 通过 | 验收成功 | 仅覆盖合成加载记录、分片、汇总及异常拒绝 |
| [TP-04AG](#tp-04ag) | [15.1 Qwen3.5 普通进程 TP 的输入 Embedding 布局](../docs/tp/QWEN35_PROCESS_MIGRATION.md#embedding-layout) | 已接分片读取及设备回读检查 | 待验证 | 未验收 | 核对各卡加载的有效行覆盖完整词表、无重叠，每行保留完整隐藏维度。查表与合并见 [TP-01](#tp-01) |
| [TP-04AG1](#tp-04ag1) | [词表布局夹具](../docs/tp/IMPLEMENTATION_PLAN.md#tp-vocabulary) | Python 独立列举 TP1、TP2 词表区间 | 7 组权重夹具通过 | 验收成功 | 限源数据、行号和形状参考，不含原生加载 |
| [TP-04AG2](#tp-04ag2) | [本卡词表映射与源区间校验](../docs/tp/IMPLEMENTATION_PLAN.md#tp-vocabulary) | C++ 检查器已接映射导出及四种故障 | 待编译及主机验证 | 未验收 | 核对逐行映射及加载回执，错误区间须在写入前拒绝 |
| [TP-04AH](#tp-04ah) | [15.9 Qwen3.5 普通 DP 副本权重布局](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-dp-weights) | 稠密副本已接独立 TP 加载及分片检查，MoE 已接 TP=1 独立副本 | 待实机核对分片 | 未验收 | 核对每个副本独立覆盖完整模型，输入 Embedding 与 LM Head 按本副本的 TP 规模切分 |
| [TP-04AHa](#tp-04aha) | [常驻会话 KV 页负载协议](../docs/tp/IMPLEMENTATION_PLAN.md#resident-load) | Python 会话接入版本 2 | 17/17 后台模拟通过 | 验收成功 | 仅握手、流式反馈与拒绝路径 |
| [TP-04AHb](#tp-04ahb) | [常驻批次活动页核算](../docs/tp/IMPLEMENTATION_PLAN.md#resident-load) | C++ 已接入并补主机断言 | 待编译及运行 | 未验收 | 核实批内占用、共享页去重与归还次序 |
| [TP-04AHc](#tp-04ahc) | [Qwen3.5 稠密普通 DP 入口与分组](../docs/tp/IMPLEMENTATION_PLAN.md#dense-dp) | Python 工厂、会话和路由接入 | 15/15 后台模拟通过 | 验收成功 | 含启动失败清理和独立副本重建，不含 GPU 加载 |
| [TP-04AHd](#tp-04ahd) | [稠密 DP 同副本并发转交](../docs/tp/IMPLEMENTATION_PLAN.md#dense-dp-batch) | Python 入口与副本池已接入 | 13/13 后台模拟通过 | 验收成功 | 核对在途数、逆序应答、取消、故障和权限 |
| [TP-04AHe](#tp-04ahe) | [稠密 DP 实机批次执行](../docs/tp/IMPLEMENTATION_PLAN.md#dense-dp-batch) | 已补正式模型入口的组批检查 | 待实机验证 | 未验收 | 分别检查每个副本实际收到多请求批次和逐请求输出 |
| [TP-04AHf](#tp-04ahf) | [稠密副本分片与组批证据校验](../docs/tp/IMPLEMENTATION_PLAN.md#dense-dp-native) | 已补正反例和副本目录隔离 | 26/26 后台模拟通过 | 验收成功 | 限 Python 检查器及模拟会话，加载与生成分别见 TP-04AH、TP-04AHe |
| [TP-04AHg](#tp-04ahg) | [MoE 普通 DP 副本工厂与分发](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-dp) | Python 服务接入单卡副本 | 12/12 模拟通过 | 验收成功 | 按负载或轮询路由，核验进程身份、重建和拒绝路径 |
| [TP-04AHh](#tp-04ahh) | [MoE 普通 DP 同副本并发转交](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-dp) | HTTP 服务和会话已接入 | 7/7 模拟通过 | 验收成功 | 每副本两个请求、乱序响应、取消、限流和故障隔离 |
| [TP-04AHi](#tp-04ahi) | [MoE 普通 DP 实机批次执行](../docs/tp/IMPLEMENTATION_PLAN.md#tp-moe-dp) | 已补两种专家布局的双卡生成检查 | 待编译及 GPU 验证 | 未验收 | 单卡副本独立加载、真实组批、逐请求输出对照与收尾 |
| [TP-04AH1](#tp-04ah1) | [15.9 Qwen3.5 Attention DP/EP 的复制权重](../docs/tp/QWEN35_PROCESS_MIGRATION.md#parallel-weight-layout) | 已接 TP=1 复制、传输及 EP 回执核对及多卡进程组，已接 C++ 生成与 Python 入口 | 待验证 | 未验收 | 逐卡核对完整词表、注意力、归一化、路由器及配置中存在的稠密 MLP、共享专家和门控权重 |
| [TP-04AI](#tp-04ai) | [模型休眠与唤醒](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-sleep) | 后续可选扩展，待单独讨论 | 待确定验证方案 | 未验收 | 评估临时释放显存与恢复同一模型的需求，独立于[模型卸载](#tp-04q3) |
| [TP-04AJ1](#tp-04aj1) | [17.1 CUDA Graph 公共机制与执行器分工](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-capture-replay) | 已接[公共图管理](../docs/tp/IMPLEMENTATION_PLAN.md#worker-graph)与存量进程路径 | 待验证 | 未验收 | 仅迁移现有两处捕获入口。Qwen3.5 预热与执行能力另列 |
| [TP-04AJ1a](#tp-04aj1a) | 原进程图会话证据 | Python | 5/5 方法 | 验收成功 | 仅模拟协调器和报告检查 |
| [TP-04AJ1b](#tp-04aj1b) | 本卡图状态与失败保护 | C++ 主机检查已编写 | 待编译运行 17 例 | 未验收 | 覆盖持有、销毁、调用顺序和故障注入 |
| [TP-04AJ1c](#tp-04aj1c) | 公共图机制接入既有进程计算 | CUDA C++ | 待编译及设备验证 | 未验收 | 核对稠密 Decode 和专家步骤的真实捕获、回放、生成及卸载 |
| [TP-04AJ2](#tp-04aj2) | [17.1 普通 Decode 预热捕获](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-graph-capture-replay) | 已接入[单行](../docs/tp/IMPLEMENTATION_PLAN.md#dense-single-graph)及[双行捕获](../docs/tp/IMPLEMENTATION_PLAN.md#dense-pair-graph)，待编译与设备验证 | 待验证 | 未验收 | 检查正式请求到达前已生成可执行图，预热状态不会被首个请求继承 |
| [TP-04AJ2a](#tp-04aj2a) | 单行图参数和进程应答核对 | Python 模拟 | 12/12 | 验收成功 | 单次、命令行、服务和错误应答 |
| [TP-04AJ2b](#tp-04aj2b) | 单行图入口实际加载和关闭 | Python 入口与 C++ 进程组 | 待编译及设备运行 5 例 | 未验收 | 核对首步结束或仅加载时的捕获及零回放 |
| [TP-04AJ3](#tp-04aj3) | [17.1 匹配的 Decode 批次回放](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-graph-capture-replay) | 稠密单卡单行及双行图已接入，待其他规格及设备验证 | 待验证 | 未验收 | 核对连续两轮使用同一图且各自读取正确的 Token、位置和缓存映射，对照 Eager 输出及进度 |
| [TP-04AJ3a](#tp-04aj3a) | 单行图验收证据判定 | Python 模拟 | 32/32 | 验收成功 | 仅生成比对、回放记录与异常证据检查 |
| [TP-04AJ3b](#tp-04aj3b) | 单行图实际生成 | C++ 与 CUDA，Python 对照 | 待编译及设备运行 5 例 | 未验收 | 短输入、跨页、分块和首步结束 |
| [TP-04AJ4](#tp-04aj4) | [17.1 执行前选择 Eager](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-capture-replay) | 协调器下发前选择普通前向已接入，待设备验证 | 待验证 | 未验收 | 核对实际执行路径、输出和缓存更新，确保同一段只执行一次 |
| [TP-04AJ5](#tp-04aj5) | [Prefill 的 CUDA Graph 适用性](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-capture-replay) | 后续优化，待讨论 | 待确定验证方案 | 未验收 | 分析整段与分块 Prefill 的可复用性、捕获成本及实际收益，独立于首版 Decode 回放验收 |
| [TP-04AK1](#tp-04ak1) | [17.2 普通 Decode 动态批次选图](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-graph-batch-selection) | C++ 精确优先及最小安全补齐已接入，待原生检查 | 待验证 | 未验收 | 核对实际请求数、可用规格与选中的图，跳过不兼容的规格 |
| [TP-04AK1a](#tp-04ak1a) | 会话图规格交集报告 | Python 模拟 | 7/7 | 验收成功 | 单卡、双卡、四卡及不一致的报告 |
| [TP-04AK1b](#tp-04ak1b) | 普通 Decode 选图和批次报文 | C++ 主机检查已编写 | 待编译运行 29 例 | 未验收 | 覆盖选图、原序回读、非法规格与协议拒绝 |
| [TP-04AK1c](#tp-04ak1c) | 双行图换序证据判定 | Python 模拟 | 24/24 | 验收成功 | 只覆盖回放计数、页表、位置、输出归属和逐级接受规则 |
| [TP-04AK1d](#tp-04ak1d) | 整批解码位置确认 | C++ 主机检查已编写 | 待编译运行 7 例 | 未验收 | 非法输入不改进度，提交后任一行失败使整批失效 |
| [TP-04AK1e](#tp-04ak1e) | [稠密 TP1 双行图回放](../docs/tp/IMPLEMENTATION_PLAN.md#dense-pair-graph) | C++ 与已有 CUDA C++ 算子已接入 | 待编译及设备运行 1 例 | 未验收 | 两次换序分别跨页，退出后缩至单行，逐请求对照 Eager |
| [TP-04AL1a](#tp-04al1a) | 两卡加载应答中的补齐能力交集 | C++ 加载校验已补用例 | 待编译运行 | 未验收 | 只有根卡允许补齐时仍保留共同精确规格 |
| [TP-04AK2](#tp-04ak2) | [17.2 填充位置的状态隔离](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-batch-selection) | [稠密 TP1 四行图](../docs/tp/IMPLEMENTATION_PLAN.md#dense-four-graph)已接入，待设备检查 | 待验证 | 未验收 | 批次缩小再补入新请求，逐请求核对三类缓存、采样状态、输出和进度 |
| [TP-04AK2a](#tp-04ak2a) | 四行图补齐隔离的证据检查 | Python 模拟 | 27/27 | 验收成功 | 核对专用页、历史缓存、空行元数据、换序、补入新请求及告警 |
| [TP-04AK2b](#tp-04ak2b) | 可选补齐页的预留条件 | C++ 主机检查已编写 | 待编译运行 5 例 | 未验收 | 未开启、槽数不足、最低容量、额外一页和越界 |
| [TP-04AK2c](#tp-04ak2c) | 4 → 3 → 4 贪心解码隔离 | 已接入 C++ 正式进程组 | 待编译及设备运行 1 例 | 未验收 | 真实页、补齐页、三类缓存、生成轨迹、退出与槽位复用 |
| [TP-04AK2d](#tp-04ak2d) | 补齐行不消耗随机数 | C++ 进程组与 Python 验收已接入 | 待编译及设备运行 1 例 | 未验收 | 同一请求换序、缩批及新请求补入后核对逐步抽样流 |
| [TP-04AK2e](#tp-04ak2e) | 补齐行随机流证据检查 | Python 模拟 | 12/12 | 验收成功 | 核对多抽、漏抽、贪心、复用旧流及身份和结果错误 |
| [TP-04AK3](#tp-04ak3) | [17.2 关闭 Padding](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-batch-selection) | [服务和协调器配置](../docs/tp/IMPLEMENTATION_PLAN.md#graph-exact-entry)已接入，待多行设备验证 | 待验证 | 未验收 | 关闭填充后仍可回放精确匹配的图，无法精确匹配时在执行前回退到 Eager |
| [TP-04AK3a](#tp-04ak3a) | 关闭图补齐的入口与应答 | Python 模拟 | 10/10 | 验收成功 | 五种入口及选项冲突、回执缺失或变化 |
| [TP-04AK3b](#tp-04ak3b) | 关闭补齐的原生参数传递 | Python 入口与 C++ 协调器 | 待编译及设备运行 5 例 | 未验收 | 检查真实原生回执和单行图生命周期 |
| [TP-04AK4](#tp-04ak4) | [17.2 捕获规格评估](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-batch-selection) | 具体规格待实测确定 | 待验证 | 未验收 | 比较候选规格的显存占用、预热时间、回放覆盖率、延迟和吞吐量 |
| [TP-04AL1](#tp-04al1) | [17.3 TP 组预热捕获](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-tp-execution) | 已接入原生多卡预热、页数确认和规格交集 | 待验证 | 未验收 | 核对参与卡的捕获结果，未获全组确认的规格不得用于推理 |
| [TP-04AL1b](#tp-04al1b) | 多卡图预热和回放证据检查 | Python 模拟 | 33/33 | 验收成功 | 包含页数收缩、错误协商、缺卡、错步及跨卡输入不一致 |
| [TP-04AL1c](#tp-04al1c) | TP2 单请求普通解码图 | 原生 C++ 生成入口已接入 | 待编译及设备运行 4 例 | 未验收 | 逐卡预热、回放与同组 Eager 生成对照 |
| [TP-04AL1d](#tp-04al1d) | TP4 单请求普通解码图 | 原生 C++ 生成入口已接入 | 待编译及设备运行 4 例 | 未验收 | 逐卡预热、回放与同组 Eager 生成对照 |
| [TP-04AL1e](#tp-04al1e) | 多卡图入口与应答交集校验 | Python 模拟 | 23/23 | 验收成功 | 五种入口、逐卡扩展、能力损坏、槽位越界、卸载变化与进程回收 |
| [TP-04AL1f](#tp-04al1f) | TP2 图入口与进程回收 | Python 入口已接入 | 待编译及设备运行 5 例 | 未验收 | 检查两卡启动、生成或健康状态、关闭 |
| [TP-04AL1g](#tp-04al1g) | TP4 图入口与进程回收 | Python 入口已接入 | 待编译及设备运行 5 例 | 未验收 | 检查四卡启动、生成或健康状态、关闭 |
| [TP-04AL2](#tp-04al2) | [17.3 TP 组统一执行计划](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-graph-tp-execution) | 按共同规格统一下发，待设备回放验证 | 待验证 | 未验收 | 核对各卡模式、批次规格和请求排列一致，无逐轮全组查询或额外同步屏障 |
| [TP-04AL2a](#tp-04al2a) | TP 动态批次逐卡证据校验 | Python 模拟 | 31/31 | 验收成功 | 两卡、四卡、独立页号、非根卡错序、错误规格与补齐污染 |
| [TP-04AL2b](#tp-04al2b) | TP2 缩批换序与补入 | 已接入进程组检查器 | 待编译及设备运行 2 例 | 未验收 | 核对双卡前向模式、页表、根卡采样及回收 |
| [TP-04AL2c](#tp-04al2c) | TP4 缩批换序与补入 | 已接入进程组检查器 | 待编译及设备运行 2 例 | 未验收 | 复验四卡同批排列、三行回退与尾行隔离 |
| [TP-04AL2d](#tp-04al2d) | 末卡延迟与失效证据校验 | Python 模拟 | 36/36 | 验收成功 | 迟到、重复下发、部分输出、隔离及回收异常 |
| [TP-04AL2e](#tp-04al2e) | TP2 末卡延迟 | 已接入时序诊断 | 待编译及双卡运行 | 未验收 | 首卡先准备输入并到达图提交位置，延迟解除后验证生成 |
| [TP-04AL2f](#tp-04al2f) | TP4 末卡延迟 | 已接入时序诊断 | 待编译及四卡运行 | 未验收 | 前三卡独立到达提交位置，恢复后核对四卡结果 |
| [TP-04AL3](#tp-04al3) | [17.3 图内集合通信](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-tp-execution) | 稠密 TP 已接入图内查表和投影 SUM 及单行逐次对照 | 待验证 | 未验收 | 核对各卡回放对应同一次集合捕获，通信顺序及归约结果正确 |
| [TP-04AL3a](#tp-04al3a) | 单行归约证据与逐次复算 | Python 模拟 | 28/28 | 验收成功 | 卡号、捕获代次、身份、字节布局及张量告警 |
| [TP-04AL3b](#tp-04al3b) | TP2 单行解码图内 SUM | 已接入逐次采集 | 待编译及设备运行 3 例 | 未验收 | 双卡逐次复算并与普通前向对照 |
| [TP-04AL3c](#tp-04al3c) | TP4 单行解码图内 SUM | 已接入逐次采集 | 待编译及设备运行 3 例 | 未验收 | 四卡逐次复算、捕获代次与结果对照 |
| [TP-04AL4](#tp-04al4) | [17.3 TP 组执行前回退](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-graph-tp-execution) | 已接入三行及五行整批回退对照，待设备验证 | 待验证 | 未验收 | 无共同兼容图且允许回退时，核对全组尚未提交前向，各卡用原始批次执行一次 |
| [TP-04AL4a](#tp-04al4a) | TP 无匹配图时的回退证据校验 | Python 模拟 | 29/29 | 验收成功 | 批次顺序、进度、零回放、采样和分片缓存 |
| [TP-04AL4b](#tp-04al4b) | TP2 整批回退 | C++ 进程组及 Python 对照已接入 | 0/2 | 未验收 | 三行无精确匹配、五行超过上限 |
| [TP-04AL4c](#tp-04al4c) | TP4 整批回退 | C++ 进程组及 Python 对照已接入 | 0/2 | 未验收 | 三行无精确匹配、五行超过上限 |
| [TP-04AL5](#tp-04al5) | [17.3 执行计划下发后图失效](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-tp-execution) | 已接入计划下发后的末卡图失效注入 | 待验证 | 未验收 | 模拟其他卡可能已提交的情况，核对故障上报、中止及防止重复写入 |
| [TP-04AL5a](#tp-04al5a) | TP2 下发后图失效 | 已接入故障检查 | 待编译及双卡运行 | 未验收 | 核对故障定位、无重放和双卡回收 |
| [TP-04AL5b](#tp-04al5b) | TP4 下发后图失效 | 已接入故障检查 | 待编译及四卡运行 | 未验收 | 核对四个进程的处置及未发布故障步输出 |
| [TP-04AL6](#tp-04al6) | [分段 CUDA Graph 的本地模式选择](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-tp-execution) | 后续评估，待讨论 | 待确定验证方案 | 未验收 | 集合通信放在图外时，评估各卡独立选择本地计算模式的可行性 |
| [TP-04AM1](#tp-04am1) | [18.1 公共 MTP 框架](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-architecture) | 公共配置、调度、贪心验证和交付已接入，待模型联调 | 待验证 | 未验收 | 核对候选管理、接受规则和结果提交共用同一流程，公共层无模型专有分支 |
| [TP-04AM2](#tp-04am2) | [18.1 GPU Worker 内的 MTP 流程](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-architecture) | 单卡和 TP 稠密贪心候选、验证与保留已接入 | 待验证 | 未验收 | 跟踪候选生成、主模型验证和结果反馈，核对未接受的候选不会推进生成进度 |
| [TP-04AM3](#tp-04am3) | [18.1 MTP 调度与预算分工](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-architecture) | C++ 调度器已按请求核算候选和基本解码，待验证 | 待验证 | 未验收 | 核对请求选择、预测数量及预算均来自调度计划，计数细节见 [TP-04L12g](#tp-04l12g) |
| [TP-04AM4](#tp-04am4) | [18.1 MTP 批次计划传递](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-architecture) | 已接入混合计划传输及本卡映射，待实际执行 | 待验证 | 未验收 | 核对一轮计划可以驱动多个候选的计算，无需逐候选往返协调进程 |
| [TP-04AM4a](#tp-04am4a) | 预测行传输与 Worker 输入映射 | 已接入 C++ 主机检查及三种选图边界 | 0/29 | 未验收 | 真实编解码、不同 K、换序、设备槽归属及错误路径 |
| [TP-04AM5](#tp-04am5) | [18.1 MTP 专有代码隔离](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-architecture) | 稠密预测层已接入同版执行器，MoE 待独立实现 | 待验证 | 未验收 | 核对稠密和 MoE 执行器各自维护网络、权重、前向和专有状态，无交叉依赖 |
| [TP-04AM5a](#tp-04am5a) | [稠密预测层权重夹具](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-dense-weights) | Python 合成数据及分片参考 | 6/6 通过 | 验收成功 | 仅覆盖夹具的源区间、目标布局和转换后长度 |
| [TP-04AM5b](#tp-04am5b) | [稠密预测层主机加载](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-dense-weights) | C++ 读取、预读交接及分片回执核对已编码 | 待编译运行 0/16 | 未验收 | 核对主机原始字节、模型配置及非法权重拒绝 |
| [TP-04AM5c](#tp-04am5c) | [稠密预测层设备权重](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-dense-weights) | 已补 CUDA 回读入口 | 待编译运行 0/7 | 未验收 | 预热前逐张量核对指定分片的数据、形状和总占用 |
| [TP-04AM6](#tp-04am6) | [18.1 MTP 能力校验](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-architecture) | 已接入单卡上报及缺失拒绝，待设备核验 | 待验证 | 未验收 | 核对实际可用能力，显式要求 MTP 而无法支持时须明确报错 |
| [TP-04AM6a](#tp-04am6a) | 进程 MTP 参数及能力回执 | Python 模拟 | 25/25 | 验收成功 | 旧协议、越界、双卡上限不同及缺失拒绝 |
| [TP-04AM6b](#tp-04am6b) | MTP 加载扩展与能力校验 | 已接入 C++ 主机检查 | 0/25 | 未验收 | 开关、加载帧、回执往返与逐卡取小 |
| [TP-04AM7](#tp-04am7) | [18.1 未启用 MTP 的普通 Decode](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-architecture) | 关闭时不发送预测扩展，待普通路径回归 | 待验证 | 未验收 | 关闭 MTP 时核对普通 Decode 的实际路径、生成结果和请求进度 |
| [TP-04AN1](#tp-04an1) | [18.2 MTP 预测数量配置](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-verification) | 已接入进程加载、重试和重建，待设备验证 | 待验证 | 未验收 | 默认关闭，正整数为每请求每轮的候选数量上限 |
| [TP-04AN2](#tp-04an2) | [18.2 执行器预测数量上限](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-verification) | 已接入稠密预测上限、用户上限及副本取小 | 待验证 | 未验收 | 核对各执行器的实际预测上限，公共框架不固定具体模型的上限 |
| [TP-04AN3](#tp-04an3) | [18.2 按资源调整预测数量](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-verification) | 已按额度、页数、长度及预测就绪条件动态缩小，待模型联调 | 待验证 | 未验收 | 按[第 18.4 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-budget)核对 Token 余量、KV 页、临时快照容量及执行器上限 |
| [TP-04AN4](#tp-04an4) | [18.2 Qwen3.5 链式预测](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-verification) | 稠密单卡及 TP 贪心预测已编码 | 待验证 | 未验收 | 核对后续候选使用前一步的预测结果和相应隐藏状态 |
| [TP-04AN5](#tp-04an5) | [18.2 主模型批量验证](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-verification) | 稠密单卡及 TP 按请求验证 K+1 行，按批拼接分数 | 待验证 | 未验收 | 核对每个请求的 K 个候选与 K+1 个验证位置逐一对应 |
| [TP-04AN6](#tp-04an6) | [18.2 贪心采样的接受与输出](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-verification) | 稠密单卡及 TP 贪心接受和缓存回退已接入 | 待验证 | 未验收 | 覆盖首个拒绝、中途拒绝和全部接受，核对替换或额外输出 |
| [TP-04AN6a](#tp-04an6a) | [贪心验证与进度回执主机检查](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-greedy-output) | 已增加进度、回退及页容量核对 | 待编译运行 0/39 | 未验收 | 核对连续接受、跨页回退、混排、停止和多卡应答拒绝 |
| [TP-04AN7](#tp-04an7) | [18.2 MTP 逐 Token 停止](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-verification) | 公共验证行按停止 ID 截断，协调端核对长度并逐个交付，待设备联调 | 待验证 | 未验收 | 核对 EOS、指定停止 Token、输出及上下文长度限制 |
| [TP-04AN7a](#tp-04an7a) | [MTP 提前停止证据判读](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-stop-evidence) | 已完成 | 模拟 24/24 | 验收成功 | 仅验证停止位置、各卡实际输出和保留范围的判读 |
| [TP-04AN7b](#tp-04an7b) | [MTP 提前停止设备对照](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-stop-evidence) | 正式生成对照已编码 | 待运行 0/6 | 未验收 | TP1、TP2、TP4 按同组普通生成校准指定停止 ID |
| [TP-04AN8](#tp-04an8) | [18.2 MTP 随机采样](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-verification) | 已确认保持目标分布，具体算法待评估 | 待确定验证方案 | 未验收 | 评估接受和拒绝后的补采样对主模型目标分布的影响 |
| [TP-04AN9a](#tp-04an9a) | [单卡预测与回退证据检查](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-dense-process) | Python 模拟 | 24/24 通过 | 验收成功 | 限模拟证据规则，未运行模型 |
| [TP-04AN9b](#tp-04an9b) | [稠密单卡 MTP 生成对照](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-dense-process) | 正式入口成对检查已编码 | 待运行 0/8 | 未验收 | 对照普通 Decode 的输出、执行轨迹、缓存长度及资源收尾 |
| [TP-04AO1](#tp-04ao1) | [18.3 MTP 有效输入前缀](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-cache-rollback) | 单卡按实收输入截断，补充输出留到下一步 | 待验证 | 未验收 | 首个或中途拒绝时，缓存止于最后一个有效输入 |
| [TP-04AO1a](#tp-04ao1a) | [MTP 验证区间与普通缓存确认隔离](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-position-confirm) | 已区分两种确认并补齐等长批次核对 | 待编译运行 0/11 | 未验收 | 核对同批不同保留长度、跨页和错误确认 |
| [TP-04AO2](#tp-04ao2) | [18.3 全部接受时保留缓存](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-cache-rollback) | 全接受时保留主模型状态，预测 KV 对齐真实隐状态 | 待验证 | 未验收 | 无需回退或重算，额外输出留作下一轮输入 |
| [TP-04AO3](#tp-04ao3) | [18.3 MTP 的 KV 页回退](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-cache-rollback) | 单卡校验独占后缀并归还整页，重设尾页长度 | 待验证 | 未验收 | 保留含有效输入的尾页，安全归还多余页 |
| [TP-04AO4](#tp-04ao4) | [18.3 MTP 卷积历史恢复](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-cache-rollback) | 按有效输入长度恢复本请求的窗口 | 待验证 | 未验收 | 逐层对照普通 Decode 在相同位置的卷积历史 |
| [TP-04AO5](#tp-04ao5) | [18.3 MTP 递归状态恢复](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-cache-rollback) | 恢复本请求的递归矩阵和物理转置标记 | 待验证 | 未验收 | 逐层对照普通 Decode 在相同位置的递归状态 |
| [TP-04AO6](#tp-04ao6) | [18.3 MTP 临时快照容量](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-cache-rollback) | 已按候选与并发上限计入两类快照容量 | 待验证 | 未验收 | 核对预测上限内的各个回退位置都有可用快照 |
| [TP-04AO7](#tp-04ao7) | [18.3 MTP 回退后的缓存一致性](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-cache-rollback) | 已接入提交末端对照，待实际回退和续算证据 | 待验证 | 未验收 | 三类缓存对应同一前缀后才确认进度 |
| [TP-04AO7a](#tp-04ao7a) | [MTP 缓存对照证据检查](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-cache-evidence) | 已完成 | 模拟 21/21 | 验收成功 | 仅检查 Python 证据判读，不含设备执行 |
| [TP-04AO7b](#tp-04ao7b) | [稠密单卡 MTP 逐层对照](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-cache-evidence) | 正式生成入口已接入 | 待运行 0/3 | 未验收 | 对齐真实有效前缀，单列回退及后续推进的覆盖范围 |
| [TP-04AP1](#tp-04ap1) | [18.4 基本解码优先](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-budget) | 公共调度先安排基本解码再追加候选，待验证 | 待验证 | 未验收 | 多个请求竞争预算时，MTP 额外预测不得挤占其他请求的基本解码额度 |
| [TP-04AP1a](#tp-04ap1a) | [预测调度的主机检查](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-scheduler-budget) | 已接入 C++ 检查与 Python 启动器 | 待编译运行 0/24 | 未验收 | 核对基本解码、预算边界、页预留、撤回与按轮恢复 |
| [TP-04AP1b](#tp-04ap1b) | [多请求预测扣账与保留位置判读](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-rounds) | 已接入 Python 记录核对 | 模拟 34/34 | 验收成功 | 只检查合成记录中请求、预算、验证和各卡缓存的对应关系 |
| [TP-04AP1c](#tp-04ap1c) | [并发解码与预测恢复](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-rounds) | 正式常驻会话已接入 6 项设备对照 | 待编译及 GPU 验证 | 未验收 | TP1、TP2、TP4 三请求竞争，分别验证 3 和 5 个位置下的真实扣账、逐卡截断和恢复生成 |
| [TP-04AP2](#tp-04ap2) | [18.4 本轮预算不足时的普通 Decode 回退](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-round-fallback) | 单请求和连续批处理按剩余额度缩小 K 或回退，待验证 | 待验证 | 未验收 | 先缩小预测数量，只够基本解码时执行一步普通 Decode，基本解码也无法执行时暂缓 |
| [TP-04AP2a](#tp-04ap2a) | [18.4 普通 Decode 后自动恢复 MTP](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-round-fallback) | 稠密执行器已按各卡确认的历史就绪上限恢复预测 | 待验证 | 未验收 | 每轮重新评估资源，预测状态与当前请求进度对齐后才能恢复 MTP |
| [TP-04AP2b](#tp-04ap2b) | [18.4 解码方式切换时的生成连续性](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-round-fallback) | 两条生成入口已按保留长度续算，待模型联调 | 待验证 | 未验收 | 核对输入、缓存进度和采样状态连续，切换不改变请求阶段或用户配置 |
| [TP-04AP3](#tp-04ap3) | [18.4 MTP 启动预算下限](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-startup-budget) | 启动沿用既有下限，已补临界值检查 | 待验证 | 未验收 | 启用 MTP 后沿用每轮 Token 上限 ≥ 最大并发数 − 1 + L，预测数量上限不提高启动门槛 |
| [TP-04AP4](#tp-04ap4) | [18.4 MTP 预测资源独立管理](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-budget) | 稠密执行器已按本卡划分预测 KV、状态和临时候选槽 | 待验证 | 未验收 | 单独核对预测计算、KV 页、临时快照和工作区，预测位置不再扣减主模型预算 |
| [TP-04AP5](#tp-04ap5) | [18.4 按接受概率和耗时调整验证规模](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-budget) | 已确认后续优化方向，待实现 | 待确定验证方案 | 未验收 | 保障基本解码后按可用资源动态选择验证数量 K，主模型仍按 `K + 1` 计数 |
| [TP-04AQ1](#tp-04aq1) | [18.5 TP 组的 MTP 验证输入](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-tp-graph) | 已接入逐候选汇总采样与广播，待多卡联调 | 待验证 | 未验收 | 核对同一请求各卡的候选数量、Token ID 和验证顺序 |
| [TP-04AQ2](#tp-04aq2) | [18.5 TP 组的 MTP 接受结果](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-tp-verify) | 已接入统一主模型采样、接受及各卡进度复核 | 待验证 | 未验收 | 核对各卡接受长度、最终输出和停止决定一致，仅 Rank 0 回报有效输出 |
| [TP-04AQ3](#tp-04aq3) | [18.5 TP 组的 MTP 有效缓存进度](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-tp-verify) | 已按保留位置恢复各卡缓存，待实际续算验证 | 待验证 | 未验收 | 各卡独立恢复到同一有效输入前缀，按同一 Token 续算 |
| [TP-04AQ3a](#tp-04aq3a) | [多卡预测记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-tp-eager) | 已完成 | 模拟 24/24 | 验收成功 | 仅检查 Python 对候选、结果、位置及采样归属的核对 |
| [TP-04AQ3b](#tp-04aq3b) | [稠密 TP 贪心预测对照](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-tp-eager) | 正式进程入口已接入 | 待运行 0/8 | 未验收 | TP2、TP4 逐卡输入和进度，对照同配置普通生成 |
| [TP-04AQ4](#tp-04aq4) | [18.5 MTP 验证图的捕获范围](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-tp-graph) | 已接稠密 1、2、4 请求主模型验证捕获 | 待验证 | 未验收 | 首版只捕获主模型批量验证前向，各 Worker 持有本卡验证图和固定缓冲区 |
| [TP-04AQ4a](#tp-04aq4a) | [MTP 验证槽复用记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-slots) | 已核对每卡每轮记录 | 模拟 7/7 | 验收成功 | 仅覆盖并发槽及异常证据判读 |
| [TP-04AQ4b](#tp-04aq4b) | [MTP 验证槽独占与复用](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-slots) | 稠密执行器已接入真实验证路径 | 待编译和设备实测 0/3 | 未验收 | TP1、TP2、TP4 分别核对三请求同轮验证、跨轮复用及生成结果 |
| [TP-04AQ4c](#tp-04aq4c) | [验证段 KV 页表与拷贝记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-pages) | 已增加逐位置检查 | 模拟 17/17 | 验收成功 | 仅覆盖模拟记录完整性及错误检测 |
| [TP-04AQ4d](#tp-04aq4d) | [验证段预分配与设备写页](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-pages) | 稠密验证已共用一份页表 | 待编译和 GPU 运行 0/6 | 未验收 | 逐层核对候选保留前后写页和后续生成 |
| [TP-04AQ4e](#tp-04aq4e) | [多位置验证输入记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-inputs) | 核对实际 Token 和位置 | 模拟 6/6 | 验收成功 | 仅覆盖回退续算和输入故障识别 |
| [TP-04AQ4f](#tp-04aq4f) | [设备端验证输入与位置准备](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-inputs) | 稠密前向已使用验证槽 | 待编译和 GPU 运行 0/6 | 未验收 | 单卡确认每轮首项、全部候选及实际位置 |
| [TP-04AQ4g](#tp-04aq4g) | [验证投影与批次采样行判读](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-scores) | 覆盖多卡分片及单行覆盖 | 模拟 22/22 | 验收成功 | 仅验证输出记录与错误分类 |
| [TP-04AQ4h](#tp-04aq4h) | [验证投影的固定存储与批次转换](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-scores) | 稠密验证已写入批次分数区 | 待编译和 GPU 运行 0/6 | 未验收 | TP1、TP2、TP4 各核对两种预算下的行排列和转换 |
| [TP-04AQ4i](#tp-04aq4i) | [等长多请求预测顺序判读](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-phases) | 已覆盖逐卡阶段边界 | 模拟 15/15 | 验收成功 | 仅验证交错日志与异常识别 |
| [TP-04AQ4j](#tp-04aq4j) | [等长批次先预测后验证](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-phases) | 稠密进程已接入 Eager 阶段划分 | 待编译和 GPU 运行 0/6 | 未验收 | TP1、TP2、TP4 分别核对等长批次和紧预算下的混合批次 |
| [TP-04AQ4k](#tp-04aq4k) | [验证前向工作区记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-work) | 已核对缩短验证及零候选 | 模拟 14/14 | 验收成功 | 仅覆盖单卡预算与复用证据的判读 |
| [TP-04AQ4l](#tp-04aq4l) | [稠密验证前向工作区复用](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-work) | 已接入模型加载、逐层计算和卸载 | 待编译和 GPU 运行 0/8 | 未验收 | 单卡核对实际占用、跨轮地址约束和生成结果 |
| [TP-04AQ4m](#tp-04aq4m) | [验证段两种 KV 布局的证据检查](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-kv-layout) | 已按源布局核对逐行位模式 | 17/17 页映射模拟 | 验收成功 | 仅覆盖记录检查器 |
| [TP-04AQ4n](#tp-04aq4n) | [稠密验证按原始布局直接写页](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-kv-layout) | 已接入非融合和融合前向 | 待编译和 GPU 运行 0/6 | 未验收 | 单卡验证跨页、回退和实际布局 |
| [TP-04AQ4o](#tp-04aq4o) | [逐位置递归证据判读](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-recurrent-rows) | 已按验证宽度与线性层数复核 | 模拟 3/3 | 验收成功 | 仅覆盖逐位置记录和缺失检测 |
| [TP-04AQ4p](#tp-04aq4p) | [稠密验证逐位置递归复用](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-recurrent-rows) | 已接入备用路径与快照回退 | 待编译和 GPU 运行 0/2 | 未验收 | 单卡关闭融合后核对短段、跨页及生成结果 |
| [TP-04AQ4q](#tp-04aq4q) | [原生分页验证段镜像与设备读取](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-attention-mirror) | 已接入同源主机表复用 | 待编译和 GPU 运行 0/2 | 未验收 | 核对跨页因果结果和设备尾长 |
| [TP-04AQ4r](#tp-04aq4r) | [原生分页验证段过期镜像拒绝](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-attention-mirror) | 已增加四类镜像核对 | 待编译和 GPU 运行 0/4 | 未验收 | 逐一拒绝错误查询区间、页数、页号及尾长 |
| [TP-04AQ4s](#tp-04aq4s) | [原生分页多位置图跨页回放](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-page-graph) | 已接入固定查询和设备页表预热 | 待编译和 GPU 运行 0/1 | 未验收 | 两页、单页及逆序双页因果输出 |
| [TP-04AQ4t](#tp-04aq4t) | [FlashInfer 多位置图跨页回放](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-page-graph) | 已扩展私有动态计划 | 待编译和 GPU 运行 0/1 | 未验收 | 严格命中 FlashInfer 并复核三次输出 |
| [TP-04AQ5](#tp-04aq5) | [18.5 MTP 验证图的匹配与回放](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-graph-selection) | 已接稠密单请求和等长多请求精确回放 | 待验证 | 未验收 | 按请求数与等长验证输入匹配全组共同规格，核对实际回放路径 |
| [TP-04AQ5a](#tp-04aq5a) | [验证图逐卡能力与共同规格判读](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-graph-plan) | 已接 Python 正式入口 | 模拟 21/21 | 验收成功 | 仅检查启动报告、候选上限及交集 |
| [TP-04AQ5b](#tp-04aq5b) | [验证图选图与进程组计划](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-graph-plan) | 已接 C++ 选图、编解码和本卡复核 | 待编译，主机 0/27 | 未验收 | 等长精确匹配、Eager 回退、拒绝错误帧 |
| [TP-04AQ5c](#tp-04aq5c) | [单请求验证图执行记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-one-graph) | 已区分验证回放、普通图和短候选验证 | 模拟 31/31 | 验收成功 | 仅验证记录判读与错误检测 |
| [TP-04AQ5d](#tp-04aq5d) | [稠密单请求验证图与变长回退](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-one-graph) | 已接入单请求最大候选宽度 | 待编译和 GPU 运行 0/15 | 未验收 | TP1、TP2、TP4 逐卡复核实际路径与生成 |
| [TP-04AQ5e](#tp-04aq5e) | [等长多请求验证图记录判读](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-batch-graphs) | 已接逐卡事件、请求顺序和槽号核对 | 模拟 31/31 | 验收成功 | 仅判读规格与各卡执行证据 |
| [TP-04AQ5f](#tp-04aq5f) | [两请求和四请求等长验证图及三请求回退](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-verification-batch-graphs) | 已接入稠密进程模型和正式在线用例 | 待编译和 GPU 运行 0/9 | 未验收 | 核验 3、5 两种宽度、真实生成、回退与卸载 |
| [TP-04AQ6](#tp-04aq6) | [18.5 MTP 验证前的 Eager 回退](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-graph-selection) | 已接入无验证图时的全组 Eager 回退和普通图预测历史维护 | 待验证 | 未验收 | 无共同兼容图或验证长度不同时，全组在提交前保留原候选执行 Eager |
| [TP-04AQ6a](#tp-04aq6a) | [验证回退与普通图证据判读](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-graph-fallback) | 已完成 | 模拟 20/20 | 验收成功 | 仅检查记录覆盖、各卡回放与预测历史的核对 |
| [TP-04AQ6b](#tp-04aq6b) | [验证回退与普通图设备对照](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-graph-fallback) | 已扩展正式生成对照 | 待运行 0/15 | 未验收 | TP1、TP2、TP4 普通图、验证图与 Eager 验证共存 |
| [TP-04AQ7](#tp-04aq7) | [18.5 MTP 预测阶段的图捕获评估](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-tp-graph) | 已确认后续评估方向 | 待确定验证方案 | 未验收 | 评估候选预测等阶段进一步捕获的可行性和收益 |
| [TP-04AQ8](#tp-04aq8) | [18.5 MTP 变长验证图评估](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-tp-graph) | 已确认后续评估方向 | 待确定验证方案 | 未验收 | 评估同一批次各请求验证长度不同时的图回放 |
| [TP-04AQ9](#tp-04aq9) | [18.5 MTP 验证图的填充隔离评估](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-tp-graph) | 已确认后续评估方向 | 待确定验证方案 | 未验收 | 评估 Padding 对候选、采样及缓存状态的影响 |
| [TP-04AQ10](#tp-04aq10) | [18.5 MTP 验证图的捕获规格评估](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-tp-graph) | 已确认后续评估方向 | 待确定验证方案 | 未验收 | 按请求数和验证长度评估预热成本、显存占用、覆盖率与实际性能 |
| [TP-04AR1](#tp-04ar1) | [19.1 故障组回收与资源隔离](../docs/tp/QWEN35_PROCESS_MIGRATION.md#worker-group-recovery) | C++ 已接强制回收超时保护，设备安全性待核实 | 待编译和故障注入 | 未验收 | 旧组未全部回收或资源安全性不明时，阻止重建并上报 |
| [TP-04AR1a](#tp-04ar1a) | [空闲会话的故障交接](../docs/tp/IMPLEMENTATION_PLAN.md#idle-group-failure) | 已接 C++ 隔离唤醒与独立退出核对 | 待编译和主机控制模式验证 | 未验收 | 首尾卡退出、心跳超时和健康组隔离 |
| [TP-04AR2](#tp-04ar2) | [19.1 受影响 TP 组的自动重建](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-worker-group-recovery) | 已接空闲和在途故障的整组重建 | 待编译及实机验证 | 未验收 | 由存活的 C++ 协调进程重建整组 Worker，隔离新旧会话 |
| [TP-04AR2a](#tp-04ar2a) | [空闲组重建控制流程](../docs/tp/IMPLEMENTATION_PLAN.md#idle-worker-rebuild) | 已接入六项主机用例 | 待编译和主机验证 | 未验收 | 验证有限重建、连续故障、主动关停与健康组保护 |
| [TP-04AR3](#tp-04ar3) | [19.1 进程组自动重建次数限制](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-worker-group-recovery) | 已接显式上限与间隔，默认值未定 | 待编译及实机验证 | 未验收 | 重建失败先清理，达到次数上限后保持隔离并上报。次数与间隔留待配置设计 |
| [TP-04AR4](#tp-04ar4) | [19.1 重建后恢复接单](../docs/tp/QWEN35_PROCESS_MIGRATION.md#worker-group-recovery) | 已接新组身份核验和保留请求交接 | 待编译及实机验证 | 未验收 | 确认新组权重、通信和必要资源全部就绪后才恢复调度 |
| [TP-04AR4a](#tp-04ar4a) | [空闲组恢复与副本路由模拟](../docs/tp/IMPLEMENTATION_PLAN.md#worker-recovery-service) | 已接入 Python 服务与多副本路由 | 31/31 模拟通过 | 验收成功 | 核对新旧成员、事件顺序、负载、隔离与恢复后生成，仅模拟协调器 |
| [TP-04AR4b](#tp-04ar4b) | [空闲组重载后真实生成](../docs/tp/IMPLEMENTATION_PLAN.md#worker-recovery-device) | 已接 TP1 和 TP2 设备用例 | 待编译和 GPU 验证 | 未验收 | 专用进程故障、全组替换与相同输入再生成 |
| [TP-04S10c](#tp-04s10c) | [健康副本在重载期间独立生成](../docs/tp/IMPLEMENTATION_PLAN.md#worker-recovery-device) | 已接 DP2 设备用例 | 待编译和 GPU 验证 | 未验收 | 健康组在故障组恢复前完成同输入生成，旧副本重建后重新接单 |
| [TP-04AS1](#tp-04as1) | [19.2 未执行请求保留原队列](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-requests-during-recovery) | 已接重建后的原队列交接 | 待编译和实机验证 | 未验收 | 首次排队的请求保留顺序和已等待时间，新组就绪后再检查准入 |
| [TP-04AS2](#tp-04as2) | [19.2 未对外输出的 Prefill 重算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-requests-during-recovery) | 已接未输出原始输入的新代重算 | 待编译和实机验证 | 未验收 | 确认输入完整且尚未输出后才可从头重算，旧代确认回收后按原 UUID 另建执行记录 |
| [TP-04AS3](#tp-04as3) | [19.2 Decode 中断反馈](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-requests-during-recovery) | 已接中断回执与 HTTP 503 | 待编译和实机验证 | 未验收 | 终止受影响的生成并明确报错，不重复发送已返回内容 |
| [TP-04AS4](#tp-04as4) | [19.2 收尾请求的故障清理](../docs/tp/QWEN35_PROCESS_MIGRATION.md#requests-during-recovery) | 已接原结束原因与逐请求清理记录 | 待编译和实机验证 | 未验收 | 保留原结束原因，按卡核实回收结果，清理失败独立记录 |
| [TP-04AS5](#tp-04as5) | [19.2 故障期间的新请求路由](../docs/tp/QWEN35_PROCESS_MIGRATION.md#requests-during-recovery) | 普通 DP 已剔除失联副本和重建中的组，待实机验证 | [模拟通过](#tp-04s10a) | 未验收 | 优先选择健康副本，无可用副本时明确返回服务不可用 |
| [TP-04AS6](#tp-04as6) | [19.2 恢复期间的取消和超时](../docs/tp/QWEN35_PROCESS_MIGRATION.md#requests-during-recovery) | 已接原时限、重建间隔及加载期间的终止交付 | 待编译和实机验证 | 未验收 | 沿用原请求的取消关系及超时时限，已经终止的请求不再调度 |
| [TP-04AS7](#tp-04as7) | [19.2 重建最终失败时结束等待](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-requests-during-recovery) | 已接组级故障中的逐请求错误反馈 | 待编译和实机验证 | 未验收 | 向仍依赖故障组的保留请求报告失败，继续隔离未核实的资源 |
| [TP-04AS1a](#tp-04as1a) | [故障组请求交接主机检查](../docs/tp/IMPLEMENTATION_PLAN.md#worker-request-handoff) | 已补 8 个 C++ 调度场景 | 待编译运行 | 未验收 | 核对新代、原顺序、取消、时限和已输出请求不重放 |
| [TP-04AS3a](#tp-04as3a) | [在途请求的服务回执模拟](../docs/tp/IMPLEMENTATION_PLAN.md#worker-request-handoff) | 已接 Python 常驻会话 | 6/6 模拟通过 | 验收成功 | 验证重算、生成中断、收尾及非法回执，限模拟协调器 |
| [TP-04AS2a](#tp-04as2a) | [在途故障注入与进度判定模拟](../docs/tp/IMPLEMENTATION_PLAN.md#inflight-recovery-device) | Python 专用会话及轨迹检查 | 11/11 模拟通过 | 验收成功 | 限模拟进程、流式交付和合成轨迹 |
| [TP-04AS2b](#tp-04as2b) | [分块 Prefill 中途故障后重算](../docs/tp/IMPLEMENTATION_PLAN.md#inflight-recovery-device) | 已补 TP1、TP2 设备入口 | 待实机验证 | 未验收 | 旧代仅完成部分输入，新代从零重算，核对完整生成 |
| [TP-04AS3b](#tp-04as3b) | [流式 Decode 中断后停止生成](../docs/tp/IMPLEMENTATION_PLAN.md#inflight-recovery-device) | 已补 TP1、TP2 设备入口 | 待实机验证 | 未验收 | 中断片段与原生轨迹一致，原请求不重放，后续请求正常 |
| [TP-04AS6a](#tp-04as6a) | [等待重建的停止回执模拟](../docs/tp/IMPLEMENTATION_PLAN.md#worker-recovery-stop) | Python 常驻会话已接入 | 10/10 模拟通过 | 验收成功 | 新组放行前按原提交取消或到期，拒绝无效回执 |
| [TP-04AS6b](#tp-04as6b) | [等待重建的调度主机检查](../docs/tp/IMPLEMENTATION_PLAN.md#worker-recovery-stop) | 已补 3 个 C++ 场景 | 待编译运行 | 未验收 | 装载未结束时消费取消和时限，核对同时到达的事件裁决 |
| [TP-04AS7a](#tp-04as7a) | [重建最终失败的服务反馈模拟](../docs/tp/IMPLEMENTATION_PLAN.md#worker-final-failure) | 已接会话和普通 DP | 12/12 模拟通过 | 验收成功 | 核对错序回执、未确认提交、故障隔离与健康副本，不含原生执行 |
| [TP-04AS8](#tp-04as8) | [19.2 运行中请求的透明恢复](../docs/tp/QWEN35_PROCESS_MIGRATION.md#requests-during-recovery) | 后续扩展，待讨论 | 待确定验证方案 | 未验收 | 后续讨论如何从中断位置继续生成，首版不承诺恢复 Decode |
| [TP-04AS9](#tp-04as9) | [19.2 已接收请求的跨副本迁移](../docs/tp/QWEN35_PROCESS_MIGRATION.md#requests-during-recovery) | 后续扩展，待讨论 | 待确定验证方案 | 未验收 | 后续讨论故障组已有请求能否转交健康副本 |
| [TP-04AT1](#tp-04at1) | [19.3 协调进程故障检测与副本隔离](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-coordinator-recovery) | 普通 DP 已监听连接和组长退出 | [模拟通过](#tp-04s10a) | 未验收 | 现有 Python 服务监督协调进程，失联副本立即停止接单 |
| [TP-04AT2](#tp-04at2) | [19.3 协调进程故障后的整组回收](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-coordinator-recovery) | 已检查旧组和登记的 Worker，待 TP4 及设备验证 | [模拟通过](#tp-04at3a) | 未验收 | 旧协调进程及 Worker 全部退出且所需资源安全后才允许重建 |
| [TP-04AT3](#tp-04at3) | [19.3 新会话与副本重建](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-coordinator-recovery) | 普通 DP 已按原配置创建新会话 | [模拟通过](#tp-04at3a) | 未验收 | Python 服务创建新会话和协调进程，新协调进程按原配置创建全部 Worker |
| [TP-04AT3a](#tp-04at3a) | [普通 DP 新会话重建模拟](../docs/tp/IMPLEMENTATION_PLAN.md#dp-recovery) | 进程回收、启动与接单恢复已接入 | 25/25 后台模拟通过 | 验收成功 | 三种路由、整池恢复、失败清理和停服，仅 Python 正式入口与模拟执行端 |
| [TP-04AT4](#tp-04at4) | [19.3 副本就绪后恢复路由](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-coordinator-recovery) | 普通 DP 已按新组就绪回执恢复路由 | [模拟通过](#tp-04at3a) | 未验收 | 新协调进程确认全组就绪，Python 服务核对新会话应答后恢复路由 |
| [TP-04AT5](#tp-04at5) | [19.3 协调进程自动重启上限](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-coordinator-recovery) | 已接显式上限与间隔，项目默认值未定 | [模拟通过](#tp-04at3a) | 未验收 | 每次失败先清理，达到上限后停止重启、保持隔离并上报 |
| [TP-04AT5a](#tp-04at5a) | [普通 DP 重建配置拒绝](../docs/tp/IMPLEMENTATION_PLAN.md#dp-recovery) | 已接并行配置校验 | 11/11 后台参数用例通过 | 验收成功 | 缺项、非法数值与不支持的并行模式 |
| [TP-04AT6](#tp-04at6) | [19.3 确定未提交的请求保留](../docs/tp/QWEN35_PROCESS_MIGRATION.md#coordinator-recovery) | 普通 DP 已接改派、等待、超时与取消 | [模拟通过](#tp-04at3a) | 未验收 | 仅保留 Python 已接收且确定尚未提交的请求，优先选择健康副本 |
| [TP-04AT7](#tp-04at7) | [19.3 已提交或提交情况不明的请求](../docs/tp/QWEN35_PROCESS_MIGRATION.md#coordinator-recovery) | 普通 DP 已报中断且不重发，待原生分阶段验证 | [模拟通过](#tp-04s10a) | 未验收 | 原队列、Prefill、Decode 和发送中断时结果不明的请求明确报错，禁止自动重发 |
| [TP-04AT8](#tp-04at8) | [19.3 已完成响应的保护](../docs/tp/QWEN35_PROCESS_MIGRATION.md#coordinator-recovery) | 已验证模拟服务终态只交付一次 | [模拟通过](#tp-04at3a) | 未验收 | 保留客户端已收到的最终结果，不重复响应或追加错误 |
| [TP-04AT9](#tp-04at9) | [19.3 请求状态持久化](../docs/tp/QWEN35_PROCESS_MIGRATION.md#coordinator-recovery) | 后续扩展，待讨论 | 待确定验证方案 | 未验收 | 评估协调进程退出后能否可靠恢复请求进度 |
| [TP-04AT10](#tp-04at10) | [19.3 协调进程热备](../docs/tp/QWEN35_PROCESS_MIGRATION.md#coordinator-recovery) | 后续扩展，待讨论 | 待确定验证方案 | 未验收 | 评估备用协调进程接管故障副本的条件 |
| [TP-04AU1](#tp-04au1) | [20.6 删除前保留可回滚的 Git 版本](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-backend-retirement) | 已确认，待落实 | 待验证 | 未验收 | 保留删除前的提交及匹配的构建和部署配置 |
| [TP-04AU2](#tp-04au2) | [20.6 旧线程调度与线程级 TP 移除](../docs/tp/QWEN35_PROCESS_MIGRATION.md#backend-retirement) | 已确认，待落实 | 待验证 | 未验收 | 删除旧后端专属实现和调用路径 |
| [TP-04AU3](#tp-04au3) | [20.6 后端选择参数与旧配置退出](../docs/tp/QWEN35_PROCESS_MIGRATION.md#backend-retirement) | 已确认，待落实 | 待验证 | 未验收 | 取消后端选择参数，显式指定旧线程后端时明确报错 |
| [TP-04AU4](#tp-04au4) | [20.6 旧后端专属构建和打包项移除](../docs/tp/QWEN35_PROCESS_MIGRATION.md#backend-retirement) | 已确认，待落实 | 待验证 | 未验收 | 移除专属构建选项、源文件引用及打包项 |
| [TP-04AU5](#tp-04au5) | [20.6 共用组件与进程内部线程保留](../docs/tp/QWEN35_PROCESS_MIGRATION.md#backend-retirement) | 已确认，待落实 | 待验证 | 未验收 | 保留公共算子、基础组件和协调进程内部必要的线程 |
| [TP-04AU6](#tp-04au6) | [20.6 移除后的干净构建](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-backend-retirement) | 待移除后验证 | 待验证 | 未验收 | 在空构建目录中重新构建，不依赖旧后端产物 |
| [TP-04AU7](#tp-04au7) | [20.6 移除后的发行包安装](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-backend-retirement) | 待移除后验证 | 待验证 | 未验收 | 安装新构建生成的发行包，核对实际加载的组件 |
| [TP-04AU8](#tp-04au8) | [20.6 移除后的正式入口验证](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-backend-retirement) | 待移除后验证 | 待验证 | 未验收 | 核对保留入口实际走进程路径并返回有效结果 |
| [TP-04AU9](#tp-04au9) | [20.6 移除后的 Qwen3.5 回归](../docs/tp/QWEN35_PROCESS_MIGRATION.md#backend-retirement) | 待移除后验证 | 待验证 | 未验收 | 复测已迁移的 Qwen3.5 模型及保留功能 |
| [TP-04AU10](#tp-04au10) | [20.6 移除后的 Qwen3 回归](../docs/tp/QWEN35_PROCESS_MIGRATION.md#backend-retirement) | 待移除后验证 | 待验证 | 未验收 | 复测既有 Qwen3 进程推理路径 |
| [TP-04AU11](#tp-04au11) | [20.6 移除后的 Qwen2 MoE 回归](../docs/tp/QWEN35_PROCESS_MIGRATION.md#backend-retirement) | 待移除后验证 | 待验证 | 未验收 | 复测既有 Qwen2 MoE 进程推理路径 |
| [TP-04AU12](#tp-04au12) | [20.6 移除后的普通 DP 回归](../docs/tp/QWEN35_PROCESS_MIGRATION.md#backend-retirement) | 待移除后验证 | 待验证 | 未验收 | 复测保留的多副本路由和生成 |
| [TP-04AU13](#tp-04au13) | [20.6 移除后的 Attention DP/EP 回归](../docs/tp/QWEN35_PROCESS_MIGRATION.md#backend-retirement) | 待移除后验证 | 待验证 | 未验收 | 复测注意力副本与专家并行路径 |
| [TP-04AU14](#tp-04au14) | [20.6 移除后的 PD 回归](../docs/tp/QWEN35_PROCESS_MIGRATION.md#backend-retirement) | 待移除后验证 | 待验证 | 未验收 | 复测保留的 Prefill 与 Decode 分离路径 |

### Attention DP/EP

<a id="attention-dp-ep-checklist"></a>

详细功能清单见 [Attention DP/EP 功能实现清单](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md)。
本节汇总编号、实现状态、验证状态、验收状态和下一步；具体功能范围在独立清单维护。
已有 PD 范围的验收继续保留在 PD 主表，不扩大为整个 Attention DP/EP 功能通过。

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| [EP-01](#ep-01) | 前缀缓存命中/未命中输出一致性 | 部分实现（前缀未修复） | [12 月 16 日复验](#repo-10c)未命中 40/40 exact，命中 50/50 均在第 99 步由 20 变为 3 | 未通过 | 2026-12-16 按用户要求暂停排查和修复，保留证据 |
| [EP-02](#ep-02) | 全链路批次不变性 | 部分实现（专家 GEMM） | 未通过 | 未通过 | 保留完整生成目标，本轮跳过前缀差异排查 |
| [EP-03](#ep-03) | 完整正确性与回归矩阵 | 部分实现（已有脚本） | 未通过（仅局部 PASS） | 未通过 | 修复后拆分 165 项矩阵，每脚本 ≤50 |
| [EP-04](#ep-04) | 服务与生命周期验收 | 部分实现（已有入口/测试） | 部分通过 | 未验收 | 核对 HTTP、取消、超时等缺项 |
| [EP-05](#ep-05) | 性能与最终交付 | 部分实现（已有报告入口） | 未通过（部分组 FAIL） | 未通过 | 补缺失报告，修复版本重新对比 |
| [EP-06](#ep-06) | HTTP、小模型、TP/DP、HF 回归 | 部分实现（已有脚本） | 部分通过 | 未验收 | 核对剩余分项报告并复验失败项 |
| [EP-07](#ep-07) | 性能与交付材料汇总 | 已实现（汇总入口） | 未通过（3 组 PASS / 4 组 FAIL） | 未通过 | 核对 2 组缺报及完整测量数值 |
| [EP-08](#ep-08) | Decode 分页容量边界用例修正 | 已实现（测试修正） | 部分通过（35 项 Python） | 未验收 | 服务器复跑 Eager/Graph 两批 |
| [EP-09](#ep-09) | 固定 Split-K 专家 GEMM 评估 | 未实现 | 待验证 | 未验收 | 先明确固定归约，再验不变性与性能 |
| [EP-10](#ep-10) | MoE 按目标 rank 按需分发与回收（Eager 通信正确性） | 待实现 | 待验证 | 未验收 | 设计目标 rank 打包、输入去重、反向映射及空闲 rank 协议 |
| [EP-11](#ep-11) | 按需分发的 CUDA Graph 与缓冲区生命周期 | 待实现 | 待验证 | 未验收 | 复用现有捕获/回放，验证动态路由、固定地址与资源复用 |
| [EP-12](#ep-12) | 按需分发的正式模型生成对照 | 待实现（验收入口待接入新后端） | 待验证 | 未验收 | 对照现有通信路径，按三级规则验证 Eager/Graph 和并发场景 |
| [EP-13](#ep-13) | 按需分发的通信量与端到端性能对比 | 待实现（测量入口待接入新后端） | 待验证 | 未验收 | 确认实际后端，分别测量传输量、打包/回收开销与整体收益 |
| [EP-14](#ep-14) | Prompt 最多 2048 Token 的硬限制 | 待处理（修改方案待定） | 已静态确认现有限制；修改未验证 | 未验收 | 结合 [KV-19G17 进程版 8192 Token 动态回载测试](#kv-19g17) 讨论目标长度、改造范围与验收标准 |
| [EP-15](#ep-15) | Prefill CUDA Graph 支持 | 待实现（方案待定） | 待验证 | 未验收 | 确定长度适配、捕获范围、回退策略及验收方案；本次仅记录 |
| [EP-16](#ep-16) | 混合 Prefill/Decode 轮次的 Graph 协商差异 | 待改进（方案待定） | 已核对当前策略及上游代码；改进待验证 | 未验收 | 结合 EP-15 讨论整组能力协商及回退条件；差异见独立功能清单，本次仅记录 |

### 模型初始化与权重加载

功能总入口见 [CPU 权重卸载功能清单](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md)。[第一部分](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md)记录初始化策略与用例，[第二部分](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#runtime)记录推理时的权重读取策略、Eager 基线与验收用例。4 × V100 16 GB 的模型准备、服务器执行顺序和容量专项见 [V100 功能测试计划](../docs/cpu_offload/V100_TEST_PLAN.md)。

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| <a id="load-01"></a>[LOAD-01](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#load-01) | 单卡初始化时多线程读取 safetensors 权重分片 | C++ 进程加载器按源文件轮流派发稠密权重 | [首轮](#load-v100-first)全卸载对照通过，[第三轮复测](#load-v100-real)部分卸载的单线程与四线程放置、摘要一致，跨分片读取重叠 6.470 ms | 验收成功 | 单卡进程后端，重叠记录仅证明读取并发 |
| <a id="load-02"></a>[LOAD-02](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#load-02) | CPU 权重卸载总开关 `--enable-cpu-weight-offload`，默认关闭 | 正式入口已接入 | [用户回传](#load-v100-first)单卡默认关闭及启用预算后的实际放置通过 | 验收成功 | 单卡进程后端开关对照完成 |
| <a id="load-03"></a>[LOAD-03](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#load-03) | CPU 权重卸载分组选层对齐 vLLM | C++ 已接入按组选择和本地清单 | [首轮](#load-v100-first)3/2 尾组检查通过，[第三轮](#load-v100-real)单卡及 TP4 的 4/1 默认、显式、4/2 与 4/4 清单通过 | 验收成功 | 限分组选层与实际放置，预取时序见 LOAD-20 |
| [LOAD-04](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#budget) | 每卡 CPU 常驻权重预算 | 已接入每 rank 完整张量预算 | [用户回传](#load-v100-first)单卡恰好达标、完整张量跨过预算、候选耗尽均通过 | 验收成功 | TP4 各 rank 分片预算见 LOAD-06 |
| [LOAD-05](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#filter) | 参数名筛选与本地卸载清单 | 已接入完整名称片段筛选 | [首轮](#load-v100-first)重叠名称、候选耗尽和无匹配通过，[第三轮](#load-v100-real)匹配充足时按预算停止通过 | 验收成功 | 真实 Qwen3-4B 按 Gate/Up 过滤，单卡选中 3 项、TP4 每 rank 11 项 |
| [LOAD-06](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#tp) | TP 各 rank 的 CPU 权重分片 | 已接入 TP 本地分片 | [用户回传](#load-v100-tp4)TP4 初始化 9/9，逐 rank 清单、分片内容、预算和放置通过 | 验收成功 | 仅涵盖初始化，分组推理另见 LOAD-20 |
| [LOAD-07](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#dp) | 普通 DP 各副本的 CPU 常驻权重 | 已接入独立进程 DP 副本 | [首轮](#load-v100-dp)副本生成通过，[第六轮](#load-v100-multi)DP4、DP2×TP2 放置 12/12 | 验收成功 | 含仅预算、预算加名称筛选和各副本分片逐字节对照 |
| [LOAD-08](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#attention-ep) | Attention DP/EP 各 rank 的 CPU 常驻权重 | 已接入 Qwen2 MoE Attention DP/EP | [首轮](#load-v100-tp4)E2 筛选通过，[第六轮](#load-v100-multi)EP4 放置 6/6，逐张量内容通过 | 验收成功 | 两层各 12 个专家，核对本地专家、复制权重和无匹配 rank |
| [LOAD-09](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-cpu) | 无磁盘层的 CPU 分页专家存储 | 已接入单卡 Qwen2 MoE 完整主机缓存 | [第四轮](#load-v100-paging)4 层共 16 行预算恰好足够，CPU 全行摘要通过，少 1 行拒绝 | 验收成功 | 限 4 层等价容量边界，原 2 层 8 行见 LOAD-09A |
| [LOAD-09A](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-cpu) | 两层 8 行无磁盘主机容量示例 | 沿用单卡专家分页 | [第五轮](#load-v100-limits)全显存基线、8 行成功和 7 行拒绝均通过 | 验收成功 | 两层各 4 行，单行 336 字节 |
| [LOAD-10](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-single-gpu) | 专家分页的单卡启动限制 | 入口和 worker 均校验本端拓扑 | [第四轮](#load-v100-paging)磁盘开关两侧的 TP、DP、PP、Attention DP、EP 分别拒绝，双卡 worker 读权重前拒绝，合法单卡启动通过 | 验收成功 | PP 通过配置字段校验，未启动 PP 服务 |
| [LOAD-11](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-disk) | 磁盘层开启时的初始专家放置 | 已接入专家磁盘层和部分主机驻留 | [第四轮](#load-v100-paging)CPU 全量和部分驻留时，初始内容、GPU 槽及完整磁盘字节均通过 | 验收成功 | 4 层，每层 4 个专家 |
| [LOAD-12](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#cache-restart) | 原模型重启复用专家磁盘缓存 | 已接入原子发布与重启恢复 | [第四轮](#load-v100-paging)同路径重启命中原缓存，未读源专家，恢复的全部 CPU 行摘要和生成均通过 | 验收成功 | 对照原始权重及全显存基线 |
| [LOAD-13](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#cache-stale) | 替换源权重后的专家缓存失效 | 已接入源文件版本校验 | [第四轮](#load-v100-paging)同路径替换首层 E2 后使用新缓存，CPU 中 E2 摘要、磁盘字节及新基线生成通过 | 验收成功 | 旧缓存保留且内容不变 |
| [LOAD-14](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#runtime) | 推理时读取 CPU 常驻权重（单卡、多卡并行及 PD 分离） | 已接入 Qwen 进程 Eager 和单卡稠密 Qwen3 线程 Eager | [单卡、TP4 和 EP4](#load-v100-tp4)、[普通 DP](#load-v100-dp)、[线程 Eager](#load-v100-batch-retry) 通过，[第六轮](#load-v100-multi)补齐三种四卡拓扑读取证据，[第七轮](#load-v100-pd-forward)两端实际前向与生成通过 | 验收成功 | 限已测 Eager 功能，显存边界见 LOAD-26～29 |
| [LOAD-15](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#pd-prefill-only) | PD 仅 P 开启专家分页 | 已接入按 P/D 各自配置启动 | [用户回传复测](#load-v100-pd-retry) P 单卡分页、D 双 rank 默认放置，两端就绪 | 验收成功 | 限两处代表权重，完整清单见 LOAD-17A |
| [LOAD-16](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#pd-decode-only) | PD 仅 D 开启分组卸载 | 已接入按 P/D 各自配置启动 | [用户回传复测](#load-v100-pd-retry) D 第 3 层 Attention 权重在 CPU，P 默认放置，两端就绪 | 验收成功 | 限两处代表权重，完整清单见 LOAD-17A |
| [LOAD-17](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#pd-mixed-modes) | P 按预算筛选专家，D 按组卸载 | 已接入 P/D 独立模式 | [用户回传复测](#load-v100-pd-retry) 第 0 层目标专家仅 P 卸载，第 3 层目标 Attention 仅 D 卸载 | 验收成功 | 限两处代表权重，完整清单见 LOAD-17A |
| [LOAD-17A](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#pd-offload) | PD 三种正常启动配置的完整权重清单 | 已支持按 rank 逐字节读回 | [第七轮](#load-v100-pd-forward)仅 P 分页、仅 D 分组、两端独立模式均通过 | 验收成功 | 每个 rank 135 个本地张量，含 D 双卡分片 |
| [LOAD-18](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#pd-missing-switch) | P 开启卸载时 D 缺少总开关 | 已接入服务本地开关校验 | [用户回传复测](#load-v100-pd-retry) D 因缺少总开关在读取权重前非零退出，未就绪 | 验收成功 | 限 D 显式传分组参数、仅 P 开启总开关 |
| [LOAD-19](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#pd-paging-topology) | PD 专家分页按开启端校验单卡限制 | 已接入服务本地拓扑校验 | [用户回传复测](#load-v100-pd-retry) P 单卡分页就绪，D 因 TP=2 在读取权重前拒绝分页 | 验收成功 | 与 LOAD-15 的 D 默认模式对照 |
| [LOAD-20](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#group-prefetch) | 分组默认预取、`--offload-prefetch-step` 步长和触发时机对齐 vLLM | 已接入按实际卸载层推进预取 | [第三轮](#load-v100-real)单卡及 TP4 的 36 层默认步长、显式 1/2 的顺序与地址及负步长拒绝通过 | 验收成功 | 36 层覆盖第 3、7、11 层和跨轮复用，步长 0 拒绝见首轮 |
| [LOAD-21](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#budget-uva) | 普通卸载显式指定 UVA 时的启动校验 | 已接入严格 UVA 设备及映射检查 | [用户回传](#load-v100-tp4)单卡及 TP4 的 UVA 读取、零 H2D 和 EP4 筛选生成通过，[第七轮](#load-v100-pd-forward)P/D 显式 UVA 直读通过 | 部分验收 | 补设备不支持或映射失败时的报错和非零退出码 |
| [LOAD-22](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#budget-copy) | 普通卸载显式指定 copy 后端 | 已接入按模块复制及回收 | [单卡与 TP4](#load-v100-capacity)、[DP4、DP2×TP2 和 EP4](#load-v100-multi)及 [P/D 两端](#load-v100-pd-forward)显式 copy 的内容、复制与生成通过 | 验收成功 | P、D 分别启用，Pull 和 Push 各 2 项 |
| [LOAD-23](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-gpu-capacity) | 单卡专家分页通过 `--paged-experts-num-resident` 自动或手动确定每层 GPU 槽位数 | 已接入按 KV 预留或手动槽数分配 | [第四轮](#load-v100-paging)默认与显式 auto、K=2/4/5、非法 K、磁盘上限和 KV 不足拒绝通过 | 验收成功 | top_k=2 验初始容量，top_k=1 验受限显存，其他边界见 LOAD-23A |
| [LOAD-23A](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-gpu-capacity) | top_k=2 的受限显存容量边界 | 按 KV 预留或固定槽数计算 | [第五轮复测](#load-v100-limits)空闲 4 槽、受限 2 槽和手动建槽后 KV 不足拒绝通过 | 验收成功 | 前向额外预留 352 MiB，仍不足以容纳第三槽 |
| [LOAD-24](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-gpu-initial-experts) | 单卡专家分页按编号填充 GPU 初始槽位 | 已接入按编号冷启动 | [第四轮](#load-v100-paging)反序分片，首次路由前逐层核对 K=2/4 的槽号、专家编号及完整权重摘要通过 | 验收成功 | 4 层，手动 K=5 截至 4 槽 |
| [LOAD-25](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-host-budget) | 普通路由 CPU 专家缓存总预算与每层容量 | 已接入显式预算和自动估算 | [第四轮](#load-v100-paging)四层 16/10/8/4 行显式预算、磁盘开关、现场自动估算和逐层内容通过 | 验收成功 | 限普通路由缩比，原始规模、容器边界和哈希路由见 LOAD-25A～C |
| [LOAD-25A](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-host-budget) | 每行 1 GiB 的四层显式 CPU 预算 | 普通路由已接入 | [第五轮](#load-v100-limits)1 GiB 精确预算计算 8/8，实测每行 1 GiB 减 256 字节，四档磁盘开关通过 | 验收成功 | 限 16/10/8/4 GiB 预算与可驻留行数，FP16 权重按实际字节核对 |
| [LOAD-25B](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-host-budget) | 容器可用量受限时的自动 CPU 预算 | 按主机和容器可用量取小值 | [第五轮](#load-v100-limits)容器快照及现场全量驻留通过 | 部分验收 | 真实 16/14 GiB 受限容器待验，当前 cgroup 只读 |
| [LOAD-25C](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-host-budget) | 前置哈希路由层的 CPU 预算 | 待接入 | 普通 Qwen2 MoE 不覆盖哈希路由 | 未验收 | 验半预算阈值和其余层的容量分配 |
| [LOAD-26](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#budget-copy-oom) | 普通卸载 copy 权重副本分配失败时上报 OOM | 已接入 CUDA 分配错误传播 | [第二轮](#load-v100-capacity)单卡及 TP4、[第六轮](#load-v100-multi)DP4、DP2×TP2、EP4 及[第八轮](#load-v100-pd-capacity) P/D 缩比验收成功，均在首次申请 768 MiB 副本时按预期 OOM。[第九轮](#load-v100-gib)用户回传单卡 6 GiB 副本首次申请整块时报告 OOM | 验收成功 | 单卡原始规模及多卡缩比，原始规模并行见 LOAD-26A |
| [LOAD-26A](#load-v100-gib) | 并行原始规模 6 GiB 副本的首次分配失败 | 目标 rank 可用 4 GiB | 并行仅有缩比记录 | 未验收 | 核对故障 rank、阶段与组回收 |
| [LOAD-27](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#budget-uva-capacity) | 显存容不下整块权重时通过 UVA 直读计算 | 已接入锁页主机地址映射 | [第二轮](#load-v100-capacity)单卡及 TP4、[第六轮](#load-v100-multi)DP4、DP2×TP2、EP4 及[第八轮](#load-v100-pd-capacity) P/D 缩比验收成功，受限 UVA 映射直读、零复制，生成 exact。[第九轮](#load-v100-gib)用户回传单卡 6 GiB 权重映射直读，无 GPU 副本，生成 exact | 验收成功 | 单卡原始规模及多卡缩比，原始规模并行见 LOAD-27A，显式启用失败见 LOAD-21 |
| [LOAD-27A](#load-v100-gib) | 并行原始规模 6 GiB 权重的 UVA 直读 | 目标 rank 可用 4 GiB | 并行仅有缩比记录 | 未验收 | 核对映射地址、零复制及生成 |
| [LOAD-28](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#group-prefetch-pool) | 分组预取按步长预分配 GPU 缓冲槽 | 已接入固定的逐布局槽位 | [第二轮](#load-v100-capacity)单卡及 TP4、[第六轮](#load-v100-multi)DP4、DP2×TP2、EP4 及[第八轮](#load-v100-pd-capacity) P/D 缩比验收成功，双槽空闲建池成功、受限建池按预期 OOM。[第九轮](#load-v100-gib)用户回传单卡每槽 3 GiB，空闲建双槽，受限建池拒绝 | 验收成功 | 单卡原始规模及多卡缩比，原始规模并行见 LOAD-28A |
| [LOAD-28A](#load-v100-gib) | 并行原始规模 3 GiB 双槽建池 | 目标 rank 可用 4 GiB | 并行仅有缩比记录 | 未验收 | 核对空闲建池和目标 rank 受限拒绝 |
| [LOAD-29](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#group-prefetch-reuse) | 分组预取跨层、跨轮复用固定 GPU 槽位 | 已接入复制流和读写事件 | [第二轮](#load-v100-capacity)单卡及 TP4、[第六轮](#load-v100-multi)DP4、DP2×TP2、EP4 及[第八轮](#load-v100-pd-capacity) P/D 缩比验收成功，受限单槽地址、复制顺序及生成通过。[第九轮](#load-v100-gib)用户回传单卡 3 GiB 单槽两轮复用，连续块逐字节通过，整层生成 exact | 验收成功 | 单卡原始规模及多卡缩比，原始规模并行见 LOAD-29A |
| [LOAD-29A](#load-v100-gib) | 并行原始规模 3 GiB 单槽复用 | 目标 rank 可用 4 GiB | 并行仅有缩比记录 | 未验收 | 核对逐层地址、内容与计算输出 |
| [LOAD-30](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#paged-gpu-replacement) | 专家分页在 GPU 槽位已满时原址换入 | 已接入保留本轮专家与 LRU 复用 | [第四轮](#load-v100-paging)B/C 路由保留 B，仅 C 覆盖槽 0。B/A/D 路由淘汰更久未用的 B，地址和内容通过 | 验收成功 | 受限显存下两槽，单行 384 MiB |
| [LOAD-31](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#paged-gpu-hit) | 无磁盘分页的 GPU 专家命中 | 已接入 GPU 命中直接计算 | [第四轮](#load-v100-paging)仅路由 B 时从槽 1 读取，实际 Gate/Up 和 Down 指针、摘要、零 H2D 及生成通过 | 验收成功 | 计算时剩余显存不足一个完整专家 |
| [LOAD-32](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#paged-waves) | 同批命中的专家数超过 GPU 槽数时分轮计算 | 已接入按专家槽数分轮执行 | [第四轮](#load-v100-paging)A/B/C/A 在两槽内分轮，逐 Token 路由索引、计算槽和合并后生成通过 | 验收成功 | 单卡 top_k=1，含同一专家多次选中 |
| [LOAD-33](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#paged-host-hit) | 磁盘分页的 CPU 缓存命中 | 已接入 CPU 命中换入 | [第四轮](#load-v100-paging)C 命中 CPU 既有槽，零补读，复制源、目的、权重内容及生成均通过 | 验收成功 | 单卡普通路由、磁盘分页、两槽 |
| [LOAD-34](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#paged-host-replace) | 磁盘分页双未命中时按 LRU 复用 CPU 满槽 | 已接入按需补读及 CPU LRU | [第四轮](#load-v100-paging)先选 C、D 再选 E。E 读入 C 原槽后上传，保留 D，再选 E 无补读或 H2D | 验收成功 | CPU 和 GPU 各两槽，逐步对照地址与完整内容 |
| [LOAD-35](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#batch-weight-reuse) | 普通 copy 与分组预取在同一批内共用稠密层 GPU 权重副本 | 单卡稠密 Qwen3 批量 Eager 已接入 | [用户回传](#load-v100-batch-retry) Qwen3-0.6B，生成与搬运复测 12/12，目标权重 12 MiB | 验收成功 | 限 V100 功能计划的批内复用，清单中 1 GiB 权重规模见 LOAD-35A |
| [LOAD-35A](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#batch-weight-reuse) | 批内复用清单中的 1 GiB 单张量规模 | 沿用单卡线程 Eager | [第八轮](#load-v100-pd-capacity)用户回传复测 12/12，54 条生成 exact | 验收成功 | copy 与预取各自实测 Decode 1/8 GiB、Prefill 1/4 GiB |
| [LOAD-36](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#weight-transfer-speed) | 加速 CPU 权重读取与 GPU 权重卸载 | 待讨论 | 未验证 | 未验收 | 明确哪些 GPU 副本可直接释放、哪些权重需回传，讨论如何减少传输量和计算等待，按 Prefill、Decode 比较收益 |
| [LOAD-V01](#load-v100-first) | V100 初始化检查器与进程 worker 构建 | C++ / CUDA，CUDA 12.6、SM70 | 用户回传构建成功，worker 加载 CUDA 12 版 NCCL | 验收成功 | 推理阶段构建见 LOAD-V04 |
| [LOAD-V02](#load-v100-first) | CPU 卸载命令行配置校验 | Python 正式解析器 | 用户回传首轮总退出码 0，按串行命令确认 23 项通过 | 验收成功 | 仅涵盖参数解析及拒绝逻辑 |
| [LOAD-V03](#load-v100-first) | V100 单卡稠密 Qwen3 初始化放置回归 | 进程后端，FP16 双分片小模型 | 用户回传 GPU 0 汇总 PASS，9/9，总退出码 0 | 验收成功 | 四卡放置见 LOAD-06 |
| [LOAD-V04](#load-v100-tp4) | V100 进程 TP 和 MoE 生成器构建 | C++ / CUDA | 用户回传两个生成器均链接成功 | 验收成功 | 仅涵盖构建 |
| [LOAD-V05](#load-v100-tp4) | V100 进程 Eager 卸载回归 | 小型 Qwen3 和 Qwen2 MoE | 用户回传原始 23/25，TP4 两项按 rank 复核 2/2，合计 25/25 | 验收成功 | 仅计本组 25 项，复核不重复计数 |
| [LOAD-V06](#load-v100-tp4) | 多 rank 预取事件解析 | Python 按记录识别 rank、槽号和地址 | 本地合成日志 34/34，复现原报告两条错序，22 项错误输入均被拒绝 | 验收成功 | 只覆盖解析器，GPU 结果见 LOAD-V05 |
| [LOAD-V07](#load-v100-dp) | V100 普通 DP 测试的 Python 分词依赖 | 测试脚本生成本地词表和小模型 | 用户回传 `tokenizers` 0.22.1 和 `transformers` 4.57.3 导入成功，DP 测试通过 | 验收成功 | 依赖放在 `/workspace/v100-setup/dp-deps/lib` |
| [LOAD-V08](#load-v100-dp) | V100 普通 DP 与混合 DP/TP 卸载回归 | DP4、DP2×TP2 各测基线、copy、UVA、预取 | 用户回传汇总 PASS，8/8，退出码 0 | 验收成功 | 限合成稠密模型，额外初始化取证见 LOAD-07 |
| [LOAD-V09](#load-v100-model) | V100 批内复用测试的 Qwen3-0.6B 模型准备 | 官方未量化权重、分词器及配置 | 用户回传 7/7 文件校验通过，权重和分词器已补齐标准文件名 | 验收成功 | 仅涵盖模型准备，真实模型生成与批内复用见 LOAD-35 |
| [LOAD-V10](#load-v100-batch) | V100 线程推理库构建及加载 | C++ / CUDA，SM70 | 用户回传首轮编译通过，两个 Python 入口加载同一 CUDA 库，[复测](#load-v100-batch-retry)增量构建及加载检查通过 | 验收成功 | 生成与搬运复测见 LOAD-V14 |
| [LOAD-V11](#load-v100-batch-retry) | 线程全显存基线返回完整 logits 时的零温度贪心选择 | C++ 全词表采样已修改 | 用户回传复测 12/12，包含 4 个基线的逐步贪心校验 | 验收成功 | 限该模型与本组输入，首轮失败证据[保留](#load-v100-batch) |
| [LOAD-V12](#load-v100-batch) | 单卡批内复用的目标权重搬运量 | copy 与分组预取各 4 种形状 | 用户回传原日志复核 8/8，字节数与前向次数均匹配 | 验收成功 | 仅计目标权重，不计为 8 个完整用例通过 |
| [LOAD-V13](#load-v100-batch) | 批内复用报告区分基线失效、生成异常、搬运失败 | Python 分开取证，失败返回非零 | 本地合成报告逻辑检查 36/36 | 验收成功 | 仅检查报告逻辑，不计入 91 项服务器用例 |
| [LOAD-V14](#load-v100-batch-retry) | V100 真实模型单卡批内复用回归 | Qwen3-0.6B，FP16，线程 Eager | 用户回传汇总 PASS，12/12，退出码 0 | 验收成功 | 全显存、copy、预取各 4 项，首轮与复测不重复计数 |
| [LOAD-V15](../docs/cpu_offload/V100_TEST_PLAN.md#现有脚本与执行顺序) | 4 × V100 首轮功能测试计划 | 7 组运行，按用例去重 | 用户回传累计 **91/91 通过**，参数 23、初始化 18、TP/EP 等推理 25、DP 8、批内复用 12、[PD 启动隔离 5](#load-v100-pd-retry) | 验收成功 | 按各阶段实际版本汇总，复核与复测不重复计数 |
| [LOAD-V16](#load-v100-pd) | V100 进程 PD 扩展构建及加载 | C++ / CUDA，SM70 | 用户回传 worker、生成器及 PD 扩展构建通过，Python 实际加载指定构建目录的扩展 | 验收成功 | 仅涵盖构建与加载 |
| [LOAD-V17](#load-v100-pd) | PD 启动健康探测 | Python 使用正式控制客户端 | 本地 P/D 回环 HTTP 接口及错误分支通过 | 验收成功 | 仅限探测逻辑，未在本地启动原生模型 |
| [LOAD-V18](#load-v100-pd) | 进程会话启动和卸载的 KV 页池校验 | Python 区分预留容量与页面占用 | 本地合成状态复现旧错误，空池就绪、占用拒绝和卸载残留检查通过 | 验收成功 | 仅限状态校验，V100 专家分页见 LOAD-15、19 |
| [LOAD-V19](#load-v100-capacity) | 第二轮单卡显存边界 | 正式进程 Eager，合成 FP16 Qwen3 | 用户回传模块 5/5、预取复测 5/5，共 **10/10** | 验收成功 | 仅限第二轮缩比配置 |
| [LOAD-V20](#load-v100-capacity) | 第二轮 TP4 显存边界 | 正式进程 Eager，仅 rank 0 限制显存 | 用户回传模块 5/5、预取复测 5/5，共 **10/10** | 验收成功 | 仅限第二轮缩比配置，复测不重复计数 |
| [LOAD-V21](#load-v100-real) | 第三轮 Qwen3-4B 模型准备 | 原版三分片和 tokenizer | 用户回传迁移或下载命令退出 0，文件校验通过 | 验收成功 | 目录 `/home/models/Qwen3-4B/` |
| [LOAD-V22](#load-v100-real) | 第三轮 Qwen3-4B 单卡推理 | 进程 FP16 Eager | 用户回传复测 **9/9**，18 条请求均 exact，四线程跨分片读取通过 | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V23](#load-v100-real) | 第三轮 Qwen3-4B TP4 推理 | 进程 FP16 Eager | 用户回传复测 **9/9**，18 条请求均 exact，逐 rank 证据通过 | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V24](#load-v100-real) | 预取负步长启动拒绝 | 正式配置解析 | 用户回传复测 **1/1**，负步长 -1 在读权重前被拒绝 | 验收成功 | 独立计 1 项 |
| [LOAD-V25](#load-v100-paging) | 第四轮分页配置拒绝 | Python 参数校验与双卡 worker | 用户回传 **15/15** | 验收成功 | 13 项配置校验，2 项双卡 worker 拒绝 |
| [LOAD-V26](#load-v100-paging) | 第四轮四层容量及缓存初始化 | 反序 FP16 权重、逐槽摘要和磁盘字节 | 用户回传 **21/21** | 验收成功 | 14 项生成，7 项预期拒绝 |
| [LOAD-V27](#load-v100-paging) | 第四轮磁盘换入与 CPU 淘汰 | 两层六专家定向路由 | 用户回传 **2/2** | 验收成功 | 含全显存对照，10 条生成记录 |
| [LOAD-V28](#load-v100-paging) | 第四轮受限显存下的 GPU 槽位复用 | 单层四专家，384 MiB 每行 | 用户回传 **7/7** | 验收成功 | 空闲 4 槽，受限 2 槽，含 KV 不足拒绝 |
| [LOAD-V29](#load-v100-limits) | 第五轮精确 1 GiB 行的显式预算 | 独立 C++ 预算程序 | 用户回传复测 **8/8** | 验收成功 | 精确行大小，独立验证容量计算 |
| [LOAD-V30](#load-v100-limits) | 第五轮自动预算和信息缺失 | C++ 读取隔离的主机和容器文件快照 | 用户回传复测 **11/11** | 验收成功 | 根组快照只读取一次，真实受限容器另验 |
| [LOAD-V31](#load-v100-limits) | 第五轮两层 8 行主机容量 | 单卡进程 Eager | 用户回传 **3/3** | 验收成功 | 两层 8 行含全显存对照 |
| [LOAD-V32](#load-v100-limits) | 第五轮 top_k=2 受限显存 | 单卡进程 Eager | 用户回传复测 **7/7**，6 条生成均 exact | 验收成功 | 空闲和双槽配置均通过，手动 K 后 KV 不足按预期拒绝 |
| [LOAD-V33](#load-v100-limits) | 第五轮大专家显式预算 | 四卡 EP 对照与单卡分页 | 用户回传 **9/9** | 验收成功 | 含 EP4 全显存基线，显式四档预算，专家行比 1 GiB 小 256 字节 |
| [LOAD-V34](#load-v100-limits) | 第五轮现场自动预算 | 单卡磁盘分页 | 用户回传 **1/1**，实际缓存每层 4 行 | 验收成功 | 本次容器剩余额度足以全驻留 |
| [LOAD-V35](#load-v100-multi) | 第六轮 DP4 权重放置 | 逐分片内容、预算筛选与实际读写 | 用户回传 **6/6** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V36](#load-v100-multi) | 第六轮 DP4 模块显存边界 | copy 副本 OOM 与 UVA 直读 | 用户回传 **5/5** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V37](#load-v100-multi) | 第六轮 DP4 预取池显存边界 | 双槽 OOM 与单槽复用 | 用户回传 **5/5** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V38](#load-v100-multi) | 第六轮 DP2×TP2 权重放置 | 逐分片内容、预算筛选与实际读写 | 用户回传 **6/6** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V39](#load-v100-multi) | 第六轮 DP2×TP2 模块显存边界 | copy 副本 OOM 与 UVA 直读 | 用户回传 **5/5** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V40](#load-v100-multi) | 第六轮 DP2×TP2 预取池显存边界 | 双槽 OOM 与单槽复用 | 用户回传 **5/5** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V41](#load-v100-multi) | 第六轮 Attention DP4×EP4 权重放置 | 逐分片内容、预算筛选与实际读写 | 用户回传 **6/6** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V42](#load-v100-multi) | 第六轮 Attention DP4×EP4 模块显存边界 | copy 副本 OOM 与 UVA 直读 | 用户回传 **5/5** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V43](#load-v100-multi) | 第六轮 Attention DP4×EP4 预取池显存边界 | 双槽 OOM 与单槽复用 | 用户回传 **5/5** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V44](#load-v100-pd-forward) | 第七轮 全显存 P/D 基线 | D 单卡与双卡 | 用户回传 **4/4** | 验收成功 | Pull 与 Push 各 2 项 |
| [LOAD-V45](#load-v100-pd-forward) | 第七轮 分组预取 | 仅 P 或仅 D 开启 | 用户回传 **4/4** | 验收成功 | Pull 与 Push 各 2 项 |
| [LOAD-V46](#load-v100-pd-forward) | 第七轮 两端独立策略 | P 仅专家，D 仅第 3 层 | 用户回传 **2/2** | 验收成功 | Pull 与 Push 各 1 项 |
| [LOAD-V47](#load-v100-pd-forward) | 第七轮 显式 copy | P 与 D 分开核对副本 | 用户回传 **4/4** | 验收成功 | Pull 与 Push 各 2 项 |
| [LOAD-V48](#load-v100-pd-forward) | 第七轮 显式 UVA | P 与 D 分开核对映射直读 | 用户回传 **4/4** | 验收成功 | Pull 与 Push 各 2 项 |
| [LOAD-V49](#load-v100-pd-forward) | 第七轮 专家分页 | P 分页时 D 单卡或双卡，D 分页时单卡 | 用户回传 **6/6** | 验收成功 | Pull 与 Push 各 3 项 |
| [LOAD-V50](#load-v100-pd-capacity) | 第八轮 线程全显存基线 | 两层 FP16 Qwen3 | 用户回传复测 **4/4** | 验收成功 | 四种输入的生成自检 |
| [LOAD-V51](#load-v100-pd-capacity) | 第八轮 线程 copy 批内复用 | 1 GiB 融合权重 | 用户回传复测 **4/4** | 验收成功 | 核对 1、8、1、4 GiB |
| [LOAD-V52](#load-v100-pd-capacity) | 第八轮 线程预取批内复用 | 两层交替复用同址单槽 | 用户回传复测 **4/4** | 验收成功 | 核对 1、8、1、4 GiB |
| [LOAD-V53](#load-v100-pd-capacity) | 第八轮 P/D 全显存基线 | 两种模型 × 两个方向 | 用户回传复测 **4/4** | 验收成功 | 生成、权重摘要及 KV 交接 |
| [LOAD-V54](#load-v100-pd-capacity) | 第八轮 P/D 空闲 copy | P 与 D 分开校准 | 用户回传复测 **4/4** | 验收成功 | 核对首次及逐步复制 |
| [LOAD-V55](#load-v100-pd-capacity) | 第八轮 P/D 受限 copy | 目标 768 MiB | 用户回传复测 **4/4** | 验收成功 | 首次申请副本时 OOM |
| [LOAD-V56](#load-v100-pd-capacity) | 第八轮 P/D 空闲 UVA | P 与 D 分开校准 | 用户回传复测 **4/4** | 验收成功 | 核对映射地址与读取 |
| [LOAD-V57](#load-v100-pd-capacity) | 第八轮 P/D 受限 UVA | 可用显存小于目标副本 | 用户回传复测 **4/4** | 验收成功 | 映射直读与生成 |
| [LOAD-V58](#load-v100-pd-capacity) | 第八轮 P/D 空闲双槽 | P 与 D 分开校准 | 用户回传复测 **4/4** | 验收成功 | 两槽分配与生成 |
| [LOAD-V59](#load-v100-pd-capacity) | 第八轮 P/D 受限双槽 | 可用显存仅够单槽 | 用户回传复测 **4/4** | 验收成功 | 初始化建池时 OOM |
| [LOAD-V60](#load-v100-pd-capacity) | 第八轮 P/D 空闲单槽 | P 与 D 分开校准 | 用户回传复测 **4/4** | 验收成功 | 两层交替读取与生成 |
| [LOAD-V61](#load-v100-pd-capacity) | 第八轮 P/D 受限单槽 | 可用显存仅够单槽 | 用户回传复测 **4/4** | 验收成功 | 同一槽位交替读取与生成 |
| [LOAD-V62](#load-v100-gib) | 第九轮 命令行上限拒绝 | 零、负数及 uint64 溢出 | 用户回传 **3/3** | 验收成功 | 启动 worker 前拒绝 |
| [LOAD-V63](#load-v100-gib) | 第九轮 源张量读取上限 | 默认 1 GiB 和 6 GiB 少一字节 | 用户回传 **2/2** | 验收成功 | 加载期拒绝，不读权重，不生成 |
| [LOAD-V64](#load-v100-gib) | 第九轮 进程全显存基线 | 两种合成 FP16 Qwen3 | 用户回传 **2/2** | 验收成功 | 权重摘要及生成自检 |
| [LOAD-V65](#load-v100-gib) | 第九轮 空闲 copy | 6 GiB 融合权重 | 用户回传 **1/1** | 验收成功 | 逐次申请、复制、计算及生成对照 |
| [LOAD-V66](#load-v100-gib) | 第九轮 受限 copy | 6 GiB 副本对 4 GiB 余量 | 用户回传 **1/1** | 验收成功 | 首次申请整块副本时报 OOM |
| [LOAD-V67](#load-v100-gib) | 第九轮 UVA 直读 | 空闲和受限各一次 | 用户回传 **2/2** | 验收成功 | 映射同址、无副本、生成对照 |
| [LOAD-V68](#load-v100-gib) | 第九轮 整层双槽建池 | 每层合计 3 GiB | 用户回传 **2/2** | 验收成功 | 空闲生成，受限建池 OOM |
| [LOAD-V69](#load-v100-gib) | 第九轮 整层单槽复用 | 每层合计 3 GiB | 用户回传 **2/2** | 验收成功 | 空闲和受限均检查地址、顺序及生成 |
| [LOAD-V70](#load-v100-gib) | 第九轮 连续双槽建池 | 第 3、7 层各一块 3 GiB 权重 | 用户回传 **2/2** | 验收成功 | 空闲检查两槽内容和计算，受限建池 OOM |
| [LOAD-V71](#load-v100-gib) | 第九轮 连续单槽复用 | 第 3、7 层跨两轮同址复用 | 用户回传 **2/2** | 验收成功 | 空闲和受限均逐字节检查并核对矩阵输出 |

<a id="load-v100-gib"></a>

**2026-12-13，第九轮单卡原始容量。** 用户回传 V100 服务器 `3859b120b668754172c74487cdc9adb90c23daa1`，
[第九轮测试计划](../docs/cpu_offload/V100_TEST_PLAN.md#第九轮单卡大张量)共 **19/19**，退出码 0。
报告为 `test/distributed/results/20261213T042416Z_offload_round9_6a15a7e3/20261213T042424Z_offload_gib_c1ff5ba0/summary.json`。
仅使用逻辑卡 0，固定种子合成 FP16 Qwen3。六个受限用例均实测 4295229440 字节可用，约 4 GiB。

- 上限拒绝 5 项。零、负数及溢出在启动前拒绝。默认上限和比 6 GiB 少一字节的上限在加载阶段拒绝。
- 正式 Eager 生成入口 10 项。8 条生成均为 exact，含 2 条全显存基线自检和 6 条卸载对照。
  另 2 项分别在申请 6442450944 字节 copy 副本和建立两个整层槽时按预期 OOM，未生成 Token，worker 已回收。
  受限 UVA 直读没有创建 GPU 权重副本。每层合计 3221225472 字节的单槽在两层间交替使用，完成生成。
- 独立连续槽 4 项。第 3、7 层各一块连续 3 GiB 权重。受限双槽在建池时按预期 OOM。
  空闲双槽、空闲单槽、受限单槽各跑两轮，分别读回并逐字节核对 12 GiB。
  每项 786432 个 FP32 输出均为 PASS，超差元素数均为 0。此组未计入生成对照。

九轮按各自实测版本累计 **353 项通过**（91 + 20 + 19 + 45 + 39 + 48 + 24 + 48 + 19），不重复计入复测或请求数。
并行缩比记录分别见[第二轮](#load-v100-capacity)、[第六轮](#load-v100-multi)和[第八轮](#load-v100-pd-capacity)。
LOAD-26A～29A 单列相同字节数下的并行范围。显式 UVA 映射失败、真实受限容器和前置哈希路由分别见 LOAD-21、25B、25C。

<a id="load-v100-pd-capacity"></a>

**2026-12-13，第八轮服务器复测。** 用户回传四卡 V100 服务器 `4dc00bd53d0afe1f028279ce788b16e1be4a19c6`，
两个脚本共 **48/48**，退出码 0。复测目录为 `test/distributed/results/20261213T034725Z_offload_round8_retry_d24cd811`。

- 单卡线程报告 `20261213T034729Z_offload_batch_ab185980/summary.json` 为 **12/12**，含 4 项全显存基线。
  54 条生成均为 exact。copy 和单槽预取分别实测第 0 层 Gate/Up 权重的消费量。
  8 请求 Decode 合批 1073741824 字节、串行 8589934592 字节。1024 Token Prefill 整块 1073741824 字节、
  四块 4294967296 字节。每份目标权重恰为 1 GiB，保留空 EOS 列表。
- P/D 报告 `20261213T034936Z_offload_pd_capacity_8fa75985/summary.json` 为 **36/36**，Pull、Push 各 18 项。
  28 条生成均为 exact，包含 4 项全显存基线。单 KV 头传输 1024、2048 字节各 14 次。
  另外 8 项为预期 OOM，未产生 Token。两组共 82 条生成记录，含 22 条基线自检及 60 条卸载对照。
- 模块受限时首个实测值为 604241920 字节，放不下 805306368 字节副本。4 项 UVA 直读通过。
  4 项 copy 均在整块副本申请时失败，HTTP 503，故障服务在途请求数归零，服务退出且 worker 已回收。
- 预取按新配置复测。实测建池前 2214854656 字节，每槽 1213219072 字节，单槽可用，双槽需 2426438144 字节。
  4 项单槽复用与生成通过，4 项双槽按预期在建池前拒绝。旧配置下 D 端的 KV OOM 证据保留，未在原压力点复验。

八轮按各自实际版本累计 **334 项通过**（91 + 20 + 19 + 45 + 39 + 48 + 24 + 48），复测与逐请求对照不重复计数。
LOAD-26～29 的缩比功能已覆盖 P/D 两端，单卡原始容量见[第九轮](#load-v100-gib)。

**2026-12-13，第八轮首跑。** 用户回传服务器 `cd72ef81` 四卡空闲、磁盘可用 22 GiB。
按[第八轮方案](../docs/cpu_offload/V100_TEST_PLAN.md#第八轮-pd-显存压力与批内复用)串行执行线程 12 项和 P/D 36 项。
用户回传服务器 `b8e90e355f0d71f61d9109e0b2415671a5600e7c` 首跑 **31/48**，退出码 1。
原始目录为 `test/distributed/results/20261213T025728Z_offload_round8_c87b2189`。

- `20261213T025734Z_offload_batch_73cba905` 为 1/12，出现段错误、CUDA 700 和无效输出。
  空 EOS 列表让单值编号缺少初始化，旧掩码缺少下标检查。保留原模型配置复测。
- `20261213T025931Z_offload_pd_capacity_d1617544` 为 30/36，26 条生成 exact。
  4 条 copy 预期 OOM 均命中 805306368 字节副本申请失败，但服务在进程组回收后仍向其发送结束指令，关闭超时。
  2 条 D 端单槽用例建池后出现 FT paged cache OOM，建池前实测 1107558400 字节，每槽 609239296 字节。
  复测扩大预取权重与显存预算，仍要求只能容纳一个槽。原始 6 GiB 副本与 3 GiB 单槽另验。

<a id="load-v100-pd-forward"></a>

**2026-12-13，第七轮服务器验收。** 用户回传四卡 V100 的 P2P 读写检查通过。
服务器从 `3b9acf1d` 更新到 `cd72ef81ba12a60ef91a809e8a62b52b2ad226bb`，按[第七轮方案](../docs/cpu_offload/V100_TEST_PLAN.md#第七轮-pd-分离推理)
运行正式 P/D 服务，汇总 **PASS 24/24**，退出码 0。用户回传报告位置为
`test/distributed/results/20261213T023902Z_offload_round7_3d2feed3/20261213T023906Z_offload_pd_forward_e1dd01dc/summary.json`。

- Pull 和 Push 各 12 项，每个方向 P TP1 → D TP1 通过 10 项，P TP1 → D TP2 通过 2 项。
  核对两端每个 rank 的 135 个本地张量位置与内容，包含仅 P 分页、仅 D 分组和 P 筛选专家且 D 分组三种启动配置。
- 48 条请求均为 exact，含 8 条全显存基线自检及 40 条卸载对照。每条请求生成 4 个 Token，
  检查 D 端原生候选、实际前向读取、交接 ID、物理设备、KV 头范围和释放。各服务的 worker 回收检查通过。
- 每个提示 Token 对应 6 层 × 2 份 K/V × 1 个 KV 头 × 4 个 FP16 元素，共 96 字节。
  4、6 Token 提示在 D 单卡分别传输 384、576 字节，各 20 次。D 双卡复制同一个 KV 头，
  分别传输 768、1152 字节，各 4 次。

七轮按各自实际版本累计 262 + 24 = **286 项通过**，请求数量和复测不重复计入。
第七轮覆盖 LOAD-14、17A、22 的 P/D 功能。P/D 显存压力见[第八轮](#load-v100-pd-capacity)，原始张量规模、UVA 启动拒绝与性能另验。

<a id="load-v100-multi"></a>

**2026-12-13，第六轮服务器验收。** 用户回传四张 V100 各空闲 16145 MiB，磁盘余量 29 GB。
服务器从 `ec7db5a3` 更新至 `3b9acf1d0076299b6dcc6d8e538b3da3bf9e1619`，按[第六轮方案](../docs/cpu_offload/V100_TEST_PLAN.md#第六轮四卡副本和显存边界)
执行，汇总 **PASS 48/48**，退出码 0。用户回传报告位置为
`test/distributed/results/20261213T020841Z_offload_round6_c5c1909e/20261213T020848Z_offload_multi_2ca4d00b/summary.json`。

- DP4、DP2×TP2、Attention DP4×EP4 各 16 项，分别为权重放置 6 项、模块显存边界 5 项、预取池显存边界 5 项。
  小模型按实际存储逐字节核对，EP 每层本地专家分别为 0/4/8、1/5/9、2/6/10、3/7/11。大模型采用同拓扑全显存分片摘要对照。
- 42 项完成生成，140 条请求均为 exact，含 30 条基线自检和 110 条卸载对照。
  6 项为预期 OOM，每种拓扑各有一次 copy 副本分配失败、一次预取双槽建池失败。
- 只限制逻辑 GPU 0。三种拓扑的 copy 与 UVA 均实测可用 604241920 字节，低于 768 MiB 整块副本。
  双槽和单槽建池前均有 1107558400 字节可用，单槽跨层、跨轮复用成功。未改变容器内存限制。

六轮按各自实际版本累计 91 + 20 + 19 + 45 + 39 + 48 = **262 项通过**，复测不重复计入。
本轮覆盖 LOAD-07、08 和 LOAD-14、22、26～29 的 DP 与 EP 范围。P/D 分端前向和原始规模仍按主表单独验收。

<a id="load-v100-limits"></a>

**2026-12-13，第五轮准备。** 用户回传服务器 `fc7d9d1a`，四卡各空闲 16145 MiB，磁盘余量 45 GB。
cgroup v2 只读，内存上限 91630862336 字节。按[第五轮方案](../docs/cpu_offload/V100_TEST_PLAN.md#第五轮专家分页容量边界)
分别记录精确预算计算、真实模型和容器现场读数。14/16 GiB 边界用隔离文件快照，未修改服务器限制。

**用户回传初测 cacc2138。** 服务器报告目录
`20261213T013335Z_offload_round5_c9a38331/20261213T013354Z_offload_limits_5dea878d/`。
36/39，退出码 1。预算 19/19，小模型 3/3，大专家 10/10，受限显存组 4/7，已完成的 11 条生成均为 exact。
大专家显式 16 GiB 每层 4 行，磁盘开启时 10 和 8 GiB 每层 2 行，4 GiB 不能保留两个 GPU 槽。
现场自动模式读取主机可用量 97916239872 字节，容器剩余 51879542784 字节，足以全驻留。
根组路径带尾斜杠导致同一容器读数出现两次，改为根组只读取一次，使用隔离根组和子组快照检查读取次数。

默认、显式 auto 和手动 K=2 三个受限正例已就绪，执行时 GPU 0 OOM。空闲卡从 15728902144 降到
13382189056 字节，减去非分页权重 4530176 字节、4 个 384 MiB 专家槽和 384 MiB KV 后，
其他显存开销为 328916992 字节，超过初测预留的 256 MiB。复测按空闲卡测量值校准。
独立负例在建好双槽后申请 402653184 字节 KV 时失败，符合预期。原报告保留。

**2026-12-13，用户回传复测 ec7db5a3。** 服务器报告目录
`20261213T015056Z_offload_limits_retry_f21c97f8/20261213T015102Z_offload_limits_aad31fa9/`。
预算组 19/19，显存组 7/7，汇总 PASS 26/26，退出码 0。根组快照只记录一次，
上限 18253611008 字节、已用 1073741824 字节，可用 16 GiB。真实容器限额未改动。
显存组空闲卡自动和手动均建 4 槽。按实测校准后，前向余量为 369098752 字节（352 MiB），
三个受限正例在容量检查时均有 1583611904 字节可用，扣除非分页权重和 KV 后只能放两个专家。
负例仍保持原条件，1046740992 字节可用时建好两个槽再按预期报 KV 分配失败。
本次更正测试预留量，未验证原先 256 MiB 余量下可完成前向。

按组采用复测 26 项和初测未重跑的小模型 3 项、大专家 10 项，合计 **39/39**。
19 项为独立预算计算，20 项为模型流程，含 6 项预期拒绝。14 条生成记录均为 exact，
包含 3 条全显存基线自检和 11 条分页对照。大模型使用四卡 EP 全显存对照，小模型和显存组使用单卡对照。
五轮按各自实际版本累计 91 + 20 + 19 + 45 + 39 = 214 项，复测不重复计入。

<a id="load-v100-paging"></a>

**2026-12-13，第四轮准备。** 用户回传服务器 `deffb46b`，四张 V100 各空闲 16145 MiB，
容器内存上限 91630862336 字节，结果盘余量 45 GB。[第四轮方案](../docs/cpu_offload/V100_TEST_PLAN.md#第四轮单卡专家分页)
使用单卡合成 Qwen2 MoE。离线检查用例展开、夹具、配置和合成事件，未在本地编译。

**2026-12-13，用户回传第四轮 fc7d9d1a。** 服务器报告目录
`20261213T011150Z_offload_round4_d961dd9b/20261213T011210Z_offload_paging_fb277f63/`。
汇总 PASS 45/45，退出码 0。22 个生成用例和 23 个预期拒绝用例。52 条生成记录均为 exact，
其中全显存基线自检 12 条，分页与同形状基线对照 40 条。四轮按各自运行版本累计
91 + 20 + 19 + 45 = 175 项，复测不重复计入。各项范围以主表为准。

GPU 0 容量检查时，非分页权重 4530176 字节，单个专家 402653184 字节，KV 预留 134217728 字节。
空闲时可用 15728902144 字节，auto 建 4 槽。受限时可用 1281622016 字节，
扣除非分页权重后足够 3 槽，再扣除 KV 仅够 2 槽。默认和显式 auto、手动 K=2 及 LRU 用例均为 2 槽。
可用 476315648 字节时，放下最小单槽后不足以预留 KV，按预期在读取权重前拒绝。
本轮同步读回只验证功能，未测性能。

<a id="load-v100-real"></a>

**2026-12-12，第三轮模型准备。** 用户回传服务器 `f39dccac`，`/home/models/Qwen3-4B/`
占用 7.6G，三个权重分片和 tokenizer 通过校验，四张 V100 当时均空闲。
[第三轮方案](../docs/cpu_offload/V100_TEST_PLAN.md#第三轮真实稠密模型) 使用 36 层真实稠密权重。
本地离线核对参数、分片形状、合成事件及拒绝分支，28/28 通过，未在本地编译。

**用户回传初测 ea113999。** 结果在
`20261212T154130Z_offload_round3_f396f331/20261212T154132Z_offload_real_a6337722/`。
18/19，退出码 1，36 条请求均为 exact。单卡显式 copy 四线程的 399 次读取来自 3 个分片，
同文件重叠 77 对，跨文件重叠 0 对。串行清单、权重摘要、搬运和生成已通过。
并发派发改为按源文件轮转后，保留同一判据，在服务器增量编译后复测 19 项。

**2026-12-12，用户回传复测 82d32501。** 服务器报告目录
`20261212T155405Z_offload_real_retry_e659badf/20261212T155428Z_offload_real_721ec19e/`。
汇总 PASS 19/19，退出码 0。18 个推理用例含 2 个全显存基线，每项用中英文请求各 1 条，
共 36 条均为 exact。另 1 项为负步长拒绝。单卡显式 copy 记录 4 个线程、399 次读取，
其中分片 3 的读取区间为 [3652386202646322, 3652386213338300) ns，
另一线程读取分片 2 的区间为 [3652386206867844, 3652386217663471) ns，
交集 6470456 ns。以上按用户回传的进程读取时间统计，不代表物理磁盘带宽或加速比。

<a id="load-v100-capacity"></a>

**2026-12-12，第二轮显存边界。** [第二轮方案](../docs/cpu_offload/V100_TEST_PLAN.md#第二轮显存边界)
独立于首轮 91 项。每种拓扑先跑两种形状的全显存及卸载对照，再按同配置实测余量施压。
本地仅检查 Python 夹具、参数和合成日志，34/34 通过，未在本地编译或运行 GPU。
用户回传 `a0c18f61` 初测 15/20，退出码 1，证据目录
`20261212T151333Z_offload_round2_b424e9a6/20261212T151338Z_offload_capacity_f8cfb10f/`。
单卡与 TP4 模块组共 10/10，受限时 rank 0 可用 537133056 字节，copy 触发预期 OOM，
UVA 生成 exact。单卡双槽受限时可用 535035904 字节，按预期拒绝。单槽已建池，
前向报 FT paged cache CUDA OOM。TP4 两个空闲对照生成 exact，但共享 stderr 在第 128 字节
拆开指针，两项受限测试缺少标定。原报告保留。调整建池目标并集中写入日志后，仅复测两组预取。

**2026-12-12，用户回传预取复测。** 服务器版本 `a0ef707a`，预取 10/10，退出码 0。
建池前目标余量由 512 MiB 调至 608 MiB，为建池后的常驻权重、分页缓存及工作区留出空间。
TP4 的空闲双槽及单槽对照可用 16118972416 字节，受限两项均为 635699200 字节。
双槽在建池阶段按预期拒绝，单槽跨层及跨轮使用相同地址并通过生成对照。
按拓扑和配置汇总，模块沿用 `a0c18f61` 的 10 项，预取采用此次复测的 10 项。
合计 20/20，未重测最初的 512 MiB 单槽压力点。后续扩展见第六、八、九轮。UVA 映射失败见 LOAD-21。

<a id="load-v100-first"></a>

**2026-12-12，V100 首轮服务器回传。** 用户在 C.65454449 上运行，根目录为
`test/distributed/results/20261212T131704Z_offload_first_e596ebe9/`，
单卡报告子目录为 `20261212T132253Z_offload_placement_7e9ca34e/`。
回传含 worker 构建完成、独立目录 NCCL 动态库路径、单卡放置汇总 PASS 及总退出码 0。
参数脚本先于构建执行，按遇错即停的命令和总退出码推定其通过。服务器 Git 提交及逐项 JSON 未随本次日志回传。

<a id="load-v100-tp4"></a>

**2026-12-12，V100 四卡服务器回传。** 用户在 C.65454449 上运行，提交 `bd185feabe66273c664fc40152a8aa5a9928d58a`，
根目录为 `test/distributed/results/20261212T133030Z_offload_tp4_3c7cf2cc/`。四卡 P2P 读写矩阵均显示 OK。
`20261212T133031Z_offload_placement_6c3583c6/` 初始化 9/9 通过。原推理报告
`20261212T133125Z_weight_offload_43bc22bf/` 为 23/25，总退出码 1。
两项在逐请求生成和各 rank 权重集合检查通过后，因 rank 0 的预取事件顺序判为失败。

用户回传的原日志中，`tp4_group1/native.stderr.log:497` 的第 7 层复制属于 rank 2，
第 1201、1273 行的结束事件属于 rank 1。`tp4_group2/native.stderr.log:536`、第 610 行的结束事件属于 rank 2。
旧检查器把同一行中其他 rank 的事件计入 rank 0。分开后四个 rank 的第 3、7 层均各有 6 次开始和结束。

用户另存的复核报告位于 `test/distributed/results/20261212T134217Z_offload_recheck_965c2ce7/`。
按 `rank-record-v2` 拆分同一行的独立记录，逐 rank 复核六轮预取顺序、槽号及地址，并核对原报告逐请求生成结果。
用户回传两项 PASS、退出码 0。复核只读取历史证据，原始失败报告保留。

本地以这些混排行和合成事件验证解析，记录在 `test/distributed/results/20261212T134126Z_offload_prefetch_static_263378d9/`，未运行 GPU 推理。

<a id="load-v100-dp"></a>

**2026-12-12，V100 普通 DP 首次准备。** 用户回传 `test/distributed/results/20261212T134902Z_offload_dp4_240d4075/`。
服务器已快进到 `master` 的 `c090b20cdc9512cdc271113444cddc8a06fe9e15`。
增量编译之前导入 `tokenizers` 报 `ModuleNotFoundError`，外层命令退出码 1，未产生 DP 用例结论。

**2026-12-12，V100 普通 DP 重试。** 用户回传 `test/distributed/results/20261212T135551Z_offload_dp_retry_896c3e5f/`。
服务端提交仍为 `c090b20cdc9512cdc271113444cddc8a06fe9e15`，分词依赖和增量构建均完成。
普通 DP 与混合 DP/TP 汇总 PASS，退出码 0。8 个用例使用自动生成的 8 层 Qwen3，独立于真实模型下载。

<a id="load-v100-model"></a>

**2026-12-12，Qwen3-0.6B 下载。** 同次运行的独立下载任务使用官方版本 `c1899de289a04d12100db370d81485cdf75e47ca`。
用户回传 7 个文件下载完成，但重定向后权重和分词器的文件名变为哈希值，按标准文件名校验时报文件不存在，下载任务退出码 1。
模型准备与 DP、真实模型推理分别统计。

**2026-12-12，用户回传就地复核。** 在 `/workspace/models/Qwen3-0.6B/` 复用原始下载内容。
权重和分词器的 SHA-256 均通过，其余 5 个文件的 Git blob ID 均匹配。
通过硬链接补齐标准文件名，原文件保留，模型目录内已记录版本。服务器主分支仍为 `c090b20c`，
构建配置为 CUDA、SM70、进程 TP 开启、PY_API 关闭。

<a id="load-v100-batch"></a>

**2026-12-12，V100 线程 Eager 批内复用首轮。** 用户回传 `c090b20c` 的
`test/distributed/results/20261212T140222Z_offload_batch12_4314858a/20261212T140747Z_offload_batch_89c31330/`。
线程 CUDA 库构建与加载检查通过。GPU 0 使用 Qwen3-0.6B、FP16、关闭前缀缓存和 CUDA Graph。
4 种形状各测全显存、copy、分组预取，12 项均报 `step=0: token is not a greedy maximum`，退出码 1。

用户复核原始输出，4 个全显存基线合计 34 步都返回 0，首个合批请求第 1 步最高分是 315。
copy 和分组预取共 68 步均选中本步最高分，但缺少有效的全显存生成对照。
旧版 C++ 全词表采样对零温度求倒数，正分数会同时变为正无穷。修复位置见
[fastllm.cpp:3612](../src/fastllm.cpp#L3612)。旧报告及原始 token 保留，须重新自由生成。

用户另以原搬运检查器复核 8 份日志。第 3 层 Gate/Up 权重每份 12,582,912 字节。
两种模式的 8 请求 Decode 合批各消费 1 份，逐请求各消费 8 份。1024-token Prefill 整块各消费 1 份，
分成 4 个 256-token 块各消费 4 份。对应 12、96、12、48 MiB。

本地 Python 合成检查目录为 `test/distributed/results/20261212T141606Z_offload_batch_static_cbc62363/`。
覆盖正常报告、基线无效、请求缺失、搬运与生成同时异常、候选等级接受和退出码。未本地编译或运行 GPU。

<a id="load-v100-batch-retry"></a>

**2026-12-12，V100 线程 Eager 批内复用复测。** 用户回传
`test/distributed/results/20261212T142157Z_offload_batch_retry_2e148dab/`。
更新主分支并增量构建后，CUDA 库检查通过，线程 Eager 批内权重复用汇总 PASS，退出码 0。
复测沿用 8 请求合批及逐条 Decode、1024-token Prefill 整块及四分块，分别运行全显存基线、copy 和分组预取。
汇总通过覆盖 4 个基线、8 个卸载对照及目标权重搬运校验。未回传逐请求接受等级，不推断全部 exact。
远端 `master` 的 `7ff51ab3` 与 `sk` 的 `5f552b30` 文件树相同。服务器此次具体提交以运行目录中的记录为准。

<a id="load-v100-pd"></a>

**2026-12-12，V100 PD 卸载启动首轮。** 用户回传 `7ff51ab321517e58d76bcab3d8122f41a63ece18` 的
`test/distributed/results/20261212T143028Z_offload_pd5_4dcd1acb/20261212T143030Z_offload_pd_b4aa37cd/`。
原生构建和扩展路径核对通过。全部 5 项在 P 端失败，退出码 1。每项 P 均有两条权重检查记录，D 均未启动。

- `p_paging`、`d_paging_tp2` 的 P 以退出码 1 结束，报 `invalid FT paged prefix cache resources/backend`。
  普通 TP 的专家分页会预建 KV 页池，旧会话把首次就绪当成卸载，要求预留容量也为零。新检查仍要求首次就绪时无页面占用和历史计数，卸载后容量归零。
- `d_group`、`independent_modes`、`d_missing_switch` 的 P 均已生成原生就绪记录。健康探测未带认证，旧脚本把 HTTP 错误一律重试，180 秒超时后服务退出码为 143。
  [正式接口 service.py:204](../tools/weaveinfer/pd/service.py#L204) 对未认证请求返回 401。已改为[带认证的健康探测 run_weight_offload_pd.py:49](../test/distributed/run_weight_offload_pd.py#L49)。

本地 `test/distributed/results/20261212T144506Z_offload_pd_static_43a60898/` 共 38 项 Python 检查通过。
使用正式 HTTP 处理器和模拟健康状态复现 401，分别核对 P、D 带认证请求。页池证据使用合成数据。
未本地编译或执行 GPU 推理。首轮失败报告保留，服务器复测记录见下方。

<a id="load-v100-pd-retry"></a>

**2026-12-12，V100 PD 卸载启动复测。** 用户回传服务器更新至 `origin/master` 的 `b5b317ad`，
P/D 独立权重放置汇总 PASS，原 5 项逐项 PASS，退出码 0。远端该合并提交与 `sk` 的 `005c41e4` 文件树相同。
本次回传未附复测目录名。按[原用例矩阵 run_weight_offload_pd.py:159](../test/distributed/run_weight_offload_pd.py#L159)核对范围如下。

- `p_paging`、`d_group`、`independent_modes` 核对两端就绪及模型标识一致。
  [逐 rank 校验 run_weight_offload_pd.py:35](../test/distributed/run_weight_offload_pd.py#L35)覆盖第 0 层专家 0 的 Down 权重和第 3 层 Attention 输出投影的放置、字节数与内容摘要。
- `d_missing_switch` 和 `d_paging_tp2` 分别验证 D 缺少总开关和 TP=2 开启专家分页时按预期拒绝。
  [拒绝检查 run_weight_offload_pd.py:119](../test/distributed/run_weight_offload_pd.py#L119)要求 D 非零退出、错误原因匹配，且无就绪、读权重或原生 worker 日志。

本组覆盖启动隔离。完整 P→D 请求生成、显存压力和性能测量均在本轮 91 项范围之外。

### 通用 KV 与实例路由

<a id="kv-discussion"></a>

**KV 分层缓存待讨论事项**

- [KV-05B 默认写入策略](#kv-05b) · [KV-07D2 DMA 区段合并后的 Auto 选择策略](#kv-07d2) · [KV-19B1 多进程 TP 回载重试失败后整组回退重算](#kv-19b1)
- 跨模块关联 [EP-14 进程推理的 2048 Token 上限](#ep-14)。讨论如何支持 [KV-19G17 进程版 8192 Token 长前缀动态回载](#kv-19g17)，长度限制的修改方案与验收仍由 Attention DP/EP 主表跟踪。

[KV 分层缓存批量验证顺序](#kv-batch-plan)

[设计方案](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md) · [分层缓存实施计划](../docs/kv_hierarchical_cache/IMPLEMENTATION_PLAN.md) · [KV 分层缓存测试方案](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md) · [功能](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#functional) · [模块性能](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#module) · [端到端性能](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#e2e) · [分布式兼容性](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#distributed) · [压力](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#stress) · [稳定性](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#stability)

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| [KV-01](#kv-01) | PD / 非 PD 共用淘汰、抢占与重算 | 部分实现（PD已接入；公共分页LRU已修复） | 公共页池CPU回归KV-01A及P侧压力LRU模型S11-06已通过；其余跨路径待验 | 部分验收 | 公共页管理器由C++实现LRU和引用保护，Python仅编排/报告；S11-06修复后PASS/exact，原FAIL保留；07输出FAIL，不扩大为完整抢占恢复或非PD模型验收 |
| [KV-01A](#kv-01a) | 公共分页管理器CPU回归（原5项＋3项LRU） | 已实现（正式C++页管理器；Python编排/报告） | 已通过（2026-11-30用户回传132543Z页池退出码0、8/8 PASS；非代理运行） | 验收成功 | 覆盖完整页/内容、位置隔离、多池前缀、活动清理、淘汰及LRU冷尾页/复用观测/受保护后代；不替代GPU、S11-06～08或完整跨路径验收 |
| [KV-02](#kv-02) | Attention DP/EP 复用普通进程 TP 的分页 Attention | 已接入 | 2026-12-17 用户回传 C.66392519 专项 45/45 PASS，退出码 0 | 验收成功 | EP 1/2/4 的 Prefill、Decode 分页路径已核对。普通 TP 回归见 KV-02J，真实模型生成见 KV-02A |
| [KV-02A](#kv-02a) | Attention DP/EP 分页 KV 生成准确性 | 已适配 | 2026-12-17 用户回传四卡实模 38/38 PASS，退出码 0 | 验收成功 | 34 次生成与 HF Eager 逐 Token 一致，4 项执行检查通过，限本轮 4 条输入 |
| [KV-02A1](#kv-02a1) | C.66392519 的 Qwen1.5-MoE-A2.7B-Chat 模型文件 | 已下载 | 2026-12-17 用户回传 MOE MODEL PASS 15/15，退出码 0 | 验收成功 | 8 个权重分片和 7 个配置、分词器及索引文件，分片集合一致 |
| [KV-02A2](#kv-02a2) | 四卡 Hugging Face Eager 独立生成参考 | 已有入口 | 2026-12-17 用户回传 KV-02A 完整对照通过，退出码 0 | 验收成功 | 4 条 FP16 参考生成和四卡放置为对照前置检查，不重复计入 38 项 |
| [KV-02B](#kv-02b) | 分页迁移的 Python 入口与协议模拟回归 | 已实现 | 本地 8 组 95/95 PASS | 验收成功 | 2026-12-17 代理运行，限 Python 模拟和报告逻辑 |
| [KV-02C](#kv-02c) | 进程后端服务器构建 | 已构建 | 2026-12-17 用户回传 C.66392519 增量构建 BUILD PASS，退出码 0 | 验收成功 | 原目录保留 SM70 产物，GPU 分页路径及生成另验 |
| [KV-02C1](#kv-02c1) | C.66392519 四卡 V100 拓扑与 P2P 能力 | 已采集 | 2026-12-17 用户回传 12 个有向组合读、写均 OK | 验收成功 | 仅覆盖设备与拓扑快照，实际传输另验 |
| [KV-02C2](#kv-02c2) | C.66392519 的 SM70 构建环境 | 已配置独立 CUDA 12.6、NCCL cu12 和 pybind11 | 2026-12-17 用户回传 V100 ENV PASS，退出码 0 | 验收成功 | nvcc 12.6.85 支持 sm_70，运行库从独立目录加载。进程后端构建另见 KV-02C |
| [KV-02D](#kv-02d) | 副本页池容量与生命周期 | 已接入 | 2026-12-17 用户回传专项通过 | 验收成功 | 默认 16 页，显式 2/32 页，超长拒绝、继续生成、结束和卸载 |
| [KV-02E](#kv-02e) | 各副本独立复用整页 | 已接入 | 2026-12-17 用户回传前缀场景 42/42 PASS | 验收成功 | 页边界、末 Token 重算、冷/热和清理，分叉共享 150 Token 时复用 128 |
| [KV-02E1](#kv-02e1) | 副本前缀位置隔离 | 已接入 | 2026-12-17 用户回传 ROPE PASS 16/16，全部 exact，退出码 0 | 验收成功 | 两副本分别验证起点 0、37、0、37，依次复用 0、0、8、8 个 Token |
| [KV-02E2](#kv-02e2) | 副本前缀 LRU 淘汰 | 已接入 | 2026-12-17 用户回传 LRU PASS 32/32，全部 exact，退出码 0 | 验收成功 | 每副本 3 页，满池淘汰顺序、活动页保护、重新访问及释放均通过 |
| [KV-02F](#kv-02f) | 跨请求 Decode Graph | 已接入 | 2026-12-17 用户回传专项通过 | 验收成功 | 空闲转活跃、跨页回放和 Hold 期间接收状态保持 |
| [KV-02F1](#kv-02f1) | 空闲与 Hold 期间 KV 内容保护 | 已接入 | 2026-12-17 用户回传 GRAPH GUARD PASS 12/12，生成 12/12 exact，48 次回放，退出码 0 | 验收成功 | Idle、活动请求 Hold、PD 等待尾页各 4 项，物理页偏移和 KV 字节未变，结束后页引用归零 |
| [KV-02G](#kv-02g) | 副本轮转与前缀路由 | 已适配 | 2026-12-17 用户回传专项通过 | 验收成功 | 轮转覆盖全部副本，分叉请求回到持有整页的副本 |
| [KV-02G1](#kv-02g1) | 分页后的负载评分路由 | 已适配 | 2026-12-17 用户回传 LOAD ROUTE PASS 48/48，全部 exact，退出码 0 | 验收成功 | EP2 页池占用从 50% 升至 75% 时第 5 条请求改投副本 1，EP4 混合负载与同分轮转均通过，Eager 与 Graph 一致 |
| [KV-02H](#kv-02h) | PD 在途页引用 | 已接入 | 2026-12-17 用户回传 PD 持有用例 PASS | 验收成功 | 结束请求后仍保护 8 个 K/V 页区间，重复解锁后无残留。跨设备传输另验 |
| [KV-02I](#kv-02i) | PD 跨设备 KV 传输 | 已接入 | 2026-12-17 用户回传 IPC 24/24、真实模型 P→D 6/6、D→P 复测 3/3 PASS，三轮退出码均为 0 | 验收成功 | 合计 33 项，包含不同页长、非满尾页、历史补算及页池回收。生成准确性见 KV-02I4 |
| [KV-02I1](#kv-02i1) | C.66392519 跨进程 CUDA IPC 传输基础检查 | 已有入口 | 2026-12-17 用户回传 PD IPC PASS 24/24，退出码 0 | 验收成功 | 合成数据传输 12 项、拒绝 8 项、取消 4 项。真实模型分页交接另验 |
| [KV-02I2](#kv-02i2) | 真实 MoE 的 P→D 分页 KV 跨设备内容核对 | 已有原生入口 | 2026-12-17 用户回传 PD KV BYTES PASS 6/6，退出码 0 | 验收成功 | TP2→EP2、EP2→TP2、EP2 副本间分别 pull、push，每项 25362432 字节完全一致 |
| [KV-02I3](#kv-02i3) | 真实 MoE 的 D→P 历史 KV 回传 | 已修正测试断言 | 2026-12-17 用户回传 PD HISTORY PASS 3/3，退出码 0 | 验收成功 | 三组均完成历史关闭，D 剩余导出为 0，P 补算保留原前缀，双方页池均已回收 |
| [KV-02I3A](#kv-02i3a) | D→P 回传后、P 续算前的 129 Token KV 内容 | 已执行逐字节核对 | 2026-12-17 用户回传首轮与复测均通过三组字节检查 | 验收成功 | 每组 25362432 字节，包含在 KV-02I3 中，不重复计数 |
| [KV-02I4](#kv-02i4) | 分页 PD 原生 Eager 生成与 Hugging Face 对照 | 已有原生入口 | 2026-12-17 用户回传 PD HF PASS 24/24，全部 exact，退出码 0 | 验收成功 | TP2→EP2、EP2→TP2、EP2 副本间，pull、push 各 4 条。前缀缓存关闭，合计 192 个输出 Token 一致 |
| [KV-02I5](#kv-02i5) | 分页 PD 原生 CUDA Graph 生成与 Hugging Face 对照 | 已有原生入口 | 2026-12-17 用户回传 PD GRAPH HF PASS 24/24，全部 exact，192 步，退出码 0 | 验收成功 | 前缀缓存关闭。TP2→EP2、EP2→TP2、EP2 副本间各 8 条，D 端两卡回放增量及分页后端均通过检查 |
| [KV-02I6](#kv-02i6) | PD 的 P 端整页前缀复用与 D 端 Graph 生成 | 已有原生入口 | 2026-12-17 用户回传 32/32 exact，重复请求 24/24 命中，Graph 256 步，退出码 0 | 验收成功 | 三种组合的 pull、push 均核对 P 端整页复用量，仍传输完整 Prompt KV。D 端免重复传输见 PD-36 |
| [KV-02I7](#kv-02i7) | PD 的 P 端整页前缀复用与 D 端 Eager 生成 | 已有原生入口 | 2026-12-17 用户回传 32/32 exact，重复请求 24/24 命中，Eager 256 步，退出码 0 | 验收成功 | 与 KV-02I6 相同输入及页长，三种组合均覆盖 pull、push。仍传输完整 Prompt KV |
| [KV-02J](#kv-02j) | 普通进程 TP 分页回归 | 沿用共用路径 | 2026-12-17 用户回传稠密 TP2、TP4 各 26/26，普通 MoE TP 12/12，合计 64/64 PASS | 验收成功 | 功能范围。普通 MoE TP4 跨页 logits 告警见 KV-02J3A |
| [KV-02J1](#kv-02j1) | 普通 TP2 分页前缀与单卡对照 | 已有用例 | 2026-12-17 用户回传 Eager、CUDA Graph 复验各 13/13 PASS，退出码 0 | 验收成功 | 含单 rank 单层清理后重新建立共同前缀 |
| [KV-02J1A](#kv-02j1a) | TP2 常规前缀、跨页、淘汰和拒绝路径 | 已实现 | 2026-12-17 用户回传，除 uneven_hits 外 24/24 PASS | 验收成功 | 限 KV-02J1 首轮两种模式各 12 项 |
| [KV-02J1B](#kv-02j1b) | TP2 单 rank 单层清理及共同命中 | 已修正 worker 命令检查 | 2026-12-17 用户回传 uneven_hits 两种模式复验通过 | 验收成功 | 清理后共同复用 0 Token，重建后复用 4 Token |
| [KV-02J2](#kv-02j2) | 普通 TP4 分页前缀与单卡对照 | 已扩展 | 2026-12-17 用户回传 Eager、CUDA Graph 各 13/13 PASS，退出码 0 | 验收成功 | 覆盖四个 rank 的页池、单层清理、共同命中与跨页边界 |
| [KV-02J2A](#kv-02j2a) | 扩展 TP4 后的 Python 测试入口与报告回归 | 已适配 | 2026-12-17 本地四组 51/51 PASS | 验收成功 | 仅限 Python 及模拟证据，TP4 原生执行另验 |
| [KV-02J3](#kv-02j3) | Qwen1.5-MoE 普通 TP2、TP4 分页前缀回归 | 已有进程入口 | 2026-12-17 用户回传 MOE TP PASS 12/12，退出码 0 | 验收成功 | 单 rank 单层清理、共同命中、跨页 Decode 和释放。TP4 Graph 张量比对有 WARNING |
| [KV-02J3A](#kv-02j3a) | 普通 MoE TP 跨页 logits 差异复核 | 已复核原始输出 | 2026-12-17 用户回传 12 组对照及总退出码 0 | 验收成功 | 限复核工作。前缀开启时 Graph 与 Eager 四组均无超差，TP4 前缀开关有一处 Top-1 分歧，见 KV-02J3B |
| [KV-02J3B](#kv-02j3b) | 普通 MoE TP4 复用 128 Token 后的 Top-1 分歧 | 已定位到固定输入步骤 | 用户回传 Eager 和 Graph 命中时均为 64，关闭前缀时为 698 | 待排查 | 保留 8 组前缀开关数值 WARNING，区分固定 Decode 输入与自由生成，根因未定 |
| [KV-02K](#kv-02k) | 专家卸载与页池显存预算 | 已适配 | 2026-12-17 用户回传 OFFLOAD KV PASS 12/12，11 项生成 exact，1 项按预期拒绝，退出码 0 | 验收成功 | 整页计费和自动缩槽通过，手动两槽装载后剩余 233570304 字节，无法容纳 384 MiB KV |
| [KV-02L](#kv-02l) | 分页压力与回收 | 已接入 | 2026-12-17 用户回传 STRESS PASS 48/48，抢占 32 次，取消 32 次，448 个输出 Token 与 CPU 参考一致，退出码 0 | 验收成功 | 满池取消、等待时取消、抢占后恢复各 16 项，逐项检查两端引用归零和页池回收 |
| [KV-02M](#kv-02m) | 默认专家路径分页执行性能，输入 512、输出 128 | 已测量 | 2026-12-17 用户回传 16/18 PASS，2 FAIL，退出码 1 | 未通过 | 热缓存并发 4、8 输出不同。SM70 专家 GEMM 定向复测 4/4 见 [KV-02M11](#kv-02m11)、[KV-02M12](#kv-02m12) |
| [KV-02M1](#kv-02m1) | Eager 分页性能基线 | 已测量 | 用户回传 9/9 PASS | 验收成功 | 前缀关闭、冷启动、热缓存各覆盖并发 1、4、8。限性能基线 |
| [KV-02M2](#kv-02m2) | Graph 前缀关闭和冷启动性能对照 | 已测量 | 用户回传 6/6 PASS | 验收成功 | 并发 1、4、8，输出历史和复用量与对应 Eager 一致 |
| [KV-02M3](#kv-02m3) | Graph 热缓存并发 1 性能对照 | 已测量 | 用户回传 1/1 PASS | 验收成功 | 每请求复用 384 Token，Graph 13.965 Token/s，加速比 0.991 |
| [KV-02M4](#kv-02m4) | Graph 热缓存并发 4 性能对照 | 已测量 | 用户回传 FAIL，第 3、4、5 批各 1 对不同，共 3/20 对 | 未通过 | 3 对均为 rank 0，第 19 个 Token 首次不同。Eager、Graph 各有 3 种完整输出 |
| [KV-02M5](#kv-02m5) | Graph 热缓存并发 8 性能对照 | 已测量 | 用户回传 FAIL，第 2、5 批各 2 对不同，共 4/40 对 | 未通过 | 4 对均为 rank 0，第 19 个 Token 首次不同。Eager 有 3 种完整输出，Graph 有 2 种 |
| [KV-02M6](#kv-02m6) | 热缓存 rank 0 准入组合与输出复核 | 已复核原报告 | 用户回传 30 条，推断 1+3、2+2、3+1 各对应一种完整输出 | 验收成功 | 仅限历史报告归类，不计入 18 项，不改变 KV-02M4、KV-02M5 的失败结论 |
| [KV-02M7](#kv-02m7) | 固定 2+2 读取时的严格输出不变性 | 已复现分歧 | 2026-12-17 用户回传 FIXED22 FAIL，48 条中 20 条与各自 rank 的首批 Eager 基线不同，退出码 1 | 未通过 | rank 0 首次写入 1+3 后读出 V2，2+2 后读出 V1。独立诊断，不计入性能矩阵 |
| [KV-02M7A](#kv-02m7a) | 固定写入组合下四个 rank 的 Eager/Graph 输出对照 | 已复核 | 用户回传 24/24 对输出一致，rank 0 同历史分数 24/24 对逐字节相同 | 验收成功 | 限 FIXED22 同条件配对，每个 rank 6 对 |
| [KV-02M7B](#kv-02m7b) | 同一写入条件下两次 2+2 读取的输出一致性 | 已复核 | 用户回传 16/16 对输出一致，rank 0 同历史分数 16/16 对逐字节相同 | 验收成功 | 限 FIXED22 每个 rank 4 对 |
| [KV-02M7C](#kv-02m7c) | 两种准入组合冷启动时的生成 Token 一致性 | 已复核 | 用户回传 8/8 对输出一致 | 验收成功 | 仅限生成 Token，rank 0 同历史分数 0/8 对逐字节相同 |
| [KV-02M7D](#kv-02m7d) | 两种首次写入组合下固定 2+2 命中的生成 Token 一致性 | 已复核 | 用户回传 0/16 对输出一致，四个 rank 各 4 对不同 | 未通过 | rank 0 同历史分数 0/12 对逐字节相同，未直接比较 KV |
| [KV-02M8](#kv-02m8) | rank 0 按实际复用长度复核输出 | 已复核原报告 | 用户回传 90 条，未命中 50 条均为 V3，命中 40 条中 37 条不同于 V3 | 验收成功 | 仅指完成分组复核。不能据此认定缓存损坏或准入组合是唯一原因，不新增性能用例 |
| [KV-02M9](#kv-02m9) | rank 0 复用的前三页 K/V 内容保持 | 已逐字节核对 | 2026-12-17 用户回传默认路径、SM70 专家 GEMM 各 3/3 相同 | 验收成功 | 6/6 对写入与命中时的前 384 个 Token 完全一致 |
| [KV-02M10](#kv-02m10) | 默认专家路径下不同准入组合首次写入的 rank 0 前缀 K/V 一致性 | 已复现分歧 | 用户回传 1+3 与 2+2 有 32,303,814 个 FP16 元素的位模式不同，最大绝对误差 0.708 | 未通过 | 首处为层索引 1 的 K，页 0、Token 0、Head 0、维度 25。10 项中仅此项失败 |
| [KV-02M10A](#kv-02m10a) | 两次 1+3 首次写入的 rank 0 前缀 K/V 一致性 | 已逐字节核对 | 用户回传默认路径、SM70 专家 GEMM 各 1/1 相同 | 验收成功 | 两种后端分别清空目录重做，中间插入一次 2+2 |
| [KV-02M10B](#kv-02m10b) | SM70 专家 GEMM 下不同准入组合首次写入的 rank 0 前缀 K/V 一致性 | 已逐字节核对 | 用户回传 1+3 与 2+2 的全部受检页一致 | 验收成功 | 仅限 rank 0 各层前三页，未验证完整生成 |
| [KV-02M11](#kv-02m11) | SM70 专家 GEMM 热缓存并发 4 性能对照 | 已复测 | 2026-12-17 用户回传 2/2 PASS，20/20 对输出一致 | 验收成功 | Eager 57.355、Graph 66.554 Token/s。两种模式共 40 条计时请求只有一种输出 |
| [KV-02M12](#kv-02m12) | SM70 专家 GEMM 热缓存并发 8 性能对照 | 已复测 | 2026-12-17 用户回传 2/2 PASS，40/40 对输出一致 | 验收成功 | Eager 57.212、Graph 55.944 Token/s。两种模式共 80 条计时请求只有一种输出 |
| [KV-03](#kv-03) | [KV 分层缓存命令行总开关](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#cli) | 已接入线程模型及进程执行器 | [第一批](#kv-batch1)线程和进程均已验证 | 验收成功 | 总开关省略、主参数、别名分别为关、开、开。关闭时核对零预算和进程基准 |
| [KV-03A](#kv-03a) | 分层缓存 Python 启动配置、内存采样与指标聚合回归 | 加入估时与默认回载计数去重 | 本地后台和[服务器配置回归](#kv-batch2)各 45/45 PASS，退出码 0 | 验收成功 | 限 Python 入口和模拟环境，原生与模型验证单列 |
| [KV-04](#kv-04) | [KV 分层缓存自动分配的主机内存占比上限](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#capacity) | 已接入采样与预算计算 | 参数边界、原生预算及多 Rank 实测通过 | 验收成功 | 同一实例只预留一次 10 GiB，实际预算与占用见 [KV-04B](#kv-04b) |
| [KV-04A](#kv-04a) | CPU 槽位池分配、引用和回收 | 已接入按需分配与同形状槽位复用 | 用户回传 native 组中槽位池 5/5 | 验收成功 | 限主机分配、布局、复用、引用释放、溢出及失败回滚 |
| [KV-04B](#kv-04b) | 普通 DP 同实例主机总预算 | DP2 × TP1/2，默认占比、0.5 和 1 | 2026-12-22 用户回传 [KV-20H](#kv-20h) 中 6/6 组通过 | 验收成功 | 逐 Rank 容量和服务汇总一致，每组槽位合计采样峰值 448.000 MiB，清理后归零 |
| [KV-05](#kv-05) | [KV 分层缓存写入策略选择](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#write-policy) | 已接入三种写入策略 | [配置回归](#kv-03a)、9/9 往返及[第一批](#kv-batch1)原生启动通过 | 验收成功 | 默认值、非法值及子参数独立性由解析器验证，三种策略已核对线程配置、进程传参和写入时机 |
| [KV-05A](#kv-05a) | [写入策略业务对照用例与判优规则评审](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#write-policy) | 已提供两档策略回放，待业务评审 | 待评审 | 未验收 | 确认两档负载参数、链路压力判据和判优口径 |
| [KV-05B](#kv-05b) | 开启分层缓存后是否将默认写入策略改为选择性直写 | 待讨论 | [合成输入端到端](#kv-19g19)已测 | 未验收 | 结合业务请求分布，比较减少卸载的收益与首次复访时额外重算的代价 |
| [KV-06](#kv-06) | [P、D 独立配置分层缓存](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#pd-handoff) | 已接入双端独立配置 | [第二十三批](#kv-06d) 启停四组合 × 推拉两种模式通过 | 验收成功 | 两端各 TP1，独立预算及卸载、回载计数逐端核对 |
| [KV-06A](#kv-06a) | [D 端 CPU 前缀命中免重复传输](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#pd-handoff) | 已接入 D 端本地恢复和后缀交接 | [第二十三批](#kv-06d) D 本地 GPU 和 CPU 分别命中 512，实传 1 | 验收成功 | Qwen3-1.7B，513 Token，push、pull 均核对实际字节和输出 |
| [KV-06B](#kv-06b) | [P → D 交接与本地回载期间的页保护](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#pd-handoff) | 已接入独占目标和导出引用保护 | [正常](#kv-06d)与[取消和失败](#kv-06e)均核对双端释放 | 部分通过 | 现有 D 端先回载再公布接收范围，尚无两种并发完成顺序证据 |
| [KV-06C](#kv-06c) | 第二十二批 PD 原生环境 | C++ 模块、ABI 和 CUDA 可达性 | 3/3 PASS | 验收成功 | 核对四卡 12 条有向跨卡边，实际传输另验 |
| [KV-06D](#kv-06d) | 第二十三批双端配置及缺失后缀 | Qwen3 TP1，Eager，CUDA IPC | 9 个独立用例通过，48/48 exact | 验收成功 | 1 个共享基准及 8 个组合，未启用 D→P 历史回传 |
| [KV-06E](#kv-06e) | 第二十五批 PD 后缀在途取消与部分提交失败 | 实际 CUDA IPC，控制完成可见时点 | 首轮 4/5，修复复测 5/5，24/24 exact | 验收成功 | 两端占用、重复取消、故障清理和后续正常生成 |
| [KV-07](#kv-07) | [KV 分层缓存传输后端选择](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#io-backend) | 已接入双向 DMA、Kernel、Auto | [配置组](#kv-20a4)核对默认值、三种合法值、独立传参和非法值 | 验收成功 | 双向实际路径和强制后端拒绝见 [KV-07E](#kv-07e) |
| [KV-07A](#kv-07a) | [Kernel 批量卸载 KV 页](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#kernel-offload) | 已实现 CUDA 分段搬运算子 | [第一批](#kv-20b2)单页和离散页，[第二批](#kv-07e)连续区段及前后哨兵均一致 | 验收成功 | 限 Kernel 搬运内容，调度合批与性能单列 |
| [KV-07B](#kv-07b) | [Kernel 卸载性能对比](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#transfer) | [固定 16 段](#kv-07b1)、[页数](#kv-07b2)、[批量](#kv-07b3)、[并发推理](#kv-07b4) | 115/115 PASS | 验收成功 | V100 现有后端对照。保留 Auto 卸载使用 Direct。合并和调优另计 |
| [KV-07B1](#kv-07b1) | 单卡固定 16 区段双向搬运性能 | [Direct、Kernel、Auto 复测](../docs/performance/kv_hierarchical_cache.md#transfer-io) | 用户回传 24/24 PASS，双向带宽和往返统计齐全 | 验收成功 | 8 组均以 Kernel 往返中位耗时最低，相对 Direct 加速 1.043× 至 1.847× |
| [KV-07B2](#kv-07b2) | 第十七批实际页大小下连续页数 | 每批 16 段，每段 1 至 32 页 | 36/36 PASS | 验收成功 | Kernel 往返中位数在 8/12 组低于 Direct |
| [KV-07B3](#kv-07b3) | 第十八批实际页大小下批量与布局 | 单页区段，补单端离散等布局 | 45/45 PASS | 验收成功 | Kernel 往返中位数在 12/15 组低于 Direct |
| [KV-07B4](#kv-07b4) | 第十九批并发推理与同卡卸载 | 1024 输入，单轮 1 GiB 背景 D2H | 10/10 PASS，54/54 exact | 验收成功 | 三档批量均为 Direct 的首 Token 和卸载中位延迟较低 |
| [KV-07C](#kv-07c) | CUDA 双向搬运与边界哨兵 | 独立 CUDA 检查目标构建成功 | 用户回传复测 24/24 PASS、退出码 0 | 验收成功 | 限双向搬运及边界内容检查，首次解析失败保留，性能见 KV-07B1 |
| [KV-07D](#kv-07d) | DMA 连续区段合并（DMA Merged） | 待实现 | 待双向搬运验证 | 未验收 | 按[卸载](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#batch-transfer)和[回载](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-batch)规则核对实际拷贝次数、数据内容和边界 |
| [KV-07D1](#kv-07d1) | DMA 合并前后与 Kernel 的性能对照 | 待补充对照用例 | 待目标 GPU 实测 | 未验收 | 复用[搬运测试矩阵](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#transfer)，比较 GPU 空闲和计算繁忙时的提交次数、延迟及有效带宽 |
| [KV-07D2](#kv-07d2) | DMA 区段合并后是否调整 Auto 后端选择策略 | 待讨论 | 待 [KV-07D1](#kv-07d1) 实测结果 | 未验收 | 分别评估卸载和回载，明确保留或调整现有规则的依据 |
| [KV-07E](#kv-07e) | 第二批双向传输边界 | CUDA C++，V100 GPU 0 | [第二批](#kv-batch2) 7/7 PASS，逐字节差异为 0 | 验收成功 | 连续区段、分块尾部、强制拒绝与 Auto 选择边界 |
| [KV-08](#kv-08) | [主机内存缓存模式](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#host-memory-mode) | 已限制为 cache | [配置组](#kv-20a4)显式与默认 cache 等价，单独指定不开启缓存 | 验收成功 | 已修正 buffer_only 的 L3 提示，Python、C++ 拒绝路径通过，中转功能仍见 KV-09 |
| [KV-09](#kv-09) | [主机内存中转模式](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#host-memory-mode) | 后续阶段（依赖 L3） | 待验证 | 未验收 | 接入 L3 后支持 `buffer_only`，核对传输完成后缓冲区复用及 L3 回载 |
| [KV-10](#kv-10) | [KV 分层缓存写入范围](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#write-scope) | 已接入页与快照范围过滤 | [第一批](#kv-20e1)混合满页和非对齐输入，[第二批](#kv-20e2)对齐输入、纯 Decode 满页与默认值均通过 | 验收成功 | 限完整 KV 页和参数选择，混合模型快照另见 [KV-14B](#kv-14b) |
| [KV-11](#kv-11) | [CPU KV 缓存布局](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#mem-layout) | 已按对象分配层优先槽位 | [配置组](#kv-20a4)三种后端默认与显式 layer_first 一致，独立指定保持关闭 | 验收成功 | Python 和 C++ 拒绝三种非法布局，均提示 layer_first |
| [KV-12](#kv-12) | [CPU KV 缓存淘汰策略选择](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#eviction-policy) | 已接入 LRU 和 ARC | [配置组](#kv-20a4)默认和显式 LRU、ARC、独立开关和非法值通过 | 验收成功 | 限策略选择，目录行为见 KV-12A 至 KV-12D，未做跨框架实跑 |
| [KV-12A](#kv-12a) | [ARC 请求级复用与队列更新](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#cpu-arc) | 已接入按请求结算复用 | [目录组](#kv-20b3)逆序结算、同请求和未完成副本不晋升，跨请求重复写入晋升 | 验收成功 | 结合第一批复用去重，核对 4 个前缀项依次淘汰及读者释放 |
| [KV-12B](#kv-12b) | ARC 淘汰历史与目标容量 | 已接入有界历史和目标容量调整 | [两批目录验证](#kv-20b3)覆盖 B1/B2 再入、历史上限、重试、目标值小数与上下限 | 验收成功 | 容量 4 时观察到目标值 1.500，清空后目标值和历史均归零 |
| [KV-12C](#kv-12c) | ARC 批量淘汰 | 已接入候选预选与统一淘汰 | [第一批](#kv-20b1)保护、回退和原子淘汰，[第二批](#kv-20b3)核对目标边界和失败写入 | 验收成功 | T1 数量低于、等于和高于目标整数部分，失败写入未增加淘汰历史 |
| [KV-12D](#kv-12d) | ARC 未结束请求的前缀保留顺序 | 已接入活动分支后缀优先 | [目录组](#kv-20b3)共享前缀和受保护尾页、请求结束及清空重建均通过 | 验收成功 | 保护一条分支的尾页时淘汰另一分支尾页，旧请求结束不晋升新对象 |
| [KV-13A](#kv-13a) | Dense TP 的 Decode KV 前缀缓存 | 分层路径已登记 Decode 满页 | [混合满页](#kv-20e1)和[纯 Decode 满页](#kv-20e2)均通过 | 验收成功 | TP2 两种执行模式排除仅采样的末 Token，修改第二页后 GPU 和 CPU 仅复用首张页 |
| [KV-13B](#kv-13b) | 普通 DP 的 Decode KV 前缀缓存 | 分层路径复用各副本本地登记 | [第一批](#kv-20e1) DP2 × TP2，Eager 和 Graph 均通过 | 验收成功 | 原副本复用含生成内容的满页，交叉请求在无历史的副本上重算 |
| [KV-13C](#kv-13c) | Attention DP/EP 的 Decode KV 前缀缓存 | 已接入各 Attention 副本本地 Decode 前缀 | [第二十四批](#kv-20h6) EP2/4 × Eager/Graph | 验收成功 | 仅输入复用 32，含生成复用 64，跨副本未误命中 |
| [KV-14](#kv-14) | [按 Token 配置前缀快照间隔](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#snapshot-interval) | 已接入 Token 间隔及混合模型校验 | Python 互斥、[混合布局](#kv-20b8)与[整模最终页长](#kv-20e6)通过 | 验收成功 | 页长 128，间隔 256，核对非对齐拒绝、Token 优先级与缺省行为 |
| [KV-14A](#kv-14a) | 线性注意力按指定位置生成快照 | 已接入 Qwen3.5 文本调度边界 | [整模重访](#kv-20e6)及[独立停算与前缀续算](#kv-20e8)通过 | 部分通过 | [MTP 同输入分量对照](#kv-20e11)通过。[512 分块生成](#kv-20e12)仍有差异 |
| [KV-14B](#kv-14b) | [快照生成与卸载入队解耦](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#write-policy) | 已接入 Qwen3.5 快照写入和恢复 | [构造状态](#kv-20b8)、[整模生成](#kv-20e6)与[真实快照回读](#kv-20e7)通过 | 验收成功 | 三策略、两范围、三后端均核对生成位置、备份触发与回读内容 |
| [KV-15](#kv-15) | [KV 页与快照自动合批卸载](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#batch-transfer) | 已接入同批任务合并及尾批提交 | [第一批](#kv-20b1)跨请求主机合批和尾批通过 | 部分通过 | [第二十九批](#kv-20b12)等布局页与快照通过。布局隔离和 DMA 连续区段合并尚未实现 |
| [KV-15A](#kv-15a) | [卸载队列优先级与写入策略解耦](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#offload-queue) | 已接入受阻任务提升与同级 FIFO | [第四批](#kv-20b5)三种策略先回收 C 时均先写 C | 部分通过 | [无缺口与两次独立回收](#kv-20b12)通过。同一请求两页一起提升待实现 |
| [KV-15B](#kv-15b) | [卸载队列满载调度](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#offload-queue) | 已接入容量限制和紧急预留 | [第五批](#kv-20b6)双卡 127 项、溢出与原位提升通过 | 部分通过 | 普通队列达 127 时会触发提交。同一队列叠加独立紧急新任务的入口待实现 |
| [KV-15C](#kv-15c) | [卸载批次的任务数与字节数上限](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#batch-transfer) | 已接入按数目及字节拆批 | [第一批](#kv-20b1)按数目、字节和两者同时触发均通过 | 验收成功 | 逐对象核对顺序、内容和总字节数，性能调参另计 |
| [KV-15D](#kv-15d) | [卸载队列防饥饿机制](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#offload-fairness) | 已接入连续紧急批次上限 | 第十三轮 13 个计数场景，[第五批](#kv-20b6)双卡交错和饱和后切换通过 | 部分通过 | [第十四批](#kv-20b10)已核提交和完成失败、空任务、旧代保护。待核独立取消和来源未就绪 |
| [KV-15E](#kv-15e) | 连续紧急批次上限性能对照 | 未实施 | 用户确认仅做功能测试 | 已取消（未验收） | 功能验收见 [KV-15D](#kv-15d) |
| [KV-16](#kv-16) | [CPU 副本的前缀识别](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#write-dedup) | 已接入完整前缀核对 | 第一批核对哈希冲突、位置及对象类型，[第四批](#kv-20b5)换号和覆盖通过 | 验收成功 | 同一前缀换页保留副本序号，新前缀覆盖原物理页后形成独立副本 |
| [KV-16A](#kv-16a) | CPU 副本并发写入去重 | 已接入排队与传输去重 | [第四批](#kv-20b5)三种策略各 8 个请求并发，每组仅写 1 份 | 验收成功 | 直写在登记时竞争，写回在回收时竞争，每组实际 D2H 65536 字节 |
| [KV-16B](#kv-16b) | CPU 副本失效与重试 | 已接入失效清理与重新登记 | [第四批](#kv-20b5)锁页分配失败及清空后重新登记通过，首批已核提交和完成失败 | 部分通过 | [第十四批](#kv-20b10)已核满载入队失败及释放请求的写保护，待核独立取消 |
| [KV-17](#kv-17) | [按需回载与连续前缀匹配](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-prefix) | 已接入 GPU 后连续匹配 | [页组](#kv-20b4)旧计划失效后重新匹配，[生成组](#kv-20e2)核对实际复用与重算长度 | 验收成功 | [第七批](#kv-20e3)在途副本不可见，TP1 全量重算通过。[正式线程抢占后重新匹配](#kv-20e14)通过 |
| [KV-17A](#kv-17a) | [混合模型共同恢复位置](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-boundary) | 已接入 Qwen3.5 状态约束，压缩窗口沿用模型快照 | [第十批](#kv-20b9)两卡页、分片和状态缺失均按共同位置恢复 | 部分通过 | 待验证滑动窗口内外旧页与跨进程协商 |
| [KV-17B](#kv-17b) | [回载时的 GPU 空间分配](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-space) | 已接入页预留、释放和空间不足处理 | [第一批](#kv-20b2)预留不足，[第二批](#kv-20b4)加急写回、等待期间候选淘汰与重查通过 | 验收成功 | 核对暂缓时无残留页占用、已命中 GPU 页受保护，CPU 断点后不再回载 |
| [KV-18](#kv-18) | [回载队列调度](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-queue) | 已接入按层提交及在途上限 | [第六批](#kv-20b7)两队列独立，第 129、130 项依次等待本卡最早两项 | 部分通过 | 正式入口按调用提交，尚无跨请求层优先级调度器 |
| [KV-18A](#kv-18a) | [并发回载去重](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-queue) | 已接入相同物理目标的共享等待 | 同一只读目标共用事件，私有目标独立提交，[第九批](#kv-20b8)可写状态隔离通过 | 验收成功 | 两请求恢复同一构造快照，分别改写不覆盖对方或原始备份 |
| [KV-18B](#kv-18b) | [按层合批回载](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-batch) | 已接入同层多页拆批 | 按字节拆批及[第六批](#kv-20b7)数量边界、双端断点与保护区通过 | 部分通过 | 跨请求同层合批和层隔离依赖回载调度器 |
| [KV-18C](#kv-18c) | [CPU → GPU 数据回载正确性](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#io-backend) | 三种写入与三种搬运交叉验证 | 2026-12-22 用户回传第十三轮回归 9/9 PASS，总退出码 0 | 验收成功 | 两层 FP16 K/V 物理页覆盖后逐字节回载，核对发布与回收 |
| [KV-18C1](#kv-18c1) | 再次淘汰后复用同一 CPU 副本 | 两层 FP16 K/V，3 页，Direct | 用户回传[单卡补测](#kv-20b2) direct_repeat 通过 | 验收成功 | 两次回载内容逐字节一致，CPU 副本序号不变，未新增卸载，引用释放通过 |
| [KV-18C2](#kv-18c2) | 混合模型状态回载内容 | 递归状态和卷积历史 | [构造状态](#kv-20b8)、[真实权重](#kv-20e7)与[地址布局](#kv-20b11)均通过 | 验收成功 | 24 层递归状态和卷积历史，四种地址布局，三种搬运配置 |
| [KV-19](#kv-19) | [逐层同步与完整对象发布](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-sync) | 进程执行器逐层等待，线程准入整批等待 | [页组](#kv-20b4)延迟第 3 层 V，[第八批](#kv-20e4)实测生成与独立读者查询 | 验收成功 | 发布前 0/56、发布后 56/56，逐层和全部等待的输出均与基准一致 |
| [KV-19A](#kv-19a) | [单层回载失败的局部重试](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-protection) | 已接入失败提交批次的一次重试 | [TP2 单页](#kv-20h4a)、共享任务和[单卡多页](#kv-20b2)一次重试通过 | 部分通过 | [第八批](#kv-20e5)确认逐层等待无重复，[第九批](#kv-20b8)快照整批重试通过，待核各层计算执行次数及快照分量粒度 |
| [KV-19B](#kv-19b) | [回载无法局部恢复时的处理](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-protection) | 已接入线程重算和进程异常上报 | [TP2 整组报错](#kv-20h4b)、共享错误传播和[后缀失败](#kv-20b4)后保护前缀、释放目标通过 | 部分通过 | [线程重试耗尽重算](#kv-20e13)通过。有效前缀后故障、范围不明和设备不可用待核 |
| [KV-19B1](#kv-19b1) | 多进程 TP 回载重试失败后整组回退重算 | 待讨论 | 待验证整组回退及生成结果 | 未验收 | 单个 Rank 局部重试仍失败时，如何让所有 Rank 从共同有效前缀继续推理，哪些故障必须上报 |
| [KV-19C](#kv-19c) | [回载期间的引用保护与取消](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-protection) | 已接入共享任务与目标的引用保护 | [TP2 取消](#kv-20h5a)、[首批](#kv-20b2)未就绪取消和[第二批](#kv-20b4)保留前缀及共享依赖通过 | 验收成功 | 首个依赖离开不阻塞其余读者，最后一个依赖释放前等设备事件完成 |
| [KV-19D](#kv-19d) | [逐层回载与计算重叠性能](../docs/performance/kv_hierarchical_cache.md#kv-overlap) | TP1 Eager，Direct，CPU 恢复 1792 Token | 第三批去重 5/5，计时与 CUPTI 分开采集 | 验收成功 | 限该负载。逐层等待 4/5 轮更快，时间线交集 0.204 ms |
| [KV-19D1](#kv-19d1) | 首 Token 延迟对照 | 同输入、同缓存状态，交替组序 | 两种等待方式各 5 轮，TTFT 中位数 93.519 → 84.732 ms | 验收成功 | 降低 9.395%，两组 CV 均约 9% |
| [KV-19D2](#kv-19d2) | 回载流与计算流时间线 | CUPTI 12.6.80 记录实际 GPU 活动 | 两组各 784 个 H2D 区段，交集 0.000 → 0.204 ms | 验收成功 | 各采一次，逐层组重叠占搬运时间的 1.064% |
| [KV-19E](#kv-19e) | [CPU 命中后回载与重算的选择](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-decision) | 整组回载采样与完整 Prefill 标定 | 整组估时及 TP1/2/4 两种长度通过，[页组](#kv-20b2)暂缓后重试通过 | 验收成功 | [混合快照连续重访](#kv-20e10)已验证默认和估时切换，[抢占后已标定重新准入](#kv-20e15)通过 |
| [KV-19E1](#kv-19e1) | CPU 决策与标定回归 | 原 40 例加 8 例 | 2026-12-22 用户回传第十三轮 48/48 PASS，总退出码 0 | 验收成功 | 8192 Token 选择、GPU 已命中、页对齐及共享、失败、关闭指标 |
| [KV-19E2](#kv-19e2) | GPU 分页回载范围 | 3 例构造计算成本，保留 GPU 首张页 | 2026-12-22 用户回传第十三轮 3/3 PASS，总退出码 0 | 验收成功 | 全量、部分、重算实际搬 3、2、0 页，逐字节核对和检查释放 |
| [KV-19E3](#kv-19e3) | Qwen3 进程正式实现的单卡决策 | TP1 Eager，513 与 1920 Token | 2026-12-22 用户回传第十四轮 10/10 PASS，总退出码 0 | 验收成功 | 两组均全量回载 35/35，各含 31 次估时和 4 次默认选择 |
| [KV-19E4](#kv-19e4) | 正式实现 TP1 Graph 与 TP2/4 Eager、Graph 决策 | 单机 V100，513 与 1920 Token，五种策略 | 2026-12-22 用户回传第十五轮去重汇总 50/50 PASS，续跑退出码 0 | 验收成功 | 十组各 5/5，另加第十四轮 TP1 Eager 共 60/60 |
| [KV-19E4A](#kv-19e4a) | TP1 Graph 正式决策 | 513 与 1920 Token | 2026-12-22 用户回传两份汇总均为 PASS，合计 10/10 | 验收成功 | 仅计这两组，首轮任务随后在 TP2 失败 |
| [KV-19E4B](#kv-19e4b) | TP2 Eager 正式决策 | 513 Token | 2026-12-22 用户回传 CUDA 12 版 NCCL 复测 5/5 PASS，退出码 0 | 验收成功 | E3 全量回载 35/35，估时 31 次、默认 4 次，复用 17920 Token |
| [KV-19E4C](#kv-19e4c) | 正式多卡决策续跑 | TP2 Eager 1920、TP2 Graph 和 TP4 Eager、Graph 两种长度 | 2026-12-22 用户回传 35/35 PASS，退出码 0 | 验收成功 | 七组 E3 各全量回载 35 次，其中估时 31 次、默认 4 次 |
| [KV-19F](#kv-19f) | [跨批次预取与共享传输预算](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-batch) | 已接入线程单候选预取及模型内在途预算 | [预取放弃](#kv-20b2)、[已完成及在途任务](#kv-20b4)复用通过，先提交的当前读取可先完成 | 部分通过 | [正式线程预取](#kv-19g19)通过。跨队列共享预算和优先级仲裁待实现 |
| [KV-19G](#kv-19g) | [动态回载策略性能对照](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#reload-benchmark) | TP1/2/4 Eager、Graph 及 TP1 两种复用比例的同卡 H2D 对照 | [本阶段收尾](../docs/performance/kv_hierarchical_cache.md#reload-final)，第十四至十七轮 80/80，E3 全量回载 560/560 | 部分通过 | 513、1920 Token 串行对照已完成。独立调度实验见 KV-19H1，8192 [线程组](#kv-19g18)通过，[进程组](#kv-19g17)受限，[正式跨批次预取](#kv-19g19)通过 |
| [KV-19G1](#kv-19g1) | Qwen3-1.7B 短前缀动态回载决策核查 | 核对六组 14 个 Rank 及 TP1 连续回放 | 2026-12-21 用户回传 5/5 PASS，总退出码 0 | 验收成功 | 已确认正式测量的 35 次 CPU 命中均选择重算，仅验收行为核查 |
| [KV-19G2](#kv-19g2) | Qwen3 动态回载成本估算偏差定位 | 单卡只改带宽采样后，E3 全量回载从 0/35 变为 35/35 | 2026-12-21 用户回传第六轮 5/5 PASS，总退出码 0 | 验收成功 | 限原负载偏差定位，独立诊断副本未合入正式代码 |
| [KV-19G2A](#kv-19g2a) | TP1 Eager 回载估时与等待采集 | 独立诊断程序，区分预热和正式命中 | 2026-12-21 用户回传第五轮 5/5 PASS，总退出码 0 | 验收成功 | 限决策与主机计时采集，未测设备侧传输时间 |
| [KV-19G3](#kv-19g3) | Qwen3 重算估时偏差定位 | 排除单 Token 速率样本后，预计重算中位数从 637.351 ms 降至 159.974 ms | 2026-12-21 用户回传第七轮 5/5 PASS，总退出码 0 | 验收成功 | 限 TP1 Eager 原负载，E3 两轮均全量回载 35/35，未观察到额外提速 |
| [KV-19G4](#kv-19g4) | Qwen3 诊断副本跨配置复验 | 第七轮独立程序，TP1 Graph、TP2/4 Eager 与 Graph | 2026-12-21 用户回传第八轮 25/25 PASS，总退出码 0 | 验收成功 | 限 513 Token，13 条 Rank 记录各 35/35 全量回载、复用 17920 Token |
| [KV-19G5](#kv-19g5) | 1792 Token 前缀与 128 Token 新输入的回载对照 | TP1 Eager 独立程序，E3 全量回载 35/35，复用 62720 Token | 2026-12-22 用户回传第九轮 5/5 PASS，总退出码 0 | 验收成功 | 限 1920 Token 单卡串行对照，8192 Token 另验 |
| [KV-19G6](#kv-19g6) | 128 Token 后缀对重算估时的影响 | 排除样本后相邻命中速率下降从 20/20 变为 0/20，预计重算中位数降至 425.772 ms | 2026-12-22 用户回传第十轮 5/5 PASS，总退出码 0 | 验收成功 | 限独立副本的同负载采样对照，E3 仍全量回载 35/35，吞吐另验 |
| [KV-19G6A](#kv-19g6a) | 第九轮相邻请求速率更新与配对延迟复核 | 20 对相邻命中、35 对同序号请求 | 2026-12-22 用户回传速率复算最大差 0.719 tok/s，配对 TTFT 节省中位数 384.375 ms | 验收成功 | 限第九轮已有记录的离线复核，不重复计算测试用例 |
| [KV-19G7](#kv-19g7) | 1920 Token 同负载吞吐波动核查 | 已拆解第九、十轮 E2、E3 共 20 条整轮样本 | 2026-12-22 用户回传，E3 多用 221.938 ms，其中首 Token 回调后增加 125.071 ms | 验收成功 | 限耗时分解，波动原因单独复测 |
| [KV-19G8](#kv-19g8) | 1920 Token 速率采样交错复测 | 四组 E3 共 140 次命中，均全量回载。两组 B 共排除 70 次短样本 | 2026-12-22 用户回传第十一轮 20/20 PASS，退出码 0 | 验收成功 | 两对 E3 吞吐分别变化 +4.307% 和 −1.595%，仅验收本次独立程序交错对照 |
| [KV-19G9](#kv-19g9) | 末次 Token 回调后耗时波动核查 | 四组 E3 共 20 次回放，按进度时间窗匹配 76 个 GPU 采样 | 2026-12-22 用户回传窗口汇总，对照整轮耗时一致 | 验收成功 | 限秒级监控与收尾耗时复核。无法排除瞬时降频或确定原因 |
| [KV-19G10](#kv-19g10) | 五种缓存策略的收尾耗时对照 | 第十一轮四组、五种策略共 100 次回放，20 个中位数均已复算 | 2026-12-22 用户回传，E1 相对 E0 增加 63.083 至 65.426 ms | 验收成功 | 限已有样本对照，E2、E3 均有波动，尚未定位原因 |
| [KV-19G11](#kv-19g11) | 请求结束、状态查询与指标发布分段计时 | TP1 Eager，1920 Token 独立诊断 | 2026-12-22 用户回传第十二轮重试 5/5 PASS，总退出码 0 | 验收成功 | 已核对 25 次回放的六段耗时，仅验收分段采集，不推断差额来源 |
| [KV-19G12](#kv-19g12) | 正式实现单卡性能对照 | TP1 Eager 两种输入，各 5 策略 | 2026-12-22 用户回传第十四轮 10/10 PASS，总退出码 0 | 验收成功 | 相对强制重算，E3 命中 TTFT 中位数降低 87.692% 和 82.044% |
| [KV-19G13](#kv-19g13) | 正式多卡回载对照数据归档 | TP2/4 Eager、Graph 各两种长度 | 2026-12-22 用户回传 8 组共 40 例明细 | 验收成功 | E3 全量回载 280/280，较强制重算的命中 TTFT 中位数降低 68.223% 至 82.154%，含一组 INFO 复测 |
| [KV-19G14](#kv-19g14) | 正式 TP1 Graph 对照数据归档 | 513 和 1920 Token | 2026-12-22 用户回传第十五轮首次运行的 10 个用例明细 | 验收成功 | E3 全量回载 70/70，命中 TTFT 中位数较强制重算降低 86.859% 和 81.986% |
| [KV-19G15](#kv-19g15) | 同卡 H2D 竞争下的动态回载 | TP1 Eager，1920 Token，无背景流量和持续 H2D 各 5 种策略 | 2026-12-22 用户回传第十六轮 10/10 PASS，退出码 0 | 验收成功 | E2 回载跨度增至 1.355 倍，E3 两组均全量回载 35/35，未触发重算 |
| [KV-19G16](#kv-19g16) | 降低前缀复用比例后的动态决策 | TP1 Eager，1024 Token 可复用、896 Token 新输入 | 2026-12-22 用户回传第十七轮 10/10 PASS，退出码 0 | 验收成功 | 两组均全量回载 35/35，加压后 E3 命中 TTFT 中位数较强制重算降低 39.178% |
| [KV-19G17](#kv-19g17) | 第十六批进程版 8192 Token 重访 | 输入超出进程上限 | 1 FAIL、3 SKIP，退出码 1 | 未通过 | 待讨论如何放宽 [EP-14 的 2048 Token 上限](#ep-14)。进程版支持 8192 Token 后，复测无缓存基准、强制重算、最长前缀回载和动态回载 |
| [KV-19G18](#kv-19g18) | 第十六批线程版 8192 Token 重访 | 8064 Token 可复用 | 4/4 PASS，54/54 exact | 验收成功 | 5 次均全量，估时 1、默认 4，首 Token 中位数 152.926 ms |
| [KV-19G19](#kv-19g19) | 第二十七批线程预取与写入策略 | Qwen3-1.7B，三种写入策略 | 9/9 PASS，336 次 exact | 验收成功 | 写回动态有 7 次部分选择，整轮中位数比最长回载多 29.114 ms |
| [KV-19H1](#kv-19h1) | 部分回载能否降低首 Token 时延 | 独立 TP1 调度实验，CPU 命中 512 Token，伴随 640 Token 真实预填充 | 用户回传恢复汇总 3/3，五次均部分回载 | 验收成功 | [测量完成](../docs/performance/kv_hierarchical_cache.md#reload-benefit)，相对最长回载 0/5 胜，TTFT 中位数高 16.800% |
| [KV-19H2](#kv-19h2) | 主动重算能否降低首 Token 时延 | 串行 TP1，CPU 命中 512 Token，无伴随计算 | 用户回传恢复汇总 3/3，五次均主动重算 | 验收成功 | [测量完成](../docs/performance/kv_hierarchical_cache.md#reload-benefit)，相对最长回载 0/5 胜，TTFT 中位数高 21.043% |
| [KV-20A](#kv-20a) | 分层缓存原生构建 | 已接入 CMake | 原四个独立目标、进程生成器与 worker 已运行，[第一批](#kv-20a3)补齐线程库 | 验收成功 | 限原定构建范围，新增页检查目标另见 [KV-20B2](#kv-20b2) |
| [KV-20A1](#kv-20a1) | 原生启动配置、预算、槽位池及分块检查 | 独立 C++ 检查 | 用户回传 native 13/13 PASS | 验收成功 | 限主机原生检查 |
| [KV-20A2](#kv-20a2) | 分层缓存原生报告的 Python 解析 | 复用完整 JSON 报告解析器 | 本地后台合成输入 21/21 PASS，退出码 0 | 验收成功 | 限 IO、策略回放及页回载的报告读取与失败判定 |
| [KV-20A3](#kv-20a3) | 线程共享库配置 | 空 Qwen3 模型 | 用户回传第一批 5/5 PASS | 验收成功 | 限启动配置、预算和非法模式拒绝 |
| [KV-20A4](#kv-20a4) | 第二批启动配置边界 | Python 命令行、程序配置和 C++ 快照 | [复验](#kv-batch2) 25/25 PASS | 验收成功 | 首轮缺 L3 提示，修复后覆盖三处拒绝入口 |
| [KV-20B](#kv-20b) | 缓存目录与队列功能 | 原 40 个原生用例 | 2026-12-22 用户回传第十三轮 CPU 组 48/48 PASS，含原 40 例 | 验收成功 | 限 CPU 上的真实目录、调度决策和注入事件，新增 8 例见 KV-19E1 |
| [KV-20B1](#kv-20b1) | 第一批目录与队列 | 主机数据及注入事件 | 用户回传 25/25 PASS | 验收成功 | 6 项淘汰、5 项目录、5 项卸载、9 项回载 |
| [KV-20B2](#kv-20b2) | 第一批 GPU 页内容和生命周期 | GPU 0，构建及链接通过 | 2026-12-22 用户回传 V100 补测 12/12 PASS，退出码 0 | 验收成功 | 首轮构建失败后仅补跑跳过项，[第一批](#kv-batch1)两轮去重共 50/50 |
| [KV-20B3](#kv-20b3) | 第二批 ARC 目录边界 | C++ 目录及只读观测副本 | [第二批](#kv-batch2) 9/9 PASS | 验收成功 | 目标值、淘汰顺序、共享前缀、失败写入与清理 |
| [KV-20B4](#kv-20b4) | 第二批 GPU 页准入与回载 | V100 GPU 0，四层 FP16 K/V 与共享读取 | [第二批](#kv-batch2) 9/9 PASS，字节差异为 0 | 验收成功 | 构造调度和延迟条件，核对实际设备数据、依赖及回收 |
| [KV-20B5](#kv-20b5) | 第四批 CPU 副本与写入 | 三种策略，每种 5 项，V100 GPU 0 | 15/15 PASS，2,162,688 个校验字节零差异 | 验收成功 | 页号变化、并发去重、单页加急、分配回滚及清空 |
| [KV-20B6](#kv-20b6) | 第五批双卡卸载队列 | 两套独立调度器，V100 GPU 0、1 | 11/11 PASS，5,488,640 字节零差异 | 验收成功 | 普通容量、提升、紧急计数与队列隔离 |
| [KV-20B7](#kv-20b7) | 第六批双卡回载队列 | 两套独立调度器，V100 GPU 0、1 | 8/8 PASS，含保护区 9,437,184 字节零差异 | 验收成功 | 最早等待、尾批、源与目标地址断点 |
| [KV-20B8](#kv-20b8) | 第九批 Qwen3.5 快照接口 | V100 GPU 0，四层构造状态，页长 128 | 22/22 PASS，656,128 个 FP32 元素零差异 | 验收成功 | 间隔、写入时机、淘汰后恢复、分支隔离和整批重试 |
| [KV-20B9](#kv-20b9) | 第十批混合模型共同恢复位置 | V100 GPU 0、1，四个分片与两个线性层 | 13/13 PASS，731,136 字节零差异 | 验收成功 | 线程模型准入，覆盖缺页、缺片、缺状态 |
| [KV-20B10](#kv-20b10) | 第十四批卸载中断、满载及重试 | 4 项调度和 3 项满载 | 7/7 PASS，415 字节零差异 | 验收成功 | 正式目录与队列，主机可控完成事件 |
| [KV-20B11](#kv-20b11) | 第十五批快照回载地址布局 | 真实状态，CPU 和 GPU 各取连续或离散 | 12/12 PASS | 验收成功 | 有效回载 320,864,256 字节，源、目标和保护区均零差异 |
| [KV-20B12](#kv-20b12) | 第二十九批三种策略的实际写入顺序 | 无缺口、依次回收两页、页和快照 | 9/9 PASS | 验收成功 | 等布局、同方向、单卡 Direct |
| [KV-20B13](#kv-20b13) | 第三十批批量追加写入与实际领页 | CPU 和 CUDA 各四组 | 8/8 PASS | 验收成功 | 页号、偏移、回收顺序和传输保护 |
| [KV-20C](#kv-20c) | 写入策略模块性能 | 两档负载，四种配置 | 2026-12-21 用户回传 wp 和 wp_high 各 28/28 PASS | 验收成功 | 限固定页序列回放，业务判优见 KV-05A |
| [KV-20D](#kv-20d) | 淘汰策略模块性能 | 11 组 LRU 与 ARC 对照 | 2026-12-21 用户回传 ep 22/22 PASS | 验收成功 | 限固定流量及容量扫描 |
| [KV-20E](#kv-20e) | Qwen3 正式生成一致性 | Qwen3-1.7B，TP1/2/4 × Eager/Graph × 5 种配置 | 2026-12-21 用户回传 30/30 PASS，120 次 exact，总退出码 0 | 验收成功 | 限同一 TP 和执行模式内的 513 Token 对照，性能见 KV-19G |
| [KV-20E1](#kv-20e1) | 混合满页复用与生成对照 | TP2 和 DP2 × TP2 | 服务器原始报告 8/8 PASS，44/44 exact | 验收成功 | 含两组无缓存基准，生成对照零告警，8 组均确认进程回收 |
| [KV-20E2](#kv-20e2) | 第二批纯 Decode 页和历史改写 | TP2，Eager 与 Graph | [第二批](#kv-batch2) 18/18 PASS，44/44 exact | 验收成功 | 包含 4 个无缓存基准，热读和淘汰后回载分别核对两卡 |
| [KV-20E3](#kv-20e3) | 第七批在途写入与正式生成 | TP1 Eager、Graph，分别含无缓存基准 | 6/6 PASS，20/20 exact | 验收成功 | 延迟完成确认，首次重访重算，后续恢复 |
| [KV-20E4](#kv-20e4) | 第八批逐层等待与索引发布 | 两种模式，整批预等待和逐层等待 | 4/4 PASS，20/20 exact | 验收成功 | 逐层检查 56 个分量，另起读者检查可见性 |
| [KV-20E5](#kv-20e5) | 第八批单页分量重试 | 两种模式，3 个分量各 2 种失败 | 12/12 PASS，60/60 exact | 验收成功 | 仅指定分量多尝试一次，重访无故障 |
| [KV-20E6](#kv-20e6) | 第十一批 Qwen3.5-4B 整模快照与重访 | 单卡 FP16，无缓存、仅 Prompt、含 Decode | 3/3 PASS，6/6 exact | 验收成功 | 最终页长 128，重访时两组均从 CPU 复用 384 Token |
| [KV-20E7](#kv-20e7) | 第十二批 Qwen3.5-4B 快照备份时机及内容 | 18 组策略组合及无缓存基准 | 复测 19/19 PASS，36/36 exact | 验收成功 | 45 份快照共 1,203,240,960 字节零差异 |
| [KV-20E8](#kv-20e8) | 第十三批 Qwen3.5-4B 独立停算与前缀续算 | 非 MTP，分块配置 128、256、512 | 17/17 PASS，10/10 exact | 验收成功 | 同分块 10 份快照 267,386,880 字节零差异，续算实际命中 256 |
| [KV-20E9](#kv-20e9) | 第二十批 Qwen3.5-4B 单草稿快照重访 | 仅输入和含生成两种写入范围 | 3/3 PASS，6/6 exact | 验收成功 | 实际执行 MTP 验证，换入 512 后继续生成 |
| [KV-20E10](#kv-20e10) | 第二十一批 MTP 混合快照连续重访标定 | 单卡，单草稿，2 种写入范围 | 首轮 1/3，修复复测 3/3 PASS，26/26 exact | 验收成功 | 每组前 3 次默认，第 4 至 6 次按估时选择 |
| [KV-20E11](#kv-20e11) | 第二十六批 MTP 同输入快照和续算 | 分块 256 和 128，含独立基准 | 17/17 PASS | 验收成功 | 同分块 10 份状态共 286,253,056 字节一致。附加连续重访回归 3/3 |
| [KV-20E12](#kv-20e12) | 第二十六批 MTP 分块 512 长请求 | 600 输入，生成 201，快照间隔 256 | 基准成功，快照组失败，1/2 | 未通过 | 第 3 个输出 82，基准 220。无候选证据，达到排查时限 |
| [KV-20E13](#kv-20e13) | 第二十八批线程双请求抢占与重试 | 两页前缀及独立重访的单层失败 | 6/6 PASS | 验收成功 | 15 次 exact、5 次 top5，保留 exact 告警 |
| [KV-20E14](#kv-20e14) | 第二十八批三请求抢占后重新匹配 | 缺一页，剩一页 | 4/4 PASS，15 次 exact | 验收成功 | GPU 128，CPU 补 128 或放弃回载 |
| [KV-20E15](#kv-20e15) | 第二十八批标定后抢占与生成 | 三请求，预热六组 | 修复后 2/2 PASS，23 次 exact | 验收成功 | 估时 8 次，默认 0 次，暂缓 6 次 |
| [KV-20F](#kv-20f) | 容量及传输压力 | 三组压力序列，LRU 与 ARC | 2026-12-21 用户回传 stress 6/6 PASS | 验收成功 | 限反复淘汰、回载、容量及传输错误检查，长稳另见 KV-20G |
| [KV-20G](#kv-20g) | ST-10 分层缓存长稳 | [四卡独立 TP1，30 分钟](../test/distributed/start_hicache_soak.sh) | 2026-12-22 用户回传 [NCCL 2.29.7 复验](#kv-20g7) 4/4，退出码 0 | 验收成功 | 仅限四个独立会话。2.28.3 首轮通过 2/4，保留两项失败 |
| [KV-20G1](#kv-20g1) | Graph 长稳 | LRU、ARC 各 1 个会话 | NCCL 2.29.7 复验 2/2 PASS | 验收成功 | 首末段 RSS 中位数分别增加 0.027、0.020 MiB，显存持平 |
| [KV-20G2](#kv-20g2) | Eager 长稳 | LRU、ARC 各 1 个会话 | NCCL 2.29.7 复验 2/2 PASS | 验收成功 | 首末段 RSS 中位数分别增加 0.020、0.012 MiB，首轮两项越界见历史记录 |
| [KV-20G3](#kv-20g3) | 四组主机 RSS 增长对照 | 四卡独立 TP1 Eager，每卡 600 个正式请求 | 2026-12-22 用户回传 4/4 采集通过，退出码 0 | 验收成功 | 关闭前缀缓存仍增长 22.895 MiB。四组 RSS 增量均来自匿名内存 |
| [KV-20G4](#kv-20g4) | 单卡堆内存增量与回收对照 | GPU 0，TP1 Eager，关闭前缀缓存 | 2026-12-22 用户回传 1/1，退出码 0 | 验收成功 | 两次回收后 RSS 净增 11.391 MiB，glibc 已分配量净增 11.284 MiB |
| [KV-20G5](#kv-20g5) | NCCL 空组主机内存复现 | 本地 CPU，CUDA 12 预编译库 2.28.3 与 2.29.7，各含版本查询对照 | 2026-12-22 本地采集 4/4，退出码 0 | 验收成功 | 2.28.3 空组每次增加 176 字节，2.29.7 为 0。未执行 GPU 集合通信 |
| [KV-20G6](#kv-20g6) | 单卡推理中验证 NCCL 对内存增长的影响 | GPU 0，TP1 Eager，关闭前缀缓存，同一进程副本和输入 | 2026-12-22 用户回传 1/1 PASS，退出码 0 | 验收成功 | 实际加载 2.29.7 cu12 后，300 个请求的回收后 RSS 净增从 11.391 降至 0.000 MiB |
| [KV-20G7](#kv-20g7) | 更换 NCCL 后复验四卡长稳 | 沿用 KV-20G 的四组配置、时长和判据 | 2026-12-22 用户回传 4/4 PASS，完整报告，退出码 0 | 验收成功 | 1802 秒，24470 个请求（含预热）。首末段 RSS 增量最大 0.027 MiB，四个进程均已回收 |
| [KV-20G8](#kv-20g8) | V100 NCCL 版本锁与进程检查 | 本地 Python 回归和预编译库加载 | 2026-12-22 本地 39/39，退出码 0 | 验收成功 | 实际库 SHA256 与单卡复验相同，覆盖旧版、混装、错包和会话回收 |
| [KV-20G9](#kv-20g9) | 新实例安装与锁定 NCCL | Ubuntu 24.04 x86_64，运行库与开发包 | 已统一 V100 安装入口，待新实例安装和重复执行 | 未验收 | 核对两个包的版本、hold 状态和实际加载库 |
| [KV-20G10](#kv-20g10) | Vast 镜像恢复 NCCL | 新导出目录构建镜像并检查实际加载库 | 已更新导出与恢复检查，待构建验证 | 未验收 | 旧镜像不自动升级 |
| [KV-20G11](#kv-20g11) | NCCL 2.29.7 多卡通信 | V100，TP2、TP4 各覆盖 Eager 和 Graph | 2026-12-22 用户回传 4/4 PASS，16/16 exact，退出码 0 | 验收成功 | 各 Rank 均加载 2.29.7 cu12，组内 AllReduce 计数一致且逐请求增长。仅验收通信与生成 |
| [KV-20H](#kv-20h) | 分布式多副本兼容 | 已验证 TP、DP 与 Attention DP/EP | DT-02 至 DT-04 及取消 58/58，[DT-05](#kv-20h6) 12/12 | 验收成功 | 生成对照 366 次 exact、4 次 top5。PD 分离另见 KV-06 系列 |
| [KV-20H1](#kv-20h1) | DT-03 普通 DP 缓存隔离 | DP2 × TP1，Eager、Graph | 4/4 PASS（含两组基准），28/28 exact | 验收成功 | 4 次跨副本首查均未命中，原副本各回载 512 Token |
| [KV-20H2](#kv-20h2) | DT-04 副本间隔离及 TP 组内协同回载 | DP2 × TP2，Eager、Graph | 6/6 PASS（含两组基准），56/56 exact | 验收成功 | 8 次跨副本首查均未命中，8 次组内回载的恢复位置与分片字节数均符合预期 |
| [KV-20H3](#kv-20h3) | DT-02 单 Rank 缺少 KV 分片 | Dense TP2，Eager、Graph | 2026-12-22 用户回传 14/14 PASS（含两组基准），56/56 exact，退出码 0 | 验收成功 | 互换 Rank 后均按较短前缀恢复 0、256、512 Token，每卡回载 0、14、28 MiB |
| [KV-20H4](#kv-20h4) | DT-02 单 Rank 回载传输失败 | Dense TP2，Eager、Graph | 2026-12-22 用户回传 16/16 PASS，52/52 生成对照 exact，退出码 0 | 验收成功 | 含 2 组无缓存基准、2 组正常回载、8 组重试恢复和 4 组重试耗尽 |
| [KV-20H4A](#kv-20h4a) | DT-02 单次失败后的协同恢复 | 两卡交替注入提交或完成确认失败 | 首次提交 4/4、完成确认 4/4 PASS | 验收成功 | 仅故障分量重试 1 次，两卡均恢复 128 Token |
| [KV-20H4B](#kv-20h4b) | DT-02 同一分量连续两次提交失败 | 两卡交替注入 | 4/4 PASS | 验收成功 | 每个目标请求尝试 2 次后整组报错，输出 0 Token，会话失效，进程均已回收 |
| [KV-20H5](#kv-20h5) | TP2 回载期间发出取消后的安全清理 | Dense TP2，Eager、Graph | 2026-12-22 用户回传 8/8 PASS，32/32 生成对照 exact，退出码 0 | 验收成功 | 4 次取消均零输出，引用检查、活动页释放、同会话热读、清空后冷读及进程回收通过 |
| [KV-20H5A](#kv-20h5a) | 最后一个依赖请求取消后停止多余提交 | Dense TP2，已接入分批检查与全组表决 | 2026-12-22 用户回传 V100 10/10 PASS，50/50 exact，退出码 0 | 验收成功 | Eager、Graph 各两组提前取消均新增 0 批，重访各卡均重新回载 56 批。迟到取消按已完成页处理 |
| [KV-20H6](#kv-20h6) | 第二十四批 DT-05，Attention DP/EP 跨副本与本地重访 | Qwen1.5-MoE-A2.7B-Chat | V100 12/12 PASS | 验收成功 | 92 次 exact，4 次 top5，保留 4 条 exact WARNING |
| [KV-20I](#kv-20i) | 清理 C.67127049 上的 Qwen3-1.7B | 全部实测和复测结束 | 核对原始版本并删除 9 个文件 | 验收成功 | 仅删除本次下载的模型目录，保留 Qwen3.5-4B |
| [KV-20J](#kv-20j) | KV 分层缓存性能结果独立归档 | [Markdown 汇总](../docs/performance/kv_hierarchical_cache.md)及 [XLSX 明细](../docs/performance/kv_hierarchical_cache.xlsx) | 已核对 33 张工作表 | 验收成功 | 历史 322 项保留首轮长稳两项失败，另含逐层回载 5、线程长前缀 4、实际页搬运 81、并发卸载 10 和跨批次预取 9 项 |
| [KV-20K](#kv-20k) | 整个 KV 测试结束后停止 Vast.ai 实例 | C.67127049 | 16:30 UTC 停止命令返回 0，SSH 随即断开，重连被拒绝 | 已执行，平台终态未回读 | 仅请求停止，保留磁盘。实例内控制通道随停机断开 |
| [RT-01](#rt-01) | 实例内路由统一与默认 load | 部分实现（PD/配置已接入） | 待验证 | 未验收 | 核对完整服务共用与默认/显式策略 |
| [RT-02](#rt-02) | 健康副本轮询与忙碌目标排队 | 待核对 | 待核对 | 未验收 | 核对两类后端与完整服务的覆盖 |

### 推理服务可观测性与性能监控

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| [OBS-01](#obs-01) | 推理性能（TTFT、ITL、输出吞吐量） | 已接入首 Token、Token 间隔和吞吐量 | Python 吞吐复算通过，待服务验证 | 未验收 | 用请求时间戳和输出 Token 数复算 |
| [OBS-02](#obs-02) | 资源利用（GPU 利用率、显存占用、内存带宽） | 待核对 | 待验证 | 未验收 | 由外部工具独立采集，按设备和采样时间核对硬件读数 |
| [OBS-03](#obs-03) | 缓存监控（KV Cache 使用率、前缀缓存命中率） | 已接入 L2 容量及命中计数 | Python 指标口径通过，待服务验证 | 未验收 | 对照页池占用和前缀复用记录 |
| [OBS-04](#obs-04) | 调度监控（排队时间、请求并发数、抢占次数） | 已接入排队、并发及线程抢占统计 | 待调度事件验证 | 未验收 | 对照请求入队、运行和抢占事件 |
| [OBS-05](#obs-05) | 推理服务指标采集开关 | 已接入两类推理服务的指标开关 | Python 开关配置通过，待服务验证 | 未验收 | 验证开启后实际采集，核对默认关闭时跳过额外统计 |

### 验证规则

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| [QA-01](#qa-01) | 全项目准确性判定与 WARNING 迁移 | 部分实现（2026-11-28 三级接受；生成不再 numeric） | 共享比较器、HF 及 PD Token-only 适配的 CPU 范围已通过，见 QA-02；其余入口与 GPU 待验 | 部分验收 | 补齐 PD 同请求候选证据，继续核对其他入口；历史报告保留 |
| [QA-02](#qa-02) | 三级生成判定、汇总及退出码的 CPU 回归 | 已实现（Python） | 已通过（5 份后台脚本共 45 个测试方法，退出码均 0） | 验收成功 | 范围仅限纯 Python 判定/编排；不替代 GPU、全项目迁移或 PD 候选采集 |

### WeaveInfer 本地迁移

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| [REPO-04](#repo-04) | 本地主目录更名 | 已迁移 | 新旧入口均定位到同一工作区 | 验收成功 | 新会话使用新路径 |
| [REPO-05A](#repo-05a) | Git 工作树关联 | 已修复 | 3 个工作树双向关联、分支和提交核对通过 | 验收成功 | 保持关联工作树原位置 |
| [REPO-05B](#repo-05b) | 历史测试文件和软链接 | 已迁移 | 57 个链接目标、5,707 个普通文件核对通过 | 验收成功 | 保留原始记录 |
| [REPO-05C](#repo-05c) | 本地编辑器路径 | 已更新 | 278 条编译数据库记录路径均有效 | 验收成功 | 从新目录打开工程 |
| [REPO-05D](#repo-05d) | 启动脚本及操作示例路径 | 已更新 | Shell 语法和路径静态核对通过 | 验收成功 | 服务器运行前核实实际目录 |
| [REPO-07A](#repo-07a) | 原生构建目标名称 | 已更名 | 4 份 CMake 配置的目标引用与结构静态核对通过 | 验收成功 | 服务器编译见 REPO-07D、07E |
| [REPO-07B](#repo-07b) | 原生库与 Python 安装清单 | 已更新 | 三平台库名、发行名、包目录及进程文件清单静态核对通过 | 验收成功 | V100 本机打包和加载见 REPO-07F1、07G |
| [REPO-07C](#repo-07c) | 编译安装脚本与启动示例 | 已更新 | 31 个 Shell、58 个 Python 文件语法及中英文首页引用静态核对通过 | 验收成功 | 按新名称重新构建 |
| [REPO-07D](#repo-07d) | 线程后端原生库编译 | 已构建 SM70 线程库 | 用户回传 C.66170193 构建、动态库和设备检查 3/3 PASS，退出码 0 | 验收成功 | 已用于 [V100 本机验证包](#repo-07f1)，模型生成另验 |
| [REPO-07E](#repo-07e) | 进程后端原生产物构建 | 已构建 SM70 进程包 | 用户回传 C.66170193 构建 170/170、BUILD PASS | 验收成功 | 线程后端及本机验证包分别见 REPO-07D、REPO-07F1 |
| [REPO-07F](#repo-07f) | 多架构及其他发行包构建 | 已更新脚本 | 用户决定不再测试 | 已取消（未验收） | 不再安排，V100 本机验证包见 REPO-07F1 |
| [REPO-07F1](#repo-07f1) | V100 本机验证包 | 复用 SM70 线程库和进程包 | 用户回传 C.66170193 的 weaveinfer 0.1.7.1 打包及清单检查 PASS | 验收成功 | 仅覆盖本机 CPython 3.12 包，发行变体见 REPO-07F |
| [REPO-07G](#repo-07g) | 安装后的原生库加载 | 已更新入口 | 用户回传 C.66170193 准备、正式加载、缺库报错和恢复 4/4 PASS，退出码 0 | 验收成功 | 同一环境的模型生成见 [TP1](#repo-08h) 和 [TP4](#repo-08i) |
| [REPO-07G1](#repo-07g1) | V100 安装包内的原生产物 | 复用独立 CUDA 12.6 | 用户回传 native PASS，线程库和 PD 扩展均来自新虚拟环境 | 验收成功 | 直接加载、设备注册、PD ABI 和进程程序权限，正式入口见 REPO-07G |
| [REPO-08A](#repo-08a) | C++ / CUDA C++ 命名空间 | 已迁移 | 命名空间及 3 个构建入口静态核对通过 | 验收成功 | 原生构建见 REPO-07D、07E |
| [REPO-08B](#repo-08b) | Python 包与打包清单 | 已迁移 | 导入路径、安装清单及同名包隔离检查通过 | 验收成功 | V100 本机打包和加载见 REPO-07F1、07G |
| [REPO-08C](#repo-08c) | CLI 命令与参数解析 | 已迁移 | 帮助、版本、示例参数及模拟设备配置检查通过 | 验收成功 | 实际安装命令见 REPO-08E |
| [REPO-08D](#repo-08d) | 环境变量迁移与配置读取 | 已迁移 | 前缀映射、缓存配置及 PD 认证信息过滤通过 | 验收成功 | 按迁移说明更新外部部署配置 |
| [REPO-08E](#repo-08e) | 安装后的 CLI 入口 | 已更新 | 用户回传 install、cli、uninstall 均 PASS，版本 0.1.7.1，整轮退出码 0 | 验收成功 | 保留本机 wheel，原测试虚拟环境已卸载该包 |
| [REPO-08F](#repo-08f) | GGUF 模型加载 | 已适配 | 用户决定不再测试 | 已取消（未验收） | 保留实现，不再安排测试 |
| [REPO-08G](#repo-08g) | 可选 Pybind11 扩展导入 | 已更新 | 用户决定不再测试 | 已取消（未验收） | 保留实现，不再安排测试 |
| [REPO-08H](#repo-08h) | 已安装 CLI 的 Qwen3 单卡生成 | 复用 V100 本机包 | 用户回传 C.66170193 的 TP1 PASS，GPU 0 生成 16 个 token，包内路径、KV 释放和进程退出检查通过 | 验收成功 | 保留该条中文请求作为 [TP4](#repo-08i) 对照 |
| [REPO-08I](#repo-08i) | 已安装 CLI 的 Qwen3 四卡 TP 生成 | 复用 V100 本机包 | 用户回传 GPU 0–3 的 TP4 PASS，16/16 个 token 和文本与 TP1 一致，整轮 2/2 PASS，退出码 0 | 验收成功 | 包内程序路径、KV 释放和进程退出检查通过，限同一条请求 |
| [REPO-09A](#repo-09a) | C.66162909 硬件与互联快照 | 已采集 | 用户回传 4 张 V100，6 对 NV2，P2P 读写均为 12/12 OK | 验收成功 | 仅覆盖原机设备及拓扑查询 |
| [REPO-09B](#repo-09b) | C.66162909 的 V100 编译依赖 | 已隔离准备 CUDA 12.6、NCCL cu12 和 pybind11 | 用户回传 V100 ENV PASS，支持 SM70，退出码 0 | 验收成功 | 仅覆盖原机独立环境 |
| [REPO-09C](#repo-09c) | 进程后端双卡、四卡 NCCL 求和 | 进程后端正式 worker | 用户回传 C.66170193 双卡各 3、四卡各 10，均 PASS，退出码 0 | 验收成功 | 仅覆盖 FP32 标量求和 |
| [REPO-09D](#repo-09d) | C.66170193 硬件和任务快照 | 已采集 | 用户回传 4 张 V100，6 对 NV2，P2P 读写均为 12/12 OK，采集时无 GPU 进程 | 验收成功 | 仅覆盖新机硬件与任务查询 |
| [REPO-09E](#repo-09e) | C.66170193 的代码和编译环境 | 已准备独立 CUDA 12.6、NCCL cu12 和 pybind11 | 用户回传 V100 ENV PASS，nvcc 12.6.85 支持 SM70，退出码 0 | 验收成功 | 编译和通信分别见 REPO-07E、REPO-09C |
| [REPO-09F](#repo-09f) | 构建目录的 PD 扩展和进程 worker 依赖 | 进程包加载 | 用户回传 C.66170193 的扩展路径、动态依赖及 LOAD PASS | 验收成功 | 安装后的库加载另见 REPO-07G |
| [REPO-09G](#repo-09g) | Qwen3-1.7B 进程单卡生成 | 复用 SM70 进程包 | 用户回传 C.66170193 复测 TP1 PASS，输入 23、输出 16 个 token | 验收成功 | 限本条中文贪心请求 |
| [REPO-09H](#repo-09h) | Qwen3-1.7B 进程 TP2 生成 | 同输入单卡对照 | 用户回传 TP2 PASS exact，16/16 个 token 和文本与 TP1 一致 | 验收成功 | 限本条中文贪心请求 |
| [REPO-09I](#repo-09i) | Qwen3-1.7B 进程 TP4 生成 | 同输入单卡对照 | 用户回传 TP4 PASS exact，16/16 个 token 和文本与 TP1 一致 | 验收成功 | 限本条中文贪心请求 |
| [REPO-09J](#repo-09j) | Qwen3-1.7B 普通 DP4×TP1 | 进程后端轮询分配 | 用户回传 4/4 个请求 PASS exact，覆盖全部 4 个副本 | 验收成功 | 每请求输出 16 个 token，对照 DP1×TP1 |
| [REPO-09K](#repo-09k) | Qwen3-1.7B 混合 DP2×TP2 | 进程后端轮询分配 | 用户回传 2/2 个请求 PASS exact，覆盖两个 TP2 副本 | 验收成功 | 每请求输出 16 个 token，对照 DP1×TP2 |
| [REPO-09L](#repo-09l) | 合成 Qwen2 MoE 的 Attention DP4 + EP4 自由生成 | Eager，关闭前缀缓存 | 用户回传 4/4 请求 PASS exact，四卡执行检查 PASS | 验收成功 | 每条 8 个 token，独立 CPU 对照 |
| [REPO-09M](#repo-09m) | 合成 Qwen2 MoE 的 Attention DP4 + EP4 解码图回放 | CUDA Graph，关闭前缀缓存 | 用户回传 4/4 请求 PASS exact，每卡捕获 1 次、回放 7 次 | 验收成功 | 限本轮合成模型的解码回放 |
| [REPO-09N](#repo-09n) | Qwen1.5-MoE-A2.7B-Chat 官方模型文件 | 指定 revision 与本地目录 | 用户回传 C.66170193 整轮退出码 0，已通过文件与 8 分片索引前置校验 | 验收成功 | 限本次所选模型文件 |
| [REPO-09O](#repo-09o) | 四卡 V100 的 Transformers 独立生成参考 | FP16，按层放置 | 用户回传整轮 PASS，四卡放置检查及 4 条独立参考均通过 | 验收成功 | 仅用于该批生成对照 |
| [REPO-09P](#repo-09p) | 真实 Qwen1.5 MoE 的 Attention DP4 + EP4 生成对照 | Eager / CUDA Graph，前缀缓存关 / 开 | 用户回传 38/38 PASS，32 次常规生成与 2 次前缀路由生成均 exact，4 项执行检查通过 | 验收成功 | 限 4 条输入，不涵盖完整批次不变性或性能 |
| [REPO-09Q](#repo-09q) | 更名后 PD 协议及逻辑映射 | C++ 核心，模拟传输完成 | 用户回传 C.66170193 protocol 41/41 PASS，退出码 0 | 验收成功 | 仅协议、映射与控制逻辑 |
| [REPO-09R](#repo-09r) | 更名后 PD Router 重试边界 | HTTP 故障注入 | 用户回传 C.66170193 router 20/20 PASS，退出码 0 | 验收成功 | 完整服务及 PD 路由重试与响应 |
| [REPO-09S](#repo-09s) | 更名后 PD 副本配对控制 | 注入拓扑和 RPC | 用户回传 C.66170193 pairing 35/35 PASS，退出码 0 | 验收成功 | 仅配对控制 |
| [REPO-09T](#repo-09t) | 更名后 PD 跨进程 KV 传输 | 四卡 V100，CUDA IPC，pull / push | 用户回传 C.66170193 ipc 24/24 PASS，退出码 0 | 验收成功 | 传输、拒绝和取消，模型生成另验 |
| [REPO-09U](#repo-09u) | Qwen3-1.7B 普通 TP2 完整服务基线 | GPU 2、3，Eager，关闭前缀缓存 | 用户回传 C.66170193 整轮 45/45 PASS，基线阶段 15 项、21 条记录完整 | 验收成功 | 生成基线，供 REPO-09V/W 对照 |
| [REPO-09V](#repo-09v) | Qwen3-1.7B 四卡 TP2 → TP2 生成对照（pull） | P 用 GPU 0、1，D 用 GPU 2、3 | 用户回传整轮通过，含 pull 15/15、21/21 exact | 验收成功 | Eager、前缀缓存关闭，核对 D 端 KV 拉取和请求释放 |
| [REPO-09W](#repo-09w) | Qwen3-1.7B 四卡 TP2 → TP2 生成对照（push） | P 用 GPU 0、1，D 用 GPU 2、3 | 用户回传 push 15/15 PASS、21/21 exact，总退出码 0 | 验收成功 | Eager、前缀缓存关闭，核对 P 端 KV 推送和请求释放 |
| [REPO-09X](#repo-09x) | Qwen3-1.7B TP2 完整服务基线（Graph + Prefix） | GPU 2、3 | 用户回传 C.66170193 整轮 45/45 PASS，含基线 15 项、21 条记录 | 验收成功 | 基线供 REPO-09Y/Z 对照 |
| [REPO-09Y](#repo-09y) | Qwen3-1.7B 四卡 TP2 → TP2 生成对照（Graph + Prefix，pull） | P 用 GPU 0、1，D 用 GPU 2、3 | 用户回传整轮通过，含 pull 15/15、21/21 exact | 验收成功 | P 前缀复用、D 图回放及 KV 拉取 |
| [REPO-09Z](#repo-09z) | Qwen3-1.7B 四卡 TP2 → TP2 生成对照（Graph + Prefix，push） | P 用 GPU 0、1，D 用 GPU 2、3 | 用户回传 push 15/15 PASS、21/21 exact，D 每卡回放 161 次，总退出码 0 | 验收成功 | P 端推送 1,176 批 KV，核对两端执行及卸载 |
| [REPO-10A](#repo-10a) | Qwen1.5 MoE 关闭前缀缓存的批次不变性抽查（Eager） | Attention DP4 + EP4，SM70 专家 GEMM | 用户回传 C.66170193 并发 1、4、8 各 5 轮，排除基线后 64/64 exact | 验收成功 | 限固定输入 1,024、输出 128，缓存开启另验 |
| [REPO-10B](#repo-10b) | Qwen1.5 MoE 关闭前缀缓存的批次不变性抽查（CUDA Graph） | Attention DP4 + EP4，SM70 专家 GEMM | 用户回传 65/65 exact，四卡各组均有回放，整轮 129/129、退出码 0 | 验收成功 | 与 REPO-10A 共用基线，限本轮输入和并发 |
| [REPO-10C](#repo-10c) | Qwen1.5 MoE 热缓存单请求生成对照（Eager 和 Graph） | 四个 rank 各预热一次 | 用户回传两种模式各 5 条 Top-5，合计 0/10 exact，退出码 0 | 验收成功 | 限三级生成对照。10 条均复用 1,023 个 token，逐 token 一致性见 [EP-01](#ep-01) |
| [REPO-10D](#repo-10d) | Qwen1.5 MoE 每轮清空缓存后并发 8 的生成对照（Eager 和 Graph） | Attention DP4 + EP4，按实际复用量分组 | 用户回传两种模式各 20 条未命中 exact、20 条命中 Top-5，合计 40/80 exact，退出码 0 | 验收成功 | 限三级生成对照。40 条命中均在第 99 步出现差异，见 [EP-01](#ep-01) |
| [REPO-10E](#repo-10e) | Qwen1.5 MoE 无前缀缓存的 Eager 与 CUDA Graph 端到端性能对照 | 复用 SM70 进程包和正式测速入口 | 用户回传 C.66170193 的 6/6 PASS，退出码 0，最高输出吞吐量为 58.435 token/s（Graph，并发 4） | 验收成功 | 保留输入 1,024、输出 128 的性能基线，本轮回归结束 |

### 已完成事项

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| [DOC-01](#doc-01) | PD 设计、功能清单与框架图整理 | 已实现 | 已通过（文档检查） | 验收成功 | 保留说明；功能验收单独跟踪 |
| [DOC-02](#doc-02) | TP 框架图与配套 README | 已实现（SVG、Markdown） | 已通过（2026-11-30 图文与源码核对、链接及 SVG 结构静态检查） | 验收成功 | 保留可编辑图与实现定位；范围仅限文档交付 |
| [DOC-03](#doc-03) | WeaveInfer 中英文首页与架构说明 | 已更新 | 已通过（链接、示例参数、模拟设备分组静态核对） | 验收成功 | 仅限文档，后续更改构建目标和命令名时同步示例 |

## 需求与验证详情

以下折叠区保留原始需求和历史记录，包括当时的“实现、验证、下一步”。
**当前状态以表格和每项开头为准**；历史“尚未实现”不覆盖后续代码接入，历史“已实现”不覆盖后续回退。
前缀问题的诊断、修复和复验步骤集中在 EP-01；验收阶段一也引用同一事项，避免重复计数。

<details>
<summary>历史状态口径（2026-11-21 / 2026-11-26）</summary>

状态核对日期：2026-11-21。每条待办分别记录**实现、验证、下一步**；“已有实现”或
“已有脚本”不等于验收通过。“待核对”表示尚未取得足够结果，不代表确定未运行。
服务器结论依据用户回传，未通过 SSH 读取。完成并通过所需验证的待办保留条目及其专属说明，
标记“验收成功”；下面已通过的局部结果作为未完成事项的验收证据保留，不代表整个事项验收通过。

2026-11-26 准确性比对规则已更新为全项目适用：优先 exact、Top-5、Top-5 加容差，数值比对
放最后；前三种比对不通过仍判 FAIL，仅数值性比对不通过记 WARNING。
下文历史 FAIL 仍按原报告保留，不代表新规则已接入脚本；
迁移状态见[全项目准确性比对规则](#全项目准确性比对规则)。

</details>

<a id="tp-01a"></a>

**TP-01a｜查表参考与故障识别**　2026-12-27 后台记录 `20261227T181506Z_vocabulary_embedding_200f961a`，退出码 0。合成检查包括归属错误、截断、丢失、合并数值偏差、误拒绝、漏拒绝及非有限输出。注入的单个向量元素偏差仅用于检查告警判定。

<a id="tp-01b"></a>

**TP-01b｜单卡查表**　使用[第 7.2 节](../docs/tp/IMPLEMENTATION_PLAN.md#tp-embedding-lookup)的设备入口，按位对照完整行，覆盖负数、越界、小数、NaN 和无穷大。

<a id="tp-01c"></a>

**TP-01c｜双卡合并**　独立核对每卡贡献和合并后结果，未命中卡必须写零。非法 ID 必须在两张卡均留下越界标记，不得读到非零填充值。

<a id="tp-01d"></a>

**TP-01d｜四卡合并**　用[词表边界](#tp-04c6a)的 1001 行示例分别检查紧凑与对齐表。四张卡均应取得相同完整向量。整模型生成与 Graph 回放由 [TP-02](#tp-02) 单独验收。

<a id="tp-04"></a>

<details>
<summary>TP-04｜移除旧线程推理后端</summary>

2026-12-16 用户要求将移除旧线程推理后端列入待办。先核对模型、量化格式和 CPU/GPU
混合推理等功能的依赖，迁移需要保留的功能，再将默认入口切换到进程后端，移除线程后端
专用实现、配置和构建打包项，保留共用算子与基础组件。

验收时确认默认入口使用进程后端，旧线程后端不再可选，保留的推理功能可在移除后正常运行。

2026-12-23 用户确认最终全项目取消线程后端，从 Qwen3.5 开始迁移。见[Qwen3.5 进程后端迁移设计方案](../docs/tp/QWEN35_PROCESS_MIGRATION.md)。
用户明确要求[分阶段编码，分项验收](../docs/tp/QWEN35_PROCESS_MIGRATION.md#development-and-validation)。按代码依赖连续推进，后续开发无需逐阶段等待验收，可以合并送测并按各项证据独立判定。
2026-12-25 用户确认按[原四部分讨论安排](../docs/tp/QWEN35_PROCESS_MIGRATION.md#decision-history)组织讨论，保留原有编号与结论。架构共同讨论，关键策略提供完整建议供决策，接口细节集中审阅。
2026-12-26 用户确认[第 20.6 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#backend-retirement)，[原 12 项架构设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#topic-map)讨论完成。[图 125](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-backend-retirement)说明移除条件和验证顺序。先按[依赖清单](#tp-04a)确认保留能力全部迁移并通过验证，完成[各入口默认切换](#tp-04j)。删除前保留可回滚的 Git 版本，删除后分别核对干净构建、发行包安装、各入口和全项目回归证据。

按[十阶段实施计划](../docs/tp/IMPLEMENTATION_PLAN.md)连续开发，首轮为 Qwen3.5-4B 文本单卡。旧版[整模重访](#kv-20e6)、
[独立停算](#kv-20e8)及 [MTP 记录](#kv-20e11)保留原适用范围。进程版独立验收。

<a id="tp-04a"></a>

**TP-04A｜依赖清单**　[首轮依赖与验收入口](../docs/tp/IMPLEMENTATION_PLAN.md#tp1-delivery)。逐入口追踪到原生调度与打包依赖，覆盖量化、混合推理、非 CUDA 平台、服务和直接调用。每项有保留或调整依据、替代路径及对应验收对象。未决定的能力不得直接删除。

<a id="tp-04a1"></a>

**TP-04A1｜主机侧构建**　开启进程后端，分别构建 `weaveinfer_tp_check` 与 `weaveinfer_executor_check`。记录构建选项及完整输出。协议、状态机及进程故障用例另按相应功能验收。

<a id="tp-04a2"></a>

**TP-04A2｜CUDA 构建**　启用进程后端和 CUDA，构建 `weaveinfer_tp_worker`、`weaveinfer_tp_generate`、`weaveinfer_qwen35_reference`。核对核心对象、CUDA 和 NCCL 链接。构建结果只用于本项，生成与资源回收另验。

<a id="tp-04b"></a>

**TP-04B｜统一模型执行接口**　2026-12-23 用户确认采用[统一模型执行接口](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-executor)。2026-12-26 用户确认[第 11.1 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-roles)保留七个接口，分开[请求初始化](#tp-04b1)与[批次执行](#tp-04b2)，其余五项职责不变。Qwen3、Qwen3.5 和后续模型分别实现该接口，普通 TP 工作进程按模型选择本卡执行器。

以现有 Qwen3 为对照，核对加载、请求初始化、批次执行、请求结束、状态查询、缓存清理及卸载行为，覆盖取消和异常清理。Qwen3.5 权重加载与生成分别由 [TP-04C](#tp-04c) 和 [TP-04D](#tp-04d) 验收。

2026-12-26 用户整体确认[第 11.4 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-signatures)的七个进程内 C++ 接口、[参数与返回结构](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-data)、[异步完成方式](#tp-04b11)和[公共错误码](#tp-04b12)。批次行为沿用[批次输入](#tp-04b7)、[分数交接](#tp-04b8)、[实际进度](#tp-04b9)和[异常反馈](#tp-04b10)的验证范围。回收结果和跟踪流程分别见 [TP-04S21](#tp-04s21) 和 [TP-04S22](#tp-04s22)。

<a id="tp-04b1"></a>

**TP-04B1｜请求上下文初始化与缓存恢复**　2026-12-26 用户确认 [`BeginRequest` 只初始化请求上下文并按需恢复缓存](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-roles)。沿正式进程入口分别提交未命中缓存和部分命中前缀的请求，对照[图 72](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-executor)核对本卡上下文、实际恢复位置和资源归属。未命中时输入进度从零开始，部分命中时仅记录已恢复的前缀，初始化本身不得执行 Prefill、Decode 或采样。

<a id="tp-04b2"></a>

**TP-04B2｜统一批次计算入口**　2026-12-26 用户确认 [`ExecuteBatch` 统一执行 Prefill、Decode 和混合批次](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-roles)。沿正式进程入口对照各轮计划和实际计算范围，检查首块从确认的恢复位置开始且只计算一次，后续分块按进度续算。覆盖纯 Prefill、纯 Decode 和[图 65](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-ipc-execute-batch)中的混合批次。核对 A 解码一步，B 的输入进度从 1536 增至 2048，B 本块不产生采样结果。跨进程指令解析见 [TP-04Q5](#tp-04q5)，混排正确性见 [TP-04L26](#tp-04l26)。

<a id="tp-04b3"></a>

**TP-04B3｜模型执行器注册与选择**　2026-12-26 用户确认[第 11.2 节的 C++ 注册表与工厂方案](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-selection)。从正式加载入口区分架构版本以及同版本的稠密模型与 MoE 模型，核对各模型登记的创建函数、加载指令中的模型类型及每个 Worker 选中的执行器一致。对照[公共协调流程](#tp-04m)，确认选择逻辑集中在注册与工厂调用处，调度器、协调器及 Worker 主流程无需按模型名称分支。

<a id="tp-04b4"></a>

**TP-04B4｜本卡执行器的创建与复用**　按[图 73](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-executor-selection)核对同一次模型加载期间各 Worker 的实例创建记录。以 TP4 为例，四个 Worker 各自在加载时创建一个本卡实例。连续和并发提交请求 A、B，核对各卡跨请求、跨批次复用实例，结束 A 后 B 可继续执行。上下文和输出隔离见 [TP-04L3b](#tp-04l3b)。

<a id="tp-04b5"></a>

**TP-04B5｜卸载时销毁执行器**　对照[模型卸载](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-unload)与普通请求结束。检查请求结束后执行器仍可复用，模型安全卸载时各卡销毁本卡实例。随后在原 Worker 中重新加载模型，核对新实例独立初始化，未沿用上一次加载的请求状态。卸载应答和进程存活见 [TP-04Q3](#tp-04q3)。

<a id="tp-04b5a"></a>

**TP-04B5a｜原进程两次加载与请求隔离**　[重载专项](../docs/tp/IMPLEMENTATION_PLAN.md#model-lifetime)用两组不同提示词复用同一请求键。逐次检查初始空占用、上下文进度、两步贪心采样和完整归还。两轮在同一组进程中完成，检查各卡 PID、设备不变和最终独立关停。

<a id="tp-04b6"></a>

**TP-04B6｜未注册模型的加载错误**　沿[模型选择流程](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-selection)检查查表失败的分支。向 Worker 下发未注册的模型类型，核对协调器收到明确的加载失败和对应模型类型，未调用其他模型的创建函数。按[启动就绪条件](#tp-04m1)检查该组没有对外接单。用[单卡进程专项](../test/distributed/begin_rejection_check.cpp)核对异步错误码、原类型、Rank、会话、指令序号及进程回收。

<a id="tp-04b7"></a>

**TP-04B7｜执行器的本卡批次输入**　2026-12-26 用户确认[第 11.3 节的七条约定](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-batch-io)。从正式进程入口执行纯 Prefill、纯 Decode 和混合批次。逐项对照[已解析的计划](#tp-04q5)与执行器实际读取的 Token、位置、KV 页映射、上下文和采样位置。改变批次顺序后，核对请求 UUID、资源代次和输入仍匹配，模型特有状态由对应执行器管理。

<a id="tp-04b8"></a>

**TP-04B8｜采样位置与 GPU 端 Logits**　按[图 74](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-executor-batch-io)核对本卡交给公共采样模块的分片只对应 A 和 C。B 的中间分块不提供采样分数，到最后一块且需要开始生成时再核对 B 的输出位置。检查默认路径直接使用设备端分数，采样计算和跨卡一致性分别见 [TP-04O](#tp-04o) 和 [TP-04Ob](#tp-04ob)。

<a id="tp-04b9"></a>

**TP-04B9｜执行器逐请求反馈进度**　对照同一批次提交后与实际完成后的记录。提前提交的下一轮未执行时不得推进进度。核对[示例批次](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-batch-io)完成后 A、C 各推进一步，B 从 1536 推进到 2048，必要的资源变化归入对应请求及资源代次。Worker 向协调器的跨进程反馈见 [TP-04Q7](#tp-04q7)。

<a id="tp-04b10"></a>

**TP-04B10｜执行器异常反馈**　分别核对请求独占状态缺失、共享计算失败、集合通信失败时执行器向 Worker 报告的原因、影响范围与结果有效性。仅 B 受影响时保留 A、C 的有效结果，整批不可信时不得使用该批输出，缺少任一卡必要分片时不得采样。公共框架的处置分别见[请求隔离](#tp-04s4)、[批次隔离](#tp-04s6)和[通信故障处理](#tp-04s8)。

<a id="tp-04b10a"></a>

**TP-04B10a｜真实进程执行终止错误**　通过[正式通信路径](../docs/tp/IMPLEMENTATION_PLAN.md#executor-failure-wire)核对执行指令、混合批次、提前提交和延迟归还。归还失败必须对应首发序号。进程先退出时按可证实的诊断处理，不复用未确认资源，不把诊断当作成功反馈。

<a id="tp-04b10b"></a>

**TP-04B10b｜合成拒绝帧**　[Python 独立构造](../test/distributed/run_input_rejection.py)并检查诊断长度、身份、原位置、采样步、占用、尾项余量、越权窗口及损坏数据。2026-12-28 后台记录 `20261228T091012Z_input_rejection_d7e77ab3`，24 项通过，退出码 0。仅覆盖合成证据。

<a id="tp-04b10c"></a>

**TP-04B10c｜主机批次完成与通信**　[C++ 主机检查](../test/distributed/input_rejection_check.cpp)中的 12 项完成和 9 项报文检查。中间、末尾或全部拒绝均保留原位置与采样槽，缺少未写入证据、代次错配、页数变化或错误作用域扩大时禁止提交部分结果。

<a id="tp-04b10d"></a>

**TP-04B10d｜调度收尾**　[正式连续调度](../docs/tp/IMPLEMENTATION_PLAN.md#batch-input-rejection)主机用例 `round` 和 `round_bad_usage`。B 被拒绝时只向 A、C 交付 Token，三项各归还一次。伪造 B 的占用时不得交付任何结果。

<a id="tp-04b10e"></a>

**TP-04B10e｜单卡正式执行**　[C++ 进程组用例](../test/distributed/input_rejection_check.cpp)在三条请求中故意令第二条超出提示词范围，查询确认该项仍持槽且进度为零。先独立归还该项，再由原 Worker 续算另两条，核对实际分数、贪心 ID、归还及卸载。此项不覆盖 TP 多卡与提前续算。

<a id="tp-04b10f"></a>

**TP-04B10f｜MoE 单卡拒绝回执与采样证据判读**　[Python 判读](../test/distributed/run_qwen35_moe_rejection.py)在 `20261228T190453Z_qwen35_moe_rejection_efb868f4` 通过 6 组正常、13 组变异证据，退出码 0。仅覆盖证据判读，不代表运行了 C++ 或 GPU。

<a id="tp-04b10g"></a>

**TP-04B10g｜MoE 单卡批内越界后的续算**　[C++ 进程组检查](../test/distributed/input_rejection_check.cpp)使用独立小模型，首、中、末、全部越界，已有一页后越界和超出分块上限分别执行。被拒绝的请求原进度和页数不变，每个有效请求继续生成并核对两步采样。检查同一进程内释放、卸载和退出，不覆盖多卡。

<a id="tp-04b11"></a>

**TP-04B11｜异步完成句柄**　通过正式进程入口核对[异步完成约定](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-signatures)。请求初始化、批次计算及请求回收分别覆盖首次检查即完成、首次检查仍在进行、后续成功或失败。核对未就绪时不阻塞其他独立任务，最终结果只被消费一次。对照[图 75](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-executor-completion)区分提交、前向完成和最后一次设备访问，不能因完成句柄已被消费而提前复用缓冲区。

<a id="tp-04b11a"></a>

**TP-04B11a｜合成事件序列**　[Python 检查](../test/distributed/run_executor_pending.py)独立核对终结、在途预取、重复提交、提前发布、隔离和迟到结果。后台记录 `20261228T083647Z_executor_pending_e8cea736`，退出码 0，不含原生执行。

<a id="tp-04b11b"></a>

**TP-04B11b｜初始化完成与槽位发布**　[主机检查](../test/distributed/executor_pending_check.cpp)使用真实完成句柄和活动表。探测未就绪、模型报错、代次或槽位冲突均不得发布上下文，完成后不重复消费。

<a id="tp-04b11c"></a>

**TP-04B11c｜批次完成与采样行归属**　[主机检查](../test/distributed/executor_pending_check.cpp)使用提交快照与主机分数占位，核对分数所有者保留、换代和上下文变更拦截、采样行错配拒绝及进度更新。真实设备并发见 [TP-04E1c](#tp-04e1c)。

<a id="tp-04b11d"></a>

**TP-04B11d｜抢占完成与资源核销**　[主机检查](../test/distributed/executor_pending_check.cpp)按原代次核对延迟归还、错上下文及混合回执。只有完成且归属正确才移除活动记录。

<a id="tp-04b11e"></a>

**TP-04B11e｜在途期间的连接与本地事件**　[本地连接检查](../test/distributed/executor_pending_check.cpp)用非阻塞套接字核对空闲、半帧和断连。检查原提交推进次数，不能消耗半帧或将断连当作完成。单独验收[公共 Worker 事件处理](../docs/tp/IMPLEMENTATION_PLAN.md#executor-pending)。

<a id="tp-04b11f"></a>

**TP-04B11f｜逐卡末段回执识别**　2026-12-28 [Python 合成证据](../test/distributed/run_forward_completion.py)运行目录 `20261228T084811Z_forward_completion_3fb47a89`，退出码 0。覆盖逐卡交错、未就绪标记以及漏报、重复、次序、代次、位置和格式错误。未调用设备。

<a id="tp-04b11g"></a>

**TP-04B11g｜混合缓存提交与确认边界**　[C++ 主机用例](../test/distributed/forward_completion_check.cpp)核对恢复后写入、提交中不可续算、残缺提交、重复或错位确认、下一段接续。范围见[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#forward-completion)。

<a id="tp-04b11h"></a>

**TP-04B11h｜单卡末段完成**　[进程重载用例](../test/distributed/model_lifetime_check.cpp)复用原 Worker，要求两次加载各完成两个输入位置和一步 Decode，逐步对照完整分数的贪心结果并归还资源。

<a id="tp-04b11i"></a>

**TP-04B11i｜双卡末段完成**　复用[同一设备入口](../test/distributed/run_forward_completion.py)，每卡独立核对两次加载的代次、上下文、顺序和完整进度，缺失任一卡的确认即失败，另核对合并分数的贪心结果。

<a id="tp-04b11j"></a>

**TP-04B11j｜实际延迟完成**　[设备记录](../test/distributed/run_forward_completion.py)中至少一项有效设备用例的 `delayed` 必须大于零，且最终输出、位置和归还检查完整。合成回执、未观测到等待、仅有提交都不能证明设备延迟分支。

<a id="tp-04b12"></a>

**TP-04B12｜公共执行错误码**　按[第 11.4 节错误表](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-errors)逐项核对错误条件、返回码、影响范围、请求键和可用的底层错误信息。对同一故障条件比较不同执行器的返回语义。未提交时直接拒绝，已有在途任务时保留其跟踪记录。普通取消、操作仍在进行和指令超时不得误报为计算失败。

<a id="tp-04b12a"></a>

**TP-04B12a｜公共执行错误报文合成检查**　2026-12-28 后台记录 `20261228T080400Z_executor_failure_9d9b8892`，退出码 0。[Python 合成输入](../test/distributed/run_executor_failure.py)覆盖 17 个错误码、可选字段缺失与显式零值、诊断长度上限，并拒绝错误序号、来源、错误码、请求缺失、旧代次、操作不匹配、多余和截断字节。未运行 C++。

<a id="tp-04b12b"></a>

**TP-04B12b｜公共执行错误主机编解码**　用[主机检查器](../test/distributed/executor_failure_check.cpp)对照独立报文，检查执行器错误解包、第二个批次成员关联、底层负数、资源占用、诊断截断以及精确拒绝原因。真实进程关联另见 [TP-04B10a](#tp-04b10a)。

<a id="tp-04b13"></a>

**TP-04B13｜模型架构版本独立实现**　2026-12-26 用户确认[各架构版本的实现边界](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-model-isolation)。检查 Qwen3.5 的配置解析、权重切分与校验、层计算和特有缓存管理，允许移植后独立维护，禁止继承、包装或调用其他版本的专有实现。核对共享代码仅提供公共接口和通用能力。注册与选择见 [TP-04B3](#tp-04b3)，公共加载见 [TP-04C7](#tp-04c7)。

<a id="tp-04b14"></a>

**TP-04B14｜同一架构不同规模的配置加载**　2026-12-26 用户确认[按架构版本划分实现](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-version-isolation)。通过正式进程入口依次加载同一架构版本、同一类型且仅规模不同的两个模型，核对两次选择同一执行器类型，分别按各自配置生成层计划并加载对应权重，新实例没有沿用上一次加载的运行状态。

<a id="tp-04b15"></a>

**TP-04B15｜同版本稠密模型与 MoE 模型独立实现**　2026-12-26 用户确认[同版本内的模型实现边界](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-version-isolation)。以 Qwen3.5 为例，检查两套适配器和执行器的配置解析、权重规划、前向计算及特有状态管理。允许移植后独立维护，禁止互相继承、包装或调用专有代码，也禁止将两类模型的专有逻辑合并进公共基类。通用算子和公共框架继续共用。注册选择见 [TP-04B3](#tp-04b3)，专家分配见 [TP-04C4c](#tp-04c4c)，Token 路由见 [TP-04C4d](#tp-04c4d)。

<a id="tp-04b15a"></a>

**TP-04B15a｜MoE 层序及状态编号判读**　20261228T165951Z_qwen35_moe_routes_6eeef288 核对[模拟证据](../test/distributed/run_qwen35_moe_routes.py)。其中包含四层交错与稠密前馈例外两种新布局，以及层类型、状态编号和前馈选择三种故障。

<a id="tp-04b15b"></a>

**TP-04B15b｜MoE 模型绑定**　[独立 C++ 模型](../src/distributed/qwen35_moe_model.cpp)完成设备绑定后，由[各卡检查程序](../test/distributed/qwen35_moe_routes_check.cpp)导出层计划并从首层取得专家入口。执行器注册和整模型生成另行核对。

<a id="tp-04b15c"></a>

**TP-04B15c｜MoE 全注意力参考值和记录判读**　20261228T171523Z_qwen35_moe_attention_e6ccb7f9 由 [Python 单层对照](../test/distributed/run_qwen35_moe_attention.py)分别按批次和独立请求计算参考历史，验证 11 种输入及 6 种证据变异。合成模式不执行模型。

<a id="tp-04b15d"></a>

**TP-04B15d｜MoE 单层分页全注意力**　[设备检查](../test/distributed/qwen35_moe_attention_check.cpp)绑定混合模型中的全注意力层，用实际页表按位置回读 K、V 和输出投影。错误行偏移、过短工作区须拒绝，数值偏差单列 WARNING。完整执行器另按 [TP-04B15](#tp-04b15) 验证。

<a id="tp-04b15e"></a>

**TP-04B15e｜MoE 线性注意力参考和状态判读**　20261228T171920Z_qwen35_moe_linear_80965750 以 [Python 矩阵参考](../test/distributed/run_qwen35_moe_linear.py)独立重放 11 种批次及 6 种记录变化。保留输入、各轮输出和状态。未执行 GPU 算子。

<a id="tp-04b15f"></a>

**TP-04B15f｜MoE 单层线性注意力**　[C++ 单层检查](../test/distributed/qwen35_moe_attention_check.cpp)在本卡绑定混合模型的线性注意力层。按每轮每个请求的有效顺序保存两个状态区并与参考值比较。实际多层混合前向归入 [TP-04B15](#tp-04b15)。

<a id="tp-04b15g"></a>

**TP-04B15g｜MoE 混合前向记录与独立参考**　20261228T172454Z_qwen35_moe_forward_073a71e5 由 [Python 参考](../test/distributed/run_qwen35_moe_forward.py)逐条执行小模型公式，核对 9 种计划、7 种功能故障和 1 种张量偏差的判定。全组空闲没有有效分数，张量比较记 SKIP。

<a id="tp-04b15h"></a>

**TP-04B15h｜MoE 多轮混合模型前向**　[多进程设备检查](../test/distributed/qwen35_moe_forward_check.cpp)记录每卡每轮的有效行、采样行、逻辑长度、剩余页数和完整词表分数。设备 Decode 编号由测试预置到独立槽。此项不覆盖真实采样和服务。

<a id="tp-04b15i"></a>

**TP-04B15i｜MoE 执行器记录判读**　20261228T173712Z_qwen35_moe_executor_f550327d 通过[模拟判读](../test/distributed/run_qwen35_moe_executor.py)覆盖四种权重布局、截断、错误容量与状态占用、非有限分数及数值偏差。该结果不包含设备执行。

<a id="tp-04b15j"></a>

**TP-04B15j｜MoE 单卡执行器与抢占重入**　[C++ 设备检查](../test/distributed/qwen35_moe_executor_check.cpp)通过注册表取得独立执行器。验证异步批次、分数视图存活期、释放边界、重算历史和查询代次。服务路由和多卡 EP 另行验证。

<a id="tp-04b15k"></a>

**TP-04B15k｜MoE 进程生成报告判读**　20261228T174403Z_qwen35_moe_generate_6f049ff6 通过[模拟生成判读](../test/distributed/run_qwen35_moe_generate.py)，覆盖 exact、top5、top5_near_tie 和三项均失败，以及路径、关停或证据错误。未调用 GPU。

<a id="tp-04b15l"></a>

**TP-04B15l｜MoE 单卡权重加载回执**　[C++ 主机检查器](../test/distributed/qwen35_moe_report_check.cpp)构造真实协议帧，逐条对照文件区间，检查错误行列、名称、重复、遗漏、词表、容量与分块回执。

<a id="tp-04b15m"></a>

**TP-04B15m｜MoE 单卡进程命令行生成**　[原生生成入口](../tools/src/tp_generate.cpp)显式选择单卡 MoE，记录实际执行器、词表分数、Worker 和回收状态。与同一份权重的独立逐步自由生成结果比较。

<a id="tp-04b15n"></a>

**TP-04B15n｜MoE 单卡 Python 显式入口与协议**　[入口模拟](../test/distributed/run_qwen35_moe_entry.py)以真实子进程代替原生计算，覆盖嵌套和扁平配置、模型身份错配、能力缺失、非法选项及退出检查。证据 `20261228T175227Z_qwen35_moe_entry_ffbe5613`。模拟不覆盖 C++ 读取、CUDA 前向或服务监听。

<a id="tp-04b15o"></a>

**TP-04B15o｜MoE 单卡 Python 原生联调**　[设备入口](../test/distributed/run_qwen35_moe_entry.py)使用微型混合模型和固定输入 ID，检查实际输出 Token 范围、预算、Worker 身份与正常卸载。仅替换分词器和网络监听循环。生成准确性由 [TP-04B15m](#tp-04b15m) 单列。

<a id="tp-04b16"></a>

**TP-04B16｜请求准备与首次计算**　按[第 20.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-integration)保留进程间单条启动请求指令。检查无命中、完整页命中、分层回载和回载取消。已恢复位置不得重复计算，首个输出要与原始路径一致。禁止首次前向之前解码、重复提交同一后缀或在失败时发布前缀。取消后检查资源归还与下次请求隔离。

<a id="tp-04b17"></a>

**TP-04B17｜Qwen3 统一接口**　通过正式 Worker 确认加载、请求初始化、批次执行、收尾、状态查询、缓存清理和卸载均经[统一执行器](../docs/tp/QWEN35_PROCESS_MIGRATION.md#executor-roles)。区分兼容指令与模型实现，不能只验证注册成功。

兼容入口先核对实际权重分片类型。普通 TP 的请求指令按会话和启动序号关联，分开检查缓存恢复位置与首次计算区间。执行时验证每卡输出行、生成步及词表范围。回载取消后仍要确认同一请求收尾，重复结束不影响后续请求。无状态 Prefill、按层清除前缀均不得改变活动请求的计算进度。卸载后重新加载，确认无旧图或请求残留。

[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md)中的主机侧用例只检查进程内参数及回执。实际生成、图回放、前缀复用和异常回收须另查进程后端原始输出及各卡状态。公共协调器和 Qwen2 MoE 分别见 [TP-04B18](#tp-04b18) 与 [TP-04B19](#tp-04b19)。

<a id="tp-04b18"></a>

**TP-04B18｜公共协调流程**　确认 Qwen3 与 Qwen3.5 复用公共计划下发和结果处理，保留各自采样语义。核对固定输入生成、观察回调、取消、失效应答及失败后的资源隔离。

[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md)中的 C++ 主机契约覆盖公共协议分块计划和旧协议的双进程应答。Python 对端仅提供固定分数和故障帧。正式验收需分别核对单次生成和常驻会话，包括连续请求、固定种子、EOS、流式回调、前缀回载取消、正常收尾和进程组故障。检查普通请求不再额外查询全组，借用已有组或从 PD 切回生成时仍须保护原有上下文。

<a id="tp-04b19"></a>

**TP-04B19｜Qwen2 MoE 兼容性**　沿用正式普通 TP 会话，以迁移前程序为基线，TP1 Eager、TP2 Eager、TP2 Graph 加前缀缓存各执行 A、B、A 三次。逐请求保留原始 Token、各步完整词表分数和三级接受结果。构建要求与后台命令见[实施计划 4.3](../docs/tp/IMPLEMENTATION_PLAN.md#qwen2-moe-compat)。

<a id="tp-04b19a"></a>

**TP-04B19a｜Attention DP/EP 生成**　通过两卡联合执行入口复验 Eager 和 Graph 加前缀缓存。按 0、1、0 轮转，核对同一请求返回原副本后能否命中前缀，各卡回放次数、活动 KV 及退出状态须与执行计划相符。

<a id="tp-04b19b"></a>

**TP-04B19b｜专家层操作**　完整层、包含空闲卡的多 Token 专家计算、双卡单 Token 索引计算分别留证。按数学参考检查权重与专家编号，直接对照两版浮点张量。浮点超差记 WARNING，错误路由、缺失输出、非有限值、通信或资源管理错误记 FAIL。

<a id="tp-04b19c"></a>

**TP-04B19c｜稠密接口误用**　专用专家权重加载后调用稠密层，分别核对两版错误原因、非零退出码、进程组失败标记、Worker 回收与关闭确认。任意错误退出不能替代预期拒绝。

<a id="tp-04c"></a>

**TP-04C｜加载**　以真实 Qwen3.5-4B 权重核对文本参数、两类注意力层计划、词表与本地张量。缺失或不兼容权重须在可服务前拒绝。

<a id="tp-04c1"></a>

**TP-04C1｜模型配置解析**　2026-12-26 用户确认[第 14.1 节职责划分](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-config-parsing)。进程后端复用公共配置读取与通用校验能力，由 C++ 模型适配器解析 Qwen3.5 的文本配置，执行器据此生成本卡加载计划。按[图 92](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-model-config-parsing)核对词表、隐藏维度、层数、头数、RoPE、每层注意力类型、权重前缀与输入输出绑定关系。配置解析与[单卡实际加载](#tp-04c)分开验收。

[配置与加载计划的检查入口](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-config)。2026-12-27 本地仅校验了 30 份小模型夹具的文件头、区间、分片索引和用例对应关系，另查脚本语法。记录目录为 `20261227T070754Z_qwen35_config_offline_23983b4a`。这些检查没有运行 C++ 加载器。实际读取本卡分片见 [TP-04C7a](#tp-04c7a)，前向按层计划执行见 [TP-04D1](#tp-04d1)。

<a id="tp-04c1a"></a>

**TP-04C1a｜稠密文本服务入口配置**　2026-12-27 接入公共加载后复查，记录目录为 `20261227T073150Z_qwen35_config_6a6b5a48`，8 例退出码 0。2026-12-27 本地通过[服务入口检查](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-config)调用 Python 正式请求准备逻辑，固定分词结果为 ID 15。核对生成配置、文本配置及外层 EOS 的优先关系与去重，拒绝越界输入、越界 EOS、内外层专家配置和量化配置。记录目录为 `test/distributed/results/20261227T070721Z_qwen35_config_8fc2d001`，退出码 0，保留逐例 JSON 和四种汇总报告。

<a id="tp-04c1b"></a>

**TP-04C1b｜稠密投影分片与缓存尺寸参考**　2026-12-27 通过[分片夹具](../docs/tp/IMPLEMENTATION_PLAN.md#tp-dense-partition)的 12 份本卡对照。两层分别使用线性和全注意力。13 个 MLP 通道无法均分，Gate、Up 和 Down 使用同一段。记录目录为 `test/distributed/results/20261227T182432Z_qwen35_partition_8469ce2f`，退出码 0。未运行原生加载器或 GPU。

<a id="tp-04c1c"></a>

**TP-04C1c｜稠密分片加载计划与本卡缓存预算**　沿用 [TP-04C1b](#tp-04c1b) 的手工分配，核对 C++ 分片计划、实际读取位置和融合结果。按 2048 个位置、每页 128 个位置核对 FP16 KV 总字节数及一份卷积历史和递归矩阵的大小。检查计算结果，实际建池另验。

<a id="tp-04c1d"></a>

**TP-04C1d｜稠密分片归属异常**　对有效 TP2 计划逐次只更改一个字段。主机检查器要求加载器报告分片归属错误，且未向写入回调交付任何数据。

<a id="tp-04c1e"></a>

**TP-04C1e｜稠密模型按本卡尺寸初始化**　设备检查器在预热前核对实际模型配置、层序、精度、形状、占用和张量内容。两卡可执行 TP2 的 4 例，四卡覆盖全部 12 例。各卡分别加载，不涉及集合通信和多卡生成。

<a id="tp-04c2"></a>

**TP-04C2｜全注意力层权重切分**　2026-12-26 用户确认[第 15.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#full-attention-layout)。Qwen3.5 执行器可移植已有的头分配与切分逻辑并独立维护。逐卡将加载的张量与原权重切片对照，检查每个 Q 头恰好出现一次、门控随对应 Q 头加载，O 输入列与该头的输出一致。卡数超过 KV 头数时，检查共享同一 KV 头的各卡都持有正确的 K、V 权重。

<a id="tp-04c2a"></a>

**TP-04C2a｜全注意力输出合并**　2026-12-26 用户确认[图 96 的合并方式](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-full-attention-layout)。固定输入，分别覆盖 KV 头按组分配和必要复制两种布局。将各卡经 AllReduce SUM 合并的输出与单卡完整 O 投影对照，记录张量误差。按[最小必要同步原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#minimal-sync)检查依赖合并结果的计算时点，协调器不增加逐层屏障。双卡生成由 [TP-04G](#tp-04g) 单独验收。

<a id="tp-04c2a1"></a>

**TP-04C2a1｜输出投影求和与残差参考**　2026-12-27 运行[第 7.4 节夹具](../docs/tp/IMPLEMENTATION_PLAN.md#tp-output-reduction)。14 个普通分片对照和 7 个故障注入的检查结论符合预期。故意修改求和值且各卡仍一致的用例保留数值 WARNING。记录目录为 `test/distributed/results/20261227T183349Z_qwen35_projection_57cbf896`，退出码 0。该范围没有执行原生算子。

<a id="tp-04c2a2"></a>

**TP-04C2a2｜普通 TP 的 FP16 输出投影与残差算子**　使用[设备检查器](../docs/tp/IMPLEMENTATION_PLAN.md#tp-output-reduction)按不同本卡宽度驱动完整输出投影、NCCL SUM 和残差加法。验证每卡均取得全宽结果、残差仅加一次。全注意力、线性注意力和 MLP 的整层对照分别见 [TP-04C2a](#tp-04c2a)、[TP-04C3a](#tp-04c3a) 和 [TP-04C4b](#tp-04c4b)。

<a id="tp-04c3"></a>

**TP-04C3｜线性注意力层权重切分**　2026-12-26 用户确认[第 15.3 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#linear-attention-layout)。Qwen3.5 进程后端优先沿用该版本线程后端的分片规则。对照原始权重，核对每个 K 头与对应 Q、V 头及门控同卡，卷积通道与本卡 Q、K、V 一致，递归参数和输出投影列对应本卡 V 头，共享归一化权重在各卡完整复制。覆盖组内卡数小于和等于 K 头数的配置。

<a id="tp-04c3a"></a>

**TP-04C3a｜线性注意力输出合并**　2026-12-26 用户确认[图 97 的合并方式](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-linear-attention-layout)。固定输入、卷积历史和递归状态，将各卡经 AllReduce SUM 合并的输出与单卡完整投影对照，记录张量误差。按[最小必要同步原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#minimal-sync)核对各卡独立推进本地计算，依赖完整输出的操作在合并完成后继续。双卡生成见 [TP-04G](#tp-04g)。

<a id="tp-04c3b"></a>

**TP-04C3b｜线性注意力的 TP 规模与分片检查**　2026-12-26 用户确认[进程后端首版限制](../docs/tp/QWEN35_PROCESS_MIGRATION.md#linear-attention-tp-limit)。按[图 92](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-model-config-parsing)核对加载前检查。组内卡数小于或等于 K 头数且分片合法时应通过。卡数超限、某卡未分到完整 K 头或头分配不匹配时，应在加载权重前拒绝，报告 TP 规模、该层 K 头数及原因。核对失败组未报告就绪，未通过复制 K 头绕过检查。

<a id="tp-04c3b1"></a>

**TP-04C3b1｜加载拒绝诊断判定**　2026-12-28 [Python 专项](../test/distributed/run_linear_limit.py) 20261228T072507Z_linear_limit_5ed198e0，核对错误码、作用域、Rank、配置、清理结果及负向对照。另有 292 项兼容模拟，未执行原生程序。

<a id="tp-04c3b2"></a>

**TP-04C3b2｜权重索引解析前的分片检查**　主机检查器使用损坏的索引和非法配置，逐卡验证先报分片错误。原有 [TP2/TP4 分片专项](../test/distributed/run_qwen35_partition.py)另核对合法边界、非均分及人为偏移的 K/V 分片。

<a id="tp-04c3b3"></a>

**TP-04C3b3｜正式双卡入口拒绝非法线性分组**　从正式生成命令启动两个 Worker，检查 TP2 超过一个 K 头、两个 K 头无法均分三个 V 头两种场景。退出信号、缺卡、权重读取、错误发布或重试均不能认作正确拒绝。

<a id="tp-04c3c"></a>

**TP-04C3c｜线性注意力支持更大 TP 规模**　2026-12-26 用户确认将[组内卡数超过 K 头数的支持方案](../docs/tp/QWEN35_PROCESS_MIGRATION.md#linear-attention-large-tp)作为后续独立优化。后续评估各卡的计算分工、状态归属和输出合并方式，具体方案另议。首版配置检查按 [TP-04C3b](#tp-04c3b) 单独验收。

<a id="tp-04c4"></a>

**TP-04C4｜稠密 MLP 权重切分**　2026-12-26 用户确认[第 15.4 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mlp-layout)。Qwen3.5 执行器可移植已有切分逻辑并独立维护。逐卡核对 Gate、Up 的输出行和 Down 的输入列对应相同的全局中间通道，所有分片无遗漏、无重叠。按[图 98](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mlp-layout)核对 TP2 均分时通道 4607、4608 分别落在 GPU 0 和 GPU 1。

<a id="tp-04c4a"></a>

**TP-04C4a｜本卡 Gate、Up 融合计算**　2026-12-26 用户确认支持本卡 Gate、Up 权重合并存储及融合计算。核对合并后的通道顺序，确认正式推理路径进入融合实现。固定输入与权重，将融合结果与分开计算 Gate、Up 后逐通道计算 `SiLU(Gate(x)) × Up(x)` 的结果对照，记录张量误差。

<a id="tp-04c4a1"></a>

**TP-04C4a1｜稠密 Gate/Up 独立对照与证据检查**　2026-12-28 [Python 专项](../test/distributed/run_qwen35_mlp.py) 20261228T073255Z_qwen35_mlp_f7f87518 涵盖 FP16、BF16、FP32 源权重，两层手工点积，错序、错形状、非法文件及激活误差。另有 316 项兼容模拟。未执行原生程序。

<a id="tp-04c4a2"></a>

**TP-04C4a2｜实际融合路径与门控输出**　使用 Qwen3.5 稠密模型检查双卡 Eager 真实门控路径。基于 [TP-04M2c](#tp-04m2c) 的逐轮证据关联相邻两次归约，逐层用本卡输入和原始矩阵复算门控，另行核对各卡输入、归约及生成。

<a id="tp-04c4a3"></a>

**TP-04C4a3｜稠密门控非法布局拒绝**　[设备检查器](../test/distributed/qwen35_projection_check.cpp)以独立的本卡张量调用正式门控入口。核对预期拒绝、输出与工作区未分配，输入回读保持原值。

<a id="tp-04c4b"></a>

**TP-04C4b｜稠密 MLP 输出合并**　2026-12-26 用户确认[图 98 的合并方式](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mlp-layout)。各卡独立执行本地投影和门控，通过一次 AllReduce SUM 合并 Down 投影的部分和。将各卡合并后的张量与相同输入下的单卡完整 MLP 输出对照，记录误差。按[最小必要同步原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#minimal-sync)检查没有额外的全组屏障。双卡生成见 [TP-04G](#tp-04g)。

<a id="tp-04c4b1"></a>

**TP-04C4b1｜稠密输出与残差证据检查**　2026-12-28 [Python 专项](../test/distributed/run_qwen35_mlp_output.py) 20261228T073708Z_qwen35_mlp_output_2fd4f21e，覆盖两层手工矩阵、通道非均分、归约错序、错误层号、非法形状、加两次或未加残差和独立数值告警。另有 336 项兼容模拟。

<a id="tp-04c4b2"></a>

**TP-04C4b2｜进程双卡 MLP 与单卡完整计算对照**　对同一层实际输入，独立以单卡全宽权重计算 Gate、Up 和 Down，核对双卡结果、每张卡的部分和与残差更新。需保留 [TP-04Q16c](#tp-04q16c) 的实际归约记录，不以最终生成相符代替逐层核对。

<a id="tp-04c4c"></a>

**TP-04C4c｜Qwen3.5 MoE 路由专家权重分配**　2026-12-26 用户确认[第 15.9 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#parallel-weight-layout)。Attention DP/EP 在 TP=1 时逐层检查 `ep_rank = expert_id % ep_size`。按[图 104](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-ep-weights)的 8 个路由专家示例，EP4 各 Rank 分别持有 0、4 号，1、5 号，2、6 号，3、7 号专家。对照原始权重核对本卡专家张量。共享专家按 [TP-04AH1](#tp-04ah1) 验证，[稠密 MLP](#tp-04c4) 单独验收。

<a id="tp-04c4c1"></a>

**TP-04C4c1｜MoE 逐卡权重审计夹具**　20261228T164310Z_qwen35_moe_shards_c6efe080 仅覆盖模拟证据。[Python 专项](../test/distributed/run_qwen35_moe_shards.py)从原始分片生成参考字节和 EP 归属，改变专家位置、目标集合、内容和统计字段，检查审计器能否识别。

<a id="tp-04c4c2"></a>

**TP-04C4c2｜MoE 主机读取及错误拒绝**　通过[检查入口](../tools/src/tp_shard_check.cpp)执行 [MoE 专用读取器](../src/distributed/qwen35_moe_shard_loader.cpp)。核对计划模式、相对目录切换、多精度分片、完整复制及本地专家字节。损坏非本卡权重也应在读取前失败。设备加载与推理另按 [TP-04C4c](#tp-04c4c) 和 [TP-04AH1](#tp-04ah1) 跟踪。

<a id="tp-04c4c3"></a>

**TP-04C4c3｜MoE 设备回读判定**　20261228T164734Z_qwen35_moe_device_ab50dc27 通过[合成记录](../test/distributed/run_qwen35_moe_device.py)检查地址重叠、对齐、字节、别名、遗漏及 Gate/Up 颠倒。未调用设备库。

<a id="tp-04c4c4"></a>

**TP-04C4c4｜MoE 本卡设备权重**　[检查程序](../test/distributed/qwen35_moe_device_check.cpp)调用[设备加载实现](../src/distributed/qwen35_moe_weights.cpp)，核对分片打包、分离专家和共享投影。对超限及非有限值检查对应拒绝原因，同一进程内卸载再加载。跨卡执行由 [TP-04C4d](#tp-04c4d) 单独验证。

<a id="tp-04c4c5"></a>

**TP-04C4c5｜EP 专家回执展开与源区间核验**　[压缩记录判读](../test/distributed/run_qwen35_moe_ep_report.py)记录 `20261228T180351Z_qwen35_moe_ep_report_6cbac40b`。五种有效布局和十种故障注入，打包、独立矩阵、混合层、7 个专家分给 8 卡及非整除分配均按原始区间保留重复计数。

<a id="tp-04c4c6"></a>

**TP-04C4c6｜EP 权重回执编解码与失败处置**　[C++ 主机检查](../test/distributed/qwen35_moe_report_check.cpp)通过公共二进制回执和协调器核对五种合法布局与七种错误，含容量不足和坏回执并发。只验收加载确认，不代表 EP 进程组已经支持生成。

<a id="tp-04c4d"></a>

**TP-04C4d｜MoE Token 路由与结果回传**　2026-12-26 用户确认[专家计算的数据流](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-ep-weights)。固定输入，通过正式进程路径覆盖选中本卡专家和跨卡专家的 Token。对照单卡参考，逐 Token 核对专家编号、路由权重及各专家计算结果，检查归属卡按原请求和位置合并每份贡献，无错配、遗漏或重复。

<a id="tp-04c4d1"></a>

**TP-04C4d1｜专家回传记录判读**　20261228T165513Z_qwen35_moe_routes_dca7d1fd 核对 [Python 模拟证据](../test/distributed/run_qwen35_moe_routes.py)。对缺失、错卡、错误编号和填充写入要求识别故障。对三种有效张量误差注入保留 WARNING，未执行设备运算。

<a id="tp-04c4d2"></a>

**TP-04C4d2｜单层专家路由与多进程回传**　[多进程检查](../test/distributed/qwen35_moe_routes_check.cpp)调用[稀疏层实现](../src/distributed/qwen35_moe_block.cu)，各卡分别保存专家编号、概率、原始贡献、加权结果及输入回读。逐卡核对后另按 [TP-04C4d](#tp-04c4d) 验证实际生成。

<a id="tp-04c4e"></a>

**TP-04C4e｜专家计算期间的请求与缓存归属**　2026-12-26 用户确认[第 15.9 节的本卡归属规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#parallel-weight-layout)。跨卡专家计算前后核对请求标识、所属 Rank 和各类缓存的持有者。检查专家通信仅交换所需的 Token 隐藏状态、路由信息及计算结果，后续计算继续使用归属卡的请求上下文、KV、卷积历史和递归状态。

<a id="tp-04c4e1"></a>

**TP-04C4e1｜MoE 归属记录判读**　20261228T170743Z_qwen35_moe_routes_ceeb7bd6 由 [Python 检查](../test/distributed/run_qwen35_moe_routes.py)构造并核对各卡记录。缓存部分单独注入槽位冲突、通信后数据变化、旧状态残留、遗漏归还、失败推进和错误字节数。只覆盖记录判读。

<a id="tp-04c4e2"></a>

**TP-04C4e2｜MoE 本卡分配和专家通信前后缓存隔离**　[设备检查](../test/distributed/qwen35_moe_routes_check.cpp)在每卡预留两个请求的独立缓存，换序追加后核对全部层的标记、进度和空闲页。使用人工标记验证隔离，真实模型计算产生的缓存仍在 [TP-04C4e](#tp-04c4e) 核对。

<a id="tp-04c4e3"></a>

**TP-04C4e3｜多卡 MoE 执行器结果判读**　[模拟检查](../test/distributed/run_qwen35_moe_ep_executor.py) 的结果位于 `20261228T181128Z_qwen35_moe_ep_executor_bdf162f0`。16 项包括 4 种正常布局和规模、11 种错误记录和 1 次专属张量数值告警。

<a id="tp-04c4e4"></a>

**TP-04C4e4｜多卡 MoE 执行器的空闲参与和续算**　[C++ 检查器](../test/distributed/qwen35_moe_executor_check.cpp) 使用真实工厂在 EP2、EP4 运行五轮，第三轮仅首卡有请求，第四轮全部续算，末轮抢占重建。按各卡自己的 Token 历史重算分数，检查本地位置和释放记录。该范围不含进程服务端的指令下发。

<a id="tp-04c4e5"></a>

**TP-04C4e5｜按卡生成和空闲轮判读**　[Python 判读](../test/distributed/run_expert_group.py) 的 `20261228T182203Z_expert_group_341a2373` 独立覆盖 4 种正常组合、12 种异常和 1 项近似并列接受。原始输出和分级诊断逐请求保存。

<a id="tp-04c4e6"></a>

**TP-04C4e6｜专家组批次协议**　[主机检查器](../test/distributed/expert_group_check.cpp) 直接复用[批次协议](../src/distributed/expert_batch.h)，共 12 项。覆盖非首卡完整 Token、零号 Token、空闲、全空轮、跨卡重复 UUID、错误宽度和归属、损坏帧、普通帧混入、过期代次及定向拒绝。

<a id="tp-04c4e7"></a>

**TP-04C4e7｜专家组逐卡控制与生成**　同一检查器的设备模式调用[进程组入口](../src/distributed/process_group.cpp) 并启动正式 Worker。每卡独立加载、初始化和采样，奇偶卡分轮续算，核对本卡进度、归还和组退出。覆盖进程组 API，外部服务调度单列。

<a id="tp-04c4e8"></a>

**TP-04C4e8｜专家组生成报告判读**　使用 [Python 判读](../test/distributed/run_expert_generation.py) 合成 4 种正例、2 种宽松通过及 16 种异常。独立记录 `20261228T183155Z_expert_generation_78aed735`。未执行 C++ 或设备路径。

<a id="tp-04c4e9"></a>

**TP-04C4e9｜专家组入口参数拒绝**　使用 [正式生成入口](../tools/src/tp_generate.cpp) 的 9 个主机拒绝用例，要求取得预期错误、退出码 1，且无 Worker 启动记录。

<a id="tp-04c4e10"></a>

**TP-04C4e10｜专家组公共生成流程**　使用 [进程组设备检查](../test/distributed/expert_group_check.cpp) 对照按负载和轮转分配、逆序提交、错误代次及空闲卡参与。[单次生成](../test/distributed/run_expert_generation.py) 对照四种源权重布局与分块生成。

<a id="tp-04c4e11"></a>

**TP-04C4e11｜专家组逐卡准入预算**　[设备检查](../test/distributed/expert_group_check.cpp) 覆盖空候选及唯一可选卡。验证同一轮可以累计使用超过单卡上限的页，任何卡均不得超额。用真实归属对照逐卡页数、各请求生成、取消及抢占后的回收。

<a id="tp-04c4e12"></a>

**TP-04C4e12｜专家组 Python 入口与协议**　首版总量限制下的历史记录，独立页池改动后见 [TP-04C4e15](#tp-04c4e15)。使用 [公开入口检查](../test/distributed/run_expert_entry.py) 运行 4 个合法流程、4 个不支持配置、5 个非法握手与 8 个独立页数判定。`20261228T183916Z_expert_entry_6a76e680` 只使用模拟设备、固定分词器和进程应答。

<a id="tp-04c4e13"></a>

**TP-04C4e13｜专家组命令行文本生成**　用 [实际设备入口](../test/distributed/run_expert_entry.py) 加载微型 MoE 模型，读取原始应答并核对终端输出。原始 Token 的参考比对见 [TP-04C4e10](#tp-04c4e10)。

<a id="tp-04c4e14"></a>

**TP-04C4e14｜专家组服务启动及退出**　使用 [服务健康检查](../test/distributed/run_qwen35_entry.py)，在监听前核对单个常驻组、直接提交、各物理卡身份、路由和清理记录。

<a id="tp-04c4e15"></a>

**TP-04C4e15｜专家组独立页池负载判读**　[入口与负载检查](../test/distributed/run_expert_entry.py) 在 `20261228T184729Z_expert_entry_7566f555` 覆盖 13 个入口与握手、12 个逐卡负载场景。含总占用超过最小池和异常页数，不含 C++ 或 GPU 实测。

<a id="tp-04c4e16"></a>

**TP-04C4e16｜逐卡预算主机调度**　[主机检查](../test/distributed/expert_group_check.cpp) 的 13 个预算用例包括正式控制器在模拟回执下两卡各占两页、按请求交付、归还，以及误选满卡时拦截批次。

<a id="tp-04c4e17"></a>

**TP-04C4e17｜同一协调器的并发文本提交**　[文本回归](../test/distributed/run_expert_concurrency.py) 记录 `20261228T185228Z_expert_concurrency_81195e2d`。每组分别覆盖同步、双流、两种混合顺序。第二个请求须先独立完成，逐项检查文本与已归还的页。仅使用模拟计算。

<a id="tp-04c4e18"></a>

**TP-04C4e18｜专家组 HTTP 并发与独立取消**　[服务回归](../test/distributed/run_expert_concurrency.py) 同次记录中 8 项通过本机 HTTP 连接，模拟原生进程先收到两个不同 UUID，逆序结束。覆盖两种路由配置，不验证实际选卡策略。

<a id="tp-04c4e19"></a>

**TP-04C4e19｜专家组实际并发组批与状态归属**　[逐卡预算](#tp-04c4e11) 和 [公共生成流程](#tp-04c4e10) 的联合设备验证。[设备用例](../test/distributed/run_expert_native.py) 选择 EP2、EP4 的两种路由，要求原生双请求批次证据。模拟进程应答仅检查服务层。

<a id="tp-04c4e20"></a>

**TP-04C4e20｜专家组按卡生成证据判读**　[离线判读](../test/distributed/run_expert_native.py) 记录 `20261228T185815Z_expert_native_c409b5ea`。4 组正常记录、2 组候选级接受及 22 个异常。合成证据仅验证判读逻辑，实际生成见 [TP-04C4e19](#tp-04c4e19)。

<a id="tp-04c5"></a>

**TP-04C5｜归一化层权重布局**　2026-12-26 用户确认[第 15.5 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#normalization-layout)。Qwen3.5 执行器制定归一化权重的布局计划，由公共模块加载。以单卡加载结果为基准，逐卡核对注意力前、MLP 前、全注意力 Q 和 K、[线性注意力输出](#tp-04c3)及 LM Head 前的归一化权重。检查隐藏维度向量和单头向量均完整复制，Q、K 分别对应各自的权重。

<a id="tp-04c5a"></a>

**TP-04C5a｜本卡归一化计算**　优先复用符合 Qwen3.5 数值语义的归一化算子。按[图 99](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-normalization-layout)对照相同输入下单卡和 TP 各卡的完整隐藏向量输出。逐头归一化时，按全局头编号对照本卡负责的 Q、K 头及线性注意力 V 头输出，覆盖按需复制的全注意力 K 头。

<a id="tp-04c5a1"></a>

**TP-04C5a1｜本卡归一化证据检查**　2026-12-28 [Python 专项](../test/distributed/run_qwen35_norm.py) 20261228T074459Z_qwen35_norm_6b4d6526，覆盖三种权重精度、偏移、Q/K 互换、额外或提前归约、输入残差、末行选择、非有限值与数值告警。另有 356 项兼容模拟。

<a id="tp-04c5a2"></a>

**TP-04C5a2｜双卡完整隐藏向量归一化**　稠密 FP16 模型分别用 7、8、9 个输入位置执行 Prefill，各跟两次 Decode。每次记录两卡实际输入、模型执行时的权重和输出。用单卡单独复算每个位置，核对 [TP-04C5](#tp-04c5) 的全部权重和 [TP-04C5b](#tp-04c5b) 的归约顺序。逐头计算另验。

<a id="tp-04c5a3"></a>

**TP-04C5a3｜逐头证据与全局头号检查**　2026-12-28 [Python 专项](../test/distributed/run_qwen35_head_norm.py) 20261228T075259Z_qwen35_head_norm_1b35626e，覆盖全局头区间、按位置或按头读取、重复 K 头差异归属、旋转位置、无效填充和归约次序。另有 382 项兼容模拟。

<a id="tp-04c5a4"></a>

**TP-04C5a4｜TP2 逐头旋转与线性门控**　保留融合算子，分别用 7、8、9 个位置 Prefill 后连续 Decode 两步。对照实际 Q、K、Z 投影和逐头 RMSNorm 后的旋转或门控结果，生成另按三级规则核对。覆盖实际到达的布局，未执行的路径不计入结论。

<a id="tp-04c5a5"></a>

**TP-04C5a5｜TP2 复制 K 头单独验证**　[专项](../test/distributed/run_qwen35_head_norm.py)须使用全注意力仅一个 KV 头、Q 和线性 K 均能分给两卡的模型。核对报告中的 `replicated_k` 及每次两卡同头 `replica_k`、`replica_key`。常规多 KV 头模型不能覆盖本项。

<a id="tp-04c5b"></a>

**TP-04C5b｜归一化的同步边界**　对照[最小必要同步原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#minimal-sync)，核查多卡执行记录。输入依赖上游求和时须等结果就绪，归一化期间不额外发起跨卡通信，协调器不插入逐层屏障。

<a id="tp-04c6"></a>

**TP-04C6｜输入 Embedding 与 LM Head 的本卡存储**　2026-12-26 用户确认[第 15.6 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#lm-head-layout)。按[图 100](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-tied-vocab)检查配置明确绑定且布局兼容时，两种操作读取同一份本卡权重，卸载时只释放一次。绑定但布局不兼容时核对两种布局对应同一组权重值。未绑定时以形状相同、数值不同的两组权重验证独立加载。

<a id="tp-04c6a"></a>

**TP-04C6a｜输入输出词表分片边界**　对照[输入 Embedding](#tp-04ag)和[输出 LM Head](#tp-04af)的各卡有效区间，覆盖均分、不均分和按需填充。以 1001 个 Token、TP4 为例，若有效行数为 251、250、250、250，每卡存储 251 行，则 3 行填充均不映射到全局 ID。输入查表排除填充行由 [TP-01](#tp-01) 验证，输出采样排除填充分数由 [TP-04Ob1](#tp-04ob1) 验证。

<a id="tp-04c7"></a>

**TP-04C7｜进程后端公共权重加载框架**　2026-12-26 用户确认[第 15.7 节方案 B](../docs/tp/QWEN35_PROCESS_MIGRATION.md#weight-loading)。按[图 101](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-weight-loading)核对 Qwen3 与 Qwen3.5 的正式加载路径。协调器下发加载信息并核对结果，各 Worker 内的公共 C++ 模块解析索引，模型执行器据此制定[本卡计划](#tp-04c1)。公共模块按计划读取、整理并调用 CUDA 运行时复制到显存。核对通信记录，确认协调器未中转权重数据。单卡实际加载见 [TP-04C](#tp-04c)，独立启动与整组接单时序见 [TP-04M1](#tp-04m1)。

<a id="tp-04c7a"></a>

**TP-04C7a｜本卡权重分片按需读取**　覆盖 safetensors 单文件和带索引的多文件。用[稠密 MLP 的 TP2 示例](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mlp-layout)逐卡核对读取的 Gate、Up 行和 Down 列，并对照[完整复制的归一化权重](#tp-04c5)。将文件头读取与张量数据读取分开核对，确认未先读入完整模型再切分。按计划转换后，对照源数据核实本卡显存中的形状、顺序和数值。

<a id="tp-04c7b"></a>

**TP-04C7b｜Qwen3.5 多线程读取正确性**　固定模型、分片计划和目标精度，检查多文件读取记录中有多个线程实际参与，逐卡对照单线程和多线程加载后的张量清单、布局和内容。[LOAD-01](#load-01) 保留原有单卡验收范围，本项单独核对 Qwen3.5 进程后端，不据此推断性能收益。

<a id="tp-04c7c"></a>

**TP-04C7c｜线性注意力三维卷积权重读取**　按[线性注意力的本卡通道映射](#tp-04c3)读取三维卷积权重。核对切分后首维对应本卡 Q、K、V 通道，其余维度保留，逐通道与源卷积核对照，检查各段首尾通道的内容和排列。

<a id="tp-04c7d"></a>

**TP-04C7d｜读取夹具与参考**　2026-12-27 按[实施计划第 4.5 节](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-weight-loading)在本地后台生成 7 组单卡或 TP2 分片夹具。检查三种源精度的字节区间、原始和转换参考的源位置、未重复取用及总字节数。记录目录为 `test/distributed/results/20261227T073150Z_qwen35_weights_d744541d`，退出码 0。此处仅验证 Python 夹具和参考。C++ 读取及 GPU 回读另按 [TP-04C7a](#tp-04c7a) 至 [TP-04C7c](#tp-04c7c) 留证。

<a id="tp-04c7e"></a>

**TP-04C7e｜读取线程数入口**　2026-12-27 在 [TP-04C7d](#tp-04c7d) 同一后台报告中记录 6 个独立参数用例。通过正式 Python 入口校验 `--threads` 的 -1、1、32、99、0、-2，依次对应 2、1、32、32、拒绝、拒绝。未创建 Worker。

<a id="tp-04c8"></a>

**TP-04C8｜Qwen3.5 进程后端的公共加载检查**　2026-12-26 用户确认[第 15.8 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#weight-validation)。通过 Qwen3.5 进程后端的正式加载入口，分别检查缺失文件、截断文件、无效数据范围、不支持的数据类型和本卡显存不足。确认错误会阻止本次加载，未校验通过的权重不能用于推理。

<a id="tp-04c8h"></a>

**TP-04C8h｜主机侧权重检查**　使用[主机侧验收入口](../docs/tp/IMPLEMENTATION_PLAN.md#tp1-delivery)的两层稠密文件夹具，验证单文件和分片计划。分别核对截断、分片索引错配、不支持的类型、卷积轴序错误、非共享输出头缺失和配置字段重复的拒绝原因。仅检查元数据，实际加载、显存不足和多卡切分分别留证。

<a id="tp-04c8a"></a>

**TP-04C8a｜Qwen3.5 本卡权重校验**　按模型配置分别构造全注意力、线性注意力和稠密 MLP 的缺失或不匹配权重。核对模型执行器检查本卡的分片范围、形状和精度，覆盖[三维卷积权重](#tp-04c7c)的通道顺序。检查各卡独立校验，不引入逐层屏障。

<a id="tp-04c8b"></a>

**TP-04C8b｜普通 TP 分片一致性**　以 Qwen3.5 的 TP2 稠密 MLP 为例，两卡各读 4608 行却都读取前半段时，协调器须识别重复与遗漏，禁止整组接单。对照合法的[全注意力 KV 头复制](#tp-04c2)和[归一化权重复制](#tp-04c5)，确认计划内复制可以通过。

<a id="tp-04c8c"></a>

**TP-04C8c｜加载错误反馈**　核对[公共错误接口](#tp-04b12)传递的原始失败原因和影响范围。分片不匹配时核对 GPU 编号、权重名、计划区间和实际区间。显存不足时核对 GPU 编号、所需和可用字节数。

<a id="tp-04c8d"></a>

**TP-04C8d｜TP 组加载失败后的资源清理**　按[图 102](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-weight-validation)模拟 TP4 中一张卡加载失败。核对整组未接单，各卡停止新增加载任务，确认在途读取和设备访问结束后清理本次新增资源。已加载成功的卡也须参与清理，[绑定权重共享的显存](#tp-04c6)只释放一次，无法确认访问结束的资源不得复用。

<a id="tp-04c8e"></a>

**TP-04C8e｜权重校验输入文件**　按[校验入口](../docs/tp/IMPLEMENTATION_PLAN.md#weight-validation-delivery)执行仅输入模式。2026-12-27 本地记录 `20261227T074812Z_qwen35_validation_b3700536`，退出码 0。核对 3 组合法结构，以及缺失分片、截断、区间越界、类型不支持、全注意力缺权重、卷积维度错误和 MLP 形状错误 7 组输入。

<a id="tp-04c8f"></a>

**TP-04C8f｜主机分片回执与异常处理**　[主机检查器](../test/distributed/qwen35_validation.cpp)读取各 Rank 的实际小文件并编解码回执。对照合法 KV 复制、归一化复制及非法 Gate 重复、Down 列越界和卷积通道顺序错误，核对清理异常不会覆盖原始诊断。模拟容量检查不替代真实显存不足检查。

<a id="tp-04c8g"></a>

**TP-04C8g｜单卡 Worker 加载拒绝**　[设备模式](../docs/tp/IMPLEMENTATION_PLAN.md#weight-validation-delivery)为每个损坏文件启动独立 TP1 进程组。检查错误包含 Worker 作用域、GPU 编号和故障原因，进程组进入失败状态、无法再加载，全部子进程均回收。TP4 真实故障清理另见 [TP-04C8d](#tp-04c8d)。

<a id="tp-04d"></a>

**TP-04D｜生成**　固定输入 Token、EOS 和采样参数，关闭跨请求缓存、Graph 与 MTP，核对首个输出和连续 16 个 Token。按项目三级规则逐请求判定，保留逐步候选与首次分歧。

<a id="tp-04d1"></a>

**TP-04D1｜加载时生成逐层执行计划**　2026-12-26 用户确认[第 14.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-attention-execution)。对照不同合法层序的配置及相应权重，核对每个实例的计划逐层匹配配置和本卡分片。连续处理多个请求时检查计划的创建次数，确认前向过程不再按权重名称判定层类型。配置解析见 [TP-04C1](#tp-04c1)，权重校验见 [TP-04C8a](#tp-04c8a)。

[本卡绑定检查](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-layer-plan)在已加载权重上验证错误末层不会留下部分计划，成功绑定后拒绝再次绑定。单卡覆盖两种相反的层序、平铺配置与独立输出头，双卡增加分片读回检查。

<a id="tp-04d2"></a>

**TP-04D2｜Prefill 与 Decode 的逐层执行顺序**　2026-12-26 用户确认[图 93 的执行流程](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-hybrid-attention-execution)。从正式进程入口记录首个 Prefill 分块、后续分块及连续 Decode 步实际经过的层号与注意力类型，逐轮对照加载时的计划，核对没有漏层、重复或换序。各卡自行推进见 [TP-04M2](#tp-04m2)，稠密与 MoE 实现隔离见 [TP-04B15](#tp-04b15)，生成结果由 [TP-04D](#tp-04d) 和 [TP-04G](#tp-04g) 分别验收。

[常驻进程用例](../test/distributed/run_qwen35_process.py)按短、长、短的顺序提交三个请求。在首轮取消测试前，读取同一 Worker 的绑定记录和每轮实际分派记录，和原始配置、输入长度、分块上限及实际生成长度逐项比对。

<a id="tp-04d2a"></a>

**TP-04D2a｜逐轮层序日志判定**　2026-12-27 本地 [Python 判定用例](../test/distributed/qwen35_layer_trace.py)记录 `20261227T081914Z_qwen35_layer_fixtures_6db329bd`，退出码 0。两种合法记录包含单 Token 尾块、连续解码与第二个请求。14 种异常包含计划缺失、错误或重复，漏层、重复、类型或层序错误，阶段、上下文、代次、步数、长度或起点不符。真实进程层序由 [TP-04D2](#tp-04d2) 单独验收。

<a id="tp-04d3"></a>

**TP-04D3｜全注意力 KV 分页布局**　2026-12-26 用户确认[第 16.1 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-cache-layout)。从正式进程入口分别检查页尾前一个位置、页尾及下一页首个位置的 K、V 内容。按逻辑 Token 位置还原本卡各头的值，与相同输入下的参考结果核对。页需求计算见 [TP-04L15a](#tp-04l15a)。

2026-12-27 补充[单卡分页检查与设备对照步骤](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-kv-boundary)。C++ Worker 校验物理池、页号序列和尾页用量。显式开启采集后，Python 在同一 Worker 上以两个请求核对 Prefill 写页前后数据及融合 Decode 跨页结果。

<a id="tp-04d3a"></a>

**TP-04D3a｜分页 KV 边界记录判定**　2026-12-27 本地 [Python 合成用例](../test/distributed/run_qwen35_kv.py)记录 `20261227T084612Z_qwen35_kv_3946c507`，退出码 0。覆盖非连续物理页、缺失或重复记录、截断、头布局、偏移、页号越界、物理页重复、跨层页表不一致、头顺序颠倒、非有限值和历史覆盖。另向一个通道注入 0.25 偏差，验证数值 WARNING 及统计量。该轮未执行原生进程或 CUDA 算子。

<a id="tp-04d4"></a>

**TP-04D4｜线性注意力卷积历史布局**　2026-12-26 用户确认[第 16.1 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-cache-layout)。以 Qwen3.5 线程端为参考，对照同一输入前缀和本卡通道范围，检查窗口未满、刚满和滚动后的各层历史内容及时间顺序。单独核对活动窗口占用，排除另存的前缀快照。

2026-12-27 补充[单卡窗口更新与设备对照步骤](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-conv-history)。覆盖进程端首次单 Token 建窗、后续分块复用历史、跨请求清空和融合路径选择。逐位核对原始输入与活动窗口，另与同前缀线程整段前向进行逐元素比较。

<a id="tp-04d4a"></a>

**TP-04D4a｜卷积历史记录判定**　2026-12-27 本地 [Python 合成用例](../test/distributed/run_qwen35_conv.py)记录 `20261227T090353Z_qwen35_conv_8b691135`，退出码 0。覆盖融合、非融合及大于窗口的分块记录，检查补零、通道顺序、历史保留、跨请求残留、时间方向、窗口占用及证据完整性。单通道注入偏差的用例核对数值 WARNING 和统计量。该轮未执行原生进程、线程前向或 CUDA 算子。

<a id="tp-04d5"></a>

**TP-04D5｜线性注意力递归矩阵布局**　2026-12-26 用户确认[第 16.1 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-cache-layout)。逐层核对实际矩阵形状、数据类型、维度顺序与读写算子的要求。对照相同前缀的参考矩阵，按相同逻辑坐标比较元素，检查布局兼容时不重复转置。若执行路径需要转换，核对转换前后的逻辑矩阵一致。

2026-12-27 补充[单卡递归矩阵的布局切换与对照步骤](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-recurrent-layout)。按模型配置核对每个线性层的 FP16 矩阵和存储容量。设备用例对照两次分块和两次连续 Decode，核对首个融合单步转换及后续复用。

<a id="tp-04d5a"></a>

**TP-04D5a｜递归矩阵记录判定**　2026-12-27 本地 [Python 合成用例](../test/distributed/run_qwen35_recurrent.py)记录 `20261227T092058Z_qwen35_recurrent_e5d36608`，退出码 0。覆盖方阵、非方阵、正反向转置、可选转置未执行、兼容布局复用、只改标记未转置、重复转换、正负零位差异、前缀错配和记录损坏。单元素数值偏差按 WARNING 保留。未执行 C++ 或 GPU 前向。

<a id="tp-04d6"></a>

**TP-04D6｜请求级缓存索引**　2026-12-26 用户确认[图 105 的定位规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-hybrid-cache-layout)。在同一 Worker 上交替安排两个请求并交换批内位置，核对各层 KV 页映射、卷积历史槽位和递归状态槽位仍对应当前请求及其资源代次。命中相同前缀时允许共享只读完整 KV 页，核对各自可写状态相互独立。批次输入见 [TP-04B7](#tp-04b7)，前缀复用见 [TP-04S26B](#tp-04s26b)。

2026-12-27 补充[稠密单卡请求级索引和检查步骤](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-request-index)。C++ 进程组显式启用两个请求槽，按 UUID、资源代次及本地上下文定位缓存。设备用例包含混排、批次换序、跨页、独立归还和旧代次重复收尾。当前关闭前缀复用，默认生成会话保持单请求。

<a id="tp-04d6a"></a>

**TP-04D6a｜请求级索引记录判定**　2026-12-27 本地 [Python 合成用例](../test/distributed/run_qwen35_index.py)记录 `20261227T093435Z_qwen35_index_f1ee4f8f`，退出码 0。核对五轮九项的独立身份、分块偏移、输入与上一轮输出的对应关系，以及层号、页号、槽位、页冲突和缺失记录。未运行 C++ 或 GPU 前向。

<a id="tp-04d6b"></a>

**TP-04D6b｜多项批次控制帧**　[原生协议检查器](../test/distributed/qwen35_index_check.cpp)使用正式 C++ 编解码路径，对照单项帧并检查多项计划、应答身份、长度边界及加载槽位限制。使用已有原生产物运行，无需启动 GPU Worker。

<a id="tp-04d7"></a>

**TP-04D7｜三类缓存的有效计算进度**　2026-12-26 用户确认[第 16.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-cache-progress)。从正式进程入口对照相同输入前缀的参考结果，逐请求、逐层核对已完成区间内的 K、V 以及段末卷积窗口和递归矩阵。覆盖整段 Prefill、长度不同的分块及连续 Decode。分块之间暂停与续算见 [TP-04L2c](#tp-04l2c)，各卡独立反馈见 [TP-04Q7](#tp-04q7)。

2026-12-27 补充[稠密单卡有效前缀检查](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-cache-progress)。每段按模型计划收齐写入记录，流完成后核对实际布局，再确认进度。设备用例从正式进程会话取得输入与采样 ID，按本段实际消费的前缀用同版线程模型整段重算。对照两条请求的七个段末，保留各层原始张量。计算失败后的故障注入见 [TP-04D9](#tp-04d9)。

<a id="tp-04d7a"></a>

**TP-04D7a｜三类缓存进度记录判定**　2026-12-27 本地 [Python 检查器](../test/distributed/run_qwen35_progress.py)合成记录目录 `20261227T094909Z_qwen35_progress_91b56afb`，退出码 0。覆盖请求归属、实际消费的输入、不同长度分块、历史 KV、递归物理顺序和残缺记录。刻意注入的三项张量差异分别保留 WARNING，核对超差统计与首次分歧。未执行 C++ 或 GPU 前向。

<a id="tp-04d7b"></a>

**TP-04D7b｜逐层写入顺序与长度**　[C++ 主机用例](../test/distributed/qwen35_index_check.cpp)调用正式[分段记录](../include/models/qwen3_5_progress.h)，使用长度 1 和 65 的输入检查全注意力、卷积、递归三种写入。覆盖空区间、缺层、乱序、重复、越界、长度错误及最后一层只更新卷积窗口的情况。

<a id="tp-04d8"></a>

**TP-04D8｜计划、计算与生成进度分开计数**　2026-12-26 用户确认[分块 Prefill 接普通 Decode 的计数规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-cache-progress)。对照提交、前向完成和有效采样事件。设输入长度为 N，首次采样后计算进度为 N、生成数为 1。第一次 Decode 完成并再次采样后分别为 N+1 和 2。提前提交、重复反馈及同一段的多卡回报均不得重复累计。异步回传见 [TP-04O2a](#tp-04o2a)。

2026-12-27 补充[普通生成计数与诊断](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-generation-counts)。在正式 TP1 进程会话连续执行两个请求，按请求、资源代次与输入区间对照协调器事件、Worker 索引和最终输出。提前提交在主机用例中注入。实际异步执行和多卡汇总分别见 [TP-04L28](#tp-04l28) 与 [TP-04G2](#tp-04g2)。

<a id="tp-04d8a"></a>

**TP-04D8a｜请求进度事件判定**　2026-12-27 本地 [Python 检查器](../test/distributed/run_qwen35_counts.py)合成记录目录 `20261227T095816Z_qwen35_counts_9499652e`，退出码 0。正常记录包含两条请求、六段输入和十六个事件，其余用例逐项注入错误。未运行原生代码或 GPU。

<a id="tp-04d8b"></a>

**TP-04D8b｜请求生命周期计数契约**　[C++ 主机用例](../test/distributed/executor_contract.cpp)直接驱动[公共生命周期](../include/distributed/request_lifecycle.h)，模拟适配层已汇总的段结果，检查提前一段、重复事件、越序或错代、收尾撤销、前缀恢复和范围溢出。另通过同步生成入口核对分块计划和输出 ID。

<a id="tp-04d9"></a>

**TP-04D9｜计算失败后的缓存保护**　2026-12-26 用户确认[图 106 的失败处理](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-hybrid-cache-progress)。在部分层已写入后模拟该请求的计算失败，检查失败段未计入有效进度、未发布快照，执行器不会仅凭旧进度记录继续使用已覆盖的状态。若允许恢复，核对续算起点对应完整有效的三类状态。故障反馈见 [TP-04B10](#tp-04b10)，失效结果过滤见 [TP-04O3b](#tp-04o3b)。

2026-12-27 补充[稠密 TP1 故障注入](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-cache-failure)。全注意力层已追加 KV、下一线性层已更新卷积窗口但尚未更新递归矩阵时中断。要求命中指定位置，历史长度只供诊断，失败段不得产生新进度和采样结果。核对进程组确已隔离并退出。当前关闭跨请求前缀缓存，诊断记录不能替代实际快照发布和恢复验证。

<a id="tp-04d9a"></a>

**TP-04D9a｜部分写入故障记录判定**　2026-12-27 本地 [Python 检查器](../test/distributed/run_qwen35_cache_failure.py)合成记录目录 `20261227T101014Z_qwen35_cache_failure_7efdd53b`，退出码 0。分别检查首块、跨页分块和解码失败，另逐项篡改退出码、层号、输入、请求归属、事件、输出或隔离证据。未运行原生代码或 GPU。

<a id="tp-04d9b"></a>

**TP-04D9b｜缓存失效与续算保护**　[C++ 主机用例](../test/distributed/qwen35_index_check.cpp)直接驱动[请求缓存位置](../src/distributed/qwen35_cache_state.h)，区分写入前拒绝、KV 写入中断、卷积更新中断、缺失写入和设备完成失败。核对未成功的区间不能推进位置，失效后的旧上下文不可复用。

<a id="tp-04e"></a>

**TP-04E｜状态隔离与回收**　同一常驻工作进程依次执行短、长、原短请求，核对新请求未读取前一请求状态。覆盖取消、执行失败和卸载，区分归还请求引用与释放物理存储。

2026-12-27 补充[单卡回收检查](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-request-release)。在正式会话的 14 个用例中用 `release` 核对逐请求设备执行及归还顺序、剩余页与槽位、取消和卸载结果。涉及已损坏的共享页池时，沿用 [TP-04D9](#tp-04d9) 的独立故障进程验证。

<a id="tp-04ea"></a>

**TP-04Ea｜单卡请求归还与状态记录判定**　2026-12-27 [Python 合成记录](../test/distributed/run_qwen35_release.py)目录 `20261227T102340Z_qwen35_release_fb2bffcc`，退出码 0。覆盖两种取消到达时机、错误归属、进度、页数、提前或重复归还及不完整张量等。三个刻意改动单个元素的用例保留 WARNING，未执行原生或 GPU 推理。

<a id="tp-04eb"></a>

**TP-04Eb｜单卡独占 KV 页归属检查**　[C++ 主机用例](../test/distributed/qwen35_index_check.cpp)直接调用[本卡页归属检查](../src/distributed/qwen35_cache_state.h)，对照活动请求页、两个可分配列表和逐页引用数。范围限关闭共享前缀时的单池检查。

<a id="tp-04ec"></a>

**TP-04Ec｜连续请求首段缓存对照**　[常驻进程入口](../test/distributed/run_qwen35_process.py)的 `initial_state` 用例通过[逐层检查器](../test/distributed/qwen35_release.py)按 UUID、代次、上下文和实际输入核对六份首段记录。只比较相同输入，保留首次分歧及各层数值统计。生成 Token 另按既有规则与线程模型对照。

<a id="tp-04e1"></a>

**TP-04E1｜批次换序与增减后的请求状态归属**　2026-12-26 用户确认[第 16.3 节的批次映射规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-hybrid-request-isolation)。从正式进程入口运行不同长度的请求，固定输入与采样条件，分别取得单独执行的对照结果。在同一 Worker 上混排分块 Prefill 和 Decode，覆盖换序、移出请求、加入新请求。按提交时的请求 UUID 和资源代次核对各轮结果，检查迟到结果不会更新同一位置的新请求。逐请求核对有效计算进度、三类缓存及生成 Token。缓存索引见 [TP-04D6](#tp-04d6)，代次校验见 [TP-04AB2](#tp-04ab2)。

2026-12-27 补充[单卡混排与独立对照](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-batch-ownership)。同一进程组执行六轮混排和九轮单项对照，覆盖 A 退出后以同一 UUID 的新代次 A2 加入、B 跨页、旧代次重复收尾。通过[逐请求检查器](../test/distributed/qwen35_batch.py)核对 18 个前向区间和 16 行实际采样证据。范围限稠密 TP1、FP16、Eager，关闭共享前缀。

<a id="tp-04e1a"></a>

**TP-04E1a｜批次映射及逐请求对照的记录判定**　2026-12-27 [Python 合成检查](../test/distributed/run_qwen35_batch.py)目录 `20261227T104110Z_qwen35_batch_2029e0ad`，退出码 0。检查缺失、错位、页冲突、历史改写、旧代次、非有限值及逐请求生成判定。初次拒绝样本满足近似并列条件，调整合成分数后复验，三级接受规则和阈值未变。

<a id="tp-04e1b"></a>

**TP-04E1b｜Worker 主机回填与旧结果保护**　[C++ 主机检查](../test/distributed/qwen35_index_check.cpp)调用[正式批次映射及回填函数](../src/distributed/executor_batch.h)，模拟请求已移除、同 UUID 更换代次、上下文失效、进度已推进及末项采样失败。检查先前项的采样值、已计算长度和页数保持原值。无 GPU 前向或异步通信。

<a id="tp-04e1c"></a>

**TP-04E1c｜异步批次完成后的结果归属**　与 [TP-04B11](#tp-04b11) 联动。使旧批次实际延迟完成，在批次位置重用、请求结束或代次变化后核对原始提交映射。检查无串写、无重复回填且在途资源直到最后一次访问结束才可复用。主机注入只覆盖回填保护。

<a id="tp-04e2"></a>

**TP-04E2｜同批请求退出后其他请求续算**　2026-12-26 用户确认[第 16.3 节的请求隔离范围](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-request-isolation)。让两个请求命中相同前缀后处理不同后缀，分别覆盖其中一个请求正常结束、取消和发生独立故障。核对清理期间另一个请求仍能引用完整 KV 页，独立更新可写 KV 页、卷积历史和递归状态，并将续算输出与单独执行结果比对。共享快照保护见 [TP-04S24](#tp-04s24)，批次级故障另见 [TP-04S6](#tp-04s6)。

2026-12-27 补充[独占页与单独执行对照](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-peer-exit)。A、B 以相同 128 个 Token 开始，后缀不同。两次收尾 A，核对只释放一次及 B 保留的状态。分别在达到长度、两轮之间取消、提交前拒绝非法计划时重放。已写入设备的故障见 [TP-04D9](#tp-04d9)，在途取消见 [TP-04S5](#tp-04s5)。

<a id="tp-04e2a"></a>

**TP-04E2a｜同批退出记录判定**　2026-12-27 本地后台合成检查共 22 例，退出码 0。证据目录 `test/distributed/results/20261227T105718Z_qwen35_peer_ff665a81`。包含三种正常处理、一次递归状态差异告警及 18 种故障证据。未调用原生程序或设备。

<a id="tp-04e2b"></a>

**TP-04E2b｜提交前的错误归属**　通过未启动的正式进程组测试十种非法输入。四种单项参数错误应携带原请求键。UUID 重复、身份或代次缺失、诊断模式不兼容、操作类型错误及多个成员同时非法时，不得报告单请求错误。

<a id="tp-04e2c"></a>

**TP-04E2c｜同批退出后的共享前缀引用**　按[共享前缀用例](../docs/tp/IMPLEMENTATION_PLAN.md#tp-shared-prefix)分别检查长度结束、取消和提交前拒绝。实际共享需核对所有全注意力层的物理页号和活动页去重结果。重复结束 A 后再领取快照，清索引后 B 继续生成，与独立运行对照。设备记录与合成记录分开验收。

<a id="tp-04e2d"></a>

**TP-04E2d｜共享前缀退出记录判定**　2026-12-28 后台运行 `--shared-prefix-only --fixtures-only`，记录目录 `20261228T001413Z_qwen35_shared_prefix_42db30bd`。三种正常退出记录及十八种故障注入，核对实际退出码和四种格式的报告。该组未启动 Worker 或访问 GPU。

<a id="tp-04f"></a>

**TP-04F｜入口选择**　2026-12-23 用户确认 Qwen3.5 的 HTTP 入口复用现有 Python 服务进程，保留独立的 C++ 推理协调进程，GPU 工作进程采用一卡一进程。核对正式入口的模型、后端及协调进程身份，检查每个 TP 副本内的设备、Rank 和工作进程 PID 一一对应，TP1 的工作进程也须独立于协调进程。未支持的组合显式报错，禁止在工作进程内启动原线程调度。

2026-12-27 补充[显式进程入口检查](../docs/tp/IMPLEMENTATION_PLAN.md#qwen35-entry-identity)。启动时对照实际子进程 PID，常驻会话另核对进程组。结束后检查关闭回执的身份及进程回收。多卡生成仍由 [TP-04G](#tp-04g) 覆盖。

<a id="tp-04fa"></a>

**TP-04Fa｜进程入口选择与错误握手判定**　2026-12-27 本地后台 31 例，退出码 0。证据目录 `test/distributed/results/20261227T110410Z_qwen35_entry_eaddf3f6`。五种入口用 Python 模拟协调器与 Worker，另有 11 组参数或应答拒绝和 15 组单字段及进程组异常。未运行真实推理或网络服务。

<a id="tp-04fb"></a>

**TP-04Fb｜HTTP 监听前的 TP1 身份核对**　分别从 `serve`、`server` 启动，核对[Python 服务进程](../docs/tp/QWEN35_PROCESS_MIGRATION.md#python-service)、[C++ 协调进程](../docs/tp/QWEN35_PROCESS_MIGRATION.md#cpp-coordinator)与[单卡 Worker](../docs/tp/QWEN35_PROCESS_MIGRATION.md#one-worker-per-gpu)身份。比较服务健康信息与会话记录，确认只加载一次且结束后没有残留进程。

<a id="tp-04g"></a>

**TP-04G｜双卡生成**　关闭前缀复用，核对两类注意力分片、词表覆盖和集合通信顺序，固定输入对照单卡生成。

<a id="tp-04ga"></a>

**TP-04Ga｜多卡单次调用回执**　[入口用例](../test/distributed/run_qwen35_tp_generate.py)使用[模拟协调器](../test/distributed/qwen35_entry_fixture.py)和独立子进程检查 TP2、TP4、错误归还与异常身份。报告目录 `20261227T232257Z_qwen35_tp_generate_7e2c51d4`，不含模型执行。

<a id="tp-04gb"></a>

**TP-04Gb｜四卡单次生成对照**　按[单次生成检查](../docs/tp/IMPLEMENTATION_PLAN.md#tp-dense-generate)对照 TP1 和 TP4 的原始 Token、文本、候选与归还回执。每项保留单独的原生命令和标准输出、错误日志。

<a id="tp-04gc"></a>

**TP-04Gc｜常驻入口模拟**　[模型工厂与服务提交](../docs/tp/IMPLEMENTATION_PLAN.md#tp-dense-session)覆盖 TP1、TP2、TP4 的服务时限和 UUID、两种多卡规模的逆序结果、容量拒绝后继续生成及七种异常回执。报告目录 `20261227T233924Z_qwen35_tp_session_93f780f8`，仅模拟分词器和原生进程应答。

<a id="tp-04gd"></a>

**TP-04Gd｜双卡常驻输出**　[设备对照](../test/distributed/run_qwen35_tp_generate.py)使用常驻模式，依次对照短输入与分块输入。每种输入连续两次流式生成，均保留原始输出和与首卡基准比对的接受等级。

<a id="tp-04ge"></a>

**TP-04Ge｜四卡常驻输出**　使用[常驻设备模式](../docs/tp/IMPLEMENTATION_PLAN.md#tp-dense-session)对照 TP4 与首卡基准，核对各次独立 UUID 和逐卡资源归还。保留启动和退出回执。

<a id="tp-04g1"></a>

**TP-04G1｜TP 各卡的缓存分片归属**　2026-12-26 用户确认[第 16.4 节的本卡缓存管理规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-multi-gpu)。在正式进程入口执行同一请求的 Prefill 和 Decode，按[全注意力分片](#tp-04c2)和[线性注意力分片](#tp-04c3)核对各卡实际更新的 KV 头、卷积通道和递归矩阵对应的 V 头。逐层与相同输入位置的单卡参考分片比对，检查按需复制的 KV 头在各使用卡上均有效。各卡独立准备及同步边界见 [TP-04Z4](#tp-04z4)。

<a id="tp-04g2"></a>

**TP-04G2｜TP 请求的公共计算进度**　2026-12-26 用户确认[第 16.4 节的多卡进度规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-multi-gpu)。按请求 UUID、资源代次和输入区间核对本卡完成记录、各卡应答与公共进度。在 TP2 下延迟一张卡的反馈，检查只收到一张卡的结果时该段尚未确认。两卡对同一段 4096 个 Token 均报告成功后，公共进度只增加 4096，交换应答顺序或重复收到应答不改变结果。单卡有效区间见 [TP-04D7](#tp-04d7)，结果汇总见 [TP-04L3h](#tp-04l3h)。

<a id="tp-04g2a"></a>

**TP-04G2a｜多卡进程组证据判定**　[Python 判定器](../test/distributed/run_qwen35_group.py)核对设备顺序、各卡容量、请求进度与活跃资源、采样记录、运行路径和退出状态。合成报告目录 `20261227T231639Z_qwen35_group_1816fa51`，不含设备执行。

<a id="tp-04g2b"></a>

**TP-04G2b｜多卡进程组控制**　[设备检查器](../test/distributed/qwen35_group_check.cpp)按[多卡进程组执行流程](../docs/tp/IMPLEMENTATION_PLAN.md#tp-dense-group)加载 Qwen3.5-4B。检查无效目标和广播查询在发送前拒绝，代次不符及已归还请求返回明确错误，其他请求可继续生成。保留逐卡状态、采样和退出证据。生成输出对照另见 [TP-04G](#tp-04g)。

<a id="tp-04h"></a>

**TP-04H｜单卡前缀恢复**　先测 GPU 前缀，检查全注意力 KV、卷积历史和递归状态从同一位置继续，输出对照无复用基准。分层回载和 MTP 另列验收。

<a id="tp-04ha"></a>

**TP-04Ha｜会话模拟**　2026-12-28 经正式模型工厂核对开关、Token 和页间隔、模拟恢复长度、清空后再次生成及异常回执。后台记录 `20261228T000045Z_qwen35_prefix_abd77a7d`，复验 `20261228T000144Z_qwen35_prefix_085045ed`，均为退出码 0。模拟器不分配 GPU 页。

<a id="tp-04hb"></a>

**TP-04Hb｜主机契约**　[独立检查器](../test/distributed/prefix_check.cpp)通过正式头文件核对快照边界、共享页、预算、加载、恢复及归还计数的编解码。运行入口见[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#tp-dense-prefix)。

<a id="tp-04i"></a>

**TP-04I｜Qwen3.5 多卡前缀恢复位置协商**　2026-12-26 用户确认[第 16.4 节的共同恢复规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-hybrid-common-position)。2026-12-27 用户确认由同一 TP 组的 Worker 自行协商共同恢复位置。沿正式进程入口核对各 Worker 的候选集合、协商结果及进程间指令，确认无需向协调器提交候选集合或等待其下发选定位置。协调器仍核对各卡实际恢复结果。

按[图 108](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-hybrid-common-position)构造 TP2 请求，两卡 KV 均覆盖前 768 个 Token，可恢复位置分别为 {256, 768} 和 {256, 512}。核对两卡均选定 256，从第 257 个 Token 续算。另覆盖多个共同位置时选取请求边界内的最大值、单卡无命中仍参与协商和交集为空时从头计算。通信异常按 [TP-04S8](#tp-04s8) 处理，不得当作空交集。各卡恢复成功后共同启用见 [TP-04W2](#tp-04w2)，恢复失败后的清理见 [TP-04S26E](#tp-04s26e)，执行中回载失败另见 [KV-19B](#kv-19b)。

<a id="tp-04ia"></a>

**TP-04Ia｜多卡前缀会话配置与回执**　2026-12-28 使用[多卡入口](../test/distributed/run_qwen35_tp_prefix.py)后台执行 `--tp-prefix-only --fixtures-only`，证据目录 `20261228T002441Z_qwen35_tp_prefix_be718037`。检查非默认设备顺序、显式间隔、恢复位置、清空及握手异常。模拟子进程不承载 GPU 通信。

<a id="tp-04ib"></a>

**TP-04Ib｜多卡离散候选与回执判定**　[主机用例](../test/distributed/prefix_check.cpp)覆盖两卡离散集合、多个共同点、空集合、四卡、非法标志和页数、通信异常及恢复应答。每卡必须取回自己的精确位置和快照引用。该组使用主机模拟归约。

<a id="tp-04ic"></a>

**TP-04Ic｜TP2 缓存冷热生成对照**　按[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#tp-common-prefix)运行八组实际设备对照。逐个核对恢复长度，保留冷、热请求的原始 Token 和三级比较结果，单独核对退出。两卡候选不同的设备验证仍归 TP-04I。

<a id="tp-04id"></a>

**TP-04Id｜两卡独立淘汰后的恢复记录判定**　2026-12-28 经[后台入口](../test/distributed/launch_qwen35_process.sh)执行 `--tp-eviction-only --fixtures-only`，证据目录 `20261228T003804Z_qwen35_tp_eviction_5a43af19`。[判定器](../test/distributed/run_qwen35_tp_eviction.py)使用五组正常记录和十七组异常记录，含缺失或错误的淘汰回执、误用各卡最大值的最小值、续算页号变化和 Decode 输入错位。合成记录未加载模型、执行 NCCL 或验证 GPU 生成。

<a id="tp-04j"></a>

**TP-04J｜全项目默认入口切换至进程后端**　2026-12-26 用户确认[第 20.5 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#default-backend)。按[依赖清单](#tp-04a)逐项核对 CLI、HTTP、WebUI、Python、C/C++ 等保留入口。调用参数和配置均未指定后端时，记录实际执行进程和生成结果。全项目切换要求全部保留能力完成迁移并验证通过，单项结果只覆盖对应组合。由 [TP-04](#tp-04) 单独核对移除旧调度、配置及专属构建项后的干净构建和发行包。

<a id="tp-04j1"></a>

**TP-04J1｜默认后端分批切换**　2026-12-26 用户确认[第 20.5 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-default-backend)。对照同一入口已切换和未切换的组合，按模型、格式、设备、平台及功能核对适配证据和实际选择。验证某一组合切换后不会改变其他组合原有的选择规则。

<a id="tp-04j2"></a>

**TP-04J2｜单卡默认进程路径**　2026-12-26 用户确认[第 20.5 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#default-backend)。在已切换的单卡组合上分别省略后端和显式选择进程，核对两次均由 C++ 协调进程与一个独立 GPU Worker 执行。使用相同输入和采样配置，核对实际生成结果。

<a id="tp-04j3"></a>

**TP-04J3｜多卡默认进程路径**　2026-12-26 用户确认[第 20.5 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#default-backend)。在已切换的普通多卡 TP 组合上，对照省略后端与显式选择进程时的设备映射、Worker 身份及生成结果。以 TP4 为例，核对一个 C++ 协调进程管理四个不同的 GPU Worker，且每个 Worker 绑定一张参与卡。

<a id="tp-04j4"></a>

**TP-04J4｜进程后端失败时禁止自动回退到线程**　2026-12-26 用户确认[第 20.5 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-default-backend)。显式选择未支持的进程组合时检查拒绝原因。在已切换组合中分别触发启动失败和运行故障，核对错误报告和实际执行路径。允许按[进程组恢复](#tp-04ar2)或[副本重建](#tp-04at3)处理，不得自动启动线程后端继续推理。

<a id="tp-04j5"></a>

**TP-04J5｜迁移期间保留线程后端对照**　2026-12-26 用户确认[第 20.5 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#default-backend)。在迁移期间对同一受支持组合分别运行旧线程对照和进程默认入口，保留实际后端、配置与输出证据。核对对照结束后，未指定后端的正式入口仍使用进程后端。

<a id="tp-04k"></a>

**TP-04K｜公共请求调度框架**　2026-12-23 用户确认全项目共用一套请求调度框架，调度器与协调器在同一个 C++ 推理协调进程内运行。验收时从各模型的正式推理入口追踪请求选择和执行计划下发，核对公共流程的复用情况及两个模块的进程身份。

<a id="tp-04l"></a>

**TP-04L｜连续批处理、线程设计与预期收益**　2026-12-23 用户要求将三者合为[一项设计讨论](../docs/tp/QWEN35_PROCESS_MIGRATION.md#topic-map)。[默认调度方式](#tp-04l4)的验证与性能评估分开记录。沿用[请求队列设计](#tp-04l5)，分别验证[默认 FCFS](#tp-04l6)和[优先级准入](#tp-04l7c)。[队首请求的跳过与复查](#tp-04l8a)和[每轮搜索上限](#tp-04l8b)分开验证。[跨轮等待保护](#tp-04l9a)独立于单轮搜索上限。并发上限分别核对[自动计算](#tp-04l10a)、[显式配置](#tp-04l10b)和[运行集合计数](#tp-04l10c)。[每轮 Token 预算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-budget)的第 1 项见[每副本独立预算](#tp-04l13a)，第 2 项见[独立预算参数](#tp-04l14)，第 3 项见 [TP-04L11](#tp-04l11)，第 4 项见[共用预算与计数规则](#tp-04l12a)，第 5 项见[默认分块](#tp-04l2a)、[块间调度](#tp-04l2)、[动态分块](#tp-04l2d)和[本轮延后](#tp-04l2e)。KV 页按[本轮需求](#tp-04l15a)分别核对 [Prefill](#tp-04l16) 和 [Decode](#tp-04l16a) 的实际分配。逐池核对[立即可用容量](#tp-04l17a)、[回收后可用容量](#tp-04l17b)、[回收确认](#tp-04l17c)和[预留对准入的影响](#tp-04l17d)。前缀命中后分别验证[只读引用](#tp-04l18a)、[回载预算](#tp-04l18b)、[可回收容量更新](#tp-04l18c)和[恢复失败后的预算重算](#tp-04l18d)。KV 页不足时分别核对[最大合法块长](#tp-04l19a)、[缩块后的预算](#tp-04l19b)、[淘汰评估边界](#tp-04l19c)及[普通 Decode 的处理路径](#tp-04l19d)。缓存淘汰分别核对[触发条件](#tp-04l20)、[目标回收页数](#tp-04l20a)、[候选页保护](#tp-04l20b)、[避免无效淘汰](#tp-04l20c)和[各卡独立回收](#tp-04l20d)。新请求延后时核对[等待状态](#tp-04l21a)及[预算与物理页占用](#tp-04l21b)。运行中请求延后时核对[运行资格](#tp-04l21c)、[阶段与资源保留](#tp-04l21d)和[本轮批次选择](#tp-04l21e)。重新调度分别核对[逐轮复查](#tp-04l21f)、[空闲等待](#tp-04l21g)、[事件唤醒](#tp-04l21h)、[保护计时到期](#tp-04l21i)和[请求时限到达](#tp-04l21i1)。所有运行中请求均缺页时按[副本独立判断](#tp-04l21j)，检查[限时等待](#tp-04l21k)、[事件响应](#tp-04l21l)、[抢占评估](#tp-04l21m)和[容量及异常排查](#tp-04l21n)。[正式抢占的触发条件](#tp-04x2)与[进入评估](#tp-04l21m)分开核对。[抢占对象](#tp-04x3)分别核对 [FCFS](#tp-04x3a)、[优先级](#tp-04x3b)和[同优先级时的准入顺序](#tp-04x3c)。[抢占数量](#tp-04x4)按实际缺口确定，核对[停止增加候选的条件](#tp-04x4b)和[无可行方案时的处理](#tp-04x4c)。[请求拒绝](#tp-04l9e)在[首次入队前](#tp-04l24)将[首个输出所需的最低驻留量](#tp-04l22a)与[各必需页池的上限](#tp-04l23)逐一比较，排队期间上限变化时[复查](#tp-04l24c)。

按[调度决策概览](../docs/tp/QWEN35_PROCESS_MIGRATION.md#scheduling-decisions)组织后续讨论。用同一个例子说明 A 正在解码时，长输入 B 到达后如何处理。

- 2026-12-25 用户确认[资源准入六项原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#admission-proposal)。优先保障运行中请求，按[方案 C](#tp-04l16b)动态预留下一步增量。按 B 的[首个实际分块](#tp-04l19a)核对[四类约束](#tp-04l13d)，[各卡独立分配](#tp-04z4)并遵循[最小必要同步](#tp-04ac)。调度器按[归还确认](#tp-04l16c)恢复额度。
- 2026-12-25 用户确认第 8.8 节组批采用[方案 B 同批混排](#tp-04l26)，预算分配采用[方案 A，普通 Decode 优先](#tp-04l26a)。跨轮公平性分别核对[启动预算下限](#tp-04l26c)、[运行时实际余量](#tp-04l26f)、[续算优先](#tp-04l26d)、[轮转顺序](#tp-04l26b)与[轮转条件](#tp-04l26e)。性能评估时在相同负载下比较 A 的逐 Token 延迟、B 的首 Token 延迟和整体吞吐量。
- 2026-12-25 用户确认[三个核心工作线程](#tp-04l27)通过消息交互。按[服务通信](#tp-04l27a)、[调度与控制](#tp-04l27b)、[GPU Worker 通信](#tp-04l27c)分别核对职责，结合[五处等待](#tp-04l3)分析通信和同步成本。
- 2026-12-27 用户确认[抢占后保留首次入队序号](#tp-04l6a)，与[重新准入后默认重算](#tp-04x1)分别验证。
- 2026-12-27 用户确认[KV 容量超限的客户端错误反馈](#tp-04l25)，沿用[入队前检查及排队期间复查](#tp-04l24)的触发条件。
- 2026-12-27 用户确认取消 Python 层的推理等待队列，由[Python 服务校验、限流和转发](#tp-04l5a)，各副本的[C++ 调度器统一管理推理排队](#tp-04l5b)。
- 2026-12-27 用户确认[空闲调度器使用 C++ 条件变量](#tp-04l21g)，分别验证[事件通知](#tp-04l21h)、[等待保护计时](#tp-04l21i)、[请求时限](#tp-04l21i1)和[资源归还等待上限](#tp-04l21k)。
- 2026-12-27 用户确认 Python 入口按[未结束请求总数](#tp-04l5a1)限流，默认不限，达到配置上限返回 HTTP 503。按[单次提交](#tp-04l5a2)跟踪名额。客户端配额与 QPS 限流交给网关，超限返回 HTTP 429。入口 Token 总量限流留作后续扩展。
- 2026-12-27 用户确认按执行器限制确定[最小合法分块及中间块对齐](#tp-04l2f)，允许[合法短尾块](#tp-04l2g)。启动时沿用[副本预算下限校验](#tp-04l26c)。
- 2026-12-27 用户确认[启动时联合评估并发数、每轮 Token 预算与缓存容量](#tp-04ae)，显式参数冲突和预热验证分别见 [TP-04AE3](#tp-04ae3)、[TP-04AE4](#tp-04ae4)。
- 2026-12-27 用户确认[请求调度器的五个模块](../docs/tp/QWEN35_PROCESS_MIGRATION.md#scheduler-modules)。资源预算管理统一核算四类资源，请求准入管理和批次调度管理[共用预算结果](#tp-04l13e)。

<a id="tp-04l1"></a>

**TP-04L1｜分块 Prefill 的执行阶段**　2026-12-24 用户确认[第 7.5.2 节图 10](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-chunked-prefill)中的阶段保持规则。按同一请求 ID 核对各轮进度和阶段。以 8192 个输入 Token、每轮处理 2048 个为例，前四轮及普通块间等待期间保持 `PREFILL`，需要继续生成时第 5 轮进入 `DECODE`。若发生[正式抢占](#tp-04w)，核对请求回到 `WAITING` 时[执行阶段立即失效](#tp-04z1)。

<a id="tp-04l2"></a>

**TP-04L2｜分块调度与跨轮续算**　2026-12-24 用户确认[块间允许重新调度](../docs/tp/QWEN35_PROCESS_MIGRATION.md#chunked-prefill-policy)。对照[图 36](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-chunked-prefill-scheduling)，核对调度器能在 A 的两块 Prefill 之间安排 B 的 Decode，也允许 A 连续获选。块间调度不要求同批混排，混排条件见 [TP-04L26](#tp-04l26)。

<a id="tp-04l2a"></a>

**TP-04L2a｜进程后端默认启用分块 Prefill**　2026-12-24 用户确认[第 8.3.2 节的分块原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-overflow)，优先复用线程后端的分块计算逻辑。省略分块参数，在上下文和资源均允许的条件下提交超过单轮预算的长输入。核对每轮用量不超限，所有未命中缓存的输入都能处理完毕。

<a id="tp-04l2b"></a>

**TP-04L2b｜复用 Prefill 分块大小参数**　固定[每轮 Token 预算](#tp-04l14)，仅改变 `--chunked_prefill_size`。在预算和资源充足、没有更早快照边界的条件下，核对长输入的实际分块随配置变化，副本每轮上限保持不变。[图 10](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-chunked-prefill) 的 2048 个 Token 仅为示例。

<a id="tp-04l2c"></a>

**TP-04L2c｜Qwen3.5 跨轮续算正确性**　2026-12-26 用户确认[第 16.2 节的进度记录规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-cache-progress)。对照连续执行与块间插入其他请求的执行记录。逐卡核对同一请求的 KV Cache、卷积历史和递归状态是否对应已完成的前缀长度。确认续算从下一个 Token 开始，并对照最终生成结果。普通块间等待期间的阶段保持见 [TP-04L1](#tp-04l1)。

<a id="tp-04l2d"></a>

**TP-04L2d｜Prefill 动态分块**　2026-12-24 用户确认[方案 A](../docs/tp/QWEN35_PROCESS_MIGRATION.md#dynamic-prefill)。按[图 37](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-dynamic-prefill)核对单块上限为 2048、本轮剩余预算为 512 且允许执行 512 个 Token 时，调度器安排并扣减 512 个 Token。下一轮预算和资源充足时可恢复到 2048 个 Token。另核对剩余输入短于上限时不超过实际待计算长度。

<a id="tp-04l2e"></a>

**TP-04L2e｜剩余额度不足最小合法分块时延后**　对照预算耗尽、余量刚低于最小合法长度和刚好满足该长度的情况。核对延后的请求不消耗额度，进度不变，下一轮按新预算重新判断。已运行请求在普通块间等待时保持原阶段，未准入请求保持等待。

<a id="tp-04l2f"></a>

**TP-04L2f｜最小合法分块与中间块对齐**　2026-12-25 用户确认将最小合法块长纳入[启动预算下限校验](#tp-04l26c)，2026-12-27 确认[第 8.4 节分块规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#prefill-chunk-limits)。通过进程后端核对执行器上报的后端、缓存及并行限制与 C++ 调度器选取的实际范围。普通文本无额外限制时，剩余预算为 1、32 个 Token 均可推进。若只要求中间块结束位置按 128 对齐，起点已对齐且仍有 1024 个 Token 时，余量 127、128、300 分别对应[本轮延后](#tp-04l2e)、计算 128、计算 256。若已完成 96 个位置，余量 32 可推进至 128。以上示例均假设单块上限和其他资源充足。

<a id="tp-04l2g"></a>

**TP-04L2g｜Prefill 短尾块处理**　按[图 37a](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-prefill-chunk-selection)，选择中间块结束位置须按 128 对齐、尾块支持实际长度的执行路径。输入 276 个 Token，已完成 256 个，分别以 19、20、32 个 Token 的余量检查最后 20 个位置。余量 19 时本轮暂缓，下一轮预算充足时完成。余量 20 和 32 时均一次完成，按[分块计数规则](#tp-04l12c)扣减 20 个 Token。核对最终有效进度为 276，各卡缓存状态与进度一致，实际生成结果与相同输入的完整 Prefill 对照。若执行器对尾块仍有硬性约束，核对调度器不会下发违反约束的分块。

<a id="tp-04l2g1"></a>

**TP-04L2g1｜分块约束合成证据**　[Python 检查器](../test/distributed/run_prefill_limits.py)枚举受限起点、合法结束位置和尾块长度，核对 19 组预期及 12 组刻意损坏的证据。仅验证模拟判定。

<a id="tp-04l2g2"></a>

**TP-04L2g2｜执行器约束与主机调度**　按[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#tp-prefill-limits)驱动正式 C++ 选择器和生成会话。每轮额度 300 时，首个输入长 320，先执行 256，余下 44 放不下第二个请求的最小 128，第三个请求以 20 个位置完成。第二轮分别核对 64 和 129。启动选档核对自动调整和显式拒绝，独立检查加载回执及 KV 增长撤回。设备生成沿用 [TP-04L2g](#tp-04l2g) 验收。

<a id="tp-04l3"></a>

**TP-04L3｜连续批处理下的五处等待**　2026-12-24 用户确认在原讨论第 5 项[连续批处理与线程设计](#tp-04l)中统一评审[现有普通 TP 进程后端的五处等待](../docs/tp/QWEN35_PROCESS_MIGRATION.md#batching-waits)。以请求 A 运行或收尾时请求 B 到达为例，逐项分析 B 在接收、准入和执行时需要等待哪些结果。评审遵循[协调器与 Worker 的执行约定](#tp-04m2)及[收尾期间继续处理独立任务的约定](#tp-04s1)。

2026-12-25 用户确认[第 1 处的六条规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#multi-request-admission)。正常请求准入采用[调度器已有的状态和预算](#tp-04l3a)，各 Worker 管理[多个请求的独立上下文](#tp-04l3b)，保留[本卡检查](#tp-04l3c)与[按需查询](#tp-04l3d)。资源状态不明确时沿用[隔离规则](#tp-04ab1)。

2026-12-25 用户确认[第 2 处的七条规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#worker-replies)。沿用[独立的 GPU Worker 通信线程](#tp-04l27c)管理本副本所有连接。分别核对[乱序接收](#tp-04l3e)、[应答归属](#tp-04l3f)、[独立事件转交](#tp-04l3g)、[汇总条件](#tp-04l3h)及[计算语义与顺序](#tp-04l3i)。

2026-12-25 用户确认[第 3 处的五条规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#worker-connection-ownership)。按[图 60](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-worker-connection-ownership)核对[控制连接归属](#tp-04l3j)、[进程组通信锁范围](#tp-04l3k)、[共享数据交接](#tp-04l3l)和[进程生命周期保护](#tp-04l3m)。

2026-12-25 用户确认[第 4 处的处理规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-kv-cleanup)。正常收尾[取消额外全组同步查询](#tp-04l3n)，按[图 61](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-kv-cleanup)核对[请求间的 KV 引用隔离](#tp-04l3o)。沿用[逐卡确认期间继续执行独立任务](#tp-04s1)和[按需查询](#tp-04l3d)的规则，保留[内存泄漏检查](#tp-04l3p)。

2026-12-25 用户确认[第 5 处的六条规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#session-concurrency)。保留[常驻进程与权重](#tp-04l3q)，允许[Python 会话并发提交](#tp-04l3r)。C++ 端沿用[服务通信线程](#tp-04l27a)、[调度与控制线程](#tp-04l27b)和[Worker 通信线程](#tp-04l27c)的分工。按[图 62](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-session-concurrency)核对[响应归属](#tp-04l3s)，同一副本多请求的实际组批见 [TP-04L4](#tp-04l4)。

<a id="tp-04l3a"></a>

**TP-04L3a｜正常准入前取消全组同步状态查询**　通过正式进程入口，在 A 解码时提交 B。检查协调器的指令记录，确认评估 B 前无需向全组同步查询活动状态。对照并发名额、Token、KV 页和模型特有资源的预算记录，分别核对资源充足时可准入、暂时不足时保留排队位置。各卡真实分配和归还仍需确认。

<a id="tp-04l3b"></a>

**TP-04L3b｜同一副本的多请求执行上下文**　按[图 58](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-multi-request-admission)比较[并发上限](#tp-04l10b)为 1 和 2 的执行路径。在每张参与卡上按 UUID 核对 A、B 的位置、KV 页引用及模型特有状态。上限为 2 且资源充足时，B 可在 A 结束前开始。结束 A 后，核对 B 的上下文、续算位置和输出。上限为 1 时，核对同一套管理流程按名额限制准入。

<a id="tp-04l3c"></a>

**TP-04L3c｜Worker 本卡准入安全检查**　对同一请求重复发起创建，核对已有上下文不被覆盖。对照正常的分块续算和[重新分配资源](#tp-04ab2)，检查合法操作能继续。模拟本卡资源不足或归还结果未知，核对相关计算不会使用未确认的资源，其他无依赖任务可以推进。

<a id="tp-04l3d"></a>

**TP-04L3d｜按需查询 Worker 状态**　在同一副本存在多个请求时，按指定范围核对执行进度与资源占用。检查诊断查询不会推进请求或解除资源引用。故障恢复时，缺失的应答不能作为[资源已归还](#tp-04ab1)的证据。

<a id="tp-04l3d1"></a>

**TP-04L3d1｜按需查询的主机协议检查**　[单卡查询](../docs/tp/IMPLEMENTATION_PLAN.md#request-query-tp1)通过同批退出检查器的主机模式运行。在两份活动记录上核对快照、错误分类、身份和应答长度。错误范围为 Worker 的故障必须保留原诊断，不能当作查询未命中。

<a id="tp-04l3d2"></a>

**TP-04L3d2｜同批查询记录判定**　2026-12-27 本地后台 `20261227T155848Z_qwen35_peer_ded07869` 退出码 0。25 例合成检查覆盖原 [22 例退出记录](#tp-04e2a)及 3 例新增查询证据异常。只核对 Python 证据判定，未调用 C++ 检查器或 GPU。

<a id="tp-04l3e"></a>

**TP-04L3e｜跨 Worker 乱序接收应答**　对照[图 59](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-worker-replies)，在正式进程路径分别延迟 Worker 0 的整条应答和部分消息。核对其他连接就绪时通信线程能先接收其完整消息，随后正确收完 Worker 0 的应答。示例中的时间仅说明事件先后，不设为性能门槛。

<a id="tp-04l3f"></a>

**TP-04L3f｜Worker 应答归属**　2026-12-26 用户确认[第 10.1.4 节的八条应答关联规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-reply-correlation)。按[图 68](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-ipc-reply-correlation)交错返回指令 102、101、100 的应答，通过会话 ID、指令序号和已校验的连接确认所属操作和来源 Worker。按内部 UUID 和生成步核对 A 的采样结果只生效一次，同批 B 的进度仍能独立处理。核对 C 的回收确认只适用于该 Worker 和对应[资源代次](#tp-04ab2)。覆盖旧会话复用序号、旧代次迟到及无法匹配的应答，检查无效反馈不改变当前请求或资源状态，无法匹配时有异常记录。不得以重复应答补足其他卡的缺失确认。

<a id="tp-04l3f1"></a>

**TP-04L3f1｜首轮与提前续算的乱序应答**　[双连接专项](../test/distributed/tp_window_check.cpp)延后根卡首轮回执，分别核实两轮进度的归属。新增 4 个独立场景，另加强[原先的快慢卡场景](#tp-04o2f)。后台执行 [21 项提前续算记录](#tp-04o2g)、[24 项批次回执](#tp-04o2a6)、28 项归还与计算交错、14 项成员故障模拟，证据分别为 `20261229T040758Z_tp_window_aa7511dc`、`20261229T040634Z_group_replies_c2f82f3a`、`20261229T040634Z_release_batch_1aa09f3a`、`20261229T040634Z_batch_peer_6e7242c1`。以上模拟未执行 C++ 接收循环。

<a id="tp-04l3f2"></a>

**TP-04L3f2｜普通多卡批次中的定向只读查询**　[C++ 进程组检查](../test/distributed/batch_peer_check.cpp)在另一卡阻塞时向已答复的卡提交只读查询，检查提前交付、半帧续读、整组交付与关闭序号。查询不计入资源归还，组内有写任务排在查询前时保留提交顺序。

<a id="tp-04l3f3"></a>

**TP-04L3f3｜定向查询对端协议模拟**　2026-12-29 后台 `20261229T041912Z_batch_peer_b5fd4b37` 共 18/18，新增 `query` 与 `split` 两种时序各交换两张卡。另有通信线程 `20261229T041912Z_worker_io_9b738f1a` 3/3、组回执 `20261229T041912Z_group_replies_720d396f` 24/24、续算 `20261229T041912Z_tp_window_df8ae156` 21/21。均为模拟，退出码 0。

<a id="tp-04l3f4"></a>

**TP-04L3f4｜归还、独立计算与定向查询的应答归属**　[C++ 主机检查](../test/distributed/batch_peer_check.cpp)令一张卡等待最终归还，另一张卡先收发查询。按两张卡的身份交换 7 类场景。查询完成不能视为慢卡已归还。错误序号触发故障隔离，指定请求查无记录保留进程组。

<a id="tp-04l3f5"></a>

**TP-04L3f5｜归还期间的定向查询对端模拟**　2026-12-29 本地后台 [Python 专项](../test/distributed/run_query_release.py) `20261229T042447Z_query_release_f219978f` 14/14。归还与计算 `20261229T042447Z_release_batch_a90ee43b` 28/28，归还进度 `20261229T042447Z_release_progress_1baa9759` 26/26，双卡对端 `20261229T042448Z_batch_peer_f0dd87a5` 18/18。均为 Python 模拟，退出码 0。

<a id="tp-04l3g"></a>

**TP-04L3g｜独立应答的及时转交**　在一张卡尚未应答时，核对另一张卡的资源确认可先交给调度与控制线程，按[状态修改权限](#tp-04v)更新本卡记录。另核对故障通知可及时转交，缺少的归还确认仍按[资源状态未知规则](#tp-04ab1)处理。

[C++ 交接规则](../docs/tp/IMPLEMENTATION_PLAN.md#rank-release)覆盖非末卡的最终零占用确认。控制线程登记后仍持有副本预算，末卡失败或分片冲突不能交付整组成功。

<a id="tp-04l3g1"></a>

**TP-04L3g1｜归还交错报告**　2026-12-28 后台合成记录 `20261228T094536Z_release_batch_a799b448` 校验部分确认数量、缺失字段、交付顺序、超时及错误归属。模拟报告不执行 C++ 事务。

<a id="tp-04l3g2"></a>

**TP-04L3g2｜主机交接**　用已编译的检查器分别运行 `--release-progress-only` 和 `--release-batch-only`。TP2 检查普通归还、补发和末卡错误。TP4 先交付独立批次，再由 Rank 3 归还，控制线程确认该卡且活动页不减少后才允许其余应答。另在 TP2 故意缺末卡，核对超时、已登记数和清理失败归属。

<a id="tp-04l3g3"></a>

**TP-04L3g3｜在途隔离**　按[进程组隔离与回收](../docs/tp/IMPLEMENTATION_PLAN.md#idle-group-failure)检查 `wake_isolation` 和 `wake_replacement`。在原事务完成前发送通知，核对只额外唤醒一次，隔离组不取新提交、已接请求还能收到取消，换组后只交接一次原消息并重新启用通知。2026-12-28 的 `20261228T095234Z_session_io_9bcda228` 仅用于既有 Python 协议模拟回归，未运行上述 C++ 用例。

<a id="tp-04l3h"></a>

**TP-04L3h｜多卡结果的汇总条件**　以需要完整词表的计算为例，核对缺少最后一个必要分片时该操作等待、独立任务可继续。补齐且校验通过后可汇总，缺片或分片无效时禁止使用残缺结果。资源归还的逐卡确认和请求最终结束分别按[收尾规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#resource-finish-gate)核对。

<a id="tp-04l3i"></a>

**TP-04L3i｜应答乱序下的计算语义与顺序**　固定输入、执行计划和采样参数，对照正常顺序与打乱到达顺序的两次执行。核对各卡集合通信次序、词表分片的覆盖范围和拼接位置，再按项目生成验收规则比较实际输出。

<a id="tp-04l3j"></a>

**TP-04L3j｜Worker 控制连接独占收发**　在同一副本内交错提交 Prefill、Decode、状态查询和心跳。按连接记录实际读写线程，核对所有控制连接只由[线程 3](#tp-04l27c)收发，其他线程通过消息提交任务并接收结果。

<a id="tp-04l3k"></a>

**TP-04L3k｜进程组通信锁的持有范围**　延迟 Worker 0 的计算应答，核对指令发出到结果返回期间的持锁范围，以及 Worker 1 已就绪的心跳应答能否先处理。依赖 Worker 0 的结果仍按[汇总条件](#tp-04l3h)处理。

<a id="tp-04l3k1"></a>

**TP-04L3k1｜普通多卡计算期间的显式与自动心跳**　通过[主机检查器](../test/distributed/batch_peer_check.cpp)调用公开入口，对调两张卡的返回顺序。慢卡未放行时错误心跳必须能终止等待。计算先完成时保留有效计算结果，错误尾帧仍隔离整组。自动心跳通过实际时限触发，另查显式探测和只读查询前后次序。

<a id="tp-04l3k2"></a>

**TP-04L3k2｜双进程心跳对端与异常帧**　本地 `20261229T044458Z_batch_heartbeat_26a60b07` 在 `--fixtures-only` 下检查双进程模拟。两种卡序分别覆盖显式、自动场景对端、允许查询补发、前后插入查询、半帧、半帧后序号错误、错序、错误正文和旧会话。回归模拟覆盖普通批次 18 项、归还查询 14 项、通信线程对端 3 项和连续追加 24 项。未执行 C++ 或 GPU。

<a id="tp-04l3l"></a>

**TP-04L3l｜线程间消息交接的同步保护**　在调度与控制线程连续提交指令、通信线程同时返回事件时，逐条对照交接前后的消息内容、标识和交付次数，核对共享数据没有被提前覆盖。

<a id="tp-04l3m"></a>

**TP-04L3m｜进程生命周期与连接关闭的同步保护**　覆盖进程组启动期间停止、应答在途时正常关闭和 Worker 异常退出。按连接核对最后一次读写、关闭及子进程回收记录，确认无关闭后读写和重复回收。

<a id="tp-04l3m1"></a>

**TP-04L3m1｜Worker 慢响应与故障夹具**　2026-12-27 后台运行[控制协议检查](../test/distributed/run_worker_io.py)的三项 Python 夹具。两进程使用独立连接，先收到 Rank 1 的完整帧，放行 Rank 0 后分别核对正常续发、关闭、故障回复及子进程退出码。记录仅覆盖模拟端。

<a id="tp-04l3m2"></a>

**TP-04L3m2｜正式进程组的通信交接与退出**　用[控制面检查器](../tools/src/tp_check.cpp)和[通信线程](../docs/tp/IMPLEMENTATION_PLAN.md#worker-io-owner)验证在途等待期间能提交下条指令和读取快照，停止和故障时未发任务收到一次错误。用正式控制 Worker 核对四个调用方合计 32 次心跳、重启、描述符和子进程回收。GPU 计算、PD 和真实多卡生成仍按各自范围验收。

<a id="tp-04l3n"></a>

**TP-04L3n｜正常收尾取消额外全组同步查询**　通过正式进程入口完成一次正常生成。对照结束指令、各卡归还确认和响应报告的时间顺序，核对生成结果中的 KV 检查和 Graph 报告均未触发额外全组同步查询。逐卡归还确认仍须满足[请求结束条件](../docs/tp/QWEN35_PROCESS_MIGRATION.md#resource-finish-gate)。

<a id="tp-04l3o"></a>

**TP-04L3o｜并发请求的 KV 引用隔离**　让 A 和 B 命中同一段只读前缀并各自追加独占页。A 先结束，按请求、Worker 和资源代次核对 A 的独占页使用权和共享引用已归还，B 仍持有自己的页及前缀引用。核对 B 后续解码使用的上下文和实际输出。

<a id="tp-04l3p"></a>

**TP-04L3p｜按需检查请求 KV 泄漏**　按需查询全组，分别对照 A 完成清理和 A 仍有未解除引用的情况，核对能识别异常残留。B 正常使用的页及公共缓存合法保留的前缀不计入 A 的泄漏。若某卡状态无法核实，按[资源状态未知规则](#tp-04ab1)处理。

<a id="tp-04l3p1"></a>

**TP-04L3p1｜合成查询记录**　[Python 检查](../test/distributed/run_request_references.py)按来源生成独立消息体，包括单卡残留、零页占槽、错代次、会话与序号错误及截断。2026-12-28 后台记录 `20261228T091825Z_request_references_6f4272e0`，19 项通过，退出码 0。未执行原生或设备路径。

<a id="tp-04l3p2"></a>

**TP-04L3p2｜原生逐卡协议**　[C++ 主机检查](../test/distributed/request_references_check.cpp)对照同一组 19 份输入，逐卡核对原始身份、位置和占用。成功载荷需逐字节还原，失败需核对具体错误。

<a id="tp-04l3p3"></a>

**TP-04L3p3｜页池实际引用**　主机分别验证两个活动引用、同伴独自持有、零引用可淘汰、隐藏的共享引用、孤立私有页及活动页误入淘汰集合。后面三种情况必须拒绝。

<a id="tp-04l3p4"></a>

**TP-04L3p4｜跨卡实测**　通过[显式组查询](../docs/tp/IMPLEMENTATION_PLAN.md#request-reference-query)核对同一代次逐卡结果。A 退出前后分别核查持有与未找到，查询不同代次须明确区分。B 续算核对真实诊断分数的贪心结果，最后新请求须还能恢复原前缀。此项不替代单独执行与混排输出的完整生成对比。

<a id="tp-04l3q"></a>

**TP-04L3q｜常驻进程与模型权重复用**　在同一推理副本的同一常驻会话中连续生成多次。对照首次加载、普通请求结束和下一次生成时的协调进程与 Worker 身份、权重加载记录，核对各次请求共用已加载的模型。请求级资源仍按[逐卡归还规则](#tp-04s1)处理。

<a id="tp-04l3r"></a>

**TP-04L3r｜Python 会话并发提交**　通过正式服务入口，在 A 已开始流式输出时提交 B。对照同一会话中 Python 发出 B、C++ 接收 B 和 A 返回最终结果的时间顺序。前两项须发生在 A 返回最终结果之前，不能仅以 Python 接收入队作为证据。对照并发名额已满和充足的场景，B 通过入队检查后的执行时机另按[准入规则](#tp-04l16b)核对。

<a id="tp-04l3s"></a>

**TP-04L3s｜同一会话按请求分发响应**　固定两个可区分的输入，在 A 持续生成期间让 B 先完成，再单独覆盖 B 发生请求级错误的情况。沿用[内部请求 UUID](#tp-04t)核对每个调用方收到的 Token、顺序、最终结果或错误。对照实际输出，确认 B 的结束或请求级错误不会截断 A 的响应。

<a id="tp-04l4"></a>

**TP-04L4｜WeaveInfer 默认采用连续批处理**　2026-12-24 用户确认[连续批处理为默认请求调度方式](../docs/tp/QWEN35_PROCESS_MIGRATION.md#continuous-batching)。按[图 26](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-continuous-batching)从正式入口使用默认调度配置，在同一副本上让 A 先结束、B 和 C 继续生成。资源充足时，核对 D 在 B、C 结束前获准执行，完成预填充后加入后续解码批次。检查逐轮请求 ID、实际执行批次和各请求输出，确认 A 已退出计算且其仍在使用的资源没有被提前复用。

<a id="tp-04l5"></a>

**TP-04L5｜每个副本的请求队列与运行集合**　2026-12-24 用户确认[第 8.2.1 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-queues)。按[图 27](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-queues)逐轮核对副本、内部 UUID 和成员关系。A、B 入选时仍在运行集合，C 跳过本轮后保留执行阶段，下一轮可直接入选。另行触发[正式抢占](#tp-04w)，核对 C 使用原 UUID 回到与新请求共用的等待队列，重新准入后才可再次入选。进入收尾的请求退出调度。核对各副本独立维护成员，公共状态仅由[请求生命周期管理模块](#tp-04v)更新。

<a id="tp-04l5a"></a>

**TP-04L5a｜Python 服务入口限流与转发**　按[入口分工](../docs/tp/QWEN35_PROCESS_MIGRATION.md#entry-queue-boundary)，从正式 HTTP 入口分别提交校验失败、受限流拦截及正常放行的请求。核对前两类请求由入口反馈，未向 C++ 提交。A 正在生成时，已放行的 B 完成输入准备后可直接提交，无需在 Python 中等待 A 结束或 GPU 名额释放。核对连接和消息缓冲不参与推理排序。

<a id="tp-04l5a1"></a>

**TP-04L5a1｜入口未结束请求总数上限与过载响应**　按[第 8.2.1 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#entry-request-limit)从正式 HTTP 入口对照默认配置和显式上限 12。单副本已有 4 个运行、8 个等待时，默认配置下第 13 个有效请求可转发，显式配置下应返回 HTTP 503，且 C++ 未收到该请求。满额时仍可[受理取消](#tp-04s3b)。再让同一入口向两个副本合计提交 11 个未结束请求，两个新请求同时争用最后一个名额，核对仅一个通过，另一个收到 HTTP 503。

<a id="tp-04l5a2"></a>

**TP-04L5a2｜单次提交的入口名额占用与归还**　按[入口计数规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#entry-request-limit)跟踪同一 UUID，从接收、准备输入、排队、运行到抢占后重新入队始终计一次。取消获受理或进入收尾时，核对入口名额仍占用，即使[副本运行名额](#tp-04l10c)已腾出。分别覆盖正常结束、取消、超时和失败，确认结束后只归还一次。另核对提交前明确失败能归还名额，重复结束通知不会多释放名额。

<a id="tp-04l5a3"></a>

**TP-04L5a3｜HTTP 入口并发与限流模拟**　2026-12-27 后台运行[入口用例](../test/distributed/run_http_admission.py)，记录 `20261227T141051Z_http_admission_3a0ddf54`，退出码 0。通过本机回环和模拟协调器验证 JSON、SSE 交错应答与内部 UUID，使用受控会话核对默认第 13 个请求放行、上限 12 时拒绝、最后一个名额争用、取消和超时后等待确认、重复结束、输入准备及线程启动失败。另核对模拟副本池总数和命令行参数。真实运行与等待比例、跨副本并发和抢占后归还仍按上两项独立检查。见[实施范围](../docs/tp/IMPLEMENTATION_PLAN.md#http-admission)。

<a id="tp-04l5b"></a>

**TP-04L5b｜C++ 调度器统一管理副本排队**　按[图 27](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-queues)对照 HTTP 转发记录、请求 UUID、目标副本和首次入队序号。让 A 占用最后一个运行名额，核对 B 通过[容量检查](#tp-04l24)后仅在目标副本的 C++ 等待队列中出现一次。资源暂时不足时 B 保留原位置。另行触发[正式抢占](#tp-04l6a)，核对请求按原序号回到同一队列，无需 Python 重新提交。

<a id="tp-04l5b1"></a>

**TP-04L5b1｜单卡生成等待队列主机协议**　[会话检查](../test/distributed/run_session_io.py)的主机模式使用[正式 C++ 服务交接与生成入口](../tools/src/tp_generation_queue.h)，通过套接字在 A 的两个生成步之间提交其他请求。分别检查 FCFS、取消等待请求、取消运行请求、非法输入类型、词表范围拒绝和清缓存边界。核对交付顺序、已分配请求的计算次数与收尾原因，以及取消、管理命令和无效请求对首次入队序号的影响。此项不验证设备计算、多请求组批或抢占。

<a id="tp-04l6"></a>

**TP-04L6｜等待请求默认按 FCFS 准入**　2026-12-24 用户确认[第 8.2.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#default-scheduling-policy)。从正式入口使用默认调度配置，让长输入 D 和短输入 E 依次进入同一副本的等待队列。两者均可单独准入且只剩一个名额时，按内部 UUID 核对入队和准入记录，确认 D 先获准执行。交换到达顺序后应由 E 先获准执行。验收依据为准入顺序，允许完成顺序不同。

<a id="tp-04l6a"></a>

**TP-04L6a｜正式抢占后保留首次入队序号**　2026-12-27 用户确认进程后端采用[方案 C](../docs/tp/QWEN35_PROCESS_MIGRATION.md#preemption-requeue)。各副本的 C++ 调度器独立分配单调递增的排队序号。按请求 UUID 核对首次入队时分配一次，[正式抢占](#tp-04w)后回到原副本的等待队列，多次重新入队均沿用原序号。

按[图 27a](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-preemption-requeue)让 C、D、E 依次首次入队，C 因缺页被[有限跳过](#tp-04l8a)，D 先准入。抢占 D 后，FCFS 下的队列应为 C → D → E。启用优先级调度，若 C、D 同为 0，E 为 -10，E 在 D 准入后到达，则重新排序为 E → C → D。两种模式均核对[等待保护](#tp-04l9a)和重新准入的资源条件。选择抢占对象时仍按[实际准入顺序](#tp-04x3a)区分先后，恢复计算见 [TP-04X1](#tp-04x1)。

<a id="tp-04l7a"></a>

**TP-04L7a｜服务启动时选择调度策略**　2026-12-24 用户确认[第 8.2.3 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-priority)。从正式服务入口分别省略 `--scheduling-policy`、指定 `fcfs`、指定 `priority`。核对前两种配置均使用 FCFS，第三种配置直接启用优先级调度，无需额外开关。

<a id="tp-04l7b"></a>

**TP-04L7b｜请求优先级字段与授权**　2026-12-24 用户确认优先级字段，2026-12-27 确认[服务层校验与接口响应](../docs/tp/QWEN35_PROCESS_MIGRATION.md#priority-validation)。从正式 HTTP 入口提交已通过一般访问检查的请求。分别在两种调度模式下省略 `priority` 或传整数 `0`，核对无额外优先级权限也按普通请求处理。启用优先级调度后，核对授权客户端提交的 `-10` 和 `5` 均原样传入 C++ 调度器。GPU Worker 无需判断客户端权限。准入顺序见 [TP-04L7c](#tp-04l7c)。

<a id="tp-04l7b1"></a>

**TP-04L7b1｜优先级参数错误的 HTTP 400 响应**　两种模式下分别传字符串 `"-10"` 等非法类型，核对 Python 服务返回 400 并指出字段类型错误。在 FCFS 模式下分别传正、负非零整数，无论客户端是否拥有优先级权限，均返回 400 并说明调度模式限制。核对这些请求未提交至 C++ 调度器。 本次[回环 HTTP 证据](#tp-04l7d)涵盖响应说明及原生转发前的零提交检查。

<a id="tp-04l7b2"></a>

**TP-04L7b2｜优先级权限不足的 HTTP 403 响应**　启用优先级调度后，用可访问推理服务但无优先级权限的客户端分别传入 `-10` 和 `5`，核对均返回 403，说明权限不足。检查 C++ 调度记录，确保请求未按指定值或默认值入队。 本次[回环 HTTP 证据](#tp-04l7d)涵盖响应说明及原生转发前的零提交检查。

<a id="tp-04l7c"></a>

**TP-04L7c｜优先级模式的准入顺序**　2026-12-24 用户确认[图 28](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-priority)所示的排序规则。让 D、E、F 在首次准入前依次排队，D 省略优先级，E 和 F 均获授权并指定 `-10`。三个请求均满足条件且每轮仅有一个新名额时，按内部 UUID 核对准入顺序为 E、F、D。交换 E 与 F 的入队顺序后应为 F、E、D。高优先级新请求默认不抢占运行中请求，见 [TP-04X2b](#tp-04x2b)。

<a id="tp-04l7d"></a>

**TP-04L7d｜服务策略与常驻会话模拟**　2026-12-27 后台记录 `20261227T151806Z_admission_policy_4b580fb3`，退出码 0。8 项配置、16 项 HTTP、6 项模拟原生会话。通过正式模型入口检查授权后的正负优先级、超过浮点精确整数范围的相邻值、JSON 和 SSE 交错应答。模拟程序还核对未继承优先级凭据。此范围不含原生排队、抢占或 GPU 生成。

<a id="tp-04l7e"></a>

**TP-04L7e｜准入与抢占主机检查**　使用[策略回归](../test/distributed/run_admission_policy.py)和[原生检查器](../tools/src/tp_check.cpp)。18 项覆盖两种排序、整数比较、跳过计数、累计等待、取消和预留。另 2 项用正式生成会话和确定性主机回执，检查低优先级先被抢占、同级最晚准入者先被抢占以及重算后输出不重复。异构首块资源为主机测试条件，当前单卡实际首块最低需求相同。

<a id="tp-04l8a"></a>

**TP-04L8a｜队首请求的跳过与复查**　2026-12-24 用户确认[第 8.2.4 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#head-of-line)。分别在 FCFS 和优先级模式下构造 A 排在 B、C 之前的场景。在尚未触发[等待保护](#tp-04l9a)时，按[图 29](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-head-of-line)核对 A 暂时缺少 KV 页时保持 `WAITING`，后续满足条件的请求按当前策略在搜索范围内准入，已有运行任务可继续推进。跟踪同一内部 UUID，核对 A 保留原排队顺序，下一轮重新检查。资源恢复且排序不变时，核对 A 优先获准执行。

<a id="tp-04l8b"></a>

**TP-04L8b｜每轮向后搜索的请求数上限**　2026-12-24 用户确认[限制每轮向后检查的请求数量](../docs/tp/QWEN35_PROCESS_MIGRATION.md#head-of-line)。2026-12-27 用户确认首版默认上限为 8，允许配置，设为 0 关闭有限跳过，保留[跨轮等待保护](#tp-04l9a)。

通过正式进程入口分别核对 FCFS 和优先级模式。按[图 29](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-head-of-line)让 A 暂时缺页。上限为 0 时不检查 B、C，为 1 时只准入 B，默认配置下依次准入 B 和 C。另构造至少 9 个后续请求，确保名额和资源仍有余量且未触发保护。省略配置和显式设为 8 时均应检查到 A 之后第 8 个请求，第 9 个本轮不检查。核对已检查但未准入的请求也计数，准入成功不重置计数，下一轮重新计数。队首始终可准入时，确认正常准入数量不受向后搜索上限限制。

<a id="tp-04l8c"></a>

**TP-04L8c｜搜索上限性能对比**　2026-12-27 用户确认单独评估 [0、8、16、32 四种搜索上限](../docs/tp/QWEN35_PROCESS_MIGRATION.md#head-of-line)。以 0 为基线，固定硬件、模型、请求到达顺序、初始缓存状态、资源预算和等待保护配置。分别覆盖队首可正常准入和长请求暂时缺页、后续短请求可准入的负载。对照每轮实际检查数、调度耗时、吞吐量和排队延迟，单列受阻长请求的等待时间。首版默认值 8 的选择不代表已有性能结论。

<a id="tp-04l9a"></a>

**TP-04L9a｜等待保护的触发条件**　2026-12-24 用户确认[第 8.2.5 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-starvation)默认启用等待时间保护。2026-12-27 用户确认首版默认阈值为 5 秒，允许配置。

在 FCFS 和优先级模式下，先按[图 30](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-starvation)省略阈值配置，核对累计等待不足 5 秒时没有候选资格，恰好达到和超过 5 秒时均有资格。再指定不同阈值，按配置值复核相同边界。改变调度频率和跳过次数，核对相同等待时长下的判断一致。实际获选条件见[保护对象选择](#tp-04l9b)。

<a id="tp-04l9b"></a>

**TP-04L9b｜每个副本的保护对象选择**　让同一副本内多个请求达到[保护阈值](#tp-04l9a)，其中等待最久的低优先级请求位于普通搜索范围外。核对 C++ 调度器仍选中该请求，每个副本同时最多保护一个请求，各副本独立选择。核对受保护请求的原始优先级不变，准入前保持 `WAITING`。

<a id="tp-04l9c"></a>

**TP-04L9c｜逻辑预留与资源使用边界**　按[图 30](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-starvation)让可用页数从 4 增至 6，再增至 8，核对竞争预留额度的新请求不能占用这些页。检查保护期间未提前分配显存、强制抢占或增加跨卡屏障，运行中请求的必要增长不受阻。另以 10 页可用、需预留 8 页验证其他请求仍可使用余下 2 页及独立资源。

<a id="tp-04l9d"></a>

**TP-04L9d｜解除等待保护和预留**　核对满足条件时受保护请求先于普通等待请求准入，预留转为正常准入记账。分别构造受保护请求取消、超时和异常结束的场景，确认立即解除[逻辑预留](#tp-04l9c)和保护，其他候选可获得保护。对照请求 UUID、预算及保护对象，检查无遗留或重复扣减。

<a id="tp-04l9e"></a>

**TP-04L9e｜超出副本最大可用容量的请求**　按[第 8.2.5 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-starvation)，在其他条件满足时对照最低需求恰好等于、超过副本最大可用容量的场景。超出容量的请求应提前拒绝，不得长期占用保护名额。仅因当前可用余量不足时应允许等待。最低需求按[第 8.7.1 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-minimum-pages)计算，按[第 8.7.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-maximum-pages)核对副本各页池上限。

<a id="tp-04l10a"></a>

**TP-04L10a｜自动计算并发上限**　2026-12-24 用户确认[第 8.3.1 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#max-batch)复用 `--max_batch`，默认值 `-1` 表示根据资源自动计算。[启动显存规划](#tp-04ae)联合计算并发和[每轮 Token 上限](#tp-04l11)，采用[首个满足约束且通过预热的组合](#tp-04ae5)。在相同资源条件下对照省略参数和显式指定 `-1` 的结果，再改变副本可用资源，逐副本核对计算结果与实际准入上限。

<a id="tp-04l10b"></a>

**TP-04L10b｜每个副本的显式并发上限**　按[第 8.3.1 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#max-batch)从正式进程服务入口分别指定 `1` 和大于 `1` 的正整数 N。在其他资源充足且有足够请求时，核对各副本可独立达到 N，新增请求不能使运行数量超过 N。资源不足时检查调度器仍遵守资源预算。

<a id="tp-04l10c"></a>

**TP-04L10c｜运行集合的并发计数**　按[图 32](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-max-batch)逐副本核对运行集合、计算批次及准入记录。按内部 UUID 计数，同一 TP 请求只占一个名额。C、D 本轮未计算仍计入，E 在等待期间不计入，获得等待保护时也一样。A 进入收尾后，分别核对剩余资源足够和不足时 E 的准入结果，确认不会提前复用 A 持有的资源。

<a id="tp-04l10d"></a>

**TP-04L10d｜多槽会话模拟**　2026-12-27 本地后台记录 `20261227T145829Z_generation_rounds_333a362f`。6 项会话检查、5 项配置检查和 11 项启动回执检查共 22/22 通过，退出码为 0。覆盖关闭时漏报能力的回归。模拟范围不含原生调度执行或设备生成。

<a id="tp-04l10e"></a>

**TP-04L10e｜调度器主机控制流**　[后台入口](../test/distributed/launch_qwen35_process.sh)选择 `--rounds-only` 和已有产物目录。4 项加载容量与降档检查、17 项逐轮生成检查。核对中途加入、轮转、缩块、预留、重算、取消、独立输出及回执损坏时禁止交付部分结果。

<a id="tp-04l10f"></a>

**TP-04L10f｜常驻会话设备生成**　[设备用例](../test/distributed/run_generation_rounds.py)在同一稠密单卡实例先独立生成，再并发提交同样的输入，按请求保存原始分数与三级接受结论。分别要求混合 Prefill 与 Decode、三个请求同时 Decode 的批次证据，不由并发提交推断设备执行方式。

<a id="tp-04l11"></a>

**TP-04L11｜每轮 Token 上限的取值与计算时机**　2026-12-24 用户确认[第 8.3.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-limit)。按[图 34](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-round-token-limit)对照默认配置、显式 `-1` 和资源可支持的正整数配置。核对前两种从[对应档位](#tp-04ae8)开始评估并按[选择规则](#tp-04ae5)确定上限，第三种采用指定上限。改变各轮请求负载，核对调度器沿用启动时确定的上限，实际分配量可按轮变化。

<a id="tp-04l12a"></a>

**TP-04L12a｜Prefill 与 Decode 共用每轮预算**　2026-12-24 用户确认[第 8.3.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-counting)。按副本和调度轮次对照执行计划与预算记录。按[图 35](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-round-token-counting)核对示例合计为 4096。计数验证无需预设混排能力或阶段比例，[预算分配策略](#tp-04l26a)与单轮耗时另行评估。

<a id="tp-04l12b"></a>

**TP-04L12b｜普通 Prefill 计数**　使用无前缀复用的普通输入，按请求核对本轮计划中的输入长度与计入预算的数量，排除尚未执行的生成额度。

<a id="tp-04l12c"></a>

**TP-04L12c｜分块 Prefill 计数**　按[分块预填充](#tp-04l1)的逐轮进度核对各块长度，包含不足整块的尾块，尚未安排的输入不提前计入。

<a id="tp-04l12d"></a>

**TP-04L12d｜普通 Decode 计数**　核对 32 个请求各执行一步普通 Decode 时合计 32 个 Token。本轮未参与计算的运行请求不消耗本轮 Token 预算。

<a id="tp-04l12e"></a>

**TP-04L12e｜Prefix Cache 命中计数**　按[图 35](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-round-token-counting)核对输入 3072、完整复用 1024、其余全部安排计算时计入 2048。若仅部分状态可恢复，以实际需要计算的位置为准。

[C++ 主机检查](../test/distributed/prefix_budget_check.cpp)覆盖完整设计示例、冷启动、部分恢复、最长整页和提交前取消。与 TP-04L13c 共用 8 个主机用例。

<a id="tp-04l12e1"></a>

**TP-04L12e1｜合成预算记录**　[独立 Python 校验](../test/distributed/run_prefix_budget.py)覆盖重复扣减、按卡数多扣、误用恢复上限、占用提前归还和输出错配。后台记录 `20261228T092758Z_prefix_budget_5ff287ce`，25 项通过，退出码 0。范围限合成记录。

<a id="tp-04l12e2"></a>

**TP-04L12e2｜单卡恢复**　按[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#prefix-token-budget)依次输入 129 和 1152 个 Token，核实第二个请求复用首 128 个位置，扣 1024 个 Token，输出和结束事件各一次。

<a id="tp-04l12f"></a>

**TP-04L12f｜抢占后重算计数**　对照[重新准入](#tp-04w)前后的执行计划。若需重算，按本轮重算长度计入，在 Prefill 中已统计的位置不重复扣减。

<a id="tp-04l12g"></a>

**TP-04L12g｜MTP 计数**　2026-12-26 用户在[第 18.4 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-budget)确认方案 C。按[图 116](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-budget)核对每个请求主模型预算为 `K + 1`，已计入基本位置时只追加 K。预测 4 个候选，验证前缩至 2 个时计 3。全部送入验证时计 5，即使第 3 个被拒绝、最终只输出 3 个 Token，仍计 5。对照调度计划和实际验证输入，核对同一批次各请求的用量合计。预测资源见 [TP-04AP4](#tp-04ap4)，启动预算下限见 [TP-04AP3](#tp-04ap3)。

<a id="tp-04l13a"></a>

**TP-04L13a｜每副本独立预算**　2026-12-24 用户确认[第 8.3.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-constraints)。使用默认配置，给两个副本分配不同负载。核对一个副本用尽本轮预算时，另一个副本仍保留自己的可用额度。

<a id="tp-04l13b"></a>

**TP-04L13b｜跨轮额度**　沿用[启动时确定的上限](#tp-04l11)。例如上限为 4096 个 Token，本轮用掉 1024 个，核对下一轮初始额度仍为 4096 个。跨轮持有的缓存和模型状态继续计入各自的资源占用。

<a id="tp-04l13c"></a>

**TP-04L13c｜TP 组内计数**　同一请求在 TP4 副本上安排 1024 个 Token 的计算，核对该副本的预算只扣减 1024 个 Token，计数不随参与计算的卡数增加。

主机用例通过[正式控制与批次协议](../src/distributed/executor_protocol.h)汇总 1、2、4 卡回执，检查分发前预算和实际执行区间。

<a id="tp-04l13c1"></a>

**TP-04L13c1｜多卡恢复**　沿用[同组输入](#tp-04l12e2)，按 TP2 和 TP4 分别检查整组确认的恢复长度、提交时余量、实际输出和退出结果。

<a id="tp-04l13d"></a>

**TP-04L13d｜执行计划的四类约束**　对照[图 33](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-round-token-constraints)，分别构造仅一项资源不足的场景，核对调度器交给推理协调器的计划始终满足四项限制。长输入按[分块原则](#tp-04l2a)处理，剩余额度不足一整块的情形见 [TP-04L2d](#tp-04l2d)。

<a id="tp-04l13e"></a>

**TP-04L13e｜准入与组批共用资源预算**　按[第 8.3 节示例](../docs/tp/QWEN35_PROCESS_MIGRATION.md#scheduler-shared-budget)在同一副本设置每轮 2048 个 Token，安排运行中的 A 解码一步，新请求 B 以 512 个 Token 的首块准入。对照 B 获准后、编入批次后和评估下一候选时的预算记录。三处均应剩余 1535 个 Token，B 只占一个新增并发名额，各卡新增 KV 页与模型状态槽均按 B 的实际计划需求计一次。四类资源各自不足时的检查见 [TP-04L13d](#tp-04l13d)。

<a id="tp-04l13f"></a>

**TP-04L13f｜预算诊断工具**　2026-12-27 本地后台证据 `20261227T152810Z_generation_budget_aa54f7bf`，22 项模拟日志，退出码 0。包含正常准入与撤回、四维重复扣减、候选或提交余量变化、提前解除状态占用、记录缺失，以及完成帧的数量与位置总数差异。仅验收 Python 检查工具。

<a id="tp-04l13g"></a>

**TP-04L13g｜共享预算主机控制流**　[原生检查器](../tools/src/tp_budget_check.h)中 2 项驱动生成会话，核对 2048 减 1 再减 512 后三处余量均为 1535，提交前取消 B 时只撤回计算相关额度。另 8 项分别核对运行名额、Token、KV 页、模型状态槽各自不足，跨页增长、撤回预留、尾页和末块。

<a id="tp-04l13h"></a>

**TP-04L13h｜预算与设备执行一致**　使用[单卡混排及并发 Decode](#tp-04l10f)的同一次运行。按提交边界解析协调器预算轨迹，对照实际确认的多请求帧，逐轮检查请求数与 Token 数。生成比对结论与预算结论分别核对，缺少原始轨迹不能视为通过。

<a id="tp-04l14"></a>

**TP-04L14｜每轮 Token 预算配置入口**　2026-12-24 用户确认[第 8.3.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#round-token-option)。通过正式启动入口显式指定不同的并发上限、每轮 Token 上限和 Prefill 分块大小。仅改变 `--max_batched_tokens`，核对调度器收到的预算配置随之变化，另外两个参数的配置值保持不变。默认取值与自动计算时机见 [TP-04L11](#tp-04l11)。

<a id="tp-04l15a"></a>

**TP-04L15a｜进程端新增 KV 页数计算**　2026-12-24 用户确认[调度设计第 8.5.1 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-page-demand)在进程端实现，优先复用已有计算逻辑。通过正式进程入口核对 Prefill 和 Decode 追加需求。按[图 38](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-page-demand)，每页 128 个 Token，已有 300 个时分别追加 84、85、213 个，预计每池分别新增 0、1、2 页。线程端结果仅作参考。

<a id="tp-04l15b"></a>

**TP-04L15b｜进程端逐池汇总需求**　同一卡同一页池内，两个没有可写尾页的请求各追加 1 个 Token，预计合计需要 2 个新页。逐卡核对各层 K、V 页池的独立需求，不能跨请求共用独占余量或跨池抵扣。

<a id="tp-04l15b1"></a>

**TP-04L15b1｜KV 追加模拟报告**　后台 --kv-demand-only --fixtures-only 在 20261228T102514Z_kv_demand_fb3fef83 核对 16 项预期记录及 10 项损坏记录。

<a id="tp-04l15b2"></a>

**TP-04L15b2｜本卡追加预检**　[主机检查器](../test/distributed/worker_kv_room_check.cpp)直接调用正式的新增页计算和预检。两个请求分别跨页应各领一页。最后一个 V 池不足或页面受传输保护时，其他池空闲页不得减少。完整页回载计数通过计划对象检查，不包含设备传输。

<a id="tp-04l15b3"></a>

**TP-04L15b3｜独立 K/V 页号及预检回执判读**　记录 `20261229T055852Z_kv_independent_ebb4fab7` 退出码为 0。15 项预期结果和 12 个报告反例通过。未运行 C++ 页池检查器。

<a id="tp-04l15b4"></a>

**TP-04L15b4｜MoE 独立页表领页前的全批核对**　按 K、V、K、V 顺序建立容量为 5、4、6、4 页的四个主机池，各先占两页，逆转最后一池领页顺序。两个请求各跨页追加一步需各池分别领取两页。只在全部满足时实际领取，零增量和无关传输不阻塞追加。核对 [MoE 归属与状态隔离](#tp-04c4e2)前还需设备侧验证。

<a id="tp-04l15c"></a>

**TP-04L15c｜进程端前缀页需求计数**　每页 128 个 Token，本卡直接复用 4096 个 Token 的完整页且本轮追加 2048 个 Token 时，核对每个相关页池的 32 个共享页不计入新增的 16 页。对照需要从其他缓存层回载的场景，核对新增目标页无重复计算。

<a id="tp-04l16"></a>

**TP-04L16｜KV 页分配策略 · Prefill 逐轮分配**　2026-12-25 用户确认[第 8.5.2 节采用方案 B](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-page-allocation)。按[图 39](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-page-allocation)通过正式进程入口核对四轮 Prefill。每轮每池新增 16 页，累计持有 16、32、48、64 页。另在分块动态缩小时核对实际取页量与本轮需要一致。

<a id="tp-04l16a"></a>

**TP-04L16a｜Decode 按需补页**　沿用[图 39](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-page-allocation)的页长和输入。尾页已满时，下一次追加 1 个 Token 需要新增 1 页。再次追加 1 个 Token 沿用该页，持有页数保持为 65。

<a id="tp-04l16b"></a>

**TP-04L16b｜运行中请求的 KV 增长预留量**　2026-12-25 用户确认[方案 C](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-growth-reservation)。每页 128 个 Token，A 已写入 127 个，本轮再写 1 个，核对本轮新增 0 页、下一步预留 1 页。下一轮跨页时只扣一次，若新尾页仍可写则下一步预留 0 页。对照[TP4 示例](../docs/tp/QWEN35_PROCESS_MIGRATION.md#admission-proposal)核对 B 在最紧张的页池可使用 12 页、首块为 1536 个 Token。分块 Prefill 按[最小合法块长](#tp-04l2f)和尾页余量计算。检查进度变化时重算、请求结束时解除预留，不提前绑定物理页。[PD 分离的 D 端预留](#pd-15)保持独立。

<a id="tp-04l16c"></a>

**TP-04L16c｜分配失败后调度器恢复资源额度**　2026-12-25 用户确认[已分配资源归还后再恢复可用额度](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-resource-admission)。撤销未准入的候选计划时只取消暂记用量。准入后某卡分配失败，结合[执行器的回滚报告](#tp-04s19)，核对已确定未分配的部分可撤销，已分配部分须按卡确认归还，重复确认不重复增加额度。延迟一张卡的确认，检查其未归还或状态未知的资源不能复用，其他已确认归还的独立资源可用。

<a id="tp-04l17a"></a>

**TP-04L17a｜KV 页立即可用容量**　2026-12-25 用户确认[调度设计第 8.5.3 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-page-capacity)在进程后端逐池统计两项容量。通过正式进程入口对照 [图 40](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-page-capacity)，1000 页中有 600 页在用、50 页回收未完成、200 页可淘汰，立即可用容量应为 150 页。另核对在途传输和状态未知的页均不可分配。

<a id="tp-04l17b"></a>

**TP-04L17b｜KV 页回收后可用容量**　沿用[图 40](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-page-capacity) 的页池，核对 150 个空闲页和 200 个可安全回收页合计为 350 页。多个前缀条目共享的物理页最多计一次，仍有请求持有或设备访问未完成的页不计入。其他页池的余量不能补足本池缺口。

<a id="tp-04l17b1"></a>

**TP-04L17b1｜逐池计数的判定**　[Python 合成用例](../test/distributed/run_kv_room.py)核对在途页未归还、可回收页重复记账、错误淘汰、引用与版本保护等记录。证据目录 `20261228T024622Z_kv_room_4e2452b2`。

<a id="tp-04l17b2"></a>

**TP-04L17b2｜主机页池的预检与领取**　[C++ 主机检查器](../test/distributed/worker_kv_room_check.cpp)调用[正式页池和前缀索引](../docs/tp/IMPLEMENTATION_PLAN.md#tp-kv-room)。以传输保护代替未完成的设备访问，对照图 40 和图 43，并核对单池不足时其他池及快照不变、旧计划失效、最近使用顺序及各本地缺口。仅顺序构造四种本卡容量，真实多卡仍见 [TP-04L20d](#tp-04l20d)。

<a id="tp-04l17b3"></a>

**TP-04L17b3｜回收容量报告**　2026-12-28 后台记录 20261228T101308Z_kv_safe_4c4ee03b。独立的 [Python 专项](../test/distributed/run_kv_safe.py)核对 16 组期望记录和 12 份损坏证据，保留每组原始结果。合成回执不证明主机或设备执行。

<a id="tp-04l17b4"></a>

**TP-04L17b4｜本卡容量交叉核对**　[主机页池检查](../test/distributed/worker_kv_room_check.cpp)核对同一张卡 K 和 V 两池空闲量与回收后总量分别取最小值，含受保护子页、祖先、传输、逻辑上限及不触发淘汰。见[执行说明](../docs/tp/IMPLEMENTATION_PLAN.md#tp-kv-safe)。

<a id="tp-04l17c"></a>

**TP-04L17c｜回收确认与容量更新**　沿用[图 40](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-page-capacity)，需求为 180 页。若 30 页处于回收中且尚未归入空闲池，立即可用容量仍为 150 页，回收后可用容量暂为 320 页。归还后核对空闲页为 180 页、可回收缓存页为 170 页，合计仍为 350 页。此项只验证回收期间的容量变化，淘汰时机见 [TP-04L20](#tp-04l20)。

<a id="tp-04l17d"></a>

**TP-04L17d｜逻辑预留对准入容量的影响**　按[逻辑预留示例](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-growth-reservation)，空闲 64 页且无可回收缓存页时，两项容量均为 64 页。为运行中请求逻辑预留 16 页后，普通新请求最多可使用 48 页。对照预留转为实际占用前后的准入结果，核对无重复扣减。按[方案 C](#tp-04l16b)，16 页对应 16 个普通 Decode 请求下一步各跨一页。

<a id="tp-04l18a"></a>

**TP-04L18a｜GPU 前缀页只读引用**　2026-12-25 用户确认[进程端调度设计第 8.5.4 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-prefix-budget)的四条规则及职责划分。通过正式进程入口对照[图 41](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-prefix-budget)，核对本卡缓存管理器为请求取得已有 32 个完整页的只读引用。前缀物理页编号和内容保持不变，引用计数随请求取得和解除引用变化，后续 2048 个 Token 写入 16 个新页。

<a id="tp-04l18b"></a>

**TP-04L18b｜前缀回载的 GPU 页预算**　沿用[图 41](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-prefix-budget)，分别核对 CPU、磁盘命中时本卡新增的 32 个回载目标页和 16 个追加页，合计 48 页。再核对其中 16 个前缀页已在本卡可直接复用时，新增需求降为 16 个回载页加 16 个追加页。完整恢复成功的三种情形均只扣 2048 个计算 Token。

<a id="tp-04l18b1"></a>

**TP-04L18b1｜CPU 前缀配置与逐卡记录判定**　[模拟脚本](../test/distributed/run_host_prefix.py)在 `20261228T032750Z_host_prefix_4ef253c1` 记录 5 例进程入口配置、6 例完整轨迹及 19 例损坏证据。模拟会话不分配物理页，二进制记录由脚本生成。

<a id="tp-04l18b2"></a>

**TP-04L18b2｜两级候选位置**　[主机检查器](../test/distributed/prefix_check.cpp)核对更长的主机命中、同位置显存优先、短公共前缀、无共同位置及错误交集。每卡只参加同一次位置协商。

<a id="tp-04l18b3"></a>

**TP-04L18b3｜主机副本回载**　[设备方案](../docs/tp/IMPLEMENTATION_PLAN.md#tp-host-prefix)用两页前缀验证全量与部分回载、卡间来源不同、只回载模型状态、显存优先和选择性写穿。显存命中时仍需登记选择性写穿的第二次访问。两页设备场景不替代上层 32 页预算算例。

<a id="tp-04l18b4"></a>

**TP-04L18b4｜磁盘前缀回载**　按[恢复与准入规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-prefix-budget)分别确认完整页、同位置模型状态和目标页归属。[设备脚本](../test/distributed/run_disk_prefix.py)用 256 个 Token 的种子前缀和其他输入产生的缓存压力核对各卡缺口，清空缓存后用相同请求对照。CPU 副本回载、权重文件加载均不能替代这一项。

<a id="tp-04l18b4a"></a>

**TP-04L18b4a｜磁盘配置与来源回执判定**　[后台模拟](../test/distributed/run_disk_prefix.py)在 20261228T160554Z_disk_prefix_a0c8e37c 记录四个常驻会话入口、十四个错误配置和十个合成来源记录。模型能力按每张卡核对，缺报或部分启用不能通过。

<a id="tp-04l18b4b"></a>

**TP-04L18b4b｜磁盘文件与中转槽位**　[主机检查](../test/distributed/disk_prefix_check.cpp)用正式 CPU 目录创建源对象，核对跨分量读写、历史和位置、布局、循环覆盖、短读、损坏、清空、预算均分及槽位保护。文件只属于本次加载。

<a id="tp-04l18c"></a>

**TP-04L18c｜前缀引用与可回收容量**　假设 32 个前缀页原先全部可回收。单独观察引用变化，首个请求取得引用时可回收页数立即减少 32，空闲页数不变。第二个请求引用相同页时不再扣减。任一请求仍持有引用时不得淘汰，最后一个请求解除引用后按[安全回收条件](../docs/tp/QWEN35_PROCESS_MIGRATION.md#prefix-cache-ownership)重新核对。

<a id="tp-04l18c1"></a>

**TP-04L18c1｜共享前缀来源与逐卡引用记录**　按[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#tp-prefix-references)通过正式二进制编解码和引用记录核对各卡共享来源。首个请求归还后，其他活动请求间的共同引用仍须保留。错误代次、缺卡和截断帧不能改变已登记关系。实际设备引用由 [TP-04L18a](#tp-04l18a) 核对。

<a id="tp-04l18d"></a>

**TP-04L18d｜缓存失效或恢复失败后的预算重算**　覆盖前缀失效和单卡部分恢复失败。核对各卡按[恢复规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-restore)安全清理本次新增引用与私有状态，执行器校验有效位置，各 Worker [重新协商共同恢复位置](#tp-04i)。沿用[图 41](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-prefix-budget) 的输入和页长，假设本轮可安排全部剩余输入且有效前缀均驻留本卡。回退至 2048 个 Token 时应重算为 4096 个计算 Token、每池新增 32 页。无共同前缀时应为 6144 个计算 Token、每池新增 48 页。调度器应按更新后的需求重新判断准入。

<a id="tp-04l18d1"></a>

**TP-04L18d1｜失效回退逐卡记录判定**　[后台模拟入口](../test/distributed/run_qwen35_tp_retry.py)的五个完整场景与十二个损坏记录，证据目录 `20261228T023126Z_qwen35_tp_retry_e6cc8446`。覆盖撤销、选择、真实前向起点和输入的判定逻辑，数据由脚本合成。

<a id="tp-04l18d2"></a>

**TP-04L18d2｜撤销协议与预算重算**　[主机检查器](../test/distributed/prefix_check.cpp)按[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#tp-prefix-retry)核对不同卡的确认和拒绝、身份及位置不符、异常中断、重复缩短、截止零上限、资源预算及额外的增长预留。6144 Token 只用于公共预算算例。

<a id="tp-04l18d3"></a>

**TP-04L18d3｜TP2 领取前失效与安全清理**　通过[常驻入口](../test/distributed/run_qwen35_tp_retry.py)分别触发两张卡单独或同时失效、无共同快照、连续两次缩短。确认未使用失效槽位，核对旧引用和私有状态清理后同代重建、已领取卡与未领取卡的不同进度及续算范围。设备通信异常仍走隔离路径。

<a id="tp-04l19a"></a>

**TP-04L19a｜KV 页不足时优先缩小 Prefill 分块**　2026-12-25 用户确认[第 8.6.1 节采用方案 A](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-prefill-shrink)。通过正式进程入口复现[图 42](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-prefill-shrink)。原计划 2048 个 Token 需要 16 页，当前可用 8 页，另有 20 页可淘汰。每页 128 个 Token，允许执行 1024 个 Token 时，核对调度器选择 1024 并保留缓存。再改变单个页池的可用容量和模型执行限制，核对计划满足所有相关约束且块长最大。

<a id="tp-04l19a1"></a>

**TP-04L19a1｜模拟缩块记录判定**　[Python 判定器](../test/distributed/run_kv_prefill.py)重建 18 组合法记录并注入 14 种损坏证据。核对单步回收、尾页续写、空闲量跨轮交接和回执故障等判定。原 17 组与 14 个反例见 `20261228T025410Z_kv_prefill_29aa05e1`。增加前缀恢复后的空闲量变化后复查见 `20261228T031606Z_kv_prefill_43d721d0`。

<a id="tp-04l19a2"></a>

**TP-04L19a2｜主机缩块与回执交接**　[主机检查器](../test/distributed/kv_prefill_check.cpp)通过[正式调度器和协议](../docs/tp/IMPLEMENTATION_PLAN.md#tp-kv-prefill)接收四卡合成回执，核对单请求入口及连续批处理提交范围、最终输出、整组旧帧、清缓存、缺卡、超限、共享和零余量。模拟初始化时已恢复 128 个位置，最少空闲页由 2 降至 1，首块必须只计算 128 个新位置。单轮另查图 42、逻辑保护、撤回和预排增量。真实页池计数及设备执行分别由 [TP-04L17b2](#tp-04l17b2) 与 [TP-04L19a](#tp-04l19a) 覆盖。

<a id="tp-04l19a3"></a>

**TP-04L19a3｜两卡页池压力记录判定**　[合成验收](../test/distributed/run_tp_kv_pressure.py)逐段生成页表与各层计数，检查伪命中、记录缺失、错误分块、页号重叠、未确认传输、过量回收、跨请求污染及错误的 Decode 输入等。证据目录 `20261228T025935Z_tp_kv_pressure_a9bf763d`。

<a id="tp-04l19a4"></a>

**TP-04L19a4｜两卡真实页池压力**　[正式入口对照](../docs/tp/IMPLEMENTATION_PLAN.md#tp-kv-pressure)在稠密 TP2 Eager 下按卡限制可用页数，要求实际池容量和加载回执一致。对调容量较小的卡、同时填满、只余一页、Decode 跨页及不跨页六种场景分别核对。确认两个不同输入之间无误命中、各池只回收本卡所缺的页，并将生成与同一会话清缓存后的独立请求按三级规则对照。

<a id="tp-04l19b"></a>

**TP-04L19b｜缩块后的 KV 页与 Token 预算**　[图 42](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-prefill-shrink) 中本轮新增 8 页，剩余计算预算应为 3072 个 Token。若改为另需回载 4 个完整页，仍只有 8 个空闲页，且允许执行 512 个 Token，则本轮安排 512 个 Token，扣减 4 个回载页和 4 个追加页，剩余计算预算为 3584 个 Token。核对已占用的页不因缩块而释放。

<a id="tp-04l19c"></a>

**TP-04L19c｜最小合法分块与淘汰评估边界**　给定执行器允许的最小块长，分别检查可用页恰好满足、少一页和必要回载页已超出可用容量的情形。前者执行，后两者在其他约束满足时进入[淘汰评估](#tp-04l20)。若 Token 预算本身无法容纳最小分块，按[本轮延后](#tp-04l2e)处理。最小块长的计算方式见 [TP-04L2f](#tp-04l2f)。

<a id="tp-04l19d"></a>

**TP-04L19d｜普通 Decode 跳过缩块**　空闲页为零时，对照普通 Decode 的独占尾页尚有一个空位和尾页已满两种情况。前者可按[本步追加需求](#tp-04l16a)继续，后者缺少新页。两种情况均不对该请求执行 Prefill 缩块。

<a id="tp-04l20"></a>

**TP-04L20｜KV 页不足时的淘汰触发条件**　2026-12-25 用户确认[第 8.6.2 节采用方案 A](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-demand-eviction)。通过正式进程入口检查[缩块仍无法执行的 Prefill](#tp-04l19c)、[本步缺页的普通 Decode](#tp-04l19d)和[前缀回载需要的新页](#tp-04l18b)。其他条件满足且回收可补足缺口时按需淘汰。空闲页足够、缩块后能执行、仅 Token 预算不足或新请求缺并发名额时均不因该请求淘汰缓存。

<a id="tp-04l20a"></a>

**TP-04L20a｜最小执行需求与目标回收页数**　按[图 43](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-demand-eviction)，原计划 16 页，最低新增需求 4 页，可用空闲页 3 页，目标回收 1 页。若能单独回收 1 页，20 个候选页中应保留 19 页。若唯一可淘汰条目含 2 个可回收页且必须整条移除，目标仍为 1 页，实际回收 2 页。另核对尾页余量、必要回载页及[逻辑预留](#tp-04l17d)均只计一次。

<a id="tp-04l20b"></a>

**TP-04L20b｜淘汰候选页的安全检查**　沿用[现有淘汰机制](#tp-04s26f)。构造本轮计划复用、已有请求引用、设备计算或传输在途、回收未完成和状态未知的页，核对这些页均不参与淘汰。多个条目共享的物理页按[逐池容量规则](#tp-04l17b)去重，确认归还之前不得分配，见 [TP-04L17c](#tp-04l17c)。

<a id="tp-04l20c"></a>

**TP-04L20c｜避免无效淘汰**　最低需要 4 页，可用空闲页有 2 页且只能安全回收 1 页时，核对调度器不为该请求淘汰缓存。其他必需页池即使能补足本池缺口，也不因这次无法执行的计划淘汰缓存。对照可回收页增至 2 页且其他条件均满足时的处理。

<a id="tp-04l20c1"></a>

**TP-04L20c1｜调度器回收容量判断**　[主机检查](../test/distributed/kv_prefill_check.cpp)从四卡批次回执进入正式调度器。非根卡无安全余量时，跨页请求暂缓，独占尾页可续写，确认归还后再安排跨页。另检查 4 页最低需求、预留与撤回、恢复、归还时序、空副本无法推进、帧截断、容量倒置、混用旧帧及非根卡超限。

<a id="tp-04l20d"></a>

**TP-04L20d｜各 GPU Worker 独立回收**　按[图 43 的 TP4 示例](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-demand-eviction)，四张卡对应页池均需新增 4 页，可用空闲页分别为 8、3、10、2 页，预期回收目标分别为 0、1、0、2 页。核对 Worker 0、2 无需同步淘汰，Worker 1、3 独立回收各自的缺口，未引入额外全组同步屏障。

<a id="tp-04l20e"></a>

**TP-04L20e｜回载与最小追加容量的模拟判读**　2026-12-29 [Python 判读](../test/distributed/run_kv_reload_room.py)检查 13 个合法场景和 8 个损坏记录。目录 `20261229T053655Z_kv_reload_room_3cf56aaf`，退出码 0。

<a id="tp-04l20f"></a>

**TP-04L20f｜回载前逐池复核及引用解除**　[C++ 页池检查器](../test/distributed/worker_kv_room_check.cpp)以 128 Token 页验证 128 和 129 的追加边界、不同驻留长度、传输保护与两池缺口。检查领取前后的活动引用与失败时零淘汰。仅检查分配，设备传输和模型输出见 [TP-04L18b3](#tp-04l18b3)、[TP-04L18b4](#tp-04l18b4)。

<a id="tp-04l21"></a>

**TP-04L21｜KV 页不足时的延迟执行**　[第 8.6.3 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-delay)区分新请求无法准入和运行中请求无法追加。新请求分别核对[等待状态](#tp-04l21a)与[资源占用](#tp-04l21b)。运行中请求延后分别核对[运行资格](#tp-04l21c)、[状态与资源](#tp-04l21d)和[批次选择](#tp-04l21e)。重新调度分别核对[逐轮复查](#tp-04l21f)、[空闲等待](#tp-04l21g)、[事件唤醒](#tp-04l21h)、[保护计时到期](#tp-04l21i)和[请求时限到达](#tp-04l21i1)。所有运行中请求均无法推进时，分别核对[推进条件](#tp-04l21j)、[限时等待](#tp-04l21k)、[等待期间事件响应](#tp-04l21l)、[抢占评估](#tp-04l21m)和[容量及异常排查](#tp-04l21n)。

<a id="tp-04l21a"></a>

**TP-04L21a｜新请求延后时的排队状态**　2026-12-25 用户确认[第 8.6.3 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-new-request-delay)。通过正式进程入口复现[图 29](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-head-of-line)，核对 A 始终留在原等待队列，准入前保持 `WAITING`，执行阶段显示「—」。在[有限跳过](#tp-04l8a)允许 B、C 先执行时，A 的排队顺序和入队时间不变。连续跳过后按累计等待时长核对[保护候选资格](#tp-04l9a)及[保护对象选择](#tp-04l9b)。

<a id="tp-04l21b"></a>

**TP-04L21b｜未准入请求的资源占用**　沿用[图 29](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-head-of-line)。A 最少需 8 页，当前只有 4 页且无可回收缓存页。搜索范围和其他条件允许 B、C 准入时，核对两者各用 2 页，本轮并发和计算 Token 预算只计入两者的实际需求。A 获得保护后，按[图 30](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-starvation)单独核对[逻辑预留](#tp-04l9c)只限制其他新请求的可用额度，A 在准入前仍不占用[并发名额](#tp-04l10c)、计算 Token 或 KV 物理页。

<a id="tp-04l21c"></a>

**TP-04L21c｜暂缓调度时的运行资格**　2026-12-25 用户确认[第 8.6.3 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-running-delay)与新请求复用公共暂缓调度逻辑。通过正式进程入口对照[图 27](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-queues)，跟踪 C 的请求 ID，核对 C 未入选时仍为 `RUNNING`，占用一个并发名额。再次入选前不经过等待队列或重新准入。核对两类请求均未新增状态或转入专用队列。

<a id="tp-04l21d"></a>

**TP-04L21d｜执行阶段和请求资源保留**　分别在已准入但尚未开始计算、两个 Prefill 分块之间和两步 Decode 之间暂缓调度，核对原阶段分别保持 `NONE`、`PREFILL`、`DECODE`。对照暂缓前后的请求进度、已持有的 KV 页引用、Token 序列及采样状态。Qwen3.5 另核对卷积历史和递归状态，继续执行时不得重复计算已完成的分块或重复返回 Token。临时工作区复用按 [TP-04S27](#tp-04s27) 验证。

<a id="tp-04l21e"></a>

**TP-04L21e｜暂缓请求与本轮批次选择**　按[图 27](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-queues)，C 缺少新页，D、E 尚未准入，A、B 可各追加 1 个 Token。核对 C、D、E 不进入批次且不消耗计算 Token 预算，A、B 均正常推进。副本仍有 3 个运行中请求，本轮实际扣减 2 个计算 Token。

<a id="tp-04l21f"></a>

**TP-04L21f｜正常调度期间逐轮复查**　2026-12-25 用户确认[第 8.6.3 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-reschedule)。从正式进程入口分别构造[等待队列中的新请求](#tp-04l21a)和[运行集合中的暂缓请求](#tp-04l21c)。在其他任务持续执行时逐轮对照可用页数、Token 预算与入选结果，核对调度器采用最新资源信息，且遵循[有限跳过](#tp-04l8a)和[等待保护](#tp-04l9a)规则。

<a id="tp-04l21g"></a>

**TP-04L21g｜调度器空闲等待**　按[图 44](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-reschedule)，分别观察无请求和仅有等待资源归还的请求两种情形。对照调度轮次、队列扫描记录和 CPU 活动，核对线程 2 在本副本的条件变量上阻塞，无事件且无期限时持续等待，不周期性扫描队列。线程 1 和 3 仍能收发消息，其他副本独立推进，不新增跨卡屏障。有可执行任务时，单个暂缓请求不得使整个副本空等。

<a id="tp-04l21h"></a>

**TP-04L21h｜调度事件唤醒与复查**　按[线程分工](#tp-04l27)，在进入等待前、进入等待时和阻塞后分别触发新请求、取消、计算完成及资源归还。核对生产线程先记录事件再通知，线程 2 无需第二次通知即可处理已到事件。连续到达的多个事件均应处理。无事件且未到期时模拟虚假唤醒，核对线程重新等待。取消及计算完成均不能代替[页面归还确认](#tp-04l17c)。

<a id="tp-04l21h1"></a>

**TP-04L21h1｜单卡调度唤醒主机检查**　[会话检查器](../tools/src/tp_check.cpp)与[测试脚本](../test/distributed/run_session_io.py)通过正式控制线程、服务通信和主机回执，核对提前通知、跨副本误用、虚假唤醒、管理命令边界、累计保护期限、取消、新请求、断连、计算及归还期间的事件交接、抢占归还时取消、归还异常。交错场景以 B 的取消回执作为 A 的事务完成前提。逐项核对描述符回收。真实 Worker 和调度延迟另行验证。

<a id="tp-04l21i"></a>

**TP-04L21i｜等待保护计时到期唤醒**　沿用[图 30](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-starvation)。无其他事件时，核对达到等待阈值能唤醒调度器，按[既有规则](#tp-04l9b)选择保护对象。A 需要 8 页且只有 4 页可用时，核对获选后仅作[逻辑预留](#tp-04l9c)。可用页达到 8 页且其他条件均满足时再准入。

<a id="tp-04l21i1"></a>

**TP-04L21i1｜请求时限到达时唤醒**　使请求时限早于等待保护和资源归还等待的截止时间。即使通信线程没有新消息，也应在请求到期时唤醒线程 2，按[事件传递与中止协调规则](#tp-04s11)处理超时。等待中加入时限更早的请求，核对调度器重新选择最近期限。反复发送无关通知，核对原请求时限未被延长。

<a id="tp-04l21i2"></a>

**TP-04L21i2｜服务请求时限协议模拟**　2026-12-27 本地后台记录 `20261227T155257Z_request_deadline_bdb11738`。正式 Python 服务与模拟进程通过回环 HTTP 和常驻连接检查时限、504、显式取消、旧协议、部分输出、错误回执隔离及后续生成。退出码 0，逐例结果见同目录 JSON 和汇总表。范围不含 C++ 调度和 GPU。

<a id="tp-04l21i3"></a>

**TP-04L21i3｜请求时限主机调度检查**　[检查器](../tools/src/tp_check.cpp)通过正式队列、生命周期和条件变量，配合主机模拟回执检查等待中插入更早时限、在途超时与同批交付、首次准入前到期、取消优先、同刻索引和抢占重排、纳秒字段、诊断拆帧、归还错误。新增普通计算在途取消和诊断拆帧间取消两例，确认下一次等待只取有效同伴的截止时间，原回执确认前不交付、不释放。按[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#request-deadline-tp1)独立记录各例。

<a id="tp-04l21j"></a>

**TP-04L21j｜副本能否继续执行的判断**　2026-12-25 用户确认[第 8.6.3 节的七条原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-progress)。通过正式进程入口对照无请求、仍有一个请求可通过尾页追加、所有运行中请求都缺页三种情形。仅最后一种进入[图 45](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-progress)的判断。核对各副本独立决定能否推进，多卡遵守[最小必要同步](#tp-04ac)，无额外全组屏障。

<a id="tp-04l21k"></a>

**TP-04L21k｜等待资源归还的超时保护**　对照在途任务能补足某个请求的缺口、只在无关页池归还、没有足够归还来源三种情况。核对前者优先限时等待，后两者继续检查可安全淘汰的缓存。归还超时时检查调度器复核容量，未重复等待无进展的操作或持续空转。只有[确认归还](#tp-04l17c)后才允许分配，结果不明时按[异常资源状态](#tp-04ab1)处理。

<a id="tp-04l21k1"></a>

**TP-04L21k1｜归还报告**　2026-12-28 的 `20261228T095907Z_kv_release_c10e94a2` 使用[报告脚本](../test/distributed/run_kv_release.py)检查 18 份合成报告和 14 份受损证据。只覆盖报告判定。

<a id="tp-04l21k2"></a>

**TP-04L21k2｜常驻页归还与调度**　[主机检查器](../test/distributed/kv_release_check.cpp)核对 10 项预算边界与 8 项常驻调度。TP2 按较少的空闲页数决定是否穿插下一步，核对独立请求的真实下发位置、输出和清理次数。模拟超时后禁止提前交付、重复提交或恢复活动页。真实进程时限和页池变化由 [TP-04L21k](#tp-04l21k) 单独验证。见[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#kv-release-progress)。

<a id="tp-04l21l"></a>

**TP-04L21l｜等待归还期间的事件响应**　等待指定页池归还期间，分别触发新请求、取消、请求超时、保护计时到期和资源变化。对照[事件传递](#tp-04s11)和[调度器唤醒](#tp-04l21h)记录，核对独立任务可继续推进，且未将取消或超时当成页面归还确认。

<a id="tp-04l21m"></a>

**TP-04L21m｜进入抢占评估的条件**　复现[图 45](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-progress)的 1000 页示例。四个运行中请求各缺 1 页，无归还来源和可淘汰页时应进入评估。对照可安全回收 1 页即可让一个请求继续执行的情形，核对先[按需淘汰](#tp-04l20)并在确认归还后重新调度。仅进入评估时，请求保持原状态和已有资源。正式抢占的触发条件见 [TP-04X2](#tp-04x2)，抢占对象见 [TP-04X3](#tp-04x3)。

<a id="tp-04l21n"></a>

**TP-04L21n｜抢占无效时的原因检查**　当抢占也无法补足缺口时，核对调度器检查最低需求和副本最大可用容量，并识别页池、Worker 或通信异常。仅当前空闲页不足时不得直接按超出容量拒绝请求。拒绝条件见 [TP-04L9e](#tp-04l9e)，异常处理沿用[故障影响范围规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#lifecycle-stop-scope)。

<a id="tp-04l21n1"></a>

**TP-04L21n1｜常驻页增长失败的会话回执**　[会话检查](../test/distributed/run_kv_progress.py)通过 Bash 后台入口 `--kv-progress-only --fixtures-only` 启动独立模拟进程。覆盖 TP1、TP4、流式已交付进度和 12 种错误证据。2026-12-28 运行目录 `20261228T020440Z_kv_progress_66df2444`，退出码 0，15 项回执通过。该范围不含原生执行器容量判定，见 [TP-04L21n](#tp-04l21n)。

<a id="tp-04l22a"></a>

**TP-04L22a｜最低 KV 驻留量**　2026-12-25 用户确认[第 8.7.1 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-minimum-pages)采用方案 B。普通全注意力且完整历史常驻时，每页 128 个 Token，输入 127、128、129 个 Token 分别需要 1、1、2 页。保持输入不变，在合法上下文范围内改变最大生成长度，最低驻留页数应不变。

<a id="tp-04l22b"></a>

**TP-04L22b｜分块 Prefill 的累计页需求**　对照[图 49](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-minimum-pages)检查每块新增量和累计驻留量。进程端实现分块调度后，可用 1024 个输入 Token、每块 256 个 Token、每页 128 个 Token 的示例核对累计 2、4、6、8 页。将块长改为 128 后累计峰值仍为 8 页。8192 个 Token 的长输入受 [EP-14](#ep-14) 限制。

<a id="tp-04l22c"></a>

**TP-04L22c｜共享前缀页的驻留量**　将相同输入分别按无命中和命中完整前缀页处理。核对共享前缀只计一次，命中时[新增物理页](#tp-04l18a)减少，完整历史常驻时最低需求不变。

<a id="tp-04l22d"></a>

**TP-04L22d｜执行方式对最低驻留量的影响**　对照实际执行路径所需的同时驻留页数。仅在支持分层计算或滑动窗口时按该路径核算。只有分层存储、推理时仍需完整回载的路径不得直接扣除 CPU 或磁盘中的页。

[进程端检查](../docs/tp/IMPLEMENTATION_PLAN.md#kv-residency)先建立两页前缀，施压后发出超过整池一个 Token 的请求，再使用相同前缀续算。对照两卡上下文、前向记录、回载收据及清理后输出，检查被拒请求未占用上下文或破坏缓存。

<a id="tp-04l22d1"></a>

**TP-04L22d1｜最低驻留量证据判读**　20261228T162034Z_kv_residency_bfed6499 覆盖 7 组冷请求、3 组分层场景和 24 组损坏证据。模拟判读核对请求归属、完整输入、分块增长、容量和拒绝回执，不含真实 C++ 调度及 GPU 页分配。

<a id="tp-04l22e"></a>

**TP-04L22e｜逐卡逐池核算最低需求**　对照各卡各层 K、V 页池上报的需求，检查调度器按池分别比较最低驻留量与容量，不提前分配页面。某一池的不足不能由其他卡或其他池的余量抵扣。

<a id="tp-04l22f"></a>

**TP-04L22f｜模型特有状态单独核算**　以 Qwen3.5 为例，核对全注意力层的 KV 页需求与[模型特有资源](#tp-04s18)分别统计。卷积历史和递归状态不得折算为普通 KV 页或漏计。

<a id="tp-04l22g"></a>

**TP-04L22g｜上下文长度独立校验**　分别构造 KV 容量充足但超出上下文限制、上下文合法但最低驻留需求超过容量的请求，核对两类判定互不替代。现有入口的长度限制由 [EP-14](#ep-14) 跟踪。

<a id="tp-04l23"></a>

**TP-04L23｜副本最大可用 KV 页容量**　2026-12-25 用户确认[第 8.7.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-maximum-pages)的容量判定规则。对照[图 50](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-maximum-pages)，1000 页中固定不可用 20 页，在用 600 页，可淘汰 200 页，空闲 180 页。核对立即可用 180 页、回收后可用 380 页、最大可用 980 页。

<a id="tp-04l23a"></a>

**TP-04L23a｜固定不可用页的扣除**　分别以包含 20 个固定保留页的 1000 页和已经排除保留页的 980 页为输入，两种情况下上限均应为 980 页。仅增加 CPU 或磁盘缓存容量时，GPU 页池上限保持不变。

<a id="tp-04l23a1"></a>

**TP-04L23a1｜启动页池模拟报告**　后台 --kv-inventory-only --fixtures-only 的 20261228T102037Z_kv_inventory_6c73d94a 核对 13 份预期记录及 9 份损坏记录，无设备执行。

<a id="tp-04l23a2"></a>

**TP-04L23a2｜逐层核对与逐卡准入**　[主机检查器](../test/distributed/qwen35_index_check.cpp)调用正式容量计算和预算逻辑。四卡容量分别为 1000、980、960、1000 时，960 页可通过，961 页定位第三张卡。动态可用页降至零不得改写该上限。

<a id="tp-04l23b"></a>

**TP-04L23b｜临时占用与容量上限**　保持页池配置不变，改变请求占用、缓存引用、回收进度和[逻辑预留](#tp-04l17d)，核对容量上限保持不变。回收未确认的页不能复用。资源状态未知时，核对隔离处理，避免按暂时故障判定请求超限。

<a id="tp-04l23c"></a>

**TP-04L23c｜GPU Worker 上报本卡页池上限**　按[图 51](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-capacity-report)核对 Worker 上报的卡、层、K 或 V 页池与本地初始化结果一致。延迟一张卡的初始化，已就绪的卡可独立核算和上报。

<a id="tp-04l23d"></a>

**TP-04L23d｜调度器逐池比较**　用 TP4 上限 1000、980、960、1000 页，对照各卡需求分别为 990、970、950、990 页的场景。每卡均满足时应通过，不能用全组最小上限 960 页限制第一张卡。核对连续请求直接复用已保存的有效上限。

<a id="tp-04l23e"></a>

**TP-04L23e｜容量信息更新**　模型重新加载后核对新页池上限。单个页池扩容、缩容时检查调度器使用新值。仅发生普通分配、归还或淘汰时不重复上报容量上限。

<a id="tp-04l23f"></a>

**TP-04L23f｜最低需求与上限的比较边界**　四卡对应页池的上限分别为 1000、980、960、1000 页，其他条件满足时，各卡同需 959 或 960 页应通过，均需 961 页应因 Worker 2 超限而判定该副本无法承载。当前余量不足不改变这一判断。[本轮准入](#tp-04l17a)和[上下文长度校验](#tp-04l22g)分开核对。

<a id="tp-04l23g"></a>

**TP-04L23g｜副本逐卡容量与预热失败回执**　[主机检查器](../test/distributed/qwen35_validation.cpp)沿用 [TP-04C8f](#tp-04c8f) 的 25 项，新增各卡需求不同、恰好相等、超过一页、漏报上限、非根卡预热不足、固定槽位不足、容量与权重错误并存和错误槽数回显，共 33 项主机用例。2026-12-27 后台 `20261227T225002Z_qwen35_validation_647fb671` 仅检查 10 组 Python 输入文件，退出码 0，不计作主机或设备验收。

<a id="tp-04l23h"></a>

**TP-04L23h｜预热槽位裁决报告检查**　2026-12-27 本地后台 `20261227T230656Z_warmup_slots_e1111a26` 核对 22 种模拟分布及缺行、错卡、错判、违规继续、错误输入标记和执行失败 6 种故障。范围限 [Python 判定器](../test/distributed/run_warmup_slots.py)。

<a id="tp-04l23i"></a>

**TP-04L23i｜多槽位预热前的组内容量确认**　[设备检查器](../test/distributed/warmup_slots_check.cpp)调用正式槽位裁决，按[预热流程](../docs/tp/IMPLEMENTATION_PLAN.md#tp-warmup-slots)验证单卡本地结果、双卡和四卡集合通信以及裁决后允许执行的归约。额外槽位不足不能只缩小 Prefill 块，实际模型预热失败重启另验。

<a id="tp-04l23j"></a>

**TP-04L23j｜稠密逐池加载回执和入队边界**　通过[加载检查器](../test/distributed/qwen35_validation.cpp)调用实际加载确认和调度入口。合法帧在单卡、双卡和四卡中分别限制最后一张卡的 K 或 V 池。用 2048 与 2049 个输入位置检查上限和队列顺序。错误场景独立核对回滚次数、卡号和错误原因。不同页长的执行布局仍需单独接入。

<a id="tp-04l23k"></a>

**TP-04L23k｜逐池容量扩展模拟**　本地 `20261229T045124Z_kv_pool_report_0af19019` 用 `--kv-pool-report-only --fixtures-only` 生成小型权重和模拟扩展，覆盖 6 个有效布局与 9 个损坏、缺失或不一致的布局。另查重建复查 15 项、容量 25 项、模型能力 27 项、模型重载 27 项模拟结果。未执行原生协议和 GPU 任务。

<a id="tp-04l23l"></a>

**TP-04L23l｜稠密模型重载时逐卡重建容量**　[设备重载用例](../test/distributed/model_lifetime_check.cpp)沿用 `--model-lifetime-only`，两次加载均须收到逐层证据，并继续验证请求创建、生成、归还与卸载。固定填充页扣减需另查开启计算图的运行记录。

<a id="tp-04l23m"></a>

**TP-04L23m｜MoE 单卡及 EP 逐池加载回执**　复用[单卡和 EP 主机检查器](../test/distributed/qwen35_moe_report_check.cpp)。`--qwen35-moe-generate-only` 中 4 组正常布局核对单卡加载，`--qwen35-moe-ep-report-only` 中 5 组正常布局和 6 组 `pool_` 损坏回执核对层号、容量与逐卡归属。全组加载后校验出错只卸载一次，有卡未加载时隔离进程组。

<a id="tp-04l23n"></a>

**TP-04L23n｜MoE 损坏容量帧判读**　本地后台 `20261229T045838Z_qwen35_moe_ep_report_f24f443e` 独立保存各卡的模拟二进制容量帧。[判读入口](../test/distributed/run_qwen35_moe_ep_report.py)在原有 15 项权重区间模拟之外，逐一核对新增 6 项的失败卡号和原因。无主机程序或设备执行。

<a id="tp-04l23o"></a>

**TP-04L23o｜EP 归属卡容量与推进边界**　[主机检查器](../test/distributed/expert_group_check.cpp)通过 `--expert-group-only` 的 `budget_owner`、`budget_owner_full`、`budget_owner_busy` 和两个调度用例，区分其他卡的上限与本卡占用。

<a id="tp-04l23p"></a>

**TP-04L23p｜MoE 预热扩池后的容量明细**　[执行器检查器](../test/distributed/qwen35_moe_executor_check.cpp)从设备执行器取得实际加载结果。`--qwen35-moe-executor-only` 与 `--qwen35-moe-ep-executor-only` 的设备模式各 4 项。

<a id="tp-04l23q"></a>

**TP-04L23q｜EP 进程组加载容量与归属**　[进程组检查器](../test/distributed/expert_group_check.cpp)通过 `--expert-group-only` 的设备模式核对各卡独立明细，并在相同组上生成。未运行 GPU。

<a id="tp-04l24"></a>

**TP-04L24｜拒绝检查时机**　2026-12-25 用户确认[第 8.7.3 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-rejection-timing)采用方案 A。核对调度器在取得实际输入 Token 数并确定目标副本后，逐池比较[该副本容量](#tp-04l23)与[最低驻留量](#tp-04l22a)。由[生命周期管理模块](#tp-04v)根据结果更新状态，客户端错误反馈见 [TP-04L25](#tp-04l25)。

<a id="tp-04l24a"></a>

**TP-04L24a｜入队前超限处理**　对照[图 52](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-rejection-timing)的 980 页上限，构造最低需求为 1200 页的新请求，核对即使队列已有等待请求也能在首次入队前拒绝。检查该请求经收尾和清理后结束，无 WAITING 或 RUNNING 记录，未分配请求所需的 GPU 页。

<a id="tp-04l24b"></a>

**TP-04L24b｜正常排队期间的检查次数**　在等待跨越多轮、空闲页数变化但上限保持不变时，按同一请求 ID 核对最大容量检查仅发生一次。

<a id="tp-04l24c"></a>

**TP-04L24c｜排队期间容量变化复查**　最低需求为 960 页，初始上限为 980 页。排队期间上限改为 960 页时应保留原排队位置，降至 950 页时应移出队列并从 WAITING 进入 FINISHING。核对未进入运行集合。

[C++ 主机调度检查](../test/distributed/capacity_recheck.cpp)共 10 项。核对两张卡中限制较小的一张变化、等于上限、重复超限、恢复重算、取消、超时和优先级。原提交在等待时超限，不向新组发出初始化或归还。

<a id="tp-04l24c1"></a>

**TP-04L24c1｜服务容量切换**　[会话模拟](../test/distributed/run_capacity_recheck.py)通过正式 Python 会话和错误体适配检查新旧组容量、迟到消费、已准入但无输出的复查失败、缺卡及伪造证据。后台记录 `20261228T093614Z_capacity_recheck_41457568`，15 项通过，退出码 0。未执行原生调度或设备测试。

<a id="tp-04l24c2"></a>

**TP-04L24c2｜实际新组容量交接**　结合[重建进程验收](#tp-04ar4b)逐卡对照新组页数、共同上限和首个负载样本，检查恢复生成。稠密入口上下文限制和超限覆盖边界见[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#capacity-recheck)。

<a id="tp-04l24d"></a>

**TP-04L24d｜逐轮资源检查**　入队检查通过后，暂时缺页时按[延迟执行](#tp-04l21)处理，恢复后重新核算本轮准入条件。检查本轮资源核对不触发逐轮全组容量上限查询。

<a id="tp-04l25"></a>

**TP-04L25｜请求拒绝后的错误反馈**　按[第 8.7.4 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-rejection-next)从正式 HTTP 入口核对响应。覆盖[入队前拒绝](#tp-04l24a)和[排队期间上限降低后拒绝](#tp-04l24c)，两条路径均应返回 HTTP 400 和 `kv_cache_capacity_exceeded`，使用本次检查的有效上限。

- 完整历史常驻、每页 128 个 Token、其他限制更宽松时，输入 8192 个 Token，限制页池上限为 48 页。核对 JSON 中的实际输入为 8192、最低需求为 64 页、上限为 48 页、建议输入上限为 6144 个 Token，提示缩短输入且 `retryable` 为 `false`。
- 对照[容量边界](#tp-04l23f)，输入 6144 个 Token 时不应返回此错误，6145 个 Token 时应报告至少需要 49 页。对照[暂时缺页](#tp-04l24d)，最低需求 64 页、上限 100 页、当前空闲 20 页时不得返回此错误。

<a id="tp-04l25a"></a>

**TP-04L25a｜单卡 KV 拒绝反馈的 HTTP 模拟**　2026-12-27 后台执行[容量用例](../test/distributed/run_kv_admission.py)，记录 `20261227T143243Z_kv_admission_1d170291`，退出码 0。通过真实回环 HTTP 入口和模拟协调器，核对 2048 与 2049 个 Token 的边界，另核对 8192 个 Token 需要 64 页而只能提供 48 页时的提示。输入超限后下一请求仍能完成。错误证据缺失、数据矛盾或类型错误均不得当作客户端超限。未覆盖实际 GPU 页池。

<a id="tp-04l25b"></a>

**TP-04L25b｜单卡入队前 KV 上限的主机检查**　[主机检查器](../tools/src/tp_check.cpp)只模拟 Worker 加载和执行应答。验证低于、等于和超过上限，分块不改变最低驻留量，最大输出不计入页数，未上报容量时不误拒绝，重建会话更新上限，已完成一次生成后仍保留加载上限。设备 KV 存储和多卡核对分别验收。

<a id="tp-04l26"></a>

**TP-04L26｜Prefill 与 Decode 同批混排**　2026-12-25 用户确认[第 8.8 节方案 B](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mixed-batch)，将混排作为 WeaveInfer 进程后端的公共调度能力。对照[图 53](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mixed-batch)，从正式进程入口核对同一批次实际执行 A 的 Decode 和 B 的[动态 Prefill 分块](#tp-04l2d)，检查同一 TP 组的请求顺序、各请求进度和计算结果归属。分轮执行用作对照。

<a id="tp-04l26a"></a>

**TP-04L26a｜混合批次的预算分配**　2026-12-25 用户确认[预算分配方案 A](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mixed-batch-budget)。对照[图 54](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mixed-batch-budget)，本轮上限为 2048，先为 3 个普通 Decode 请求各安排 1 步，Prefill 最多可用 2045 个 Token。对照[图 53](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mixed-batch)，A 解码 1 步，B 从 1536 继续到快照位置 2048，合计扣减 513，余量 1535。另核对只有 Prefill 时无固定 Decode 预留，放不下[最小合法分块](#tp-04l2e)时跳过该块，不扣减预算。

<a id="tp-04l26b"></a>

**TP-04L26b｜运行中的 Prefill 请求跨轮轮转**　2026-12-25 用户确认[跨轮公平性的四条规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#running-fairness)。对照[图 55](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-prefill-rotation)，从正式进程入口核对 A、B、A 依次获得 1920 个 Token 的续算额度。未入选的请求保持进度和执行阶段，不重新排队。余量充足时可同轮安排多个合法分块。

<a id="tp-04l26c"></a>

**TP-04L26c｜普通 Decode 的启动预算下限**　2026-12-25 用户确认[第 8.8 节公式](../docs/tp/QWEN35_PROCESS_MIGRATION.md#running-prefill-gap)。对照[图 34](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-round-token-limit)核对自动、显式及仅指定一项上限的配置。最大并发数为 8 时，L 为 1 的预算下限是 8。若支持的请求最小块长分别为 1 和 2，取 L 为 2，上限 8 不满足约束，9 和 10 满足该项约束。配置冲突处理方式见 [TP-04AE3](#tp-04ae3)。

<a id="tp-04l26d"></a>

**TP-04L26d｜Prefill 续算与新请求首块的顺序**　[普通 Decode](#tp-04l26a) 分配完成后，让可续算的请求与新请求竞争同一份余量。仅能安排一个分块时核对续算优先，有足够余量时核对新请求可以同轮准入。等待请求之间沿用[等待保护](#tp-04l9b)和[准入顺序](#tp-04l6)。

<a id="tp-04l26e"></a>

**TP-04L26e｜运行集合内的轮转条件**　对照[跨轮公平性规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#running-fairness)检查公共调度器，运行集合暂不增加等待计时器或跳过次数统计。核对[等待队列的计时保护](#tp-04l9a)不受影响。

<a id="tp-04l26f"></a>

**TP-04L26f｜普通 Decode 后的 Prefill 可用预算**　2026-12-25 用户确认通过[启动校验](#tp-04l26c)处理余量持续不足的问题，运行时不固定预留 Token，暂不增加额外公平调度机制。设最大并发数为 8、L 为 2、预算为 9，其他资源充足。7 个普通 Decode 请求各执行一步后，核对最小分块为 2 的 Prefill 请求可继续计算。只有 3 个普通 Decode 请求时余量为 6，没有 Prefill 时 8 个普通 Decode 请求均可执行。启用 MTP 后的预算下限见 [TP-04AP3](#tp-04ap3)。

<a id="tp-04l27"></a>

**TP-04L27｜每个 C++ 推理协调进程的核心工作线程数**　2026-12-25 用户确认全项目进程后端采用[图 56](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-coordinator-threads)的分工。通过正式入口按副本核对进程和线程标识。改变并发请求数或 TP 规模时，三个核心职责各由一个独立线程承担。GPU Worker 仍按卡创建独立进程。其他库的辅助线程不计入这三个核心线程。

<a id="tp-04l27a"></a>

**TP-04L27a｜服务通信线程**　对照[图 57](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-thread-events)，在 A 解码期间提交 B、取消 C。核对服务通信线程在 A 生成结束前将事件和对应请求标识转交调度与控制线程。分别检查流式 Token、结束和错误信息能返回正确的调用方。B 能否进入计算批次另按[准入规则](#tp-04l16b)判断。

<a id="tp-04l27a1"></a>

**TP-04L27a1｜Python 常驻会话并发协议**　2026-12-27 使用[会话检查](../test/distributed/run_session_io.py)对接独立的[模拟协调器](../test/distributed/qwen35_entry_fixture.py)。夹具收到 A、B 才发送首个 Token，B 先结束。核对慢回调、取消 B、观察者异常、单请求拒绝、重复 UUID、错误序号或 UUID、Token 越序、断连及握手能力非法。后台记录 `20261227T140233Z_session_io_1b6a1992` 退出码 0。仅覆盖 Python 与本机套接字，不代表 C++、HTTP 或 GPU 批次执行通过。

<a id="tp-04l27a2"></a>

**TP-04L27a2｜C++ 服务通信线程收发**　[控制面检查器](../tools/src/tp_check.cpp)通过本地套接字对接[正式服务线程](../tools/src/tp_service_io.h)。核对交错取消、兼容数据报、半帧、发送背压、取消 UUID 错配、重复活动 UUID、截断及乱序命令。各例均核对文件描述符回收。[运行范围](../docs/tp/IMPLEMENTATION_PLAN.md#session-io)独立于 GPU 生成。

<a id="tp-04l27b"></a>

**TP-04L27b｜调度与控制线程**　按线程标识核对生命周期管理、调度决策和协调器控制逻辑共用同一线程。对照新请求、取消和各卡回收反馈，核对两个通信线程只传递消息，公共状态由[生命周期管理模块](#tp-04v)统一更新。检查调度器根据最新状态生成批次，协调器将计划与收尾指令交给 GPU Worker 通信线程。

<a id="tp-04l27c"></a>

**TP-04L27c｜GPU Worker 通信线程**　延迟一张卡的应答，核对同一通信线程能继续接收其他卡的计算结果和资源确认，按请求与 Worker 转交调度与控制线程。核对 Worker 异常能及时上报，必要的通信顺序、结果完整性和[资源归还确认](../docs/tp/QWEN35_PROCESS_MIGRATION.md#resource-finish-gate)仍然有效。

<a id="tp-04l27c1"></a>

**TP-04L27c1｜早到计算进度与整组交付**　[主机路径](../docs/tp/IMPLEMENTATION_PLAN.md#tp-rank-progress)在根卡暂不回包时取出非根卡记录。续算可重排行序并跳过部分或全部请求。四卡交错回收时首个进度必须来自先发送的 Rank 3，不得提前改变预算或向客户端发出采样结果。

<a id="tp-04l27c2"></a>

**TP-04L27c2｜早到卡数量判读**　20261228T163257Z_release_batch_3ba91448 的 28 组交错回收模拟报告包含未提交、单卡、双卡、四卡、缺失、错序和故障情形，末卡随整组结果交付。非法布尔计数须拒绝。

<a id="tp-04l28"></a>

**TP-04L28｜调度与 GPU 计算的重叠**　2026-12-25 用户确认[提前准备、下发前复核](../docs/tp/QWEN35_PROCESS_MIGRATION.md#scheduling-overlap)，复用[三个核心工作线程](#tp-04l27)。2026-12-26 用户确认[方案 B](#tp-04o2)，提交计划时可引用尚在生成的设备端结果。通过正式进程入口，在 A 解码期间提交 B。按[图 63](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-scheduling-overlap)对齐 GPU 计算与 CPU 调度时间线，核对下一轮候选计划的准备与第 N 轮计算有交集，提交前完成计划复核。仅观察到 B 已入队不能证明计划准备与计算重叠。性能评估见 [TP-04L28d](#tp-04l28d)。

<a id="tp-04l28e"></a>

**TP-04L28e｜续算候选的主机调度检查**　按[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#continuation-draft)运行主机预算用例。复用逐轮生成的实际指令和输出检查，增加回执发布前后的时序约束。覆盖分块轮转、混排、新请求加入、取消、EOS、错误前向位置、抢占重算与诊断拆帧。

<a id="tp-04l28f"></a>

**TP-04L28f｜续算候选记录判定**　2026-12-27 本地后台 `20261227T160931Z_generation_budget_3fc572a1` 退出码 0。30 例中包括 22 例原有预算记录和 8 例新增候选记录。分别检查仅试排、正常采用、错误请求、错误代次、生成步不符、重复试排、时间倒退及缺少计划登记。未启动主机检查器或 GPU。

<a id="tp-04l28a"></a>

**TP-04L28a｜请求资格与 Decode 输入检查**　提交前核对请求资格和输入映射。若此时已知 A 生成 EOS 或被取消，移除 A 的续算任务。延迟设备端采样完成，核对计划可在 Worker 排队，只有任务仍有效、真实 Token 就绪且本卡资源和跨卡依赖满足时才可执行。提交后任务失效的处理见 [TP-04O3](#tp-04o3)。

<a id="tp-04l28b"></a>

**TP-04L28b｜下发前复核资源预算**　候选计划生成后让 A 进入收尾，延迟一张卡的资源归还确认。分别核对并发名额、Token、KV 页、模型特有资源和已预留的增量。检查 B 可用独立资源推进，依赖未归还页时须调整分块或暂缓。对照最终计划核对用量，避免候选计划与重排结果重复扣减。

<a id="tp-04l28c"></a>

**TP-04L28c｜Worker 故障时撤销受影响的候选安排**　在候选计划准备后、下发前触发 Worker 异常。对照故障范围和实际指令，核对受影响进程组的旧计划未下发，状态未知的资源保持隔离，其他独立健康副本继续处理请求。

<a id="tp-04l28d"></a>

**TP-04L28d｜调度与 GPU 计算重叠的性能评估**　使用相同模型、设备、输入、并发量、采样参数和缓存条件，对照串行准备、仅提前准备和提前提交一轮。核对实际输出，保留 CPU 与 GPU 时间线、逐轮计划和原始测量数据。比较 GPU 空闲间隔、排队时间、首 Token 延迟、逐 Token 延迟和吞吐量，计入通信、复核及重排开销。实际重叠与端到端收益分别报告。

<a id="tp-04m"></a>

**TP-04M｜公共推理协调器**　2026-12-23 用户确认推理协调器与具体模型解耦。每个副本沿用现有 C++ 协调进程，调度器负责决定执行计划，公共协调器负责组织各卡执行。沿 Qwen3 与 Qwen3.5 正式入口核对加载、计划下发、结果汇总及异常回收是否共用协调逻辑。检查模型选择、权重布局和模型特有状态处理是否留在适配层及工作进程内，公共协调流程不得依赖具体模型类型。与[统一模型执行接口](#tp-04b)分项验收。

2026-12-23 用户确认复用普通 TP 现有的 [GPU 工作进程创建、管理与销毁流程](../docs/tp/QWEN35_PROCESS_MIGRATION.md#gpu-worker-lifecycle)，包括按卡创建、设备初始化、心跳与父进程监控、正常关闭及异常回收。模型加载与卸载沿用[统一执行接口设计](#tp-04b)，控制指令由[公共通信协议](#tp-04p)跟踪。单次请求的取消与资源回收另见 [TP-04S](#tp-04s)。

<a id="tp-04m1"></a>

**TP-04M1｜GPU Worker 启动时独立准备本卡权重**　2026-12-24 用户确认[各卡具备本地加载条件后独立读取和准备权重](../docs/tp/QWEN35_PROCESS_MIGRATION.md#worker-local-load)。对照[图 4](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-worker-lifecycle)，在 TP4 启动时延迟 Worker 2 初始化，核对其余已具备条件的 Worker 可以在它完成初始化前开始读取本卡权重。检查通信组初始化和跨卡传输的依赖，确认在所有参与卡加载成功、分片匹配且通信可用后才对外接单。任一卡启动失败时不得将该 TP 组报告为就绪。此项只核对启动时序，常驻服务的请求执行见 [TP-04Z4](#tp-04z4)。

2026-12-28 [启动预读专项](../docs/tp/IMPLEMENTATION_PLAN.md#startup-weights)在专用 TP4 会话中暂缓 Rank 2 启动，取另外三卡的实际预读事件后放行。对比正常启动的同配置输出，单独记录原生组初始化和文件交接凭据。仅覆盖进程后端 Qwen3.5 稠密路径。

<a id="tp-04m1a"></a>

**TP-04M1a｜启动预读时序证据判定**　2026-12-28 [Python 专项](../test/distributed/run_startup_weights.py) 20261228T064556Z_startup_weights_7d982432 核对正常时序、提前发布、迟读、缺失、截断、重复、错卡和交接不符等 10 项。同期权重、布局、完整性及配置的 43 项夹具和服务检查通过。未启动原生 Worker。

<a id="tp-04m1b"></a>

**TP-04M1b｜本卡分片预读与正式加载交接**　[主机检查器](../test/distributed/qwen35_weight_check.cpp)在临时目录使用小型单文件和分片夹具。核对三种本卡布局的实际区间、读取次数、转换前字节、容量更新和二次建计划，另外六项检查错误的路径、架构、设备、Rank、组规模及装载时快照失效。

<a id="tp-04m2"></a>

**TP-04M2｜协调器与 GPU Worker 的执行边界**　2026-12-24 用户确认[协调器下发任务与 Worker 执行模型的六条约定](../docs/tp/QWEN35_PROCESS_MIGRATION.md#coordinator-execution-scope)。沿正式推理入口对照[图 20](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-decode-coordination)，关联同一轮计划、协调器与各卡之间的指令、各卡本地前向和集合通信记录。核对调度器生成计划，协调器按 Prefill 或 Decode 任务下发，Worker 自行推进各层计算。检查模型层间没有等待协调器收齐各卡完成通知并逐层放行的过程。各卡须直接按约定顺序参与必要通信，协调器只等待本轮所需结果。采样位置另见 [TP-04O](#tp-04o)。

<a id="tp-04m2a"></a>

**TP-04M2a｜指令与本卡前向的关联检查**　2026-12-28 [Python 专项](../test/distributed/run_forward_plan.py) 20261228T071857Z_forward_plan_77af42ea 覆盖两种模型、显式及间隔层序、跨卡交错、错误会话或进程、指令缺失、逐层下发、错误区间及层序。另有 241 项兼容模拟，仅检查合成证据。

<a id="tp-04m2b"></a>

**TP-04M2b｜Qwen3 稠密双卡前向边界**　按协调器、会话、进程和指令序号关联兼容请求、本卡层序和 FP32 归约。Decode 的位置由各 Worker 维护，核对连续两步起点。

<a id="tp-04m2c"></a>

**TP-04M2c｜Qwen3.5 稠密双卡前向边界**　对照公共批次的区间、层类型和 FP16 归约，关联混合注意力实际执行顺序。两种设备用例均须先满足 [TP-04Q16](#tp-04q16) 的证据要求。

<a id="tp-04n"></a>

**TP-04N｜公共采样模块**　2026-12-23 用户确认全项目共用一套与模型解耦的采样模块。沿正式生成入口核对各模型是否复用公共采样规则，覆盖贪心、温度、Top-K、Top-P 和每个请求独立的随机数状态。

<a id="tp-04o"></a>

**TP-04O｜默认 GPU 采样**　2026-12-25 用户确认[第 12.1 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#sampling-placement)。沿[图 72](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-executor)核对正式生成路径，C++ 协调器管理请求采样参数并接收结果，GPU Worker 在设备端选出 Token。普通生成无需把完整词表分数送回协调器采样。公共模块复用见 [TP-04N](#tp-04n)。

<a id="tp-04oa"></a>

**TP-04Oa｜CPU 参考采样**　用户确认保留 CPU 采样用于对照。分别核对贪心选择与随机采样，固定输入、参数及可比的随机数条件，记录返回结果和实际采样路径。

<a id="tp-04oa1"></a>

**TP-04Oa1｜CPU 参考记录判定**　2026-12-27 本地后台 `20261227T172424Z_qwen35_decode_mapping_8af17669` 退出码 0。原 14 项设备映射合成检查通过，新增缺失、多余、截断、错请求、错代次、错步号和错误 Token 7 项均按预期拒绝。样本及参考文件由 Python 合成，未执行 C++ 采样或 GPU 前向。

<a id="tp-04oa2"></a>

**TP-04Oa2｜公共 CPU 参考采样边界**　[主机检查器](../tools/src/tp_sampling_check.cpp)直接调用公共采样函数，固定输入和随机数，核对 24 个预期 ID 或预期拒绝。主机用例与真实模型的生成对照分别记录。

<a id="tp-04oa3"></a>

**TP-04Oa3｜稠密单卡贪心与 CPU 同输入对照**　沿[同输入对照流程](../docs/tp/IMPLEMENTATION_PLAN.md#sampling-cpu-reference)逐项核对 6 个本卡上下文的 16 次有效采样。按同一行 FP32 输入验证设备贪心结果、CPU 参考值及独立最大值检查。另按 [TP-04O1c](#tp-04o1c) 检查设备续算。

<a id="tp-04ob"></a>

**TP-04Ob｜普通 TP 各卡一致性 GPU 采样**　2026-12-26 用户确认[第 12.2 节的多卡采样方案](../docs/tp/QWEN35_PROCESS_MIGRATION.md#tp-sampling)。通过正式进程入口验证 TP2、TP4，覆盖贪心、温度、Top-K、Top-P、候选同分和历史惩罚。按请求及生成步记录各卡实际选择的 Token ID 和下一步输入，确认各卡分别采样且无需额外广播 Token。同一次执行中的跨卡差异属于一致性故障，不能用生成准确性的 Top-5 等级接受。外部基准对照单独判定。

<a id="tp-04ob1"></a>

**TP-04Ob1｜AllGather 汇总全词表 Logits**　对照[普通 TP 的 LM Head 分片范围](#tp-04af)，核对各卡有效分数的全局顺序和覆盖范围。构造高分候选分布在不同分片、Top-P 截断涉及多个分片的输入，核对各卡在完整词表上筛选候选，屏蔽用于对齐的填充位置。

<a id="tp-04ob1a"></a>

**TP-04Ob1a｜全词表分片参考与证据判定**　2026-12-27 本地后台 `20261227T220808Z_vocabulary_logits_fd92586b` 退出码 0。[Python 夹具](../test/distributed/run_vocabulary_logits.py)按 9 组形状分别检查贪心和固定 Top-K、Top-P，另有 8 个证据异常用例。该组无设备操作。

<a id="tp-04ob1b"></a>

**TP-04Ob1b｜设备分数汇总与候选选择**　[原生检查器](../test/distributed/vocabulary_logits_check.cpp)直接连接[正式汇总和采样](../docs/tp/IMPLEMENTATION_PLAN.md#tp-vocabulary-logits)。一张卡 5 例，两张累计 10 例，四张累计 20 例。采样器诊断回读的每个有效分数都须按位等于源文件的对应位置，各卡的固定抽样 ID 必须一致。该组不代替正式多进程生成验证。

<a id="tp-04ob2"></a>

**TP-04Ob2｜请求级随机数状态隔离**　固定目标请求的种子、采样参数和历史，改变同批其他请求的加入、退出和行顺序。按生成步和步内抽样序号对照各卡随机数，覆盖[暂缓调度](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-running-delay)、恢复与[提前排队](#tp-04o2)，核对未执行的任务不会提前消耗抽样次数。

<a id="tp-04ob2a"></a>

**TP-04Ob2a｜主机采样报告判定**　2026-12-27 本地后台 `20261227T173015Z_process_sampling_633e2003` 退出码 0。15 项合成报告均按预期处理，包括有效输出、预期异常和参考随机流。错误用例包含将浮点数或布尔值作为 ID、步数错误和原生执行失败。该组只验收 [Python 证据判定](../test/distributed/run_process_sampling.py)。

<a id="tp-04ob2b"></a>

**TP-04Ob2b｜普通 TP 请求随机流主机验证**　[原生检查器](../tools/src/tp_sampling_check.cpp)逐项记录 MT19937-64 的高 53 位，按原兼容路径计算期望值。验证第 1 和 2047 步后重建，对照第 2 和 2048 步。错误步号拒绝后，仍可按原序列继续。重建用例不替代实际抢占、回收、重新准入及多卡验证。

<a id="tp-04ob3"></a>

**TP-04Ob3｜Rank 0 采样并广播**　按[图 76](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-tp-sampling)分别覆盖未经一致性验证和已知无法保证一致的路径。核对各卡在执行前选择相同的通信顺序，只有组内 Rank 0 根据完整词表分数执行 GPU 采样。其他卡等到广播结果在本卡就绪后，才用它组装依赖该结果的 Decode 输入。向协调器回报的行为见 [TP-04O2a](#tp-04o2a)。

<a id="tp-04ob3a"></a>

**TP-04Ob3a｜组内采样角色与抽样记录判定**　2026-12-27 本地后台 `20261227T221414Z_sampling_group_b627625f` 退出码 0。[Python 夹具](../test/distributed/run_sampling_group.py)覆盖 16 组正常记录和 10 组故障记录，含非根卡误取随机数、分配排序区、根卡缺席、记录错位与 ID 分歧。未执行 GPU 通信。

<a id="tp-04ob3b"></a>

**TP-04Ob3b｜设备采样与 ID 广播**　[原生检查器](../test/distributed/vocabulary_logits_check.cpp)以一张卡一个线程提交词表汇总和采样，按卡选择不同结果槽并在每步开始前填入非法值。逐行检查实际设备结果和抽样整数，任一卡缺失、执行者错误或结果不一致均失败。正式多进程生成按 [TP-04Ob3](#tp-04ob3) 单独核对。

<a id="tp-04oc"></a>

**TP-04Oc｜采样通信与性能评估**　在相同生成负载下对照 CPU 参考、各卡一致性采样和 Rank 0 采样并广播三条路径。记录实际执行路径、结果数据和协议开销，分开统计 Logits 汇总、Token 广播、额外候选分数回传及各卡采样计算，比较逐 Token 延迟和吞吐量。[回传量示例](../docs/tp/QWEN35_PROCESS_MIGRATION.md#sampling-payload)只用于解释计算口径，性能以实测为准。

<a id="tp-04o1"></a>

**TP-04O1｜Token 占位与设备端输入映射**　2026-12-26 用户确认[第 12.3 节采用方案 B](../docs/tp/QWEN35_PROCESS_MIGRATION.md#sampling-async)。按[图 77](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-decode-mapping)将 A、B、C 重排为 C、A，核对映射 `[2, 0]` 从设备端结果 `[101, 205, 308]` 取出 `[308, 101]`。B 恢复调度时仍能取得自己的 Token。核对请求与生成步，避免重排后串用结果或将占位值计入输出。

<a id="tp-04o1a"></a>

**TP-04O1a｜单卡采样槽主机映射**　[主机检查器](../test/distributed/qwen35_index_check.cpp)用普通数组检查三个请求在槽满、重排、暂缓、归还重入时的实际指针偏移。旧代次归还回执不能影响新分配。拒绝重复、越界、未就绪和错步。该方式不验证 CUDA 访问。

<a id="tp-04o1b"></a>

**TP-04O1b｜设备结果映射记录判定**　2026-12-27 [Python 判定](../test/distributed/run_decode_mapping.py)本地后台 `20261227T162246Z_qwen35_decode_mapping_ad61a6e5` 退出码 0，14 项通过。两个合法映射覆盖相反的物理槽位安排，错误记录按预期被拒绝。原有混排、同批退出、回收与请求索引合成回归分别为 28、25、36 和 23 项，均退出 0。

<a id="tp-04o1c"></a>

**TP-04O1c｜稠密单卡设备结果续算**　按[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#device-decode-token)运行设备用例，核对混排和独立执行的 18 个前向区间与 16 个采样结果。通过原有抢占重入检查复验新代重算和同卡其他请求的续算。同步读取设备端结果不能代替下一轮提前提交和异步回传验收。

<a id="tp-04o2"></a>

**TP-04O2｜下一轮计算任务的提前提交**　对齐 CPU 准备计划、Worker 收到第 N+1 轮计划、GPU 完成第 N 轮采样和开始第 N+1 轮计算的时间。核对具备提前提交条件时，Worker 可在采样完成前收到计划，排队不推进实际计算进度。第 N+1 轮开始执行后才允许提交第 N+2 轮。执行条件见 [TP-04L28a](#tp-04l28a)。

<a id="tp-04o2b"></a>

**TP-04O2b｜提前计划收发与撤销协议**　[C++ 检查器](../tools/src/tp_ahead_check.h)用本地流式套接字调用正式收发逻辑。模拟端先收续算再发首帧，确认首帧可独立交付。另查同序撤销、半帧、初始撤销位、截止时刻、零值 EOS 和错误序号。入口见[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#ahead-decode)。

<a id="tp-04o2c"></a>

**TP-04O2c｜提前续算的调度与收尾**　控制首轮及续算回执的交付顺序，调用正式调度器和续算编码。覆盖完整、部分及全部失效，长度边界、排队与在途取消、异常位置、错误跳过和错代跳过。仅在两轮都已确认后允许归还。

<a id="tp-04o2d"></a>

**TP-04O2d｜提前接收记录判定**　2026-12-27 [Python 证据判定](../test/distributed/run_generation_ahead.py)本地后台 `20261227T163912Z_generation_ahead_d15ba2f9` 退出码 0，15 项合成用例全部通过。仅检查判定逻辑，不代表 C++ 或 GPU 已执行。

<a id="tp-04o2e"></a>

**TP-04O2e｜稠密单卡常驻会话提前续算**　无 EOS、无取消的三请求设备对照必须记录至少一个由 Worker 在首轮采样前取到的多请求续算帧。核对批次预算、原始输入、逐步采样和独立生成三级比对。性能和跨设备时间线分别见 [TP-04L28d](#tp-04l28d)、[TP-04O2](#tp-04o2)。

<a id="tp-04o2a"></a>

**TP-04O2a｜采样结果异步回传**　对[两条普通 TP 采样路径](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-tp-sampling)，按[图 63](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-scheduling-overlap)延迟组内 Rank 0 向协调器回传第 N 轮结果。已提交的续算任务满足依赖后，核对 Worker 可直接使用设备端 Token 开始下一轮。按请求和生成步核对仅 Rank 0 回报一次采样结果，输出有序且不重不漏，结果缓冲区保留到所有依赖读取及回传安全结束。

<a id="tp-04o2a1"></a>

**TP-04O2a1｜回执短写与双向收发**　[主机检查器](../tools/src/tp_ahead_check.h)通过同一对流式套接字收发。限制发送缓冲为 4096 字节，首帧消息体为 256 KiB。确认对端尚未读取回执时可以收取完整续算帧，反向半帧不丢失。另查小帧、排空、覆盖、断开和超时。

<a id="tp-04o2a2"></a>

**TP-04O2a2｜首帧受阻日志判定**　2026-12-27 [Python 记录检查](../test/distributed/run_generation_ahead.py)本地后台 `20261227T164756Z_generation_ahead_dd045419` 退出码 0。21 项中新增 6 项覆盖合规顺序、漏写、提前写完、重复暂存、错误序号和错误依赖。旧 15 项范围见 [TP-04O2d](#tp-04o2d)。

<a id="tp-04o2a3"></a>

**TP-04O2a3｜稠密单卡回传受阻时的续算**　沿用[正式设备路径](../docs/tp/IMPLEMENTATION_PLAN.md#async-worker-reply)，在控制连接写入受阻时核对同一对指令的暂存、续算完成和首帧写完记录。协调器必须按序收到两轮回执，逐请求核对输出、位置及资源释放。普通设备运行未触发短写时不能据此判定通过。

<a id="tp-04o2a4"></a>

**TP-04O2a4｜小回执触发实际写端压力**　[主机检查器](../tools/src/tp_ahead_check.h)使用 64 字节消息体，延迟读端，以压力模式提交首帧。内核必须报告暂不可写。写完后按原字节核对首帧和第二帧。

<a id="tp-04o2a5"></a>

**TP-04O2a5｜写端受阻与提前计划关联判定**　2026-12-27 [Python 记录检查](../test/distributed/run_generation_ahead.py)本地后台 `20261227T165322Z_generation_ahead_1b776855` 退出码 0，24 项合成日志中的新增 3 项覆盖有效关联、只有暂存及受阻序号错位。仅检查判定逻辑。

<a id="tp-04o2a6"></a>

**TP-04O2a6｜普通 TP 回执布局与异常样例**　2026-12-27 本地后台 `20261227T224330Z_group_replies_9e124a69` 退出码 0。[Python 帧样例](../test/distributed/run_group_replies.py)含 6 个正常输入及 18 个故障输入，检查 ID 零、单行分数、混排、缺卡、错代、漏报及重复上传等字节布局。仅覆盖输入与判定逻辑。

<a id="tp-04o2a7"></a>

**TP-04O2a7｜普通 TP 批次回执编解码与汇总**　[C++ 主机检查器](../test/distributed/group_replies_check.cpp)通过[正式批次协议](../docs/tp/IMPLEMENTATION_PLAN.md#tp-group-replies)处理上述 24 组输入。核对根卡结果、各卡逻辑页和独立工作区字节数、诊断行、拒绝原因。多进程 GPU 执行和受阻时续算仍归 [TP-04O2a](#tp-04o2a)。

<a id="tp-04o2f"></a>

**TP-04O2f｜普通 TP 提前续算主机协议**　[C++ 主机用例](../test/distributed/tp_window_check.cpp)覆盖续算已送达时快卡两轮进度均可先于根卡首帧交接、卡间读写进度不同、按原位置撤销、全跳过、非根卡过期序号、错代、掩码与资源冲突。主机只模拟交集输入，不替代 NCCL 验证。

<a id="tp-04o2g"></a>

**TP-04O2g｜普通 TP 提前续算记录判读**　[Python 合成记录](../test/distributed/run_tp_window.py)核对各卡就绪顺序、每卡至多预取一轮、执行指令号与实际撤销行。允许有卡稍后收到计划，必须有多请求提前入队证据。

<a id="tp-04o2h"></a>

**TP-04O2h｜普通 TP 提前续算设备对照**　[真实进程入口](../test/distributed/run_tp_window.py)对照同一组卡独立与并发生成。校准首个请求的停止 ID 后，按实际预排位置核对该行跳过、同伴继续、设备槽和生成三级比对。正式时延及吞吐见 [TP-04L28d](#tp-04l28d)。

<a id="tp-04o2i"></a>

**TP-04O2i｜普通 TP 带停止条件的请求初始化**　[进程组设备检查](../test/distributed/begin_rejection_check.cpp)要求所有卡收到停止条件，核对拒绝原因、进程身份、原请求进度和前后两次贪心采样。`--tp-window-only`、`--begin-rejection-only`、`--mtp-tp-only` 的既有离线样例分别通过 21、17、24 项（报告末段 `33b52dc3`、`87032e68`、`ad0c583b`），不覆盖这两项新增设备用例。

<a id="tp-04o3"></a>

**TP-04O3｜失效任务及结果处理，排队任务撤销**　2026-12-26 用户确认[第 12.4 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#sampling-invalidated)复用公共请求生命周期框架。提前提交 A、B 的第 11 轮计划，在可安全撤销时分别触发 A 的第 10 轮 EOS、停止条件、长度上限、取消或超时。核对 Worker 跳过 A 的续算，B 按原请求和生成步取得输入。无法单独撤销时见 [TP-04O3a](#tp-04o3a)，结果过滤见 [TP-04O3b](#tp-04o3b)。

<a id="tp-04o3a"></a>

**TP-04O3a｜在途任务安全收尾**　按[图 78](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-sampling-invalidated)在第 11 轮共享计算或通信开始后取消 A。对照各卡任务和通信顺序，核对无单卡跳过集合通信，B 的有效结果保留。延迟 A 的设备访问结束和归还确认，按 [TP-04S1](#tp-04s1) 和 [TP-04S15](#tp-04s15) 核对独立推进和安全回收。Worker 或通信组故障分别按 [TP-04S7](#tp-04s7)、[TP-04S8](#tp-04s8) 核对中止范围。

<a id="tp-04o3b"></a>

**TP-04O3b｜失效生成结果过滤**　延迟第 11 轮结果的回传，在 A 已进入收尾后交付。按请求 UUID 和生成步核对客户端输出、生成进度和下一轮输入，确保 A 的失效 Token 不被采用，B 的有效结果不丢失。核对 A 的[结束原因](#tp-04aa1)保持不变，迟到的故障报告和对应资源代次的归还确认仍按原规则处理。

<a id="tp-04o3c"></a>

**TP-04O3c｜稠密单卡提前续算中的单行 EOS**　按[第 6.16 节](../docs/tp/IMPLEMENTATION_PLAN.md#ahead-stop)检查真实的三请求提前批次。须观察到原行号对应的跳过位、按代次核实的进度、其余两行的设备结果来源和完整输出。未出现提前批次、只观察到迟到结果被丢弃或仅有单请求停止均不能通过。

<a id="tp-04o3d"></a>

**TP-04O3d｜单行 EOS、同伴及设备槽的证据判定**　2026-12-27 [Python 合成检查](../test/distributed/run_generation_stops.py)后台 `20261227T170135Z_generation_stops_83ef67ac` 退出码 0。覆盖首行、中间行和末行跳过，错代、错步、迟到、额外采样、同伴错槽、校准不一致与证据缺失。未执行真实生成。

<a id="tp-04o3e"></a>

**TP-04O3e｜首步 EOS 专项与定长生成比对兼容性**　2026-12-27 [Python 回归](../test/distributed/test_generation_alignment.py)后台 `20261227T170051Z_alignment_9b38ae01` 退出码 0。原有 14 项和新增 4 项均通过，首步停止必须显式选择，拒绝没有余量、未命中 EOS 或多出采样的报告。

<a id="tp-04o3f"></a>

**TP-04O3f｜连续批处理取消应答**　2026-12-27 [协议检查](../test/distributed/run_generation_cancel.py)后台 `20261227T171213Z_generation_cancel_c4937c1d` 退出码 0。首次检查发现成功与取消同时置位时先读取了缺失的 Token 列表，已修复并新增缺失成功输出的独立用例。6 项正常或兼容时序与 22 项异常均按预期处理。排队和在途的 C++ 回执、真实设备结果另验。

<a id="tp-04o3g"></a>

**TP-04O3g｜续算迟到证据判定**　2026-12-27 [合成检查](../test/distributed/run_generation_late.py)后台 `20261227T171846Z_generation_late_90615957` 退出码 0。三组有效记录及 32 组缺失、错配或相互矛盾的记录均得到预期判定。仅验证 Python 证据检查。

<a id="tp-04o3h"></a>

**TP-04O3h｜续算迟到时限与坏回执隔离**　[主机检查器](../tools/src/tp_ahead_check.h)通过公共调度与生命周期入口核对到期唤醒、原原因归还、同批有效输出。故障用例只破坏已取消行的返回位置或页数，须拒绝整批续算，保留此前已确认输出。

<a id="tp-04o3i"></a>

**TP-04O3i｜稠密单卡续算完成后取消**　按[第 6.18 节](../docs/tp/IMPLEMENTATION_PLAN.md#ahead-late)运行 `late_cancel_gpu`。必须先有第二步已完成的证据，再发出第一步之后的取消。原批次完整返回，目标行未再次交付且归还时另外两行仍有独立占用。

<a id="tp-04o3j"></a>

**TP-04O3j｜稠密单卡续算完成后到期**　同一[设备入口](../test/distributed/run_generation_late.py)的 `late_timeout_gpu` 只发送绝对时限，不发客户端取消。设备计算必须先于该时限结束，服务收到到期应答。本代归还与同批两个有效请求的完整输出均独立核实。

<a id="tp-04o4a"></a>

**TP-04O4a｜单卡采样参数与证据判定**　2026-12-27 本地后台运行 [Python 专项](../test/distributed/run_device_sampling.py)，目录 `20261227T175616Z_device_sampling_14db4672`。检查正温度与无效参数、工作区遗漏与重复计费、请求归属、步号、抽样整数、输出、参考值和非法分数。见[实施计划第 6.23 节](../docs/tp/IMPLEMENTATION_PLAN.md#sampling-device-random)。

<a id="tp-04o4b"></a>

**TP-04O4b｜公共采样工作区主机预算**　[预热预算检查](../test/distributed/run_qwen35_peak.py)使用正式 C++ 管理器和模拟驱动，验证临界预算下结果槽和排序工作区只扣一次、归还后余额恢复，非法计划未被发布。见[实施计划第 6.23 节](../docs/tp/IMPLEMENTATION_PLAN.md#sampling-device-random)。

<a id="tp-04o4c"></a>

**TP-04O4c｜单卡 GPU 随机采样与 CPU 同输入对照**　[常驻会话检查](../test/distributed/run_device_sampling.py)逐步读取真实 FP32 分数，独立推导各请求的抽样整数及预期 ID。覆盖同种子交错、不同种子、Top-K 截断和 Top-P、贪心与正温度同批。见[实施计划第 6.23 节](../docs/tp/IMPLEMENTATION_PLAN.md#sampling-device-random)。

<a id="tp-04o4d"></a>

**TP-04O4d｜单卡随机采样混排自由生成**　[正式入口](../test/distributed/run_generation_rounds.py)必须观察到三请求同轮 Decode，流式结果与最终回执一致。每组 3 个请求，分别执行 exact、top5、top5_near_tie 三级判定，保留首次分歧和告警。见[实施计划第 6.23 节](../docs/tp/IMPLEMENTATION_PLAN.md#sampling-device-random)。

<a id="tp-04o4e"></a>

**TP-04O4e｜单卡采样显存实测**　[显存检查](../test/distributed/run_qwen35_memory.py)从本卡日志读取实际键数组跨度与 CUB 临时区，核对托管字节、预热上限和 KV 扩容。单槽及多槽均需设备证据。见[实施计划第 6.23 节](../docs/tp/IMPLEMENTATION_PLAN.md#sampling-device-random)。

<a id="tp-04o4f"></a>

**TP-04O4f｜采样重入记录判定**　2026-12-27 本地后台运行 [Python 专项](../test/distributed/run_device_sampling.py)，目录 `20261227T180138Z_device_sampling_4c43329f`。43 项中 11 项覆盖重入与暂缓，其中 1 组正常记录，10 组单独破坏随机数、代次、槽位或回执。只验证检测逻辑。

<a id="tp-04o4g"></a>

**TP-04O4g｜稠密单卡随机采样抢占重入**　按[第 6.24 节](../docs/tp/IMPLEMENTATION_PLAN.md#sampling-device-reentry)使用双槽正式进程组。核对七次前向对应六次采样，第一代重复归还不影响第二代。参考随机流始终连续，设备重入后实际取值逐步与独立推导的 53 位整数比对。

<a id="tp-04p"></a>

**TP-04P｜公共进程通信协议**　2026-12-23 用户确认进程通信协议与具体模型解耦，全项目共用。沿不同模型的正式推理入口追踪请求、指令、结果及错误的传递，核对公共通信流程能否独立于具体模型复用。

<a id="tp-04q"></a>

**TP-04Q｜进程通信协议的具体设计**　2026-12-23 用户要求将公共指令集与消息格式、模型特殊能力扩展、两条通信链路的编码格式和 GPU 集合通信的管理边界纳入[同一设计项](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-design)。[TP-04P](#tp-04p) 确认的范围仅为协议解耦与全项目复用。资源归还涉及的[重试时限](#tp-04q9)与[本卡回收记录保留期](#tp-04s17)需结合验证。

<a id="tp-04q1"></a>

**TP-04Q1｜协调器与 GPU Worker 的公共指令集**　2026-12-26 用户确认[第 10.1 节的七条公共指令](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-commands)。沿正式进程入口对照协调器发送和 Worker 分派的 `LoadModel`、`BeginRequest`、`ExecuteBatch`、`EndRequest`、`QueryState`、`ClearCache`、`UnloadModel`。按[图 65](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-ipc-execute-batch)核对各卡收到的同一批次计划同时包含 A 的一步 Decode 和 B 的 512 个 Token 的 Prefill 分块，任务归属、顺序和范围一致。Worker 进程内的函数调用由[统一模型执行接口](#tp-04b)单独核对。

<a id="tp-04q2"></a>

**TP-04Q2｜协调器与 GPU Worker 的公共消息头**　2026-12-26 用户确认[消息头与请求记录的划分](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-message-format)。对照[图 64](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-ipc-header)，从正式进程入口核对各模型的协议标识、协议版本、消息类型、消息体长度、会话 ID 和指令序号。检查混合批次只有一个消息头，A、B 各自的 UUID、适用的生成步及资源代次均归入对应请求记录。核对协调器通过已校验的独立连接识别来源 Rank，公共消息头不增加 Worker 编号。

<a id="tp-04q3"></a>

**TP-04Q3｜独立卸载当前模型**　2026-12-26 用户确认保留[独立卸载指令](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-unload)，沿用现有 Qwen3 进程后端的空消息体。首轮每个 Worker 同时只服务一个模型。核对协调器仅发送公共消息头，消息体长度为 0。确认请求收尾和在途访问结束后，检查本卡模型资源已释放且原 Worker 仍能响应心跳。失败时检查应答附带原因。按[图 4](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-worker-lifecycle)区分卸载成功和后续正常关闭进程组。

<a id="tp-04q3a"></a>

**TP-04Q3a｜独立卸载的合成证据**　[Python 检查](../test/distributed/run_model_lifetime.py)覆盖 20 个协议模型和 7 个重载记录，包含缺失、错序身份、越界采样、词表改变及缺少关停记录。后台目录 `20261228T082534Z_model_lifetime_4d3e6a1e`，退出码 0，未执行原生代码。

<a id="tp-04q3b"></a>

**TP-04Q3b｜主机卸载控制帧和忙碌拒绝**　[C++ 主机检查](../test/distributed/model_lifetime_check.cpp)使用本地连接核实卸载消息体为零。校验发送前的非法字段、收发两端的多余字节、单卡和四卡忙碌确认，以及混合结果、过期指令、操作或拒绝范围错误。

<a id="tp-04q3c"></a>

**TP-04Q3c｜模型忙碌拒绝后续算**　[设备专项](../docs/tp/IMPLEMENTATION_PLAN.md#model-lifetime)在首轮加载后重复加载，首个采样后发起卸载。核对每次拒绝来源、操作、参与卡数和原因，组不转故障，原请求可继续 Decode。与成功卸载后的重载分开验收。

<a id="tp-04q4"></a>

**TP-04Q4｜按需查询指定 Worker 或请求**　2026-12-26 用户确认[第 10.1.3 节的查询范围和只读约束](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-query-state)。检查正常准入、批次执行和收尾的指令记录，确认没有主动发起查询。按[图 67](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-ipc-query-state)核对异常恢复场景，只有 Worker 2 收到针对请求 A 的查询，按 A 的 UUID 和资源代次核对本卡应答。其他 Worker 无需参与查询，已满足执行条件的请求 B 可以继续计算。

<a id="tp-04q5"></a>

**TP-04Q5｜批次执行计划的下发内容**　2026-12-26 用户确认[六项下发信息](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-execute-batch)。沿正式进程入口对照[图 64](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-ipc-header)，核对各 Worker 解析出的请求顺序和各自任务。A 使用第 2 代资源，从 GPU 读取上一步采样结果，在位置 1024 解码一步以生成第 10 个输出 Token。B 使用第 1 代资源，从原始输入位置 1536 起预填充 512 个 Token，本块不推进生成步。批次重排后按 UUID 核对输入来源及代次，避免沿用上一轮相同行号的请求信息。

<a id="tp-04q6"></a>

**TP-04Q6｜七条公共指令的消息体定义**　2026-12-26 用户整体确认[六条消息体设计原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-payload)和[七条指令的下发与应答职责](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-payload-roles)。沿正式进程入口对照各模型的收发记录，逐条核对下发内容和反馈范围。检查初始化后同一上下文的固定参数不逐轮重发，设备端已有的 Token 可通过标识或位置映射引用。核对[空消息体卸载](#tp-04q3)、[按需查询](#tp-04q4)和[混合批次计划](#tp-04q5)沿用各自约定。字段名称、数据类型、可省略条件和字节布局在详细设计阶段集中确定。

<a id="tp-04q6a"></a>

**TP-04Q6a｜采样初始化帧对照工具**　2026-12-27 本地后台 `20261227T173631Z_sampling_protocol_161852f4` 退出码 0。10 项合成记录核对完整帧及拒绝文本、错误 ID 历史、种子丢失、Top-P 舍入、停止条件缺失及进程异常。没有运行原生检查器。

<a id="tp-04q6b"></a>

**TP-04Q6b｜固定采样参数的初始化协议**　[主机对照](../test/distributed/run_sampling_protocol.py)分别构造 9 项编码、22 项解码场景。核对抢占后已接受输出为零的 ID 仍保留、旧版帧无额外字段、停止条件与采样段共同达到上限及超出一个 ID 时的行为。正温度的协议往返不代表设备支持该采样模式。

<a id="tp-04q6c"></a>

**TP-04Q6c｜本卡请求采样参数归属**　[设备映射检查](../test/distributed/run_decode_mapping.py)在换序、同标识更换分配和独立执行时逐行对照初始化种子。[抢占重入检查](../test/distributed/run_qwen35_index.py)核对 A 重入后沿用原参数，从第二步继续采样，B 暂缓后仍在原代推进。两项均使用零温度，随机抽样位置见 [TP-04Ob2](#tp-04ob2)。

<a id="tp-04q6d"></a>

**TP-04Q6d｜采样参数归属记录判定**　2026-12-27 本地后台 `20261227T174314Z_qwen35_decode_mapping_bc06fcbf` 的 33 项和 `20261227T174344Z_qwen35_index_697c7908` 的 25 项合成检查均以零退出。新增 12 项映射负例和 2 项重入负例，保留正确输出，单独破坏身份、参数或记录集合。正例逐行保留实际值。未加载模型或运行原生代码。

<a id="tp-04q7"></a>

**TP-04Q7｜批次执行反馈**　2026-12-26 用户确认各 Worker 独立反馈必要执行信息。对照[图 66](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-ipc-batch-reply)核对普通 TP 混合批次。A 成功生成第 10 个输出 Token 时，按[采样结果异步回传规则](#tp-04o2a)仅由 Rank 0 回报一次。B 本块只推进输入进度，从 1536 增至 2048。分别检查各卡的资源变化和异常能独立送达，采样结果不能代替其他卡的资源归还确认。

<a id="tp-04q8"></a>

**TP-04Q8｜公共指令的自动重试条件**　2026-12-26 用户确认[八条超时与重试原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-timeout-retry)。沿正式进程入口核对按指令类型配置时限。连接正常时，允许有限重试只读查询和幂等归还。加载、初始化请求、清缓存和卸载默认不自动重试，批次结果不明时不得重发计算。按[图 80](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-release-retry)核对仅向 Worker 2 重试，指令序号更新，请求 UUID 和资源代次保持不变。原确认和重试确认交错到达时，同一次归还只恢复一次额度。

<a id="tp-04q9"></a>

**TP-04Q9｜资源归还的重试次数与总时限**　2026-12-26 用户确认采用有限重试，具体数值留待实施和测试确定。按[候选参数](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-retry-candidates)模拟连接正常但始终无应答，从首次发送起第 10 秒和第 20 秒各重试一次，第 30 秒结束等待。另核对回收进行中只跟踪进度、成功后停止重试、Worker 崩溃或断连时直接转入[故障恢复](../docs/tp/QWEN35_PROCESS_MIGRATION.md#lifecycle-stop-scope)。结果不明时保持资源隔离，原结束原因不变，无关任务独立推进。

<a id="tp-04q9a"></a>

**TP-04Q9a｜报告判定**　[核对脚本](../test/distributed/run_control_retry.py)在 `20261228T035003Z_control_retry_a460bafd` 中记录 7 个正常样本和 13 个负例。时间、次数均为模拟数据。

<a id="tp-04q9b"></a>

**TP-04Q9b｜重发条件和控制体身份**　[主机检查](../test/distributed/control_retry_check.cpp)核对五种禁止自动重发的操作、策略边界及五类失效或冲突输入。确认 Worker 处理回调不重复执行。

<a id="tp-04q9c"></a>

**TP-04Q9c｜连接和时限**　[四连接场景](../test/distributed/control_retry_check.cpp)使用真实主机通信函数及模拟对端，包含目标卡缺一次或两次应答、迟到先后次序、冲突、头和消息体分段、查询未命中、身份错误、断连和始终无应答。候选用例使用 30 秒真实上限，其他故障用例缩短间隔。指令或回执缺失不得计为归还。

<a id="tp-04q9d"></a>

**TP-04Q9d｜稠密多卡协议**　[设备验证入口](../test/distributed/qwen35_group_check.cpp)显式启用评估配置，异步发出两个指定卡查询，先读取后一个结果，再核对请求进度和原有混排、归还证据。不要求设备故意丢失应答。

<a id="tp-04q9e"></a>

**TP-04Q9e｜进行中反馈**　[双连接检查](../docs/tp/IMPLEMENTATION_PLAN.md#tp-release-progress)覆盖未启用重试、延迟确认、另一卡补发、进度与重试交错、伪造本卡未发序号、无最终回执、身份错误、重复进度、错误会话、错误序号及异步失败。验证进度不解锁容量，真实完成后核对各卡证据。

<a id="tp-04q9f"></a>

**TP-04Q9f｜报告判定**　2026-12-28 本地后台目录 `20261228T041253Z_release_progress_57c33e6f`，退出码 0。6 份合法和 12 份损坏证据，保存 JSON、CSV、Markdown 及 XLSX。不覆盖真实套接字及设备完成时间。

<a id="tp-04q10"></a>

**TP-04Q10｜公共协议的扩展方式**　2026-12-26 用户确认[第 10.2 节七条原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-extensions)。按[图 69](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-ipc-extensions)对照模型执行器本地计算、现有指令的可选字段和独立操作三种情形。核对同一功能在不同模型间共用扩展，只有需要单独下发和跟踪、具备独立执行流程和生命周期的操作才评估新增指令。多模态和 MTP 的具体实现单独设计。

<a id="tp-04q11"></a>

**TP-04Q11｜模型加载时的能力上报**　2026-12-26 用户确认各 GPU Worker 通过 [`LoadModel` 应答](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-payload-roles)向协调器报告支持的能力。沿正式加载入口核对不同模型和运行配置下各卡实际支持的能力、应答内容及协调器收到的信息。

<a id="tp-04q11a"></a>

**TP-04Q11a｜会话能力核对**　[模拟会话](../test/distributed/run_model_features.py)在 `20261228T034055Z_model_features_f58afab3` 记录 20 个单卡、双卡和四卡用例，含缺失必需能力、根卡独有能力、交集顺序、主机配置、非法名称与卸载时变更。未启动 GPU Worker。

<a id="tp-04q11b"></a>

**TP-04Q11b｜加载能力帧与汇总**　[主机检查](../test/distributed/qwen35_validation.cpp)从小型权重文件读取本卡分片，模拟实际启用能力，覆盖旧帧缺报、名称与数量上限、截断、尾随字节、交集、分块及抢占必要能力、缓存不一致与卸载次数。磁盘能力须全组一致并依赖 CPU 层，合法交集和两类错误分别构造。

<a id="tp-04q11c"></a>

**TP-04Q11c｜实际启用能力**　[多卡检查](../test/distributed/qwen35_group_check.cpp)对照关闭缓存时的各卡能力与实际混排生成。[主机前缀场景](../test/distributed/run_host_prefix.py)还要核对主机能力和实际回载证据。

<a id="tp-04q11d"></a>

**TP-04Q11d｜稠密与 MoE 单卡能力误报**　[稠密入口](../test/distributed/run_family_features.py)运行 `20261229T060531Z_family_features_b52eb28d`，拒绝末卡多报专家并行或缺失多请求释放能力。[MoE 入口](../test/distributed/run_expert_entry.py)运行 `20261229T060531Z_expert_entry_87a5c651`，新增 3 例拒绝仅末卡宣告 GPU、主机或磁盘缓存。仅核对模拟回执与 Python 处理。

<a id="tp-04q11e"></a>

**TP-04Q11e｜稠密模型误报专家并行**　[主机探针](../test/distributed/qwen35_validation.cpp)在末卡加入专家并行标记，要求报告逻辑编号与设备号并且只卸载一次。

<a id="tp-04q11f"></a>

**TP-04Q11f｜容量不足与缓存配置矛盾同时出现**　同一 [主机探针](../test/distributed/qwen35_validation.cpp)对首卡注入容量不足，另在尾卡增加主机缓存或移除磁盘缓存。要求保留协议失败原因，不向未完成加载的组发卸载。

<a id="tp-04q12"></a>

**TP-04Q12｜必要能力缺失时的错误反馈**　2026-12-26 用户确认[必要能力不受支持时须明确报错](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-extensions)。对照需要和不需要同一能力的请求。以图文输入为例，缺少图片处理能力时不得丢弃图片后按纯文本返回成功。普通文本请求无需携带图片扩展字段。

<a id="tp-04q12a"></a>

**TP-04Q12a｜文本输入边界**　上列 [TP-04Q11a](#tp-04q11a) 同一后台报告中的 7 个独立用例覆盖纯文本、图片消息、额外图片字段、原始输入、HTTP 拒绝和正向对照。分词器由桩替代，不验证模型输出。

<a id="tp-04q12b"></a>

**TP-04Q12b｜采样准入**　[主机检查](../test/distributed/qwen35_validation.cpp)中两项使用已汇总的加载回执，检查未启用随机采样时拒绝正温度请求，贪心仍可使用首个排队序号。另核对已启用时同样的正温度请求可入队。均在分配前取消并确认卸载后能力清空。

<a id="tp-04q13"></a>

**TP-04Q13｜Python 服务与 C++ 协调器的请求和结果编码**　2026-12-26 用户确认[第一条链路沿用 JSON](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-ipc-encoding)。通过正式进程入口交错提交两个请求，核对协调器解析的请求参数和 Python 收到的流式结果、最终结果及错误均归属正确。检查编码逻辑与模型、请求处理逻辑分离，后续可单独评估二进制编码。核对独立取消通道与[主动取消入口](../docs/tp/QWEN35_PROCESS_MIGRATION.md#cancel-interface-details)定位到同一次提交。

<a id="tp-04q14"></a>

**TP-04Q14｜C++ 协调器与 GPU Worker 的指令和应答编码**　2026-12-26 用户确认[第二条链路沿用二进制编码](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-ipc-encoding)。沿正式进程路径对照[公共消息头](#tp-04q2)和[指令消息体](#tp-04q6)，核对各模型收发双方编解码前后的字段含义一致。对混合批次按请求核对 Prefill 范围、Decode 生成步和返回进度。

<a id="tp-04q15"></a>

**TP-04Q15｜大规模数据的引用传递**　2026-12-26 用户确认[优先使用共享内存、数据引用或位置映射](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-encoding)。以跨轮复用的输入为例，对照各轮消息内容和接收方实际读取的数据，核对已可访问的完整输入无需随每轮指令重发，批次重排后引用仍指向正确请求的数据。

<a id="tp-04q16"></a>

**TP-04Q16｜公共 GPU 集合通信模块**　2026-12-26 用户确认[集合通信独立于进程控制协议，全项目共用](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-collectives)。沿正式 TP 推理入口对照[图 71](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-ipc-collectives)，核对 Qwen3 和 Qwen3.5 执行器在需要跨卡归约时调用各 Worker 内的公共通信模块，检查各卡归约结果及其使用情况。对照进程控制消息确认协调器无需转发层间张量。逐层执行边界沿用 [TP-04M2](#tp-04m2)。

<a id="tp-04q16a"></a>

**TP-04Q16a｜归约张量与布局证据判定**　2026-12-28 [Python 专项](../test/distributed/run_worker_sum.py) 20261228T071008Z_worker_sum_53a08989 检查两种精度、错误序号、进程、形状、精度、路径、非有限数、截断输入及单点数值告警。另有 225 项兼容模拟，未在本地执行 C++ 或 CUDA。

<a id="tp-04q16b"></a>

**TP-04Q16b｜Qwen3 稠密 TP2 的 FP32 归约**　从[正式进程生成入口](../tools/weaveinfer/qwen3_process_chat.py)运行 TP1 与 TP2，以每层注意力和下投影两次归约核验 FP32 NCCL 的本卡输入与结果。TP2 记录要与两张卡的启动和退出身份匹配，按三级规则保留生成结论。

<a id="tp-04q16c"></a>

**TP-04Q16c｜Qwen3.5 稠密 TP2 的 FP16 归约**　同样通过[正式入口](../tools/weaveinfer/qwen3_process_chat.py)运行两个并行规模，按文本层数核对每轮词嵌入和每层两次投影。TP2 使用 FP16 NCCL，检查各卡向量及实际生成。不得用投影微测试代替。

<a id="tp-04q17"></a>

**TP-04Q17｜GPU 通信组初始化**　2026-12-26 用户确认[协调器组织建组，各 Worker 初始化本卡通信资源](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-collectives)。核对协调器确定的参与成员与实际建组的 Worker 一致。分别检查初始化成功、单卡延迟及单卡失败，确认依赖通信的操作只在所需通信可用后执行，该组满足[启动就绪条件](#tp-04m1)后才接单。

2026-12-28 [通信组初始化](../docs/tp/IMPLEMENTATION_PLAN.md#communicator-startup)在各卡本地校验组规模、Rank、设备与异步错误。正常和延迟启动的设备验证复用 [TP-04M1](#tp-04m1)，按进程号逐卡关联原生日志和对外握手信息。

<a id="tp-04q17a"></a>

**TP-04Q17a｜通信组启动协议夹具与成员判定**　2026-12-28 [启动专项](../test/distributed/run_communicator_startup.py) 20261228T065315Z_communicator_startup_bc693d86 覆盖 10 组控制连接故障帧及 7 组成员证据。同期另有 224 项兼容模拟，均不涉及原生协调器、CUDA 或 NCCL。

<a id="tp-04q17b"></a>

**TP-04Q17b｜慢卡半帧期间的启动失败反馈**　使用[控制检查器](../tools/src/tp_check.cpp)与[模拟 Worker](../test/distributed/control_exit_worker.py)核对握手失败、初始化回执错误、进程退出及关闭重启共 14 项。首卡保持半帧，后一张卡发出错误后保持连接，要求定位故障卡并在原检查时限内清理，禁止依赖超时或对端退出发现错误。

<a id="tp-04q17c"></a>

**TP-04Q17c｜TP4 单卡绑定失败时禁止整组接单**　[专用测试入口](../test/distributed/run_communicator_startup.py)只对本次新启动的 Rank 2 隐藏设备。必须记录目标卡绑定错误、整组失败及清理成功，不能出现通信就绪、装载交接或服务就绪凭据。

<a id="tp-04q18"></a>

**TP-04Q18｜GPU 通信组正常销毁**　2026-12-26 用户确认[协调器组织销毁，各 Worker 释放本卡通信资源](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-collectives)。在仍有集合通信进行时发起正常关闭，核对协调器停止下发依赖该组的新任务，参与卡完成约定的在途通信，各 Worker 在相关访问结束后释放本卡通信资源。通信失败时按[故障中止](#tp-04s8)与[事件传递](#tp-04s11)核对处理范围。 [TP2 NCCL 入口](../test/distributed/run_communicator_shutdown.py)要求在途 SUM 正常返回，逐卡核对两次规约计数和 257 个元素，确认进程回收。

<a id="tp-04q18a"></a>

**TP-04Q18a｜关闭协议夹具与释放顺序判定**　2026-12-28 [Python 专项](../test/distributed/run_communicator_shutdown.py) 20261228T070240Z_communicator_shutdown_3e1a5d44 包含 7 项双进程报文和 13 项合成释放轨迹。另核对 1269 项启动、故障及兼容模拟，不包含真实规约或模型运行。

20261228T110128Z_communicator_shutdown_15f7f805 的 shutdown_order 在收到完整关闭回执前断连，原夹具没有保存子进程错误输出，无法追溯唯一原因。补充 PID 发布、读取和原始输出保护后，20261228T110455Z_communicator_shutdown_78c44efb 及另两次独立复跑各覆盖原 20 项与 7 项退出状态边界。主机及设备验收仍分列。

<a id="tp-04q18b"></a>

**TP-04Q18b｜停止接单和回执异常处理**　使用[原生检查器](../tools/src/tp_check.cpp)与[控制夹具](../test/distributed/control_exit_worker.py)核对在途心跳正常返回、排队心跳撤销、后续提交被拒，另查乱序关闭、错误帧、错误会话与序号、非空回执、提前断连和回复后异常退出。

<a id="tp-04q18c"></a>

**TP-04Q18c｜TP2 共享显存规约关闭**　使用具备双向 P2P、原生原子能力的卡。核对两次实际共享显存规约及本卡[规约工作区](../src/distributed/process_allreduce.cu)释放、通信组销毁与全部进程回收。不得静默改走 NCCL。

<a id="tp-04q18d"></a>

**TP-04Q18d｜TP4 生成结束后逐卡释放通信资源**　复用[独立准备权重专项](../test/distributed/run_startup_weights.py)两次真实生成。核对每张卡的 Rank、设备与进程身份，确认结束访问、释放规约服务、销毁通信句柄依次完成，再检查服务退出。

<a id="tp-04r"></a>

**TP-04R｜公共请求生命周期管理框架**　2026-12-23 用户确认全项目共用一套[请求生命周期管理框架](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-lifecycle)。每个副本将请求生命周期管理模块、[请求调度器](#tp-04k)和[推理协调器](#tp-04m)部署在现有的 C++ 推理协调进程内。沿各模型正式推理入口核对框架复用情况，按副本比对三个模块所在进程的 PID。线程分工见 [TP-04L27](#tp-04l27)，具体生命周期规则见 [TP-04S](#tp-04s)。

<a id="tp-04s"></a>

**TP-04S｜请求生命周期管理的具体设计**　2026-12-23 用户要求将[五个问题](../docs/tp/QWEN35_PROCESS_MIGRATION.md#topic-map)合并为一个讨论事项。[TP-04R](#tp-04r) 记录框架复用和同进程部署，[TP-04T](#tp-04t) 和 [TP-04U](#tp-04u) 分别记录请求标识和状态定义。第 7.3 节的状态修改权限见 [TP-04V](#tp-04v)，第 7.4 节的主状态转换见 [TP-04Y](#tp-04y)，第 7.5 节的执行阶段转换见 [TP-04Z](#tp-04z)。第 7.6 节的[结束原因确定时机](#tp-04aa)、[不可修改规则](#tp-04aa1)和[首次写入前的事件优先级](#tp-04aa2)已确认。第 7.7 节已确认[正常回收规则](#tp-04ab)、[异常转换规则](#tp-04ab1)和[抢占后重新分配与资源代次](#tp-04ab2)。第 7.8.1 节的主状态与执行阶段约束见 [TP-04Z1](#tp-04z1)，第 7.8.2 节的主状态与结束原因约束见 [TP-04Z2](#tp-04z2)，第 7.8.3 节的主状态与资源回收状态约束见 [TP-04Z3](#tp-04z3)，第 7.8.4 节的执行阶段与资源回收状态约束见 [TP-04Z4](#tp-04z4)。第 7.9 节分为[断连取消](#tp-04s2)和[主动取消](#tp-04s3)。2026-12-27 用户确认[第 7.9.1 节取消接口的兼容与反馈](../docs/tp/QWEN35_PROCESS_MIGRATION.md#cancel-interface-details)，保留 DELETE 接口，按单次提交异步受理。2026-12-24 用户确认[故障影响范围最小化](../docs/tp/QWEN35_PROCESS_MIGRATION.md#lifecycle-stop-scope)，按[请求](#tp-04s4)、[同批取消](#tp-04s5)、[批次故障](#tp-04s6)、[Worker 崩溃](#tp-04s7)、[集合通信](#tp-04s8)、[CUDA 上下文](#tp-04s9)和[独立副本](#tp-04s10)分别核对。[事件传递与中止协调](#tp-04s11)明确各模块的职责，具体通信机制见 [TP-04Q](#tp-04q)。请求结束与资源回收沿用[请求结束条件](../docs/tp/QWEN35_PROCESS_MIGRATION.md#resource-finish-gate)和[异步回收约定](#tp-04s1)，按[资源所有权](#tp-04s12)分别核对[独占资源归还](#tp-04s13)和[共享引用解除](#tp-04s14)。[幂等回收机制](#tp-04s15)覆盖归还确认和重复回收防护。[请求对象销毁](#tp-04s16)和[本卡回收记录清理](#tp-04s17)分开管理。第 13.3 节分别核对[各卡分配职责](#tp-04s18)和[分配失败时的回滚](#tp-04s19)。第 13.4.1 节的[回收通知](#tp-04s20)复用[统一模型执行接口](#tp-04b)。第 13.4.2 节分别核对[执行器的回收反馈](#tp-04s21)和[Worker 对未完成回收的跟踪](#tp-04s22)。第 13.4.3 节分别核对[请求与快照的生命周期](#tp-04s23)、[共享快照只读约束](#tp-04s24)和[底层存储回收条件](#tp-04s25)。[第 13.5 节](#tp-04s26)对照线程后端的缓存路径，明确进程后端的六项缓存设计。[第 13.6 节](#tp-04s27)核对模型计算工作区的并发复用。[第 13.7 节](#tp-04s28)核对 CUDA Graph 固定缓冲区的保留、重新分配与释放。本卡[公共显存管理器](#tp-04ad)与[专用资源池](#tp-04s18)的分工见[图 81a](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-worker-memory-manager)。

<a id="tp-04s1"></a>

**TP-04S1｜请求收尾期间继续处理独立任务**　2026-12-24 用户确认[请求 A 等待回收确认时，无关任务可继续执行](../docs/tp/QWEN35_PROCESS_MIGRATION.md#nonblocking-cleanup)。对照[图 24](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-cleanup)，在 TP4 中延迟 Worker 2 对 A 的归还，记录各卡回收确认、A 的主状态和 B 的任务下发与执行时点。核对生命周期管理模块异步处理确认，A 保持 `FINISHING` 期间调度器和协调器仍可推进 B。Worker 0、1、3 能先执行已就绪的本地任务，Worker 2 有独立资源且无依赖冲突时也可推进 B。核对 B 未提前复用 A 的资源，集合通信顺序不变。最后一张卡确认归还且其他清理完成后，A 才能进入 `FINISHED`。

<a id="tp-04s1a"></a>

**TP-04S1a｜归还和独立续算交错**　[主机检查](../test/distributed/release_batch_check.cpp)通过真实控制连接驱动正式调度和进程组收发，用模拟 Worker 应答覆盖 TP1、TP2、TP4、两种先后顺序、各卡顺序不一致、单卡补发、分块 Prefill、前缀可用页、在途取消、预算与诊断回退、伪造序号、错代、超时和两类迟到故障。分别用已交付的 B 输出和 A 终态解锁另一项最终应答，不凭耗时猜测先后。

<a id="tp-04s1b"></a>

**TP-04S1b｜报告判定**　2026-12-28 本地后台目录 `20261228T042725Z_release_batch_b04e5743`，退出码 0，12 份合法与 15 份损坏记录。仅检查 [Python 判定](../test/distributed/run_release_batch.py)，不覆盖 C++ 收发或设备执行。

<a id="tp-04s1c"></a>

**TP-04S1c｜实际占页与独立续算**　[主机入口](../test/distributed/release_batch_check.cpp)覆盖已执行但取消的两种容量边界、轮间取消、轮间到期、满员时保留等待请求和同时有两项退出。检查 16 页已满时不借用待归还页，有独立容量时按本代实际占用和新一轮 Token 上限核算。与 [TP-04S1a](#tp-04s1a) 共用入口。

<a id="tp-04s1d"></a>

**TP-04S1d｜满池报告**　2026-12-28 后台目录 `20261228T043224Z_release_batch_7ddc4ece`，退出码 0。28 份报告包含 [TP-04S1b](#tp-04s1b) 的 27 份回归及新增 1 份满池取消后提前提交的错误记录。实际设备占用另验。

<a id="tp-04s1e"></a>

**TP-04S1e｜在途归还期间连续追加独立计算**　[主机入口](../test/distributed/release_batch_check.cpp)使用正式调度与 Unix 流式连接。通过在最后一个有效 Token 交付前延迟归还、或在原请求终态交付前延迟末批输出，核对两个方向均能独立交付。追加后继续保留待归还资源，每批按最新状态重建预算。首批开始前没有其他合法任务时仍走普通归还。真实 GPU 时序另见 [TP-04S1](#tp-04s1)。

<a id="tp-04s1f"></a>

**TP-04S1f｜连续续算报告校验**　2026-12-29 后台 [Python 模拟](../test/distributed/run_release_stream.py) `20261229T043505Z_release_stream_31fa725a` 24/24，原有归还与计算 `20261229T043505Z_release_batch_79e9e93c` 28/28、KV 等待 `20261229T043506Z_kv_release_394dd9b5` 32/32、归还期间查询 `20261229T043506Z_query_release_eabdae1f` 14/14。均退出 0，未执行 C++ 或 GPU。

<a id="tp-04s2"></a>

**TP-04S2｜普通聊天断连取消**　2026-12-24 用户确认普通聊天优先通过中断本次请求取消，沿用[双层 ID](#tp-04t)。按[图 21](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-cancel-target)核对流式和非流式请求，Python 服务入口核对原请求对象，C++ 引擎按其内部 UUID 处理。A 结束后 B 复用外部 ID，延迟触发 A 的断连回调，确认 B 仍可继续生成。

<a id="tp-04s3"></a>

**TP-04S3｜主动取消的目标匹配**　2026-12-24 用户确认[主动取消须定位一次具体提交](../docs/tp/QWEN35_PROCESS_MIGRATION.md#cancel-interface)。2026-12-27 用户确认[兼容旧入口并支持唯一标识精确取消](../docs/tp/QWEN35_PROCESS_MIGRATION.md#cancel-interface-details)。服务端以 `X-Submission-ID` 交付本次 UUID，排队期间可选临时回执。按[图 21](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-cancel-target)让 A、B 先后使用同一外部 ID，核对 Python 服务匹配的提交与 C++ 收到的 UUID 一致。只有明确指向 B 的取消才能影响 B。

<a id="tp-04s3a"></a>

**TP-04S3a｜旧客户端取消与 HTTP 409**　从正式 DELETE 入口只传外部 ID。能唯一定位时按[异步受理](#tp-04s3b)处理。B 复用 A 的外部 ID 后，即使当前只有 B 活跃，无法区分两次提交时也应返回 409，提示补充唯一标识。核对引擎未收到取消事件且 B 继续生成。

<a id="tp-04s3b"></a>

**TP-04S3b｜异步受理取消与 HTTP 202**　分别取消排队和执行中的请求，核对 HTTP 202 仅表示已受理。对执行中请求延迟一张卡的资源归还确认，核对接口先返回，服务端仍按[异步收尾](#tp-04s1)跟踪到清理完成。

<a id="tp-04s3c"></a>

**TP-04S3c｜同一提交重复取消的幂等性**　对同一 UUID 并发提交取消，并在取消已受理、资源尚未归还时再次提交。核对请求未结束时均返回 202，按 UUID 只触发一次中止，不重复[归还资源](#tp-04s15)。结束后按[已结束记录](#tp-04s3d)判断。

<a id="tp-04s3d"></a>

**TP-04S3d｜已结束请求的 HTTP 200 响应**　分别让 A 正常结束和因取消结束。A 的结束记录仍在时，携带 A 的唯一标识发起迟到取消，核对返回 200 并说明已结束，未改写[原结束原因](#tp-04aa1)。若 B 已复用同一外部 ID，核对 B 未受影响。

<a id="tp-04s3e"></a>

**TP-04S3e｜找不到提交记录的 HTTP 404 响应**　覆盖不存在的请求和 A 的结束记录已清理两种情况。使用 A 的旧标识且不能匹配任何记录时，核对返回 404，不向复用外部 ID 的 B 转发取消。仅提供有歧义的外部 ID 时按 [TP-04S3a](#tp-04s3a) 验证。

<a id="tp-04s3f"></a>

**TP-04S3f｜单次提交取消**　2026-12-28 本机回环通过[正式 HTTP 入口](../tools/weaveinfer/qwen3_process_server.py)收发临时回执、最终 JSON、SSE 和取消响应。执行端阻塞时四个并发取消只置位一次。完成记录被淘汰后旧标识返回 404，同名活动项仍要求精确标识。历史索引失效时拒绝猜测。证据 `20261228T044001Z_http_cancellation_bf54a3b7`。另在[时限回归](../test/distributed/run_request_deadline.py)核对模拟协调器收到的 UUID。

<a id="tp-04s3g"></a>

**TP-04S3g｜原接口兼容**　2026-12-28 复跑[普通聊天](../test/distributed/test_qwen3_http.py)及[流式聊天](../test/distributed/test_qwen3_stream.py)的回环用例。证据 `20261228T044016Z_legacyCancelFinal_static_60900471`。真实 C++ 协调器、设备清理和跨副本身份传递另行验证。

<a id="tp-04s4"></a>

**TP-04S4｜请求级故障隔离**　按内部 UUID 对照 A 和其他请求的调度记录。取消、断连、请求超时后停止 A 的新计算，参数非法时仅拒绝 A。独占资源明确分配失败时核对等待或终止路径，结果不明时遵循[资源隔离规则](#tp-04ab1)。普通取消不得终止 Worker。

<a id="tp-04s4a"></a>

**TP-04S4a｜逐卡合成证据**　2026-12-28 后台记录 `20261228T081420Z_begin_rejection_1e0cf5ee`，退出码 0。单卡、四卡正常拒绝与 14 种不可作为拒绝处理的组合，见[独立检查](../test/distributed/run_begin_rejection.py)。未运行 C++ 或设备。

<a id="tp-04s4b"></a>

**TP-04S4b｜主机协议**　通过[正式编解码](../src/distributed/executor_failure.h)复核 16 种组合。即使某卡报告已知零占用，混入资源证据的拒绝也不能作为无分配回执。全组缺任一卡、混入终止错误或成功帧、错代、重试恢复和临时资源不足都不满足条件。

<a id="tp-04s4c"></a>

**TP-04S4c｜主机调度**　[主机检查器](../test/distributed/begin_rejection_check.cpp)以合成回执驱动正式生成会话。检查独立调用、同步轮次、异步等待、取消先裁决及取消与错误同时出现。B 未获分配时只交付一次，A、C 使用原预算，B 不执行计算或归还。

<a id="tp-04s4d"></a>

**TP-04S4d｜真实进程续算**　[实施计划 7.58](../docs/tp/IMPLEMENTATION_PLAN.md#begin-rejection)分别下发重复请求和越界输入，核对所有 Worker 的原进程号和原请求位置，续算后对照真实采样与完整词表并正常归还。未注册模型独立按 [TP-04B6](#tp-04b6) 核对。

<a id="tp-04s4e"></a>

**TP-04S4e｜槽位忙碌的合成证据**　2026-12-28 后台记录 `20261228T085649Z_begin_rejection_c00f3d72`，退出码 0。[合成检查](../test/distributed/run_begin_rejection.py)在原 16 项基础上加入四卡一致确认无空槽，普通资源不足仍不允许按未执行处理。

<a id="tp-04s4f"></a>

**TP-04S4f｜连续调度暂缓**　[C++ 主机检查](../test/distributed/begin_rejection_check.cpp)覆盖逐卡协议、原请求继续执行、无空转、归还后按首次顺序准入、等待回执期间与恢复排队后取消，以及没有可归还来源的组级异常。见[第 7.62 节](../docs/tp/IMPLEMENTATION_PLAN.md#initial-slots)。

<a id="tp-04s4g"></a>

**TP-04S4g｜单卡槽位复用**　[设备用例](../test/distributed/begin_rejection_check.cpp)令 A 占用唯一槽位，确认 B 未分配，核对 A 的位置和下一步采样。A 归还后以原身份重新申请 B，检查实际采样和归还。

<a id="tp-04s4h"></a>

**TP-04S4h｜双卡槽位复用**　[同一设备入口](../test/distributed/run_begin_rejection.py)核对 TP2 两张卡的一致拒绝、原进程身份、旧请求进度和新旧请求实际采样，最后确认资源归还和工作进程退出。

<a id="tp-04s4i"></a>

**TP-04S4i｜独占分配失败的零占用证据**　后台 `20261229T050556Z_begin_allocation_32c992f5` 使用[独立模拟入口](../test/distributed/run_begin_allocation.py)。3 个有效组和 14 种否定证据，未执行主机或设备程序。

<a id="tp-04s4j"></a>

**TP-04S4j｜首次独占分配失败的主机协议**　[C++ 检查器](../test/distributed/begin_rejection_check.cpp)以真实完成句柄和二进制错误帧核对 17 种场景。明确检查缺少占用、仍有页或槽或字节、原生错误、错代、重算身份不符、异步完成、部分成功等均不可作为普通拒绝。

<a id="tp-04s4k"></a>

**TP-04S4k｜零占用拒绝后的请求调度**　沿用[同一主机入口](../test/distributed/run_begin_allocation.py)的 5 个 `drive_` 用例。直接生成、同步组批、异步组批、先取消和同次错误裁决分别核对结果、预算和释放顺序。

<a id="tp-04s4l"></a>

**TP-04S4l｜稠密模型私有描述符失败后复用**　设备模式在开启索引诊断时逐卡设定第 2 次领取后模拟主机分配异常。核对原进程、首请求进度、两个采样结果和新请求的槽位领取与归还。证据不能外推到设备写入后或混合成功的请求。

<a id="tp-04s4m"></a>

**TP-04S4m｜MoE 本卡登记失败时撤回槽位**　[MoE 执行器](../src/distributed/qwen35_moe_executor.cpp)在登记未发布时只删除本次插入的映射，释放实际取得的句柄。归还不明时隔离。回滚后复核槽表和保留请求的所有句柄，见[单卡](#tp-04s4s)与[专家组](#tp-04s4t)。

<a id="tp-04s4n"></a>

**TP-04S4n｜双卡定向归还的模拟协议**　后台 `20261229T051629Z_begin_partial_d6e195b5` 使用[协议对端](../test/distributed/batch_peer_worker.py)模拟两张卡。首次运行发现测试拒绝帧整数个数错误，修正后全量重跑，未使用 C++ 进程组或 GPU。

<a id="tp-04s4o"></a>

**TP-04S4o｜普通 TP 首次申请部分成功的通信回滚**　使用[独立入口](../test/distributed/run_begin_partial.py)和正式 C++ 通信线程，核对首次申请的成功卡独自收到归还，进行中回执不提前结束，未决补发不影响后续心跳。身份冲突、非零占用、无效槽位和词表不匹配必须隔离。

<a id="tp-04s4p"></a>

**TP-04S4p｜首次申请回滚后的调度与取消**　同一入口另有 4 个 `rollback_` 主机用例，覆盖直接生成、连续调度、提前取消和同次错误。核对申请撤销与实际归还分别记账，禁止重发清理、重复增加容量或错误覆盖先前终止原因。

<a id="tp-04s4q"></a>

**TP-04S4q｜稠密模型部分成功后复用槽位**　在保持原请求 A 活动时，B 的第二次槽位领取在 TP2 的卡 0 或 TP4 的卡 1、3 失败。C 应在 A 归还前使用新空位，A 继续成功解码。只覆盖无前缀初次准入。

<a id="tp-04s4r"></a>

**TP-04S4r｜MoE 登记回滚的模拟判读**　后台 `20261229T052200Z_qwen35_moe_registration_90d3b711` 检查 8 份有效证据和 12 份异常证据。首次运行有用例目录与后台 PID 记录重名，修正后全量重跑。只验证 [Python 判读](../test/distributed/run_qwen35_moe_registration.py)。

<a id="tp-04s4s"></a>

**TP-04S4s｜MoE 单卡登记前后故障**　以[正式进程入口](../test/distributed/expert_group_check.cpp)在已完成 Prefill 的 A 旁分别注入写入活动表前、写入后且成功回执生成前的登记失败。确认 B 无占用、C 可立即占用和归还，A 后续生成逐请求比较。

<a id="tp-04s4t"></a>

**TP-04S4t｜MoE 专家组归属卡登记回滚**　沿用单卡入口，检查 EP2 各卡和 EP4 的卡 3。所有参与卡保持 PID、原有进度和独立页占用，B 不能残留绑定，C 在其目标卡复用，A 等原有请求完成后统一卸载。

<a id="tp-04s4u"></a>

**TP-04S4u｜前缀申请部分失败的协议模拟**　2026-12-29 [Python 协议对端](../test/distributed/batch_peer_worker.py)由两侧分别持有槽位，核对 8 种初始与终结帧组合。记录 `20261229T053039Z_prefix_participation_a87a1d2a`，退出码 0。仅覆盖模拟帧，不含 C++ 进程组和设备。

<a id="tp-04s4v"></a>

**TP-04S4v｜前缀协商次数及空候选**　[C++ 主机检查](../test/distributed/begin_rejection_check.cpp)在加载实例内核对拒绝、正常、重复、错误宽度、非空交集、遗漏、通信失败与跳过八种路径。

<a id="tp-04s4w"></a>

**TP-04S4w｜带前缀的定向归还与容量核对**　用正式通信线程驱动两张模拟卡，确认归还前后同卡的直接可用页与安全可用页均未改变。回执不完整时不能报告已收回。

<a id="tp-04s4x"></a>

**TP-04S4x｜TP2、TP4 混合拒绝后的快照复用**　[Python 专项](../test/distributed/run_prefix_participation.py)核对真实稠密模型逐卡候选、交集及恢复位置。注入只作用于第三次申请，须保持原进程和存活请求的计算进度。

<a id="tp-04s4y"></a>

**TP-04S4y｜重入或缩短前缀时的申请失败**　覆盖首次申请、抢占重入、缩短重试、延迟结果、主机分配失败、原生设备错误、组故障和求交后错误。[检查器](../test/distributed/begin_rejection_check.cpp)使用公共完成句柄、固定宽度主机标记及计数回调。模拟协议回归未执行新增的 C++ 用例。

<a id="tp-04s4z"></a>

**TP-04S4z｜多卡重入拒绝后的通信退出**　等待真实多卡故障注入，核对各卡进入同一轮集合通信的次数、错误归属、前缀领取与进程组退出。旧代已归还和新代已完成恢复分别核实，不能沿用首次申请的零占用证明。

<a id="tp-04s5"></a>

**TP-04S5｜在途批次中取消单个请求**　以[图 22](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-fault-scope)为例，在 A、B、C 的批次已经提交后取消 A。核对各卡安全完成本轮共享计算与集合通信，丢弃 A 的迟到生成结果，仍处理 A 的回收确认，检查 B、C 输出及后续调度。

[多卡取消检查](../docs/tp/IMPLEMENTATION_PLAN.md#tp-cancel-row)覆盖 TP2 三个取消位置和 TP4 中间行。第二轮已提交时取消，在整组确认前不退页，根卡实际采样须含取消行的第二步。其余两条请求各自与同组独立生成结果比较。检查器从控制线程的等待回调交付取消，不据此认定 HTTP 取消链路已验收。

<a id="tp-04s5a"></a>

**TP-04S5a｜证据判定**　后台记录 20261228T104832Z_tp_cancel_fa525a17。合成首轮三行 Prefill、第二轮三行 Decode 与后两轮双行 Decode，核对交付、逐卡证据、同伴序列及采样文件的异常判定。未调用原生程序。

<a id="tp-04s5b"></a>

**TP-04S5b｜主机控制流**　使用 --tp-cancel-only 和已有检查器，确保等待中发生取消后仍核实实际占页与各卡归还。两个损坏回执用例专门破坏末行，即使前两行有效，也不得在整批通过检查前交付其第二步。

<a id="tp-04s6"></a>

**TP-04S6｜批次级故障隔离**　在共享资源、通信和设备均可靠时，核对故障批次的不可信结果没有用于采样，其他独立批次仍正常生成。若故障影响共享状态，应按实际依赖扩大隔离范围。

[首个隔离场景](../docs/tp/IMPLEMENTATION_PLAN.md#batch-sample-failure)限定在无共享前缀的独立多请求批次。设备已同步且所有参与卡对非有限分数的位置、逐行身份与实际页数证据一致，才允许保留该组。需以真实模型核对同组后续请求的输出、原进程存活和资源可复用，不能用协议样例代替。

<a id="tp-04s6a"></a>

**TP-04S6a｜故障帧判定**　2026-12-28 后台 --batch-isolation-only --fixtures-only，记录 20261228T110114Z_batch_isolation_a3d13f1b。每张卡保存原始帧，中间 Prefill 无采样位置，跨页 Decode 仍计入实际占用。

<a id="tp-04s6b"></a>

**TP-04S6b｜主机路径**　C++ 检查器用可控采样回调和逐卡消息核对首、中、末个采样行失效。要求已生成的本批结果不可读，故障批内两项归还后第三个请求才可进入原有两个槽位之一，丢失末卡凭据时不得按正常归还处理。

<a id="tp-04s6c"></a>

**TP-04S6c｜采样证据判定**　2026-12-28 后台 --sample-failure-only --fixtures-only 记录 20261228T110746Z_sample_failure_7eed9e4c。18 组合法记录、12 组证据变异，按分片和结果文件校验，不运行设备采样。

<a id="tp-04s6d"></a>

**TP-04S6d｜设备采样与复用**　[专项入口](../test/distributed/run_sample_failure.py)在两种采样策略下验证三个词表宽度。检查每张卡得到相同的拒绝信号，后续独立请求有正确的抽样位置和有效 ID。正常样本精确比较固定参数的算子结果，非法分数按原始字节检查。

<a id="tp-04s7"></a>

**TP-04S7｜Worker 崩溃时停止受影响 TP 组**　对照[工作进程管理](#tp-04m)检查任一卡进程退出后，受影响的 TP 组停止接单及新计算，未使用部分卡的返回结果继续推理，故障组进入回收流程。

<a id="tp-04s7a"></a>

**TP-04S7a｜对端协议与退出行为**　[Python 双进程模拟](../test/distributed/run_batch_peer.py)在一侧已回执后再放行另一侧，分别验证正常、提前退出、正文缺一字节、设备或通信错误帧、混合回执与旧序号。证据 `20261228T111406Z_batch_peer_d6083da1`，仅覆盖模拟对端。

<a id="tp-04s7b"></a>

**TP-04S7b｜正式进程组隔离**　[C++ 主机检查器](../test/distributed/batch_peer_check.cpp)使用同一组对端和正式的异步批次入口，核对在途批次与排队批次各自结果、拒绝新工作、唤醒调度器和回收全部子进程。详见[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#batch-peer-failure)。

<a id="tp-04s8"></a>

**TP-04S8｜NCCL 故障时中止受影响的通信**　2026-12-26 用户确认[第 10.4 节的故障处理分工](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-collectives)。在集合通信失败时核对可响应 Worker 的故障上报、协调器对受影响通信组的中止安排及各参与卡的中止记录，确认没有使用未完成的归约结果或继续等待失效的参与卡。资源无法核实时按[异常回收规则](#tp-04ab1)隔离，健康副本继续服务见 [TP-04S10](#tp-04s10)。

<a id="tp-04s8a"></a>

**TP-04S8a｜通信故障优先于局部采样故障**　[主机检查器](../test/distributed/batch_peer_check.cpp)经正式批次完成入口注入检查异常。确认前向异常阻止采样，采样后通信异常阻止整批回填，包括收到非有限分数标记的情况。控制组逐行核对 Token、位置和占用。详见[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#batch-collective-check)，真实通信故障另验。

<a id="tp-04s8b"></a>

**TP-04S8b｜退出证据判定**　模拟协调器以受测子进程的实际退出状态生成记录。[空闲及独立副本](../test/distributed/run_worker_recovery.py)的三个模拟用例见 `20261228T112715Z_worker_recovery_179ab5c8`。[在途故障](../test/distributed/run_inflight_recovery.py)的四个模拟用例及十二个非法记录用例见 `20261228T112715Z_inflight_recovery_10a7526c`。只验证日志判定逻辑。

<a id="tp-04s8c"></a>

**TP-04S8c｜主机回收快照**　[主机专项](../test/distributed/batch_peer_check.cpp)在正式进程组停止后核对逐卡身份、超时与原始退出状态，进程主动以 23 退出时不能被协调器补发信号覆盖。见[强制回收记录](../docs/tp/IMPLEMENTATION_PLAN.md#forced-worker-stops)。

<a id="tp-04s8d"></a>

**TP-04S8d｜设备退出记录**　使用正式服务入口的 Worker 恢复及在途重建专项核实旧成员的逐卡退出原因和新组生成。真实设备进程退出与 NCCL 故障注入分开验证，进程退出不能证明显存已经可以复用。

<a id="tp-04s9"></a>

**TP-04S9｜不可恢复的 CUDA 上下文故障**　核对失效上下文不再用于新任务，隔离并重建受影响的组。按[全组就绪条件](#tp-04m1)核对恢复服务的时点。

<a id="tp-04s9a"></a>

**TP-04S9a｜原始设备错误与收尾状态**　[主机专项](../test/distributed/batch_peer_check.cpp)模拟设备和通信错误、清理成功或失败、普通文本诊断及加载错误，将结果按正式协议编码后再解码。核对分类、原生码、失败请求代次及旧代拒绝，见[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#worker-device-failure)。此项不包含真实 CUDA 上下文故障。

<a id="tp-04s10"></a>

**TP-04S10｜健康独立副本持续服务**　使用没有共享故障依赖的两个副本。分别在一个副本发生 [Worker 组故障](../docs/tp/QWEN35_PROCESS_MIGRATION.md#worker-group-recovery)和[协调进程崩溃](../docs/tp/QWEN35_PROCESS_MIGRATION.md#coordinator-recovery)时，核对另一副本的进程身份、接单和生成结果，确认它无需重启或等待故障副本恢复。

<a id="tp-04s10a"></a>

**TP-04S10a｜普通 DP 故障隔离和请求去向**　2026-12-28 的 `20261228T045749Z_dp_isolation_4e2292de` 使用独立模拟进程和本机套接字，检查 TP2 组回收、三种路由、撤销和超时、JSON 与 SSE 中断、断连时仍存活的进程、全部失联与正常停服。核对实际生成内容、调度身份和原生模拟端接收次数。没有验证 GPU 资源归还。

<a id="tp-04s10b"></a>

**TP-04S10b｜普通 DP 故障改造兼容性**　2026-12-28 的 `20261228T045749Z` 至 `20261228T045750Z` 后台报告覆盖身份、HTTP 取消、准入、时限和三组既有 DP 测试，核对副本选择、停止和队列记账。按模拟范围记录，原生验收单列。

<a id="tp-04s11"></a>

**TP-04S11｜事件传递与中止协调**　2026-12-24 用户确认[事件传递与中止协调的职责](../docs/tp/QWEN35_PROCESS_MIGRATION.md#stop-coordination)。按[图 23](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-stop-coordination)追踪同一请求。Python 服务入口转发取消和断连，超时检测模块报告请求超时，推理协调器报告 Worker 故障。核对只有生命周期管理模块裁决并修改公共状态，调度器停止选取相关请求，协调器停止下发相应的新计算并通知相关 Worker。Worker 独立安全停止、回收资源并异步反馈。普通取消不增加全局同步屏障，无需强制中断每个 CUDA 算子。通信故障时由协调器组织受影响的参与方中止通信。分别按[同批取消](#tp-04s5)、[进程崩溃](#tp-04s7)、[通信故障](#tp-04s8)及[资源状态未知](#tp-04ab1)的范围验证处理结果。

<a id="tp-04s11a"></a>

**TP-04S11a｜同次唤醒与先后到达的结束事件**　[控制线程处理](../docs/tp/IMPLEMENTATION_PLAN.md#worker-stop-order)分别覆盖已启用和未启用重建。首轮已有输出，第二轮推迟原事务异常，检查故障同取消或超时一起到达、三者同到、取消或超时先确认、关闭重建共六条路径。等待请求须正常到期，故障请求不得额外交付或重算。2026-12-28 的 20261228T114139Z_tp_cancel_0142f5e4 只复查原 32 个 Python 模拟用例，未执行本项主机检查。

<a id="tp-04s12"></a>

**TP-04S12｜资源所有权与最终回收责任**　2026-12-24 用户确认[七条资源所有权原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#resource-ownership)。按资源逐项核对最终回收主体和使用者。公共管理器管理公共资源，模型执行器管理模型特有资源，各 GPU Worker 独立管理本卡物理资源，生命周期管理模块核对回收反馈。连续处理两个请求时，核对首个请求结束后模型权重仍可供下一个请求使用。

<a id="tp-04s12a"></a>

**TP-04S12a｜上下文与回执归属**　[本卡所有权核对](../docs/tp/IMPLEMENTATION_PLAN.md#worker-resource-owner)使用活动表和回执索引，检查非法初始化及错误的归还清单不能改变原持有者。正常跨池同号、同池冲突、前缀重试碰撞、引用自身共四项，归还清单六项。2026-12-28 的 20261228T114650Z_release_history_eebd930d 仅复查 10 个 Python 合成记录，未运行新增原生检查。

<a id="tp-04s13"></a>

**TP-04S13｜请求独占资源归还**　按[图 79](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-resource-ownership)跟踪 A 的独占页 P。确认最后一次相关设备访问结束后才归还，核对同一次分配只入池一次。P 已供 C 使用时再次收到 A 的归还消息，C 的使用权应保持不变。抢占后同一请求重新分配的情况另见[资源代次](#tp-04ab2)。

<a id="tp-04s14"></a>

**TP-04S14｜请求共享引用解除**　按[图 79](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-resource-ownership)跟踪 A、B 共同使用的前缀页 S。A 解除引用后，页 S 的请求引用数由 2 降为 1。重复处理 A 的归还消息后引用数仍为 1，B 的读取和生成结果应保持正确。全部请求解除引用后，缓存管理器可按缓存策略继续持有该页。

<a id="tp-04s14a"></a>

**TP-04S14a｜逐卡归还证据判定**　2026-12-28 的 20261228T115255Z_page_ownership_5acdf2c6 用[独立合成记录](../test/distributed/run_page_ownership.py)核对三个正常组规模和十七个损坏场景。各卡物理编号允许不同。此项不涉及设备计算、真实页池或实际 IPC。

<a id="tp-04s14b"></a>

**TP-04S14b｜页复用与同伴续算**　[设备检查](../docs/tp/IMPLEMENTATION_PLAN.md#page-ownership-replay)扩展[按代次查询](#tp-04l3p4)。逐卡证实 A、B 共有同一只读页，C 领取 A 刚归还的尾页。重发 A 的收尾命令后，每张卡仍持有 B 和 C 的正确使用权，B 结束时最后一个活动引用解除，后续请求仍能命中。B、C 分别与单独运行的两步自由生成比对，不能以某一条通过代替另一条。

<a id="tp-04s15"></a>

**TP-04S15｜资源归还确认与重复回收防护**　2026-12-24 用户确认[全项目统一采用幂等资源回收机制](../docs/tp/QWEN35_PROCESS_MIGRATION.md#release-idempotency)。按[图 80](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-release-retry)核对同一请求 UUID、Worker、资源代次下的具体使用权或引用。回收中重试不重复启动，已归还后重试只补发确认。检查[独占页](#tp-04s13)只入池一次、[共享引用](#tp-04s14)只扣减一次。重复确认不得代替其他卡的确认，[旧代次](#tp-04ab2)的消息不得改变新分配。无法核实时按[异常回收规则](#tp-04ab1)隔离。其他卡仍可推进[独立任务](#tp-04s1)，不得增加跨卡同步屏障。

[上下文回执契约](../docs/tp/IMPLEMENTATION_PLAN.md#context-receipt)以两个并存请求核对本卡的资源池、上下文编号和资源代次。重复或旧代次确认不得移除新分配，归还明细不符时不得撤销活动索引。此处不替代设备释放与通信重试验收。

<a id="tp-04s16"></a>

**TP-04S16｜公共请求对象销毁**　2026-12-24 用户确认[请求对象和回收记录分别管理](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-retention)。分别延迟最后一张卡的归还确认、结果移交和最后一个回调解除引用，核对任一条件未满足时对象仍有效。条件全部满足后及时销毁，即使 Worker 仍保留回收记录也不延长请求对象的生命周期。

<a id="tp-04s16a"></a>

**TP-04S16a｜主机终态交付**　使用[主机检查](../docs/tp/IMPLEMENTATION_PLAN.md#tp-request-delivery)分别测同步成功、输出异常、准入前取消，连续批处理长度、EOS、输出异常、排队超时、带回调及无回调取消、两种交付异常和末卡归还证据缺失。核对实际 Token、原因、回调和归还次数。禁止将 Python 会话模拟检查替代这项验收。

<a id="tp-04s17"></a>

**TP-04S17｜本卡回收记录保留与清理**　2026-12-24 用户确认各 Worker 有限期保留已完成的轻量级记录，后台异步清理。2026-12-26 用户确认保留期须覆盖整个[重试窗口](#tp-04q9)及在途消息处理时间。按[图 25](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-request-retention)核对 A 的请求对象销毁后，保留期内重试只重发确认，保留期届满但仍有在途操作使用记录时推迟清理。记录清理后，若独占页 P 已分给 C，核对 A 的迟到指令不能归还 C 的页。无法确认时按[异常回收规则](#tp-04ab1)处理，不能因记录过期解除隔离。核对清理期间无关推理任务和其他卡可独立推进。

<a id="tp-04s17a"></a>

**TP-04S17a｜回执报告判定**　2026-12-28 本地后台目录 `20261228T035901Z_release_history_ce46db69`，退出码 0。3 份合法记录和 7 份错误报告，检查提前失效、超期、时间缺失或类型错误、错误路径、失败状态和未知用例。明细见 JSON、CSV、Markdown 与 XLSX。

<a id="tp-04s17b"></a>

**TP-04S17b｜本卡回执索引**　按[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#tp-release-history)运行主机检查，核对原始回执、非法身份、跨代、两卡同键、空闲到期、在途借用、卸载重载、退出、上下文换主和新代次。活动表核销走 Worker 正式路径，设备物理页仍由 TP-04S17 验证。

<a id="tp-04s17c"></a>

**TP-04S17c｜候选保留期**　独立记录 60 秒候选值的实际单调时钟耗时，30 秒读回后要求在第 60 秒起的 3 秒观测窗口内确认回执自动移除。该窗口为主机测试容差，不修改控制协议的重试时限。

<a id="tp-04s18"></a>

**TP-04S18｜模型特有资源的分配**　2026-12-24 用户确认[第 13.3 节的六条分配原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-resource-allocation)。按[图 81](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-model-resource-allocation)核对各卡公共缓存管理器分配 KV 页、Qwen3.5 执行器从专用池取得卷积历史和递归状态槽位。执行器可直接申请本卡显存。公共框架只需了解需求、可用容量和分配结果。延迟一张卡分配时，核对其他卡仍能推进满足依赖的本地计算，遵守[最小必要同步原则](#tp-04ac)。

<a id="tp-04s18a"></a>

**TP-04S18a｜槽号与占用证据**　后台 --page-ownership-only --fixtures-only 在 20261228T120226Z_page_ownership_e0276f2a 复核 34 个模拟用例。按卡独立判断两槽占用，拒绝错误代次、错槽、重复记录、越界、进度或归还后占用错误。

<a id="tp-04s18b"></a>

**TP-04S18b｜双槽交替**　--request-references-only 的三个设备场景复用[双槽流程](../docs/tp/IMPLEMENTATION_PLAN.md#dense-state-slots)。请求 B 持续占用一槽，C 领取 A 归还的槽。重发 A 的归还后 B、C 继续生成，与独立对照逐请求比较。每次正式归还需要唯一的本卡槽位记录。

<a id="tp-04s19"></a>

**TP-04S19｜模型特有资源分配失败时的回滚**　2026-12-24 用户确认执行器负责安全回滚本次部分分配并上报。按[图 81 的失败场景](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-model-resource-allocation)，在取得卷积历史槽位后使递归状态槽位申请失败。核对失败通知和回滚结果，确认停止访问后只归还本次新增的槽位，既有分配和其他请求的资源保持不变。若结果无法核实，按[异常回收规则](#tp-04ab1)隔离，禁止重复归还。

<a id="tp-04s19a"></a>

**TP-04S19a｜回滚记录判定**　后台 --tp-retry-only --fixtures-only 在 20261228T103310Z_qwen35_tp_retry_2f1ade5d 核对 23 份合成记录。其中新增首卡、另一张卡及两卡同时回滚三项，另有缺失证据、错误页数及错误私有缓冲数三项。

<a id="tp-04s19b"></a>

**TP-04S19b｜显存前缀撤销**　通过 --tp-retry-only 的三个新增 TP2 设备场景，在第一份卷积历史成功后注入递归分配不足。核对撤销记录、缩短或冷启动的真实续算位置与生成三级比较，另验真实显存不足。禁止把合成记录算作设备成功。

<a id="tp-04s19c"></a>

**TP-04S19c｜主机回载撤销**　主机目录命中且已领取目标页时，递归缓冲不足不能发起加载。核对只撤销新申请的状态、只退还该请求已领页，其他请求的共享引用及主机源仍有效。

<a id="tp-04s19d"></a>

**TP-04S19d｜CPU 回载前失败证据**　后台 --host-rollback-only --fixtures-only 初次合成记录多写了上下文号，修正后复跑 20261228T103747Z_host_rollback_ec6cb589。5 项有效记录和 14 项损坏记录，检查了两卡路径不同、整段或部分回载及仅恢复模型状态等情形。未进行真实传输。

<a id="tp-04s20"></a>

**TP-04S20｜模型特有资源的回收通知**　2026-12-24 用户确认 [GPU Worker 直接调用本卡 C++ 执行器的 `EndRequest`](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-release-notification)。对照[图 82](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-model-release-notification)，核对协调器通过跨进程指令通知相关 Worker，随后 Worker 在同一进程内传入内部请求 UUID、资源代次和结束原因，无需为本卡通知新增进程通信、队列或线程。取消时若设备仍在访问递归状态，核对通知发出后槽位仍受保护。重复通知和旧代次通知沿用[幂等回收规则](#tp-04s15)。本项只核对通知路径，结果反馈见 [TP-04S21](#tp-04s21)。

<a id="tp-04s21"></a>

**TP-04S21｜模型执行器的回收结果反馈**　2026-12-24 用户确认[执行器立即返回当前回收结果](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-release-feedback)。分别核对当场完成、仍有在途访问、清理异常三个场景。失败时核对上报原因，安全性无法确认时按[异常回收规则](#tp-04ab1)隔离。执行器已归还槽位但请求仍持有 KV 页引用时，Worker 不得报告本卡回收完成。三种反馈沿用[已有资源状态](#tp-04u)，由生命周期管理模块核对本卡全部归还情况后更新公共状态。

<a id="tp-04s21a"></a>

**TP-04S21a｜完成句柄**　驱动[正式回收跟踪逻辑](../docs/tp/IMPLEMENTATION_PLAN.md#tp-release-progress)，确认未完成时两项活动记录仍在，成功时仅撤销目标项并保留原容量和引用计数，故障不得核销。

<a id="tp-04s22"></a>

**TP-04S22｜GPU Worker 跟踪未完成的回收**　2026-12-24 用户确认由 Worker 后续检查进行中的回收，不新增专用回收线程。按[图 83](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-model-release-feedback)延迟 A 的递归状态访问结束，核对 A 的槽位仍受保护，已具备执行条件的独立请求 B 可以推进。对照同一请求 UUID、Worker 和资源代次核实后续检查沿用[原回收记录](#tp-04s15)，没有重复启动回收。另核对无新请求到达时仍能跟踪到完成或失败。

<a id="tp-04s22a"></a>

**TP-04S22a｜增量接收**　[主机检查](../test/distributed/release_progress_check.cpp)用真实 Unix 流式连接驱动[正式接收函数](../docs/tp/IMPLEMENTATION_PLAN.md#tp-release-inbox)。三个分段场景收到原请求归还确认才补发另一请求查询的余段，校验完整指令、请求身份和后续心跳。另覆盖空闲完成、连续心跳、1 MiB 传输、超限头、半帧断连及句柄失败。长帧只检查传输完整性。

<a id="tp-04s22b"></a>

**TP-04S22b｜增量接收证据**　2026-12-28 后台目录 `20261228T041852Z_release_progress_2a5669a0`，退出码 0。26 份报告中原有 18 份见 [TP-04Q9f](#tp-04q9f)，新增 4 份合法和 4 份分别缺失或损坏字节数、确认、探测次数、故障原因的模拟证据。仅检查 Python 判定逻辑。

<a id="tp-04s23"></a>

**TP-04S23｜请求结束与前缀快照保留**　2026-12-24 用户确认[请求与缓存的生命周期独立](../docs/tp/QWEN35_PROCESS_MIGRATION.md#prefix-cache-ownership)。按[图 84](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-prefix-cache-ownership)核对 A 归还自己的使用权并解除自己的引用后，B 和缓存管理器仍能持有已保存的快照。各参与卡均满足[请求结束条件](../docs/tp/QWEN35_PROCESS_MIGRATION.md#resource-finish-gate)且其他清理完成时，A 可进入 `FINISHED`，无需等待 B 结束或缓存淘汰。

<a id="tp-04s24"></a>

**TP-04S24｜共享前缀快照只读**　2026-12-24 用户确认[共享前缀快照保持只读](../docs/tp/QWEN35_PROCESS_MIGRATION.md#prefix-cache-ownership)。从同一快照恢复两个请求并使用不同后缀，核对各自继续生成后，原前缀位置的 KV、卷积历史和递归状态不受任一请求的写入影响。具体存储方式见 [TP-04S26](#tp-04s26)。

<a id="tp-04s25"></a>

**TP-04S25｜前缀快照底层存储回收**　2026-12-24 用户确认[淘汰、解除全部引用和设备访问结束三个条件须同时满足](../docs/tp/QWEN35_PROCESS_MIGRATION.md#prefix-cache-ownership)。分别核对缓存管理器仍持有快照、条目已淘汰但 B 仍持有引用、所有引用已解除但仍有设备访问三种情形，均禁止提前复用存储。条件全部满足后按[本卡幂等回收规则](#tp-04s15)核对回收。

<a id="tp-04s26"></a>

**TP-04S26｜模型特有资源的缓存**　2026-12-24 用户确认[六项缓存设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-state-caching)，优先复用 Qwen3.5 线程后端的已有机制。[现状对照表](../docs/tp/QWEN35_PROCESS_MIGRATION.md#thread-prefix-cache-review)和[图 85](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-thread-prefix-cache)依据代码静态检查整理。既有[整模快照重访](#kv-20e6)和[独立停算与前缀续算](#kv-20e8)记录可供对照，进程后端仍需独立验证。

<a id="tp-04s26a"></a>

**TP-04S26A｜缓存管理职责**　2026-12-24 用户确认[第 13.5.1 节职责划分](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-roles)，2026-12-27 将[共同恢复位置的选择](#tp-04i)交给参与请求的 Worker。对照[图 86](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-cache-roles)核对本卡公共缓存管理器管理前缀索引、KV 页、引用、快照持有和淘汰，模型执行器生成、保存、校验和恢复模型特有状态，各 Worker 直接协商，推理协调器核对实际恢复长度与结果。沿用[资源所有权原则](#tp-04s12)。

<a id="tp-04s26b"></a>

**TP-04S26B｜缓存保存方式**　2026-12-24 用户确认[第 13.5.2 节沿用线程后端的前缀缓存保存方式](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-storage)。按[图 87](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-model-cache-storage)核对 B 命中 A 保存的前缀时，已有完整 KV 页增加引用，未写满的尾页不参与共享。卷积历史和递归状态在保存与恢复时分别复制，B 继续生成时应遵守[共享快照只读约束](#tp-04s24)。分层回载的数据搬运与本卡驻留页的共享分开核对。

<a id="tp-04s26b1"></a>

**TP-04S26B1｜线性状态的写时复制优化**　2026-12-24 用户同意把[写时复制](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-cow)列为后续性能优化候选方案。可对照[独立复制快照](#tp-04s26b)，分别考察卷积历史与递归状态在首次写入前能节省多少复制、额外占用多少显存，以及多请求写入时能否保持隔离。

<a id="tp-04s26c"></a>

**TP-04S26C｜快照间隔单位与页对齐**　2026-12-24 用户确认[优先按 Token 数描述和配置间隔，兼容按页配置](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-timing)。对照[图 88](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-snapshot-interval)和 [KV-14](#kv-14)，用不同页长核对实际间隔与整页校验。同日用户确认[四项保存规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-timing-rules)。下列各项分别记录验证范围，示例见[图 89](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-snapshot-timing)。

<a id="tp-04s26c1"></a>

**TP-04S26C1｜Prefill 定期保存**　对照[已有快照生成边界](#kv-14a)，比较分块大小变化、命中前缀后续算和单次跨过多个间隔时的快照位置及状态内容。已有 [MTP 分块差异](#kv-20e12)单独跟踪。

<a id="tp-04s26c2"></a>

**TP-04S26C2｜Prefill 结束时的快照**　每页 128 个 Token，显式间隔为 2048 个 Token。分别检查输入长度为 1024、4096、4608、4609 时的快照位置。1024 时无快照，后三种输入都只在 2048 和 4096 各保存一次。按页配置的首次快照例外单独核对。

<a id="tp-04s26c3"></a>

**TP-04S26C3｜Decode 期间的快照**　对照[快照生成与卸载入队解耦](#kv-14b)，在已计算 4608 个输入 Token 后，再计算 1536 个 Decode Token，核对累计到 6144 时保存第三份快照。刚采样但尚未写入 KV 的 Token 不计入长度。

<a id="tp-04s26c4"></a>

**TP-04S26C4｜间隔配置与默认值**　对照[现有参数语义](#kv-14)，评估新部署显式配置 2048 个 Token 时的快照复制开销、显存占用与前缀命中后重算量。另核对省略 Token 参数和显式指定页数时的兼容行为。

<a id="tp-04s26d"></a>

**TP-04S26D｜缓存一致性**　2026-12-24 用户确认[缓存一致性原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-consistency)。核对模型、相关配置、输入前缀、快照完成情况及各层状态是否匹配同一位置，启用 MTP 时一并校验所需状态。结合[共同恢复位置](#tp-04i)，核对单卡校验失败时各参与卡能否安全回退或从头计算。

<a id="tp-04s26e"></a>

**TP-04S26E｜缓存恢复机制**　2026-12-24 用户确认[部分恢复失败时先安全清理，再回退或重算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-restore)。对照[图 85](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-thread-prefix-cache)和[多卡共同启用约定](#tp-04w2)，核对已取得 KV 页引用但线性状态恢复失败时，能否解除本次新增的引用、清理请求私有状态并保留共享缓存。确认清理完成后再按[一致性原则](#tp-04s26d)尝试更短的共同前缀或从头计算。

<a id="tp-04s26f"></a>

**TP-04S26F｜缓存淘汰机制**　2026-12-24 用户确认[各卡独立淘汰并及时更新本卡索引](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-cache-eviction)。分别核对 KV 页或线性状态快照先被淘汰时，有完整有效副本的位置仍可命中，无法完整恢复的位置不再命中。对照[图 84](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-prefix-cache-ownership)核对已有引用和[底层存储回收条件](#tp-04s25)。多卡恢复沿用[共同恢复位置规则](#tp-04i)，无需其他卡同步淘汰。

<a id="tp-04s27"></a>

**TP-04S27｜模型计算工作区的并发复用**　2026-12-24 用户确认[工作区复用的七条原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-workspace)。按[图 90](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-model-workspace)核对 A、B 合批时共用一次批量计算的工作区，并发任务 C 的写入不影响该批次的输出。延迟区域 0 的最后一次 GPU 访问，确认任务 D 不能提前覆盖该区域。访问结束后，D 可在无其他依赖时复用区域 0，无需等待 C 或其他卡。

<a id="tp-04s27a"></a>

**TP-04S27a｜混排证据**　后台 --forward-completion-only --fixtures-only 在 20261228T120720Z_forward_completion_e4b76373 核对 25 份模拟记录，含 10 个工作区用例。缺失、多余、错误首行或复用标记均须拒绝。

<a id="tp-04s27b"></a>

**TP-04S27b｜区域持有者**　--forward-completion-only 的主机模式使用已有 C++ 产物。工作区用例覆盖串行复用、并发隔离、末段持有、输出别名、旧弱引用、最小匹配、空闲区回收、申请失败、各卡独立和预算边界。

<a id="tp-04s27c"></a>

**TP-04S27c｜设备复用**　--batch-only 设备模式在正式混排与独立对照基础上复核多行工作区。首次拼接后结束一个请求，下一次多行拼接时新请求已加入，仍应复用原存储并逐请求核对生成结果。

<a id="tp-04s28"></a>

**TP-04S28｜CUDA Graph 固定缓冲区的生命周期**　2026-12-24 用户确认[固定缓冲区的六条管理原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-buffers)。按[图 91](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-graph-buffers)核对同一张图连续服务请求 A、B 时地址保持稳定，输入更新后输出正确，并发回放不会相互覆盖。重新分配时，核对停止相关回放、确认在途访问结束、旧图失效和重新捕获的顺序。销毁图或卸载模型时，核对仍有其他使用者或在途访问的缓冲区不会提前释放。捕获与回放见[第 17.1 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-capture-replay)，动态批次适配见[第 17.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-batch-selection)。

<a id="tp-04t"></a>

**TP-04T｜全项目统一请求 ID**　2026-12-23 用户确认采用[双层请求 ID](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-id)。保留客户端可指定的外部 ID。入口在校验后、选择副本和入队前独立生成一次 128 位 UUID v4，C++ 内部以 16 字节二进制保存。沿正式入口对照调度、推理、取消、异常和清理日志，核对各进程对同一请求使用相同 UUID，且与会话 ID、指令序号和资源槽位分开管理。复用已结束请求的外部 ID 再次提交，核对新 UUID 与原 UUID 不同，迟到的取消消息不会影响新请求。跨进程编码见 [TP-04Q](#tp-04q)。

<a id="tp-04ta"></a>

**TP-04Ta｜普通 DP 提交身份**　2026-12-28 [身份用例](../test/distributed/run_dp_identity.py)通过正式工厂选择两副本、生成和取消，模拟进程记录命令序号及 UUID。覆盖三种路由、直接请求、流、HTTP 入口、排队撤销和凭据冲突。证据 `20261228T044643Z_dp_identity_cec74a04`。旧版数据报取消和真实 Worker 的跨进程验证仍属 [TP-04T](#tp-04t)。

<a id="tp-04tb"></a>

**TP-04Tb｜普通 DP 选卡兼容**　2026-12-28 按[路由约定](../docs/dp/README.md)核对已登记的预约与执行位。修复持有前缀的忙卡阻塞空闲卡的问题。修正配置回归误写命令行私有字段的测试输入，保留生产入口的拒绝规则。后台复跑副本池 24、策略 15、负载 12 个测试方法，分别见 `20261228T044643Z_dpModelFinal_static_658de82b`、`20261228T044642Z_dpRouteFinal_static_aa02c619`、`20261228T044642Z_dpLoadFinal_static_08d8c92d`。此轮只验证当时版本的兼容性。

<a id="tp-04u"></a>

**TP-04U｜全项目统一请求状态定义**　2026-12-23 用户确认由 C++ 请求生命周期管理模块[独立记录四个维度](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-state)。按同一内部 UUID 核对主状态、执行阶段、结束原因及每个参与执行的 GPU Worker 的资源回收状态。用解码取消且各卡进度不同的场景检查，确认能分别表达等待在途任务完成（`DRAINING`）、已停止访问（`QUIESCENT`）和已归还（`RELEASED`），并能识别状态未知（`UNKNOWN`）。状态转换与多卡回收规则由 [TP-04S](#tp-04s) 跟踪。

<a id="tp-04v"></a>

**TP-04V｜公共请求状态修改权限**　2026-12-23 用户确认[只有请求生命周期管理模块可以修改公共请求状态](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-state-authority)。沿正式推理入口核对调度、执行反馈、取消、异常和回收路径，确认四个维度的公共状态均由该模块更新。区分 Worker 维护的本卡计算状态与公共对象记录的各卡资源回收状态。线程分工另见 [TP-04L27b](#tp-04l27b)。

<a id="tp-04w"></a>

**TP-04W｜正式抢占与重新准入的主状态转换**　2026-12-23 用户确认[正式抢占后允许请求重新排队](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-preemption)。按同一内部 UUID 对照两种场景。仅跳过一轮的请求留在运行集合并保持 `RUNNING`。正式抢占的请求退回 `WAITING`，重新准入后回到 `RUNNING`。核对原请求 ID 和已生成 Token 保留，恢复后输出无重复、无遗漏。主状态由[请求生命周期管理模块](#tp-04v)更新。

<a id="tp-04w1"></a>

**TP-04W1｜抢占后重新准入时各卡独立准备与计算**　2026-12-24 用户确认[重新准入后的跨卡等待规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#readmission-sync)。对照[图 16](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-preemption-resources)检查原资源的保留或归还条件。重新准入后，在 TP4 中延迟 Worker 2 的资源准备，核对其余卡可独立申请显存、分配 KV Cache 和执行无跨卡依赖的回载。若已选定从头重算，核对本地输入和资源就绪的卡可先计算，直到遇到必要的数据依赖。恢复策略选择仍由 [TP-04X1](#tp-04x1) 跟踪。

<a id="tp-04w1a"></a>

**TP-04W1a｜四卡重算报告判定**　2026-12-29 新增 4 项进度缺失、错卡、重复和类型错误判读，记录 `20261229T041031Z_tp_recompute_9d64acfd`。2026-12-28 通过[后台入口](../test/distributed/launch_qwen35_process.sh)运行 `--tp-recompute-only --fixtures-only`。目录 `20261228T014005Z_tp_recompute_244a0c3a` 的 11 项有效报告和 17 项错误报告覆盖下发次序、首块位置数、尾块和生成步、取消、错误序号、同批归属和保护时机。详见[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#tp-recompute-first)。

<a id="tp-04w1b"></a>

**TP-04W1b｜四卡重算首块的实际下发顺序**　[主机检查器](../tools/src/tp_check.cpp)通过正式调度器和四对本地套接字延迟第 2 号连接。整段、同批、分块、整段取消、分块取消和回执过期分别核对末卡就绪前的计算进度、下发次数、历史长度、预算和输出。设备执行另由 [TP-04W1](#tp-04w1) 核对。

<a id="tp-04w1c"></a>

**TP-04W1c｜重算指令和完成进度的保护**　仍有前缀待协商、资源代次过期、首块起点非零、中间块请求采样时拒绝登记，通信层不得占用序号。另核对前三卡已就绪时保留在途计划，末卡确认后才可接受整组进度。

<a id="tp-04w2"></a>

**TP-04W2｜重新准入后多卡恢复状态的共同启用**　2026-12-24 用户确认[共同恢复的两个确认点](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-common-restore)。共同位置的选择见 [TP-04I](#tp-04i)。按[图 109](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-common-restore) 的 TP4 示例，四张卡选定位置 512 后分别回载和校验 KV Cache、卷积历史及递归状态。延迟一张卡的成功确认，核对其余卡可以推进无关计算，但不能使用该共同前缀。全部确认成功后，核对从第 513 个 Token 继续计算。任一卡恢复失败时，不得使用部分恢复结果。

<a id="tp-04w2a"></a>

**TP-04W2a｜四卡重新准入回执的报告判定**　2026-12-28 按[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#tp-restore-handoff)运行 `--deadline-only --fixtures-only`。目录 `20261228T011506Z_request_deadline_228c7e5b` 在 HTTP 取消用例关闭模拟进程时超时，无最终退出码。独立重跑目录 `20261228T012102Z_request_deadline_c3c9354c` 共 30 例，其中 20 项原有协议归 [TP-04L21i2](#tp-04l21i2)。本项单独核对 5 份符合预期的报告和 5 份错误报告。

<a id="tp-04w2b"></a>

**TP-04W2b｜四卡重新准入期间的事件交接与预算**　[主机检查器](../tools/src/tp_check.cpp)模拟抢占、恢复及四卡控制回执，沿公共生成会话检查恢复前后请求和预算。不得因结束事件提前释放名额、因回执迟到恢复已停止的请求，或让新到请求插入正在遍历的轮次。独立 GPU 计算仍归 [TP-04W2](#tp-04w2)。

<a id="tp-04w2c"></a>

**TP-04W2c｜四卡恢复期间的独立批次收发**　按[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#tp-restore-peers)使用四对本地套接字。最后一张卡确认初始化前，前三张卡须已收到独立任务且各自的进度已交接。恢复位置冲突时故意不发末卡计算结果，要求直接报告位置冲突。核对单次交付、取消时丢弃对应结果、恢复位置不一致或序号错误时不交付。GPU 实际执行与共同恢复验收归 [TP-04W2](#tp-04w2)。

<a id="tp-04w2d"></a>

**TP-04W2d｜四卡恢复重试与独立批次的报告判定**　2026-12-29 增加 5 项逐卡进度判读，记录 `20261229T041031Z_tp_retry_batch_52cefa78`。2026-12-28 的原始范围如下。[Python 报告检查](../test/distributed/run_tp_retry_batch.py)按 513 个输入位置和独立批次实际长度生成八组记录，另破坏十九项证据。后台记录目录 `20261228T023720Z_tp_retry_batch_9a1fad09`，仅用于核对判定器。

<a id="tp-04w2e"></a>

**TP-04W2e｜四卡恢复重试与独立批次的交接**　[主机检查器](../tools/src/tp_check.cpp)按[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#tp-retry-batch)通过四对套接字驱动正式调度及收发，逐项检查任务数、回复顺序、可用额度、输出和关闭。各次重试均不得再次交接已收到的计算进度。模拟 GPU 端回执，真实逐卡恢复见 [TP-04L18d3](#tp-04l18d3)。

<a id="tp-04x"></a>

**TP-04X｜请求抢占**　[第 8.6.4 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-preemption)分别跟踪[触发条件](#tp-04x2)、[抢占对象](#tp-04x3)和[抢占数量](#tp-04x4)。对照[进入评估](#tp-04l21m)和[正式抢占](#tp-04w)时的请求状态及资源变化。如何重新执行见 [TP-04X1](#tp-04x1)。

<a id="tp-04x1"></a>

**TP-04X1｜抢占后默认重算（Recompute）**　2026-12-24 用户要求单独讨论恢复策略，2026-12-27 确认进程后端首版采用[有效前缀复用与缺失部分重算](../docs/tp/QWEN35_PROCESS_MIGRATION.md#preemption-resume)。核对原 UUID、输入、已确认输出、生成与发送进度、采样和停止状态均保留。原资源按[安全归还规则](#tp-04x2a)处理，重新分配时核对[资源代次](#tp-04ab2)。

按[图 9a](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-preemption-recompute)准备 4096 个输入 Token，返回 200 个输出后抢占。各卡共同恢复 4096、2048 或 0 个位置时，生成第 201 个输出前分别处理 200、2248 或 4296 个位置。核对[重算预算](#tp-04l12f)与实际处理范围一致，已确认的 200 个输出不重新采样、不重发。另使一张卡的卷积历史或递归状态失效，按[恢复失败回退规则](#tp-04s26e)核对清理与重新匹配，禁止仅凭 KV 命中继续解码。

[单卡历史输入契约](../docs/tp/IMPLEMENTATION_PLAN.md#lifecycle-history)用 3 个提示词 Token 和 2 个已接受输出核对重入输入、步号与回执。首代兼容性、历史长度冲突及非法帧分别检查。主机协议用例不代替设备重算和客户端输出验收。

<a id="tp-04x1a"></a>

**TP-04X1a｜抢占时整请求换出换入（Swap）**　2026-12-27 用户确认将[整请求 Swap](../docs/tp/QWEN35_PROCESS_MIGRATION.md#preemption-swap)留作后续扩展。比较抢占时备份到 CPU、重新准入时回载完整推理状态与[重算](#tp-04x1)的代价。评估各卡恢复同一位置、下一步输入和位置校验及回载失败后的处理。命中已有分层缓存时的[前缀回载](#tp-04l18b)独立保留。

<a id="tp-04x1b"></a>

**TP-04X1b｜抢占重入的历史和恢复边界**　通过[前缀预算检查器](../test/distributed/prefix_budget_check.cpp)在 16 页容量下同时准入两个请求，第二个请求依靠正常抢占重新取得资源。主机使用正式逐卡协议编解码和模拟应答，不验证真实缓存内容。

<a id="tp-04x1c"></a>

**TP-04X1c｜稠密 TP2 抢占后逐卡回载**　对照[分层重入检查](../test/distributed/run_tier_reentry.py)记录两卡第一代的 8 个解除引用页、下一代的共同位置及每卡实际回载。每次收到输出时根据完整词表复核贪心选取，检查两次交付和最终记录一致。只覆盖稠密模型的主机层与显存层。

<a id="tp-04x1d"></a>

**TP-04X1d｜抢占重入报告判定器**　本地后台记录 `20261229T054922Z_tier_reentry_c77f7bd6` 的退出码为 0。四组主机、三组设备模拟证据和 24 个破坏记录的反例通过。未执行 C++ 检查器或 GPU 推理。

<a id="tp-04x2"></a>

**TP-04X2｜正式抢占的触发条件**　2026-12-25 用户确认进程后端采用[按需触发的被动抢占策略](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-preemption-trigger)。以[图 45](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-progress)的 1000 页场景核对各副本独立决策。具备安全暂停和恢复条件时，核对预计可回收的页能否补足至少一个保留请求在各页池的缺口。若仍有请求能推进，或缩小分块、正常归还、安全淘汰即可恢复执行，均不得正式抢占。仅剩一个运行中请求或只能归还无关页池的资源时，也不抢占。固定显存使用率、本轮 Token 预算耗尽或并发名额已满均不能单独触发抢占。

<a id="tp-04x2a"></a>

**TP-04X2a｜抢占前的安全暂停与恢复条件**　按[图 46](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-preemption-trigger)分别核对能否安全停止提交和保留恢复所需信息。只有不可恢复的候选请求时，不得正式抢占。对于可安全暂停的请求，延迟一张卡的回收确认，核对该卡未归还的页不会被提前复用。恢复方式由 [TP-04X1](#tp-04x1) 单独跟踪。

<a id="tp-04x2b"></a>

**TP-04X2b｜新请求到达时的抢占限制**　分别在默认 FCFS 和[优先级模式](#tp-04l7c)下让新请求在并发名额或空闲页不足时到达。令运行中的请求仍能推进，核对即使新请求优先级更高，也只参与等待队列的准入排序，运行中的请求不因此退回等待队列。

<a id="tp-04x3"></a>

**TP-04X3｜抢占候选范围**　2026-12-25 用户确认[第 8.6.4 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-preemption-selection)由各副本的 C++ 公共调度器先筛选候选，再按调度模式排序。分别让排序最靠前的请求无法安全暂停、无法恢复或只能归还无关页池的资源，核对该请求被排除。无安全有效的方案时，按[触发条件](#tp-04x2)不执行抢占。

<a id="tp-04x3a"></a>

**TP-04X3a｜FCFS 模式下的抢占顺序**　按[图 47](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-preemption-selection)让 A、B、C、D 依次准入，检查优先抢占 D。再保持入队先后不变，让 C 因[队首有限跳过](#tp-04l8a)晚于 D 准入，四个请求均符合候选条件时应优先抢占 C。

<a id="tp-04x3b"></a>

**TP-04X3b｜优先级模式下的抢占顺序**　沿用[图 47](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-preemption-selection) 的准入顺序，C 的优先级数值为 5，其他请求均为 0，核对优先抢占 C。高优先级请求到达时不主动抢占，见 [TP-04X2b](#tp-04x2b)。

<a id="tp-04x3c"></a>

**TP-04X3c｜同优先级候选的抢占顺序**　让 C、D 的优先级数值同为 5，A、B 均为 0。保持候选范围不变，D 晚于 C 准入时优先抢占 D。交换 C、D 的准入顺序后应优先抢占 C。

<a id="tp-04x4"></a>

**TP-04X4｜动态确定抢占数量**　2026-12-25 用户确认[第 8.6.4 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#kv-preemption-count)采用方案 C。按[图 48](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-preemption-count)的 FCFS 顺序先评估 D，再按需加入 C。D 可归还 4 页，C 可归还 8 页。剩余请求最少缺 1 页时只选 D，各缺 10 页时选 D、C。切换到[优先级模式](#tp-04x3b)后按该模式的候选顺序核对名单。

[抢占检查入口与边界](../docs/tp/IMPLEMENTATION_PLAN.md#tp-preemption-plan)将 18 项名单检查、4 项控制回执路径和 28 项报告模拟分开记录。主机侧使用小容量合成回执。实际卡上归还后的可用容量及输出按 [TP-04X4d](#tp-04x4d) 与 [TP-04X1](#tp-04x1) 复核。

<a id="tp-04x4a"></a>

**TP-04X4a｜逐卡逐池估算归还量**　让 D 与 C 共享一个物理页。只拟抢占 D 时，C 仍引用该页，预计归还量不含该页。加入 C 后，只有在其他引用也已解除且能安全归还时才计一次。对照不同卡、不同页池的同号页，核对各自独立计数。

<a id="tp-04x4b"></a>

**TP-04X4b｜停止增加抢占对象的条件**　按[图 48](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-kv-preemption-count)核对预计归还 12 页能满足一个剩余请求时就停止，不为同时满足两个请求而扩大名单。多卡场景下，若只够 A 在第一张卡和 B 在第二张卡的需求，两个请求都无法继续，应继续评估。名单中的请求不能用于证明剩余请求可推进。

<a id="tp-04x4c"></a>

**TP-04X4c｜放弃无效抢占方案**　分别覆盖候选耗尽仍不足，以及再选一个候选就会清空运行集合的情形。核对调度器放弃整个方案，不下发部分抢占，不改变请求状态或释放资源，转入[容量与异常排查](#tp-04l21n)。

<a id="tp-04x4d"></a>

**TP-04X4d｜抢占后的页复用**　对照拟抢占名单、[正式抢占](#tp-04w)和[实际归还](#tp-04l17c)的记录。以缺 10 页为例，评估 D 时不提前将 D 移出运行集合。正式抢占 D、C 后，若仅确认 D 归还 4 页且没有其他可用页，不能按预计的 12 页分配。两者归还均确认后按实际容量复核。

<a id="tp-04y"></a>

**TP-04Y｜请求主状态转换规则**　2026-12-23 用户整体确认[第 7.4 节的七种主状态转换及触发条件](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-state-transitions)，未列出的转换一律禁止。核对正常入队、准入、正式抢占、各阶段进入收尾及清理完成的路径。验证进入 `FINISHING` 后只能转到 `FINISHED`，且终态没有后续转换。抢占前后的请求连续性见 [TP-04W](#tp-04w)，抢占时机与请求选择见 [TP-04X](#tp-04x)，重新执行策略见 [TP-04X1](#tp-04x1)。

<a id="tp-04z"></a>

**TP-04Z｜执行阶段转换规则**　2026-12-23 用户确认[第 7.5 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#execution-phase-transitions)的初版规则。2026-12-24 用户采纳[阶段有效性约束](#tp-04z1)，取代初版中退出运行后等待计算停止再转到 `NONE` 的处理。按[图 9](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-phase-transitions)核对同一次 `RUNNING` 内的转换。首次执行或重算从 `NONE` 进入 `PREFILL`，预填充完成且需继续生成时进入 `DECODE`。完整恢复且可直接解码时允许 `NONE → DECODE`。禁止 `DECODE → PREFILL`。具体恢复策略见 [TP-04X1](#tp-04x1)。

[普通生成阶段检查](../docs/tp/IMPLEMENTATION_PLAN.md#lifecycle-phase)以提示词长度划分预填充和解码。核对末块未完成、首个采样尚未接受、只恢复部分前缀时均不得提前解码。提前登记计划不能代替实际执行条件。

<a id="tp-04z1"></a>

**TP-04Z1｜主状态与执行阶段的约束**　2026-12-24 用户采纳[第 7.8.1 节的执行阶段有效性约束](../docs/tp/QWEN35_PROCESS_MIGRATION.md#phase-validity)。只有 `RUNNING` 下的执行阶段可取 `NONE`、`PREFILL` 或 `DECODE`。其余主状态下均不适用。对照本轮未选中、正式抢占和解码时取消三个场景，检查运行中的请求能保留原阶段，转入 `WAITING` 或 `FINISHING` 时阶段立即失效。用[图 7 的多卡示例](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-state-authority)核对取消后禁止提交新计算，各卡仍独立报告在途访问和资源归还进度。

<a id="tp-04z2"></a>

**TP-04Z2｜主状态与结束原因的一致性约束**　2026-12-24 用户确认[第 7.8.2 节的五条约束](../docs/tp/QWEN35_PROCESS_MIGRATION.md#finish-reason-consistency)。核对从 `CREATED`、`WAITING`、`RUNNING` 进入 `FINISHING` 的三条路径。对同一请求同时读取两个字段时，收尾前结束原因须为 `NONE`，进入收尾后须为具体原因。以[图 15](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-finish-reason-consistency)为例，确认取消时不得读到 `RUNNING / CANCELLED` 或 `FINISHING / NONE`。收尾异常须单独记录并上报，直至进入 `FINISHED` 及之后都保留原原因。具体同步方式见[线程设计议题](../docs/tp/QWEN35_PROCESS_MIGRATION.md#batching-and-threads)。

<a id="tp-04z3"></a>

**TP-04Z3｜主状态与资源回收状态的一致性约束**　2026-12-24 用户确认[第 7.8.3 节的 30 种组合和五条约束](../docs/tp/QWEN35_PROCESS_MIGRATION.md#state-resource-consistency)。按请求逐卡核对五种主状态与六种资源状态。对照[图 16](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-preemption-resources)验证抢占后保留资源与归还后重新分配两条路径，核对处于 `DRAINING` 或 `QUIESCENT` 时不能重新准入。对照[图 17](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-admission-resources)验证准入后分配资源的场景，分配成功前不得提交依赖该资源的计算。

收尾时，`IN_USE` 只允许短暂存在。按[图 18](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-unknown-finishing)核对任一卡资源状态未知时隔离相关资源，恢复通信后不得继续推理或覆盖已确定的结束原因。按[TP4 示例](../docs/tp/QWEN35_PROCESS_MIGRATION.md#resource-finish-gate)核对只剩 Worker 2 处于 `QUIESCENT` 时仍为 `FINISHING`，最后一张卡归还且其他清理完成后才能进入 `FINISHED`。另核对从未分配资源的请求可在清理完成后以 `UNALLOCATED` 结束。

<a id="tp-04z4"></a>

**TP-04Z4｜执行阶段与资源回收状态的一致性约束**　2026-12-24 用户确认[第 7.8.4 节的修订方案](../docs/tp/QWEN35_PROCESS_MIGRATION.md#phase-resource-consistency)。按请求核对公共执行阶段，按 Worker 核对本卡资源状态和实际访问时机。对照[图 19](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-worker-overlap)，在 TP4 预填充时延迟 Worker 2 的资源分配，核对 Worker 0、1、3 可先执行无跨卡依赖的本地计算，Worker 2 在所需资源就绪后才访问这些资源。核对各卡按相同顺序参与集合通信，依赖归约结果的操作等结果就绪后再执行。分配失败时的协调中止流程由 [TP-04S 第 3 项](#tp-04s) 跟踪。

<a id="tp-04aa"></a>

**TP-04AA｜结束原因的确定时机**　2026-12-24 用户确认[进入收尾时确定结束原因](../docs/tp/QWEN35_PROCESS_MIGRATION.md#finish-reason)。沿同一请求 ID 核对入队前取消、排队超时、运行中正常结束等路径。生命周期管理模块进入 `FINISHING` 时同步写入具体原因，清理完成进入 `FINISHED` 时保留该值。遇到[正式抢占](#tp-04w)时仍为 `NONE`。

<a id="tp-04aa1"></a>

**TP-04AA1｜结束原因一经确定不可修改**　2026-12-24 用户确认[结束原因只写一次](../docs/tp/QWEN35_PROCESS_MIGRATION.md#finish-reason-update)。对同一请求核对进入 `FINISHING` 时写入的具体原因在收尾期间和 `FINISHED` 后均不可覆盖或重置。若 GPU 异常直接终止生成，记录 `ERROR`。若已确认取消后清理失败，保留 `CANCELLED` 并单独上报故障。首次写入前的事件优先级见 [TP-04AA2](#tp-04aa2)。

<a id="tp-04aa1a"></a>

**TP-04AA1a｜常驻会话归还故障应答判定**　2026-12-27 通过[生命周期检查入口](../docs/tp/IMPLEMENTATION_PLAN.md#lifecycle-finish)运行 Python 模拟，结果目录 `20261227T111402Z_request_lifecycle_851dc08d`，退出码 0。覆盖取消、EOS、回调异常之后归还失败，关闭请求日志、UUID 错配、非法代次、错误缺失、原因和取消标记冲突及错误允许复用。每例检查关闭进程组并拒绝下一次生成。原生裁决和归还故障注入另有 14 个 C++ 主机用例，未计入此项。

<a id="tp-04aa2"></a>

**TP-04AA2｜首次写入前的结束事件优先级**　2026-12-24 用户确认由公共请求生命周期管理模块按[统一优先级](../docs/tp/QWEN35_PROCESS_MIGRATION.md#finish-reason-priority)裁决，顺序为 `ERROR` > `CANCELLED` > `TIMEOUT` > `EOS` > `STOP` > `LENGTH`。对照[图 11](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-finish-reason)核对同一请求同一次裁决中的已知候选。`NONE` 不参与排序，单一候选立即采用。区分独立推理故障与取消导致的正常中止。核对同一 Token 同时触发 EOS 和长度上限时选择 `EOS`，写入 `CANCELLED` 后迟到的故障单独上报，原值[不可修改](#tp-04aa1)。

<a id="tp-04ab"></a>

**TP-04AB｜正常情况下的资源回收状态转换**　2026-12-24 用户确认[第 7.7 节的八条正常转换规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#resource-state-transitions)。按同一请求在同一 Worker 上的一次资源分配，对照[图 12](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-resource-transitions)核对两条路径。成功分配后从 `UNALLOCATED` 进入 `IN_USE`。停止提交新计算后，仍有在途访问时先进入 `DRAINING`，已确认无在途访问时可直接进入 `QUIESCENT`。相关访问全部结束、资源仍由请求持有时为 `QUIESCENT`，完成归还或解除引用后才进入 `RELEASED`。核对 `IN_USE` 和 `DRAINING` 均不能直接转到 `RELEASED`，同一分配周期内 `RELEASED` 不能转回 `IN_USE`。

<a id="tp-04aba"></a>

**TP-04ABa｜在途回收交接**　[主机检查](../docs/tp/IMPLEMENTATION_PLAN.md#tp-rank-draining)在对端暂停回包时核对控制线程能独立取得进行中事件。最终归还前不得增加可用资源，另查同代重复、错代、超时、独立批次先完成和末卡故障。不以主机回执替代设备事件及实际归还验证。

<a id="tp-04abb"></a>

**TP-04ABb｜在途通知报告判读**　20261228T162549Z_release_progress_4b62f3bc 的 26 例与 20261228T162549Z_release_batch_4aa2e8c0 的 28 例分别覆盖进度计数、时间窗口及交错事件。缺失或布尔型计数必须拒绝。均为合成报告。

<a id="tp-04ab1"></a>

**TP-04AB1｜异常情况下的资源回收状态转换**　2026-12-24 用户确认[第 7.7.2 节的七种异常处理场景](../docs/tp/QWEN35_PROCESS_MIGRATION.md#resource-state-unknown)。对照[图 13](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-resource-unknown)核对 Worker 故障或通信中断、分配结果未知、归还确认缺失时，受影响请求在该卡进入 `UNKNOWN`。停止新提交后仍有在途访问时转入 `DRAINING`，已停止访问且仍持有资源时转入 `QUIESCENT`，确认已归还时转入 `RELEASED`。无法恢复通信或确认安全时保持 `UNKNOWN`，隔离资源并交由进程故障恢复机制处理。

[逐卡契约检查](../docs/tp/IMPLEMENTATION_PLAN.md#lifecycle-resources)覆盖第二张卡分配成功或明确失败的迟到应答、正常等待在途访问、归还确认丢失、重新核实仍有访问及分配结果未知。另以分离初始化和首批合并两种方式注入应答丢失，检查禁止复用和禁止重发。不以主机模拟代替 GPU 设备访问与通信故障验收。

<a id="tp-04ab2"></a>

**TP-04AB2｜抢占后重新分配与资源代次**　2026-12-24 用户确认[全项目统一使用资源代次](../docs/tp/QWEN35_PROCESS_MIGRATION.md#resource-generation)。同一请求的内部 UUID 保持不变，分块 Prefill、连续 Decode、跳过一轮调度或抢占后保留原资源时沿用原代次。对照[图 14](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-resource-generation)核对归还后重新分配的场景。第 1 代已归还且第 2 代正在使用时，重复收到第 1 代的归还确认，第 2 代仍应保持 `IN_USE`，不得重复归还。代次递增不能替代停止访问和归还确认，也不能解除对 `UNKNOWN` 资源的隔离。抢占后的恢复策略另见 [TP-04X1](#tp-04x1)。

[重入主机契约](../docs/tp/IMPLEMENTATION_PLAN.md#lifecycle-reentry)核对原代资源复用或整代归还后的重算范围，分别注入旧代执行、采样、失联与归还回执。保留原资源时重新核对本次暂停的恢复条件。部分卡仍持有旧资源时不能整体提升代次。该范围不覆盖正式队列选人、设备实际释放和重新生成。

<a id="tp-04ab2a"></a>

**TP-04AB2a｜单卡抢占重入记录判定**　2026-12-27 本地后台运行 [Python 索引检查](../test/distributed/run_qwen35_index.py)，证据目录 `20261227T120226Z_qwen35_index_3ea5c2a1`。其中 5 项检查正常记录、重复步号、遗漏同卡请求、历史中间段提前采样及贪心结果不匹配。此范围只覆盖合成输入。

<a id="tp-04ab2b"></a>

**TP-04AB2b｜抢占释放指令与应答关联**　按[独立释放计划](../docs/tp/IMPLEMENTATION_PLAN.md#lifecycle-preempt-release)用 C++ 检查状态前提、完整帧、混入计算、截断、错误标记、位置越界、旧代、进度不符、残留占用和缺失回执。生成计划本身不能恢复可用预算。

<a id="tp-04ab2c"></a>

**TP-04AB2c｜Qwen3.5 稠密单卡抢占释放及重入**　在[正式进程组双请求用例](../test/distributed/qwen35_index_check.cpp)中执行一次抢占释放，检查 A 释放后 B 能继续解码，A 的新一代重算到跨页边界时旧代重复释放不能更改当前占用。保留实际分数行最大值下标和采样 ID，核对重算时未重复采样并在收尾后归零。调度策略及客户端输出另行验收。

<a id="tp-04ab2d"></a>

**TP-04AB2d｜多卡控制回执报告判定**　[Python 判定器](../test/distributed/run_replica_control.py)检查合成记录中的参与卡数、执行标识、错误来源、释放和重入证据。2026-12-27 本地记录 `20261227T225712Z_replica_control_956f747a`。未运行主机检查器。

<a id="tp-04ab2e"></a>

**TP-04AB2e｜普通 TP 请求控制与抢占重入**　按[逐卡确认流程](../docs/tp/IMPLEMENTATION_PLAN.md#tp-group-control)运行 TP2 和 TP4 各 17 项主机用例。复核混排、诊断、重算、重入前取消、归还中取消、残留占用、缺帧、旧代、进度不符、部分保留和重复确认。使用模拟 Worker 回执，不替代实机多卡验证。

<a id="tp-04ac"></a>

**TP-04AC｜GPU Worker 独立执行与最小必要同步**　2026-12-24 用户确认[七条顶层设计原则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#minimal-sync)覆盖整个进程推理生命周期。按[图 5 和对照表](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-minimal-sync)核对每处跨卡等待的对象、原因和解除条件。验证时延迟一张卡的准备或确认，对照任务依赖与实际执行顺序，检查独立任务能否推进，以及必要的通信、全组一致性和资源安全确认是否保留。具体场景见[启动加载](#tp-04m1)、[本卡执行条件](#tp-04z4)、[协调器与 Worker 分工](#tp-04m2)、[重新准入](#tp-04w1)、[共同恢复](#tp-04w2)及[请求收尾](#tp-04s1)。现有代码的[五处等待](#tp-04l3)由连续批处理设计单独评审。

<a id="tp-04ad"></a>

**TP-04AD｜C++ 公共显存管理器的本卡实例**　2026-12-24 用户将此问题列为独立议题。2026-12-27 用户确认[第 13.3.1 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#unified-gpu-memory-manager)。全项目共用 C++ 模块，每个 GPU Worker 独立持有本卡实例。按[最小必要同步原则](#tp-04ac)核对各卡的分配和回收过程，确保延迟一张卡的操作不会阻塞其他卡的独立任务。

<a id="tp-04ad1"></a>

**TP-04AD1｜本卡显存申请与释放**　按[图 81a](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-worker-memory-manager)核对公共接口与现有直接分配路径。暂不强制全部分配经过统一分配器，暂不建立覆盖全部资源的统一物理显存池。公共缓存管理器管理 KV 页和前缀快照引用，模型执行器管理卷积历史池、递归状态池及模型特有资源的布局和生命周期。分配失败时沿用[安全回滚规则](#tp-04s19)。

<a id="tp-04ad2"></a>

**TP-04AD2｜本卡显存用量统计**　以递归状态池为例，分别核对池申请显存、请求取得槽位、归还槽位、后续请求复用槽位和池释放显存时的统计。池内槽位归还或复用时，底层存储仍由池持有。

<a id="tp-04ad2a"></a>

**TP-04AD2a｜本卡显存统计记录判定**　2026-12-27 本地后台执行 [Python 合成检查](../test/distributed/run_qwen35_memory.py)，证据目录 `20261227T121010Z_qwen35_memory_eb8cb6e9`。覆盖七次取样、延迟建池、缺失和负值、设备和预算边界、重复计费、过早扣减、活动状态布局及模型配置不符。仅以合成数据核对检查器。

<a id="tp-04ad2b"></a>

**TP-04AD2b｜本卡显存查询协议**　按[显存查询范围](../docs/tp/IMPLEMENTATION_PLAN.md#worker-memory-stats)核对 C++ 旧帧及扩展帧。按请求查询及一般计算禁止携带本卡统计。额外字段、缺失标记、截断、整数溢出、非法设备读数及托管额度均须拒绝。

<a id="tp-04ad2c"></a>

**TP-04AD2c｜Qwen3.5 稠密单卡实际显存统计**　通过[双请求进程组](../test/distributed/qwen35_index_check.cpp)采集本卡十次快照，按配置核对 K、V 底层容量及卷积和递归存储，核对抢占前后和重新分配后的逻辑页、槽位、采样及托管预算。末次请求归还后页池和已用线性槽仍保留。再次领取后先取消，逻辑页数保持零。显存统计不替代实际卸载验证。

<a id="tp-04ad2d"></a>

**TP-04AD2d｜MTP 快照统计判读**　后台执行 [Python 记录检查](../test/distributed/run_mtp_memory.py) `--mtp-memory-only --fixtures-only`，新增卸载记录、分类字节与分配总数检查，证据 `20261229T034315Z_mtp_memory_62d8a435`。原 24 项范围见 `20261229T032554Z_mtp_memory_f788b612`。

<a id="tp-04ad2e"></a>

**TP-04AD2e｜工作区实际存储遍历**　[工作区主机检查](../test/distributed/forward_completion_check.cpp)保留租约别名，释放另一个租约，核对存储总数、遇错终止及后续复用。

<a id="tp-04ad2f"></a>

**TP-04AD2f｜单卡 MTP 验证槽显存统计**　[C++ 进程组检查](../test/distributed/qwen35_index_check.cpp)按 1、4、2 候选推进同一请求，按实际保留进度读取六组快照。核对槽号、复用次数、回放位置和模型卸载日志。

<a id="tp-04ad2g"></a>

**TP-04AD2g｜常驻线性状态槽记录判读**　[共享前缀判读](../test/distributed/run_qwen35_shared_prefix.py)后台模拟 27 项，含缺失及重复记录、地址变动、槽号错误、漏计和重复计费。证据 `20261229T033324Z_qwen35_shared_prefix_0984f159`。同轮普通显存和 MTP 显存模拟分别通过 21 和 24 项。

<a id="tp-04ad2h"></a>

**TP-04AD2h｜共享前缀下的实际线性槽复用**　[进程组用例](../test/distributed/qwen35_index_check.cpp)在同一实例上先发布整页，再让两请求分别恢复和续算，重复收尾、重新领取、清除缓存以及另一个请求独立重算。结合逐次显存统计与逐层内容核对，验证复用时没有继承上一请求的有效状态。

<a id="tp-04ad2i"></a>

**TP-04AD2i｜模型卸载记录判读**　后台执行 [Python 卸载证据检查](../test/distributed/run_cache_release.py) `--cache-release-only --fixtures-only`，证据 `20261229T034314Z_cache_release_f5bca815`。允许本轮内各卡乱序归还，拒绝缺失、重复、错误分类及跨卡串用。原有模型重载判读另见 `20261229T034147Z_model_lifetime_81f9fd18`。

<a id="tp-04ad2j"></a>

**TP-04AD2j｜设备缓存归还登记**　[主机检查器](../test/distributed/model_lifetime_check.cpp)使用独立对象地址核对登记、直接释放和归池。异常后即使补齐成功通知也不能算作成功。该范围不操作设备。

<a id="tp-04ad2k"></a>

**TP-04AD2k｜稠密模型实际缓存卸载与重载**　[同一进程组](../test/distributed/model_lifetime_check.cpp)两轮各执行一次 Prefill 和 Decode，核对贪心结果并尝试带活跃请求卸载。收尾后按卡查询实际持有量，对照卸载记录与模型层数，再核对原进程身份和正常关闭。带 MTP 的单卡用例见 [TP-04AD2f](#tp-04ad2f)。

<a id="tp-04ad3"></a>

**TP-04AD3｜本卡显存预算管理接口**　给不同 Worker 设置已知预算，核对本卡显存申请、释放后预算余量的变化和各卡之间的隔离。副本并发数与每轮 Token 上限的自动计算由[启动显存规划](#tp-04ae)跟踪。

<a id="tp-04ad3a"></a>

**TP-04AD3a｜本卡托管显存的预算与释放规则**　[主机用例](../test/distributed/qwen35_index_check.cpp)使用可控设备读数，复用正式显存管理器。验证恰好用完额度、驱动空闲量变化、两卡隔离、修改上限、零值、地址复用、申请失败、释放失败隔离、设备切换、异常读数和整数上界。模拟设备调用不能替代多卡实际分配验证。

<a id="tp-04ad3b"></a>

**TP-04AD3b｜多卡启动预算记录判读**　后台执行[多卡预算判读](../test/distributed/run_qwen35_tp_budget.py) `--tp-budget-only --fixtures-only`，证据 `20261229T035019Z_qwen35_tp_budget_a2b979c5`。含不同显存容量、逆序设备、各卡不同页数、词表余行、采样卡职责及错误字节数。设备执行单列。

<a id="tp-04ad3c"></a>

**TP-04AD3c｜逐笔托管分配的预留保护**　[C++ 主机用例](../test/distributed/qwen35_index_check.cpp)以可变设备读数驱动正式管理器。逐项核对保护额度、未完成申请、超计划、超界、设备总量改变、本卡失败不干扰另一卡，以及撤销后的额度。不得用合成日志替代。

<a id="tp-04ad3d"></a>

**TP-04AD3d｜双请求多卡托管显存与状态预留**　[正式进程组](../test/distributed/qwen35_group_check.cpp)以逆序可见设备号运行两请求，复用混排后的逐卡资源查询。将卡号与序号分别对照，核对托管余额、实际 K/V 分片与两份线性状态。最终同时核对采样、归还与进程退出。该项只验证默认比例下的稠密 Eager 路径。

<a id="tp-04ad4"></a>

**TP-04AD4｜混合注意力统一缓存池**　2026-12-27 用户要求将[类似 SGLang 的混合注意力统一缓存池](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-cache-pool)列为独立优化议题。比较独立专用池与共享缓存容量两种方案在不同请求长度和并发下的显存利用率、分配开销和状态隔离。评估范围不包含权重、工作区或 CUDA Graph 固定缓冲区。

<a id="tp-04ae"></a>

**TP-04AE｜推理引擎启动时的显存规划与资源参数自动计算**　2026-12-24 用户确认合并讨论[并发上限](#tp-04l10a)和[每轮 Token 上限](#tp-04l11)。2026-12-27 用户确认[第 8.9 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-memory-plan)的七条设计原则。通过正式进程入口核对 C++ 公共框架默认启动规划，按[最小合法分块](#tp-04l2f)和[预算下限](#tp-04l26c)筛选组合。连续运行多轮，核对实际准入和计算量受启动上限约束，调度器按当轮资源余量分配预算。

<a id="tp-04ae1"></a>

**TP-04AE1｜各卡启动显存核算**　对照[本卡用量统计](#tp-04ad2)和[预算管理接口](#tp-04ad3)，核对加载模型后的余量。以 24 GiB 卡为例，默认预算为 21.6 GiB，常驻占用 14 GiB 后剩余预算为 7.6 GiB，不再扣除 2.4 GiB。另覆盖其他进程占用显存的情况，新增分配不得超过本卡实际空闲量。用相同并发数、不同单轮计算量的组合检查工作区变化对 KV 页容量的影响。

<a id="tp-04ae1a"></a>

**TP-04AE1a｜启动显存记录判定**　2026-12-27 [显存检查入口](../test/distributed/run_qwen35_memory.py)的三项合成启动记录通过。保留在显存检查报告内，另 18 项统计记录判定见 [TP-04AD2a](#tp-04ad2a)。不包含 C++ 或设备执行。

<a id="tp-04ae1b"></a>

**TP-04AE1b｜本卡启动预算核算**　用[主机检查器](../test/distributed/qwen35_index_check.cpp)向正式显存管理器提供模拟设备读数。验证 24 GiB 示例，另检查外部释放掩盖常驻占用、用量溢出、超额、设备总量变化与旧分配残留。

<a id="tp-04ae1c"></a>

**TP-04AE1c｜单卡加载与预热后实测显存**　[权重回读检查](../test/distributed/qwen35_weight_check.cpp)按目标张量核对已计入的字节数。双请求显存用例检查同一 Worker 的加载前后读数与第一次查询结果。设备空闲量差值只能估计占用，预热峰值见 [TP-04AE4](#tp-04ae4)。

<a id="tp-04ae2"></a>

**TP-04AE2｜TP 组共同支持的参数组合**　按[图 55a](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-startup-memory-plan)构造各卡可用容量不同的副本。核对每张参与卡都支持所选的同一组合，覆盖各项单独可达但组合不可行的情况。独立副本分别选取上限，正常推理不为启动规划逐轮查询全组。

<a id="tp-04ae2a"></a>

**TP-04AE2a｜副本 C++ 选档**　[主机检查器](../test/distributed/replica_schedule_check.cpp)复用正式硬件选档、上限合并和预热重试。构造 79 GiB H100 与 80 GiB A100 的不同排列，检查型号例外、独立副本、槽位不足和预算调整。初始 16 槽、130 Token，最小块 128 时，自动并发收缩到 3，显式 16 槽要求至少 143 Token。

<a id="tp-04ae2b"></a>

**TP-04AE2b｜副本启动回执**　[后台检查](../test/distributed/run_replica_schedule.py)的合成记录分别改变块长、预算、重试原因、Rank 和进程身份。证据目录为 20261228T154356Z_replica_schedule_ee768d59。只检查 Python 服务适配，不证明执行器已实际预热。

<a id="tp-04ae2c"></a>

**TP-04AE2c｜正式入口多卡启动**　[设备用例](../test/distributed/run_replica_schedule.py)通过正式命令启动 Qwen3.5 稠密模型，不指定并发和每轮上限。按每张卡的身份和容量核对候选，逐卡核对加载后实际槽位，共同可用页上限取最小值。在线检查止于监听前就绪，离线检查一个生成结果及进程回收。异构硬件实测和多副本并行的资源压力仍属于父项。

<a id="tp-04ae3"></a>

**TP-04AE3｜显式上限与自动项的配置冲突**　按[四种配置](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-memory-options)核对省略参数与 `-1` 等效，指定正整数时只计算未指定的项。分别检查预算下限冲突和显存不足，显式参数无可行组合时报告原因和调整建议，不能静默改值。

<a id="tp-04ae3a"></a>

**TP-04AE3a｜调度上限传参与应答判定**　2026-12-27 本地后台记录 `20261227T131141Z_qwen35_limits_48ba8183`，退出码 0，25 项均通过。[模拟入口](../test/distributed/run_qwen35_limits.py)覆盖显式与自动参数、别名冲突、类型、旧入口、应答不一致和子进程退出。未使用 GPU。

<a id="tp-04ae3b"></a>

**TP-04AE3b｜并发与 Token 预算下限计算**　[主机检查器](../test/distributed/qwen35_index_check.cpp)调用正式解析和候选计算。并发 8、最小块长 2 时分别验证预算 8、9、10。下限超过正 int32 时要求明确拒绝。主机用例的并发值不表示单卡生成入口已支持该并发。

<a id="tp-04ae3c"></a>

**TP-04AE3c｜单卡每轮预算限制实际 Prefill**　[设备检查](../test/distributed/run_qwen35_limits.py)核对每轮预算 2、分块上限 4 和预算 7、分块上限 3 的实际分段。单次生成另核对每轮只计算一个 Token 的路径。使用协调器真实进度、生成输出和结束记录，保留设备测试日志。

<a id="tp-04ae4"></a>

**TP-04AE4｜候选组合的预热验证与容量不足处理**　按选定执行模式核对实际预热峰值和缓存容量。覆盖首次通过、确认容量不足后缩小自动项并重新预热、无可行组合和非容量故障。只有通过预热的组合才能交给调度器使用。

<a id="tp-04ae4a"></a>

**TP-04AE4a｜预热分块记录判定**　2026-12-27 [Python 检查](../test/distributed/run_qwen35_warmup.py)后台记录 `20261227T131743Z_qwen35_warmup_6d6f24f0`，退出码 0，15 项通过。包含页长两侧、错误裁剪、缺失记录和顺序异常，未使用设备。

<a id="tp-04ae4b"></a>

**TP-04AE4b｜预热块长加载协议**　[主机检查器](../test/distributed/qwen35_index_check.cpp)通过真实编解码器检验加载扩展，核对旧协议长度、多槽位、显存比例和块长组合。控制契约原分块用例另核对生成协调器只在加载时发送块长。

<a id="tp-04ae4c"></a>

**TP-04AE4c｜稠密 TP1 预热实际块长**　[设备模式](../test/distributed/run_qwen35_warmup.py)检查实际前向记录中的预热长度，先预热再按预算确定 KV 容量，最后检查生成输出。小块长下还需检查真实提交及完成范围，不能仅检查启动回显。

<a id="tp-04ae4d"></a>

**TP-04AE4d｜预热显存记录判定**　2026-12-27 [Python 检查](../test/distributed/run_qwen35_peak.py)首轮缺失记录的错误分类不符，修复后后台记录 `20261227T132734Z_qwen35_peak_676f4936` 退出码 0，25 项通过。合成日志只验证判定逻辑，未运行设备代码。

2026-12-27 按[单卡结果槽与多行分数矩阵](../docs/tp/IMPLEMENTATION_PLAN.md#device-decode-token)更新分项复算，增加漏扣临时矩阵的拒绝检查。后台 `20261227T162244Z_qwen35_peak_0a403036` 退出码 0，26 项合成记录通过。同轮显存快照、状态容量和 KV 预算合成回归分别通过 21、25 和 17 项。

<a id="tp-04ae4e"></a>

**TP-04AE4e｜本卡预热显存上限与托管预算**　[主机检查器](../test/distributed/qwen35_index_check.cpp)用可控读数驱动正式显存管理器。在基础池 4096 字节、两个状态槽各 128 字节的示例中核对只为额外槽位留出空间。校准后保持原上限，托管采样输出按申请扣一次。

<a id="tp-04ae4f"></a>

**TP-04AE4f｜稠密 TP1 Eager 预热显存观测**　[设备检查](../test/distributed/run_qwen35_peak.py)通过正式 CLI 在完整预热、最小块及小分块下读取 Worker 采样记录，根据[模型布局](../test/distributed/run_qwen35_memory.py)复算上限、扩容和实际余额，并核对真实输出。仅覆盖指定采样点，无法据此证明捕获所有库内瞬时分配。

<a id="tp-04ae5"></a>

**TP-04AE5｜多个可行组合的选择规则**　2026-12-27 用户确认[第 8.9 节的选择规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-parameter-selection)。从[初始档位](#tp-04ae8)和显式值开始，记录每个副本依次评估、预热及最终启用的组合。初始组合满足各卡资源约束和[预算下限](#tp-04l26c)且预热通过时，核对原值生效。容量不足时按[既定顺序](#tp-04ae9)调整自动项，核对第一组满足全部约束并[通过预热](#tp-04ae4)的参数生效。两种情况下均应停止尝试，不为比较性能继续预热其他组合。

<a id="tp-04ae5a"></a>

**TP-04AE5a｜启动时的缓存容量保障标准**　2026-12-27 用户确认[第 8.9 节的单请求保障标准](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-cache-capacity)。以最大服务上下文 32768 个 Token、完整历史常驻、每页 128 个 Token 为例，各必需页池至少有 256 个可用页。任一卡任一必需池只有 255 页时排除该组合，其余卡多出的页不能抵扣。并发上限变化时不按并发数乘算 KV 下限。对照[运行时请求检查](#tp-04l22a)，核对启动保障不会提前为请求锁页。

<a id="tp-04ae5a1"></a>

**TP-04AE5a1｜启动页池与末页记录判定**　2026-12-27 后台执行 [Python 容量检查](../test/distributed/run_qwen35_capacity.py)的 16 项合成用例，证据目录 `20261227T123830Z_qwen35_capacity_d792a3a8`。同轮显存合成记录见 `20261227T123830Z_qwen35_memory_24235061`，当前单卡路径首次取样缺失页池时应拒绝。上述证据只覆盖检查器。

<a id="tp-04ae5a2"></a>

**TP-04AE5a2｜完整历史 KV 池下限计算**　[C++ 主机检查器](../test/distributed/qwen35_index_check.cpp)按 32768 个位置、128 个位置一页验证每池至少 256 页。K 有 257 页且 V 只有 255 页时应拒绝。另检查不足整页、固定不可用页、字节数短缺、参数为零和计算溢出。

<a id="tp-04ae5a3"></a>

**TP-04AE5a3｜单卡最长请求实际占页**　[实机用例](../test/distributed/run_qwen35_capacity.py)调用 Qwen3.5 稠密 TP1 进程入口，用 2047 个输入和两个输出检查末次 Decode 使用的实际 Token、所有全注意力层的 K/V 页号、收尾与关闭。另从[实机显存快照](#tp-04ae1c)确认建池与首次取样一致。多卡联合验证保留在父项。

<a id="tp-04ae5b"></a>

**TP-04AE5b｜启动时的模型状态池容量**　2026-12-27 用户确认[模型状态池核算规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-cache-capacity)。使用相同模型和执行模式改变并发上限，对照执行器上报的各池单请求占用核算容量。改变执行模式时，核对验证、回滚等临时状态只计一次。任一必需状态池不足时，即使 KV 页充足也应排除该组合。

<a id="tp-04ae5b1"></a>

**TP-04AE5b1｜模型状态启动记录判定**　2026-12-27 后台运行[容量检查](../test/distributed/run_qwen35_capacity.py)，`20261227T124319Z_qwen35_capacity_b0551787` 中 9 项状态合成记录核对通过，另 16 项为 [KV 判定](#tp-04ae5a1)。同轮[显存检查](../test/distributed/run_qwen35_memory.py)记录位于 `20261227T124319Z_qwen35_memory_bec1c5cb`，只验证检查器。

<a id="tp-04ae5b2"></a>

**TP-04AE5b2｜各池状态容量与预留计算**　[C++ 主机用例](../test/distributed/qwen35_index_check.cpp)覆盖单槽、双槽、池容量充足、单池不足、零槽、两类溢出、引擎预算不足、驱动余量不足及恰好满足。使用可控设备读数核对正式显存管理器。

<a id="tp-04ae5b3"></a>

**TP-04AE5b3｜稠密 TP1 实际状态需求**　分别用[单槽最长请求](#tp-04ae5a3)和[双槽七次取样](#tp-04ad2c)核对同一模型的单请求需求、启动预留、实际状态字节数和收尾。两种模式的 KV 最低保障保持不变，未分配的卷积和递归存储按槽数分别预留。

<a id="tp-04ae5b4"></a>

**TP-04AE5b4｜MTP 工作区预留与常驻记录判读**　后台运行[工作区记录检查](../test/distributed/run_mtp_memory.py)的 8 个新增场景，与 [30 个原有场景](#tp-04ad2d)一并通过。证据 `20261229T040143Z_mtp_memory_cccbc1c3`。仅确认模拟记录判定。

<a id="tp-04ae5b5"></a>

**TP-04AE5b5｜工作区从待分配转为常驻的预算核算**　[主机检查](../test/distributed/qwen35_index_check.cpp)用 10 字节工作区和 6 字节常驻部分对照两种分配时机。卡上剩余额度在规划、分配和发布阶段分别检查，失败不得改变已确认量。

<a id="tp-04ae5b6"></a>

**TP-04AE5b6｜MTP 验证工作区逐项实测**　复用[单卡 MTP 执行](#tp-04ad2f)，从模型配置推导双槽、每槽四个候选的验证工作区。将预热、发布和首次快照的读数逐项核对，不能用 KV 页池或线性快照代替验证前向工作区。

<a id="tp-04ae5c"></a>

**TP-04AE5c｜剩余显存分配给 KV 页池**　2026-12-27 用户确认在[每卡预算](#tp-04ae6)和实际空闲量内将剩余可用空间按整页分配给 KV。按[第 8.9 节算例](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-startup-memory-plan)，3 GiB 由该模型和部署长度推导。若可用空间为 3.6 GiB，核对满足各池布局的整页均可使用，不在 3 GiB 截止，也不再扣除 20%。另核对显存不足一整页时不向上取整。

<a id="tp-04ae5c1"></a>

**TP-04AE5c1｜共享池扩容记录判定**　2026-12-27 通过[后台入口](../test/distributed/launch_qwen35_process.sh)的 `--kv-budget-only --fixtures-only` 核对正常扩容、扣除实际开销后的缩减及错误记录。本地报告 `20261227T125453Z_qwen35_kv_budget_64c11c71`，退出码 0，仅使用合成数据。

<a id="tp-04ae5c2"></a>

**TP-04AE5c2｜预算余量及页数回执**　[C++ 检查器](../test/distributed/qwen35_index_check.cpp)用可控设备读数调用公共显存管理器及页数计算。预热后核对权重下限、空闲量、状态预留及分配开销，分别检查单请求和整卡占用上限。加载回执兼容原帧，拒绝损坏的容量字段。

<a id="tp-04ae5c3"></a>

**TP-04AE5c3｜双请求共用扩容后的 KV 池**　[Python 设备检查](../test/distributed/run_qwen35_kv_budget.py)对照模型配置、启动显存、整页记录与加载回执。两个请求各经过两次分块 Prefill 和一步 Decode，核对实际占用、采样结果以及独立归还。设备须能提供至少 18 页，单请求仍限制在原有长度内。

<a id="tp-04ae6"></a>

**TP-04AE6｜进程后端显存使用比例配置**　2026-12-27 用户确认[每卡预算与安全预留](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-memory-utilization)。从正式进程入口对照省略参数、显式指定 `--gpu-memory-utilization 0.90` 和手动调整比例三种情况。核对相同比例在不同总显存的卡上分别生效，加载模型后的空闲量变化不改变计算基数。

<a id="tp-04ae6a"></a>

**TP-04AE6a｜显存比例参数与应答判定**　2026-12-27 [入口检查](../test/distributed/run_qwen35_entry.py)的 4 项正例和 6 项拒绝用例通过。证据目录 `test/distributed/results/20261227T122843Z_qwen35_entry_bab00835`，同轮原有 31 项见 [TP-04Fa](#tp-04fa)。模拟程序仅替代原生端，不包含设备核算。

<a id="tp-04ae6b"></a>

**TP-04AE6b｜显存比例加载协议**　[配置入口](../test/distributed/run_qwen35_config.py)调用正式 C++ 编解码器。覆盖默认单槽和多槽、比例及槽位组合、不同设备容量、比例上界、错误标记、截断、非法或非有限值、多余默认值及错误操作。

<a id="tp-04ae6c"></a>

**TP-04AE6c｜单卡启动比例实机核对**　通过 [Python 设备检查](../test/distributed/run_qwen35_entry.py)启动现有原生产物，对照省略参数、显式默认值、非默认值和原有拼写。核对同一卡加载日志中的实际字节上限，按入口验证生成输出或监听前健康状态，核对退出结果。

<a id="tp-04ae6d"></a>

**TP-04AE6d｜多卡显存比例传递和记录判读**　后台执行[多卡显存比例检查](../test/distributed/run_qwen35_tp_utilization.py) `--tp-utilization-only --fixtures-only`。首轮 `20261229T035418Z_qwen35_tp_utilization_66fa0eb4` 中 4 个常驻场景未取得模拟多路复用应答，改用已有完整常驻模拟后在 `20261229T035445Z_qwen35_tp_utilization_1caef2f6` 复核。5 个入口模拟和 16 个合成判读，未运行原生程序。

<a id="tp-04ae6e"></a>

**TP-04AE6e｜本卡预算整数边界**　[主机检查器](../test/distributed/executor_contract.cpp)使用实际加载指令编解码和预算函数。覆盖接近整字节但应向下取整的非默认值、最小正规比例、接近 1 的上界和异构总容量。

<a id="tp-04ae6f"></a>

**TP-04AE6f｜多卡显存比例实机核对**　[多卡实机入口](../test/distributed/run_qwen35_tp_utilization.py)分别覆盖 TP2 默认离线、TP2 显式默认在线、TP2 自定义离线、TP4 旧选项在线和 TP4 单次生成。每卡按自己的总量验算，拒绝缺失卡、重复卡、重复字段及错误上限。

<a id="tp-04ae7"></a>

**TP-04AE7｜动态显存安全余量**　2026-12-27 用户确认将动态调整安全余量列为后续独立优化。首版使用[预热实测](#tp-04ae4)验证固定比例预算。后续在相同模型、设备、并发与输入长度下，对比动态调整前后的可用 KV 容量、峰值显存占用及显存溢出情况。

<a id="tp-04ae8"></a>

**TP-04AE8｜在线与离线调度参数初始档位**　2026-12-27 用户确认[第 8.9 节的初始档位](../docs/tp/QWEN35_PROCESS_MIGRATION.md#startup-batch-defaults)对齐 vLLM V1。分别核对在线和离线入口在单卡总显存 70、160 GiB 两侧及边界的初值。对比 A100 80GB 与 H100 80GB，覆盖 GB10 例外。TP4 使用四张 24 GiB 卡时，在线初值为并发 256、每轮 2048 个 Token。只为省略或设为 `-1` 的参数选档。

<a id="tp-04ae8a"></a>

**TP-04AE8a｜使用场景与初值应答判定**　2026-12-27 [后台入口](../test/distributed/launch_qwen35_process.sh)的 `--schedule-only --fixtures-only` 核对 13 项应答。另在 `--entry-only --fixtures-only` 中核对 run、chat、serve、server 和单次调用。报告 `20261227T130225Z_qwen35_schedule_bbc42f20` 和 `20261227T130226Z_qwen35_entry_23d7f57f` 退出码均为 0，原生应答为模拟数据。

<a id="tp-04ae8b"></a>

**TP-04AE8b｜单卡硬件选档与握手扩展**　[选档检查](../test/distributed/run_qwen35_schedule.py)按两种入口分别核对 12 组设备信息。另检查 GPM1 标记、长度、总量为零、缺失名称和嵌入空字符。

<a id="tp-04ae8c"></a>

**TP-04AE8c｜正式入口实机初值核对**　[入口检查](../test/distributed/run_qwen35_entry.py)对照设备名、Worker 实际总显存和调用场景核对第一组候选，分别检查生成或服务监听前状态。TP 组共同选值另见 [TP-04AE2](#tp-04ae2)。

<a id="tp-04ae9"></a>

**TP-04AE9｜按实际资源调整自动项**　2026-12-27 用户确认[按资源评估后预热](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-startup-memory-plan)。显存不足时优先调低自动计算的每轮 Token 上限。若仍不足，或缩小工作区无法解决状态池短缺，再调低自动并发上限。每次调整均复核[预算下限](#tp-04l26c)和[缓存保障](#tp-04ae5a)。以在线初值 256、2048 为例，当资源评估给出并发 100 且每轮可计算 2048 个 Token 时，核对预热通过后保留并发 100。仅指定一项上限时，核对[显式值保持不变](#tp-04ae3)。预热失败处理见 [TP-04AE4](#tp-04ae4)。

<a id="tp-04ae9a"></a>

**TP-04AE9a｜启动尝试记录判定**　2026-12-27 [Python 检查](../test/distributed/run_qwen35_adjust.py)后台记录 `20261227T133701Z_qwen35_adjust_1ae183f6` 退出码 0，25 项通过。常驻会话使用模拟原生应答，未运行 C++ 选择器或设备预热。

<a id="tp-04ae9b"></a>

**TP-04AE9b｜资源上限、容量帧和选择顺序**　[主机检查器](../test/distributed/qwen35_index_check.cpp)核对并发 256 可收缩至 100 且保留每轮 2048 个位置，验证截断、额外字段、块长不符和相同诊断文本的非容量错误均不重试。模拟进程回收失败时不得开始下一次加载。

<a id="tp-04ae9c"></a>

**TP-04AE9c｜稠密 TP1 预热后选择单槽预算**　[设备检查](../test/distributed/run_qwen35_adjust.py)须在正式生成入口观察到预期路径。资源受限用例按实际预热读数降低引擎显存比例，确认旧实例已退出、最后一轮前向长度与实际生效值相符、生成输出有效。未出现容量不足或未观察到重试时保留证据并判失败。

<a id="tp-04ae10"></a>

**TP-04AE10｜WeaveInfer 初始档位性能评估**　2026-12-27 用户确认后续按 WeaveInfer 自身实测结果优化[初始档位](#tp-04ae8)。分别记录在线和离线的初值、实际生效值、预热次数及启动耗时，在相同工作负载下对比吞吐量和延迟，保留原档位作为基线。

<a id="tp-04ae11"></a>

**TP-04AE11｜根据实测性能自动选择参数组合**　2026-12-27 用户确认将多组参数自动调优留作独立优化。后续可在相同硬件、模型和负载下，对比[首版选择规则](#tp-04ae5)与基于吞吐量、首 Token 延迟、逐 Token 延迟选择组合的效果，单独记录额外启动耗时。[初始档位校准](#tp-04ae10)单独评估。

<a id="tp-04af"></a>

**TP-04AF｜普通进程 TP 的 LM Head 词表切分**　2026-12-26 用户确认输出层沿词表维度切分。按[图 94](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-vocab-layout)核对每卡加载的起止行及隐藏维度，逐卡验证分片边界处的局部分数对应正确的全局 Token ID，所有有效行无重叠、无遗漏。[设备用例](../test/distributed/run_lm_head.py)按会话先后对照单独生成和三请求并发，要求加载区间、原始局部分数、实际汇总和请求归属一致。多卡使用同一采样结果由 [TP-04Ob](#tp-04ob) 单独核对。

<a id="tp-04af1"></a>

**TP-04AF1｜分数与全局列号的证据判读**　20261228T161252Z_lm_head_29550b5d 包含 7 组有效数据和 34 组异常证据。覆盖 TP4 的全部余数、共享权重、单列分片、错位、填充、遗漏、跨步及跨请求混用。数据由 Python 生成，不含正式模型加载或设备通信。

<a id="tp-04ag"></a>

**TP-04AG｜普通进程 TP 的输入 Embedding 布局**　2026-12-26 用户确认[第 15.1 节方案 B](../docs/tp/QWEN35_PROCESS_MIGRATION.md#embedding-layout)。核对 Qwen3.5 各卡实际加载的全局词表行范围、行数与隐藏维度，逐卡检查首尾有效行与原始权重一致，填充行不计入有效词表。用[图 95](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-embedding-layout)核对全局 ID 与本地行号。查表与合并、正式生成与 Graph 兼容、显存与性能分别由 [TP-01](#tp-01)、[TP-02](#tp-02)、[TP-03](#tp-03) 跟踪。输入输出权重的本卡存储见 [TP-04C6](#tp-04c6)，[普通 DP](#tp-04ah) 和 [Attention DP/EP](#tp-04ah1) 的布局分别核对。

<a id="tp-04ag1"></a>

**TP-04AG1｜词表布局夹具**　2026-12-27 后台记录 `20261227T180655Z_qwen35_weights_19af6c01`，退出码 0。7 组小型权重覆盖 TP1 的 16 行和 TP2 的 8 行、7 行，包含绑定与独立输出。另 6 项读取线程参数不计入本项。

<a id="tp-04ag2"></a>

**TP-04AG2｜主机词表映射**　由[原生检查器](../test/distributed/qwen35_weight_check.cpp)带 1 或 3 个读取线程核对本卡数据及 ID 往返，四种故障单独核对诊断及写入边界。设备张量和别名另见 [TP-04AG](#tp-04ag) 与 [TP-04C6](#tp-04c6)。

<a id="tp-04ah"></a>

**TP-04AH｜Qwen3.5 普通 DP 副本权重布局**　2026-12-26 用户确认[第 15.9 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#parallel-weight-layout)。分别检查普通 DP 的单卡副本和多卡副本。TP=1 时核对每卡模型权重完整，TP>1 时逐副本对照同规模普通 TP 加载计划。按[图 103](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-dp-weights)检查每个副本的输入与输出有效词表行完整覆盖且互不重叠，允许不同副本持有相同分片。Attention DP/EP 下的完整词表见 [TP-04AH1](#tp-04ah1)。

<a id="tp-04aha"></a>

**TP-04AHa｜常驻会话 KV 页负载协议**　2026-12-28 的后台报告 `20261228T051454Z_resident_load_5649406d` 核对 TP1/2/4、其他请求占页、关闭上报、流式输出、非法版本、容量漂移、序号和结束事件。连同会话、准入及既有 DP 回归共 20 组 422 项。模拟对端只覆盖 Python 协议和输出。

<a id="tp-04ahb"></a>

**TP-04AHb｜常驻批次活动页核算**　通过[主机回归](../test/distributed/release_batch_check.cpp)核查首批逐行观察到的占用一致、不同结束顺序均回到空闲。另需在真实前缀复用与请求交错场景对照每卡活动页，确认共享前缀只计一次、已结束请求不多占页。该项不替代副本权重验收。

<a id="tp-04ahc"></a>

**TP-04AHc｜Qwen3.5 稠密普通 DP 入口与分组**　2026-12-28 的 `20261228T052351Z_qwen35_dp_7a0716df` 覆盖 DP2×TP1、DP2×TP2、DP4×TP1、轮转和负载分发、嵌套词表、流式输出、前缀恢复及清理、设备错配和容量能力拒绝、组长失联后重建。核对模拟进程组的实际 PID 与退出，首次存档和重建记录分别核对。同期另有 16 组 349 项入口与兼容模拟通过。真实权重按 [TP-04AH](#tp-04ah) 单独检查。

<a id="tp-04ahd"></a>

**TP-04AHd｜稠密 DP 同副本并发转交**　2026-12-28 的 `20261228T052931Z_qwen35_dp_batch_6c3e811d` 使用两个独立模拟进程组。每组收到两个提交后才逆序答复，逐次核对 UUID、绝对时限、授权优先级、输出、活动页、在途数及服务总上限。另覆盖单项取消、同组失联后两个请求中断而另一组继续执行、转发线程创建失败回收预约等。同期 17 组 364 项兼容回归通过。

<a id="tp-04ahe"></a>

**TP-04AHe｜稠密 DP 实机批次执行**　分别使用两个单卡副本和两个双卡副本，从正式服务并发提交，核实每组原生执行计划中有多个请求、保持请求隔离、每次生成结果满足项目准确性标准，结束后各组独立回到空闲。仅模拟端收齐两次提交不能证明原生组批。

<a id="tp-04ahf"></a>

**TP-04AHf｜稠密副本分片与组批证据校验**　2026-12-28 的 `20261228T053849Z_qwen35_dp_native_a1c3366b` 核对[检查器](../test/distributed/run_qwen35_dp_native.py)对词表余行、共享权重、错误卡号、区间重叠、缺失回执、串行伪组批、预算与回执不符、采样记录缺漏和请求错配的判断。反例逐一限定失败原因。两个模拟副本各自创建采样目录。同期 9 组 200 项相关入口模拟通过。设备用例另见[稠密副本验收](../docs/tp/IMPLEMENTATION_PLAN.md#dense-dp-native)。

<a id="tp-04ahg"></a>

**TP-04AHg｜MoE 普通 DP 副本工厂与分发**　[副本模拟](../test/distributed/run_qwen35_moe_dp.py)记录 `20261228T175808Z_qwen35_moe_dp_4d894fca`。独立协调器按逻辑卡绑定，覆盖 DP2/DP4、指定副本失效后原卡重建、非法词表输入和错误设备回执。不含设备执行。

<a id="tp-04ahh"></a>

**TP-04AHh｜MoE 普通 DP 同副本并发转交**　[HTTP 并发](../test/distributed/run_qwen35_dp_batch.py)记录 `20261228T175808Z_qwen35_dp_batch_798f237b`。共 20 例，其中 MoE 7 例。以每组第二个请求已被接收作为放行条件，检查流式结果、优先级、同副本逆序收尾及隔离后的健康副本。模拟不证明 GPU 已组批。

<a id="tp-04ahi"></a>

**TP-04AHi｜MoE 普通 DP 实机批次执行**　[设备检查](../test/distributed/run_qwen35_moe_dp.py)使用两个单卡副本，分别以整体打包与独立专家矩阵生成。检查活动页、真实批次与独占采样目录，按 UUID 逐步核对并发和同卡串行输出，保留三级结论。

<a id="tp-04ah1"></a>

**TP-04AH1｜Qwen3.5 Attention DP/EP 的复制权重**　2026-12-26 用户确认[第 15.9 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#parallel-weight-layout)中 TP=1 的复制范围。对照原始模型逐卡核对输入 Embedding 和 LM Head 的全部有效行、两类注意力、归一化、路由器及模型配置中存在的稠密 MLP、共享专家和门控权重。检查各张量形状与内容，排除误按 EP 组大小切分的情况。路由专家的分配见 [TP-04C4c](#tp-04c4c)。

<a id="tp-04ai"></a>

**TP-04AI｜模型休眠与唤醒**　2026-12-26 将[模型休眠与唤醒](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-sleep)保留为独立讨论事项。后续评估需要临时释放哪些显存、保留哪些恢复信息以及何时可以恢复接单。首轮 [TP-04Q3](#tp-04q3) 仅覆盖卸载当前模型。

<a id="tp-04aj1"></a>

**TP-04AJ1｜CUDA Graph 公共机制与执行器分工**　根据 2026-12-26 确认的[第 17.1 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-capture-replay)和[模型实现边界](#tp-04b13)，核对公共框架提供捕获、实例化、回放和销毁流程，执行器提供本模型前向及匹配条件。检查各 Worker 只使用本卡模型实例的图和缓冲区。稠密与 MoE 执行器独立性见 [TP-04B15](#tp-04b15)，固定缓冲区生命周期见 [TP-04S28](#tp-04s28)。

<a id="tp-04aj1a"></a>

**TP-04AJ1a｜旧会话协议回归**　后台 --worker-graph-only --fixtures-only 在 20261228T121258Z_worker_graph_ac2a2d8d 运行五个 Python 回归方法，检查 Eager 与 Graph 计数、缺失证据、错误回退、收尾及重新加载。没有加载原生模型。

<a id="tp-04aj1b"></a>

**TP-04AJ1b｜公共图主机检查**　--worker-graph-only 的主机模式使用已有 C++ 检查器，对空图、重复捕获、流错配、预热结果、在途访问、重复确认、多个消费者、旧弱引用、重复回放和销毁重建分别核对调用次序。在七个阶段分别注入异常，确认捕获体失败时中止捕获，失败后禁止重发。

<a id="tp-04aj1c"></a>

**TP-04AJ1c｜存量进程路径**　按原有 Qwen3 Decode、普通 TP 专家和 Attention DP/EP 设备验收，核对图工作区计数、每步结果、结束、清理及模型卸载。检查旧协议的请求级清理和已支持的模型级复用。Qwen3.5 实例的提前捕获另见 [TP-04AJ2](#tp-04aj2)。

<a id="tp-04aj2"></a>

**TP-04AJ2｜普通 Decode 预热捕获**　2026-12-26 用户确认[预热阶段提前捕获](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-graph-capture-replay)。从正式进程入口启用 CUDA Graph，核对模型加载、示例输入预热、普通 Decode 前向捕获及实例化的顺序。检查首个正式请求的计算起点和输出与相同条件的 Eager 对照相符，预热用的 KV、卷积历史和递归状态未混入请求。

<a id="tp-04aj2a"></a>

**TP-04AJ2a｜图入口应答**　[Python 专项](../test/distributed/run_qwen35_graph_entry.py)通过正式入口启动模拟进程，检查参数、后端、图规格、输出及 PID 回收。记录 20261228T124730Z_qwen35_graph_entry_80cb05f4。服务检查止于监听前，不含设备推理或 HTTP 传输。

<a id="tp-04aj2b"></a>

**TP-04AJ2b｜图入口设备加载**　[五个入口](../docs/tp/IMPLEMENTATION_PLAN.md#dense-graph-entry)须按相同配置启动、确认真实图能力和设备日志、完整关闭。多步生成另见 [TP-04AJ3b](#tp-04aj3b)。

<a id="tp-04aj3"></a>

**TP-04AJ3｜匹配的 Decode 批次回放**　2026-12-26 用户确认[匹配后回放](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-graph-capture-replay)。选择满足同一图规格的连续两轮普通 Decode，记录实际回放、每个请求的输入 Token、位置、缓存映射和完成进度。分别核对两轮读取本轮输入，逐请求与相同条件的 Eager 生成结果比对。计算进度见 [TP-04D7](#tp-04d7)，输入归属见 [TP-04B7](#tp-04b7)。

<a id="tp-04aj3a"></a>

**TP-04AJ3a｜单行图证据**　用[合成记录](../test/distributed/run_qwen35_graph.py)检查能力报告、回放次数、设备输入与槽位、生成三级判定和清理。记录 20261228T124132Z_qwen35_graph_1709b7b0。未执行 GPU 计算。

<a id="tp-04aj3b"></a>

**TP-04AJ3b｜单行图设备对照**　按照[单卡图流程](../docs/tp/IMPLEMENTATION_PLAN.md#dense-single-graph)对相同请求独立运行普通前向和图回放，检查生成、页内偏移和物理页归属。首步结束时应有捕获且零回放，其余每次普通 Decode 均须有对应的实际设备输入和采样记录。

<a id="tp-04aj4"></a>

**TP-04AJ4｜执行前选择 Eager**　2026-12-26 用户确认[首版执行范围和安全回退条件](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-capture-replay)。在允许使用 Eager 的进程配置下分别安排整段 Prefill、分块 Prefill 和[按第 17.2 节仍无兼容图](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-batch-selection)的普通 Decode。覆盖超出最大捕获规格和无法安全回放的情况。检查每段只执行一次 Eager 前向，输出、三类缓存和进度与直接使用 Eager 的对照相符。已提交且结果不明的操作沿用[公共错误处置](#tp-04b12)，禁止直接重发。

<a id="tp-04aj5"></a>

**TP-04AJ5｜Prefill 的 CUDA Graph 适用性**　[第 17.1 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-capture-replay)规定首版 Prefill 采用 Eager。后续评估不同输入长度、分块大小下可重复使用的计算范围，对照 Eager 比较额外显存占用、预热时间和首个 Token 延迟，再决定是否扩展捕获范围。

<a id="tp-04ak1"></a>

**TP-04AK1｜普通 Decode 动态批次选图**　2026-12-26 用户确认[第 17.2 节的公共选图规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-graph-batch-selection)。沿用[预热捕获](#tp-04aj2)，以 1、2、4、8 为示例规格。启用 Padding 且各规格兼容时，实际请求数为 4、3、5 的批次应分别选择规格 4、4、8。若规格 4 不兼容而规格 8 可用，3 个请求应选择规格 8。无兼容图时按[执行前回退](#tp-04aj4)核对。

<a id="tp-04ak1a"></a>

**TP-04AK1a｜会话图能力**　后台 --decode-graph-plan-only --fixtures-only 在 20261228T122112Z_decode_graph_plan_c20fc864 核对原会话对共同、单卡独有、缺失及变化能力的处理。只覆盖 Python 会话检查。

<a id="tp-04ak1b"></a>

**TP-04AK1b｜协议与选图**　--decode-graph-plan-only 主机模式用实际 C++ 编解码回读真实请求顺序和规格，覆盖禁用补齐、跳过不安全规格、畸形能力、提前续算拒绝选图及本卡能力失效。见[下发流程](../docs/tp/IMPLEMENTATION_PLAN.md#decode-graph-plan)。

<a id="tp-04ak1c"></a>

**TP-04AK1c｜双行图模拟证据**　[Python 检查器](../test/distributed/run_qwen35_batch_graph.py)在 20261228T130429Z_qwen35_batch_graph_a5be0416 完成。覆盖换序、页别名、跨页写入位置、缩批、回放缺失及逐请求三级接受。首轮异常样本仍可按近似并列规则接受，保留该样本并另加超出容差的负例。

<a id="tp-04ak1d"></a>

**TP-04AK1d｜整批位置确认**　--qwen35-batch-graph-only 主机模式核对正常换序、重复请求、空批、空指针、位置溢出、缺失递归写入和第二行核验失败。检查提交前后各行是否可用。

<a id="tp-04ak1e"></a>

**TP-04AK1e｜双行回放与单行续算**　同一检查入口的设备模式独立启动两次正式进程组，核对两次双行和一次单行回放，逐行比对设备输入、页表、分数与生成结果，并核实请求退出后页数和槽数。多卡与补齐另行验收。

<a id="tp-04al1a"></a>

**TP-04AL1a｜共同规格**　--model-features-only 主机模式的 caps_common 通过双卡分片加载校验，要求保留 4 行精确图，禁止将根卡单独拥有的补齐能力用于 3 行批次。

<a id="tp-04ak2"></a>

**TP-04AK2｜填充位置的状态隔离**　2026-12-26 用户确认[填充位置必须与真实请求隔离](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-batch-selection)。连续用同一张规格 4 的图处理 A、B、C、D，随后 D 退出，本轮只处理 A、B、C，下一轮 E 加入。与相同输入及采样参数的无填充对照逐请求比较 KV Cache、卷积历史、递归状态、采样状态和输出。核对填充位置不消耗真实请求的随机数、不产生输出或推进进度，E 不继承 D 的状态。

<a id="tp-04ak2a"></a>

**TP-04AK2a｜补齐隔离模拟检查**　[Python 专项](../test/distributed/run_qwen35_graph_padding.py)在 20261228T131316Z_qwen35_graph_padding_84a1897a 运行。首次模拟遗漏回执文件，补齐生成后重跑。覆盖末页重用、真实页别名、采样错位、额外状态、既有 KV 被修改和同历史张量告警。仅核验报告判定。

<a id="tp-04ak2b"></a>

**TP-04AK2b｜专用页容量**　--qwen35-graph-padding-only 主机模式核对最低容量不可挪用，额外可用一页时允许选取末页，并验证禁用、槽数不足及非法容量。

<a id="tp-04ak2c"></a>

**TP-04AK2c｜贪心解码隔离**　设备模式对照精确与补齐执行，两个完整四行批次之间只保留三个请求。核对补齐开关、实际回放、独占末页、按同一历史提取的缓存、请求身份与结果。另见[执行流程](../docs/tp/IMPLEMENTATION_PLAN.md#dense-four-graph)。

<a id="tp-04ak2d"></a>

**TP-04AK2d｜随机采样状态**　沿用相同批次顺序，单独核对每个真实请求的独立随机数流、抽样次数和槽位，空行不能留下采样记录。

<a id="tp-04ak2e"></a>

**TP-04AK2e｜随机抽样模拟证据**　[检查入口](../test/distributed/run_qwen35_graph_padding.py)在 20261228T131659Z_qwen35_graph_padding_d715edf8 运行。39 个模拟用例中 12 个覆盖随机流，包含有效轨迹与 11 种故障。检查范围与设备要求见[实施计划](../docs/tp/IMPLEMENTATION_PLAN.md#dense-four-random)。

<a id="tp-04ak3a"></a>

**TP-04AK3a｜显式关闭补齐**　[模拟进程入口](../test/distributed/run_qwen35_graph_entry.py)的 exact 系列用例核对实际启动参数、单次生成、常驻会话和服务应答。记录 20261228T125141Z_qwen35_graph_entry_9c80d917，另含原 12 个图入口用例。

<a id="tp-04ak3b"></a>

**TP-04AK3b｜关闭补齐的原生参数**　从[五个入口](../docs/tp/IMPLEMENTATION_PLAN.md#graph-exact-entry)显式关闭补齐，检查协调器回执、捕获及正常卸载，不将参数核对等同于多行补齐隔离。

<a id="tp-04ak3"></a>

**TP-04AK3｜关闭 Padding**　2026-12-26 用户确认[保留仅精确匹配模式](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-batch-selection)。在允许回退到 Eager 的配置下，保持捕获规格 1、2、4、8 不变，关闭 Padding。核对 4 个请求仍回放规格 4 的图，3 个请求直接执行 Eager，恢复 Padding 后 3 个请求可使用兼容的规格 4。

<a id="tp-04ak4"></a>

**TP-04AK4｜捕获规格评估**　2026-12-26 用户确认[根据实测选择预设规格](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-batch-selection)。固定模型、设备、输入和请求到达顺序，对比 Eager、仅精确匹配及允许补齐时各候选规格组合的表现。记录额外显存、预热时间、实际回放覆盖率、延迟和吞吐量，保留各轮真实请求数、选用规格和执行路径。示例规格仅用于说明选图规则。

<a id="tp-04al1"></a>

**TP-04AL1｜TP 组预热捕获**　2026-12-26 用户确认[普通 TP 预热阶段的职责](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-tp-execution)。在[本卡预热捕获](#tp-04aj2)基础上，核对各卡分别持有图和固定缓冲区。对照各 Rank 的捕获记录与协调器保存的共同规格，检查缺少任一卡确认的规格不会进入执行计划。捕获异常按[公共错误处置](#tp-04b12)核对。

<a id="tp-04al1b"></a>

**TP-04AL1b｜多卡图模拟证据**　[Python 专项](../test/distributed/run_qwen35_tp_graph.py)于 20261228T132615Z_qwen35_tp_graph_a1064ac9 运行。首次收缩样本末轮的最小候选值与目标不符，修正样本后重新运行。模拟覆盖本卡页号不同、协商次数和结果、生成身份、生命周期及缺失回放，不包含设备执行。

<a id="tp-04al1c"></a>

**TP-04AL1c｜TP2 单请求**　按[多卡图执行方案](../docs/tp/IMPLEMENTATION_PLAN.md#dense-tp-graph)使用两卡同组的普通解码与回放，核对短输入、跨页、分块和无需 Decode 的请求。

<a id="tp-04al1d"></a>

**TP-04AL1d｜TP4 单请求**　使用四卡独立复验同一组输入，检查全部四卡的能力、真实设备输入和退出记录，不以双卡结果替代。

<a id="tp-04al1e"></a>

**TP-04AL1e｜多卡图入口模拟**　[入口专项](../test/distributed/run_qwen35_tp_graph_entry.py)于 20261228T133237Z_qwen35_tp_graph_entry_c34519ae 使用独立子进程验证。补齐模拟协调器的多路复用和容量应答，同步更新旧交集模拟的图开关与单行规格后重新运行。覆盖组内部分 Worker 具备额外能力及错误地将局部能力放入交集的情况。

<a id="tp-04al1f"></a>

**TP-04AL1f｜双卡入口**　按[多卡图入口](../docs/tp/IMPLEMENTATION_PLAN.md#dense-tp-graph-entry)核对五种调用方式、两卡身份、显存比例和退出回执，实际回放另见 [TP-04AL1c](#tp-04al1c)。

<a id="tp-04al1g"></a>

**TP-04AL1g｜四卡入口**　复验五种调用方式及四个进程的完整记录。健康检查在监听前执行，实际回放另见 [TP-04AL1d](#tp-04al1d)。

<a id="tp-04al2"></a>

**TP-04AL2｜TP 组统一执行计划**　2026-12-26 用户确认[图 112](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-graph-tp-execution)的首版策略。在 TP4 下分别安排精确匹配和向上补齐，核对各卡实际执行模式、规格、请求顺序和填充位置。延迟一张卡的输入准备，检查其他卡仍可推进独立计算，正常选图无逐轮全组查询或逐层、逐轮额外屏障。沿用[最小必要同步原则](#tp-04ac)。

<a id="tp-04al2a"></a>

**TP-04AL2a｜逐卡证据**　[Python 专项](../test/distributed/run_qwen35_tp_graph_padding.py)于 20261228T134026Z_qwen35_tp_graph_padding_f7a8a6ab 从合成记录验证顺序、模式、真实输入、页表和采样的检查规则。用例包含本卡页号与其他卡不同的合法情况。未启动 GPU。

<a id="tp-04al2b"></a>

**TP-04AL2b｜双卡缩批**　按[多卡扩缩批方案](../docs/tp/IMPLEMENTATION_PLAN.md#dense-tp-graph-order)执行全贪心和混合随机采样，核对 5 个请求的 16 次采样、两卡独立进度、三行普通前向及补齐至四行的结果。

<a id="tp-04al2c"></a>

**TP-04AL2c｜四卡缩批**　检查四卡均按原定批次执行，确认非根卡接收真实 Token、独立维护本卡页表且不重复采样。单卡延迟与图内归约分别验收。

<a id="tp-04al2d"></a>

**TP-04AL2d｜迟到及失效模拟**　[Python 专项](../test/distributed/run_qwen35_tp_graph_peer.py)于 20261228T135355Z_qwen35_tp_graph_peer_80a86c01 核对合成的事件、输出和进程回执，含其他卡在提交中被中止的情况。未执行设备调用或进程终止。

<a id="tp-04al2e"></a>

**TP-04AL2e｜末卡延迟**　按[时序验收](../docs/tp/IMPLEMENTATION_PLAN.md#dense-tp-graph-peer)核对双卡各自的主机提交位置、实际回放和生成结果。就绪事件不单独证明设备已经完成。

<a id="tp-04al2f"></a>

**TP-04AL2f｜四卡时序**　独立核对前三卡均能推进到本卡的图提交位置，解除延迟后各卡均须正常完成。

<a id="tp-04al3"></a>

**TP-04AL3｜图内集合通信**　2026-12-26 用户确认[图内通信约束](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-tp-execution)。以 NCCL AllReduce 为例，核对参与卡、捕获顺序和回放所用的本卡图相互对应。记录各卡的通信顺序和张量形状，使用相同输入与 Eager 对照归约结果，确认依赖结果的计算在结果就绪后继续。

<a id="tp-04al3a"></a>

**TP-04AL3a｜归约证据模拟**　[模拟专项](../test/distributed/run_qwen35_tp_graph_sum.py)首次运行 20261228T134642Z_qwen35_tp_graph_sum_28808eb9 中退出异常的预期错误点写错。修正为最先触发的退出码校验并补充不同前缀的比较范围，复跑 20261228T134714Z_qwen35_tp_graph_sum_760fa702。模拟通过只覆盖报告校验。

<a id="tp-04al3b"></a>

**TP-04AL3b｜双卡图内归约**　按[单行归约方案](../docs/tp/IMPLEMENTATION_PLAN.md#dense-tp-graph-sum)从正式生成入口执行短输入、跨页与分块输入，保存各卡的实际贡献、输出、误差和完整生成依据。

<a id="tp-04al3c"></a>

**TP-04AL3c｜四卡图内归约**　独立核对四卡执行顺序及同一次重捕获，保留每卡对照及数值告警，不将双卡结果或仅生成比对当作四卡归约验收。

<a id="tp-04al4"></a>

**TP-04AL4｜TP 组执行前回退**　2026-12-26 用户确认[全组安全回退](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-tp-execution)。在允许回退且全组尚未提交前向的前提下，安排超过共同捕获范围的批次，以及关闭 Padding 后缺少共同精确规格的批次。逐卡核对原始批次只执行一次 Eager，按[执行前回退](#tp-04aj4)对照输出、缓存和进度。

<a id="tp-04al4a"></a>

**TP-04AL4a｜模拟回退记录**　[Python 专项](../test/distributed/run_qwen35_tp_graph_fallback.py)在 20261228T135850Z_qwen35_tp_graph_fallback_c52a3a6d 校验正常、单卡异常及张量告警。初跑 d2998749 和 fcd35e92 分别发现模拟输入长度及预期错误类别有误，修正重跑。未执行设备前向。

<a id="tp-04al4b"></a>

**TP-04AL4b｜两卡回退**　按[实施计划 7.98](../docs/tp/IMPLEMENTATION_PLAN.md#dense-tp-graph-fallback)运行 tp2_3、tp2_5，检查两卡原批次顺序和进度、根卡输出及各卡三类缓存，对照显式普通前向，结束后检查资源归还。

<a id="tp-04al4c"></a>

**TP-04AL4c｜四卡回退**　同一专项运行 tp4_3、tp4_5，检查全部四卡无图回放，按本卡分片核对状态和实际输入，逐请求比对采样及结果，确认各卡清理。

<a id="tp-04al5"></a>

**TP-04AL5｜执行计划下发后图失效**　2026-12-26 用户确认[多卡故障处理边界](../docs/tp/QWEN35_PROCESS_MIGRATION.md#graph-tp-execution)。模拟某个 Rank 在收到计划后发现本卡图失效，其余 Rank 的提交情况无法确认。核对该卡上报故障、协调器[中止受影响的任务](../docs/tp/QWEN35_PROCESS_MIGRATION.md#stop-coordination)，禁止单卡改用 Eager、整组盲目重发或采用不完整的结果，检查缓存和进度没有重复更新。

<a id="tp-04al5a"></a>

**TP-04AL5a｜双卡失效**　按[末卡故障方案](../docs/tp/IMPLEMENTATION_PLAN.md#dense-tp-graph-peer)检查末卡错误和首卡中止，禁止在同一位置退回普通前向或再次提交，检查已确认进度及两份进程回收记录。

<a id="tp-04al5b"></a>

**TP-04AL5b｜四卡失效**　末卡收到图执行计划后报告不可用，核对其余三卡仅准备或提交过一次，在实际进程退出前不得宣告回收完成。

<a id="tp-04al6"></a>

**TP-04AL6｜分段 CUDA Graph 的本地模式选择**　2026-12-26 用户确认将此项留到后续评估。若引入分段 CUDA Graph 且集合通信在图外执行，再评估各卡独立选择纯本地计算模式时，能否保持数据形状、通信顺序与计算语义一致。此项独立于[首版普通 TP 统一选图](#tp-04al2)的验收。

<a id="tp-04am1"></a>

**TP-04AM1｜公共 MTP 框架**　2026-12-26 用户确认[第 18.1 节的公共职责](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-architecture)。核对开关、参数、候选管理、接受规则与结果提交由公共层提供，模型专有计算通过执行器调用。检查公共层复用既有的采样、缓存管理、CUDA Graph 和通信机制。MTP 的捕获范围和回放条件见[第 18.5 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-tp-graph)。

<a id="tp-04am2"></a>

**TP-04AM2｜GPU Worker 内的 MTP 流程**　2026-12-26 用户确认[图 113](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-architecture)的进程分工。跟踪同一请求在 Worker 内的候选生成、主模型验证和缓存提交或回退。对照实际完成的计算与最终输出，检查未接受的候选不会作为有效 Token 回报，公共请求进度仍由[生命周期管理模块](../docs/tp/QWEN35_PROCESS_MIGRATION.md#request-state-authority)维护。

<a id="tp-04am3"></a>

**TP-04AM3｜MTP 调度与预算分工**　2026-12-26 用户确认[调度器决定参与请求及预测数量](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-architecture)。对照调度计划、资源预算和各 Worker 执行记录，核对执行器遵守分配的计算范围，最终接受数量单独记录。主模型计数见 [TP-04L12g](#tp-04l12g)，预测资源管理见 [TP-04AP4](#tp-04ap4)。

<a id="tp-04am4"></a>

**TP-04AM4｜MTP 批次计划传递**　2026-12-26 用户确认优先通过[现有批次指令](../docs/tp/QWEN35_PROCESS_MIGRATION.md#ipc-execute-batch)下发 MTP 计划。核对一轮多候选任务的进程消息与本卡执行记录，确认 Worker 可按批次计划推进预测与验证，候选之间无需协调器逐个发令。可选字段遵循[公共协议扩展约定](#tp-04q10)。

<a id="tp-04am4a"></a>

**TP-04AM4a｜验证计划与设备槽**　按[实施计划 7.100](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-batch-plan)运行主机专项。K 分别为 4 和 2 的两行共占 8 个主模型位置，与普通解码或 7 个预填充位置混合后应分别占 9 或 15 个位置。检查各行结果槽、起点、步号与代次。另按[实施计划 7.107](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-graph-fallback)检查三行等长验证、不等长验证和普通解码的选图。

<a id="tp-04am5"></a>

**TP-04AM5｜MTP 专有代码隔离**　2026-12-26 用户确认 MTP 沿用[各架构版本独立实现](#tp-04b13)及[同版本稠密与 MoE 独立实现](#tp-04b15)的原则。核对各自的 MTP 网络、权重映射与切分、预测和验证前向、专有状态保存与恢复均由对应模型执行器负责。公共层只协调有效范围，不解析模型专有缓存布局。

<a id="tp-04am5a"></a>

**TP-04AM5a｜稠密预测权重夹具**　2026-12-28 本地 --mtp-weights-only --fixtures-only 的 6 个合成用例全部通过，记录为 20261228T143442Z_mtp_weights_3c9f46c5。包含扁平文本前缀、独立输出头、双卡 KV 头拆分及复制两种布局。未执行 C++ 装载。

<a id="tp-04am5b"></a>

**TP-04AM5b｜稠密预测主机加载**　用 --mtp-weights-only 和主机检查器逐张量核对原始页内位置、融合顺序和数据。覆盖预读后启用、显式关闭、冲突配置、缺失权重、错误形状、专家参数混入及回执缺片。

<a id="tp-04am5c"></a>

**TP-04AM5c｜稠密预测设备权重**　指定设备检查器和实际编译架构，分别回读单卡和双卡布局的本地分片，包括预读交接。逐字节核对转换后的权重，模型前向和 GPU 通信另验。

<a id="tp-04am6"></a>

**TP-04AM6｜MTP 能力校验**　2026-12-26 用户确认[按能力启用 MTP](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-architecture)。分别核对执行器支持且权重齐备、缺少所需权重和运行配置不支持时的[能力上报](#tp-04q11)。对明确要求 MTP 的请求，检查必要能力缺失时返回[明确错误](#tp-04q12)。

<a id="tp-04am6a"></a>

**TP-04AM6a｜服务参数与回执**　[进程配置验收](../test/distributed/run_mtp_capability.py)在 20261228T140718Z_mtp_capability_3e901294 调用正式 Python 参数及报告校验，核对两卡上限 12 和 5、用户上限更小、未配置及异常回执。仅使用模拟数据。

<a id="tp-04am6b"></a>

**TP-04AM6b｜主机协议**　按[实施计划 7.99](../docs/tp/IMPLEMENTATION_PLAN.md#mtp-load)编译后运行 C++ 检查器。逐项核对加载帧往返、旧帧大小、非法标记、前缀配置组合、逐卡能力解析及有效上限。另行验证真实模型。

<a id="tp-04am7"></a>

**TP-04AM7｜未启用 MTP 的普通 Decode**　2026-12-26 用户确认[未启用 MTP 时保留普通 Decode](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-architecture)。在支持 MTP 的模型上关闭该功能，从正式进程入口核对实际走普通 Decode，无候选预测和验证操作。在相同输入、采样和缓存条件下，与普通 Decode 基线逐请求对照生成结果和进度。

<a id="tp-04an1"></a>

**TP-04AN1｜MTP 预测数量配置**　2026-12-26 用户在[第 18.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-verification)确认沿用现有 MTP 配置语义。复用现有 [MTP 配置入口 util.py:554](../tools/weaveinfer/util.py#L554)。核对省略参数和显式设为 0 时均关闭 MTP，正整数限制本轮候选数量。普通 Decode 路径另见 [TP-04AM7](#tp-04am7)。

<a id="tp-04an2"></a>

**TP-04AN2｜执行器预测数量上限**　2026-12-26 用户在[第 18.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-verification)确认执行器上报实际预测上限。在[可用能力校验](#tp-04am6)基础上，检查执行器上报的最大预测数量与当前模型、权重和执行路径一致。用不同上限的执行器核对公共框架按上报值限制候选数量。

<a id="tp-04an3"></a>

**TP-04AN3｜按资源调整预测数量**　2026-12-26 用户在[第 18.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-verification)确认调度器可按资源缩小预测数量。按[第 18.4 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-budget)分别改变基本解码后的 Token 余量、可用 KV 页和临时快照容量，核对调度计划与各请求实际预测的数量。例如配置上限为 8、执行器上限为 5、本轮资源只够 4 个时，计划安排 4 个候选。具体预算计数见 [TP-04L12g](#tp-04l12g)。

<a id="tp-04an4"></a>

**TP-04AN4｜Qwen3.5 链式预测**　2026-12-26 用户在[第 18.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-verification)确认Qwen3.5 采用链式预测。记录首个候选和后续各步的输入、位置及输出，核对首步从已确认的上下文开始，后续步骤沿同一请求的候选链推进。其他架构的预测方式由其执行器决定。

<a id="tp-04an5"></a>

**TP-04AN5｜主模型批量验证**　2026-12-26 用户在[第 18.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-verification)确认主模型一次前向验证多个候选。按[图 114](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-verification)检查上轮最后一个 Token 与候选的输入顺序。跟踪主模型验证前向的调用次数，逐行对照相同前缀下的下一 Token 分数，核对同批不同候选数量的请求之间无位置错配。

<a id="tp-04an6"></a>

**TP-04AN6｜贪心采样的接受与输出**　2026-12-26 用户在[第 18.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-verification)确认贪心采样只接受严格匹配的连续前缀。使用[图 114](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-verification)中的四个候选，在未触发停止条件时分别核对输出 F、A B F 和 A B C D E。首次不匹配后不得再采用依赖错误前缀的结果，已输出的 X 不重复提交。

<a id="tp-04an6a"></a>

**TP-04AN6a｜验证行的主机检查**　通过 --mtp-output-only 驱动正式 C++ Worker 完成流程、批次回执和请求生命周期。检查接受数量、精确输出、保留位置、请求代次及错误类别。采样选择和恢复回调使用固定输入，不能据此判定真实 GPU 预测或回退通过。

<a id="tp-04an7"></a>

**TP-04AN7｜MTP 逐 Token 停止**　2026-12-26 用户在[第 18.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-verification)确认逐个 Token 检查停止条件。分别在已接受前缀、替换 Token 和全部接受后的额外 Token 处触发停止条件。按普通生成规则核对有效输出、生成进度和结束原因，停止位置之后的结果不得提交。

<a id="tp-04an7a"></a>

**TP-04AN7a｜MTP 提前停止证据判读**　[Python 夹具](../test/distributed/run_mtp_stop.py)构造候选内、纠正处、额外输出和第二次验证中停止的轨迹，覆盖停止过早、越过停止词、额外采样、缺失候选、跨卡末次输出不一致等错误。只验证证据判读。

<a id="tp-04an7b"></a>

**TP-04AN7b｜MTP 提前停止设备对照**　[正式生成对照](../test/distributed/run_mtp_stop.py)在相同设备组内选择第 2 步或第 4 步起首次出现的 ID，分别运行普通生成与预测验证。两侧必须恰好在预期步首次命中并回报 EOS，逐卡检查保留范围与预测历史。按实测记录停止分支，未命中的分支不能据此认定通过。

<a id="tp-04an8"></a>

**TP-04AN8｜MTP 随机采样**　2026-12-26 用户在[第 18.2 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-verification)确认随机采样须保持主模型目标分布。以相同采样参数下主模型普通随机采样的分布为对照，评估候选接受、拒绝后补采样和全部接受时的额外采样。单独审查[现有非贪心路径 qwen3_5.cpp:16068](../src/models/qwen3_5.cpp#L16068-L16080)的 Typical Acceptance，确定算法与分布验证方法。

<a id="tp-04an9a"></a>

**TP-04AN9a｜单卡预测与回退证据检查**　2026-12-28 在独立后台目录 20261228T145231Z_mtp_process_7643a09d 运行 --mtp-process-only 的 Python 夹具，退出码为零。覆盖全部接受、部分接受、连续验证、错误候选、步号、设备槽、页数与预测层进度。范围仅限模拟输入和日志判定。

<a id="tp-04an9b"></a>

**TP-04AN9b｜稠密单卡 MTP 生成对照**　[Python 运行器](../test/distributed/run_mtp_process.py)使用已有的生成和 Worker 产物成对运行。覆盖单候选、多候选、上限收缩、分块、页边界、前缀启用和长度不足。保留候选、实际主模型输入、采样证据和逐级判定。设备状态逐层比对归入 TP-04AO7。

<a id="tp-04ao1"></a>

**TP-04AO1｜MTP 有效输入前缀**　2026-12-26 用户在[第 18.3 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-cache-rollback)确认公共 MTP 框架逐请求确定保留位置。在同一批次安排接受长度不同的请求。按[图 115](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-cache-rollback)核对首个候选被拒绝时保留 X，拒绝 C 时保留 X、A、B。替换输出 F 在下一轮完成前向后才计入缓存进度。

<a id="tp-04ao1a"></a>

**TP-04AO1a｜MTP 验证区间与普通缓存确认隔离**　[C++ 主机用例](../test/distributed/mtp_output_check.cpp)从不同起始位置提交等长验证输入，各请求独立保留已接受前缀。覆盖整段误确认、重复消费、错用普通输入、重复请求、位置溢出与写入不完整。与 TP-04AN6a 共用同一脚本，分别计数。

<a id="tp-04ao2"></a>

**TP-04AO2｜全部接受时保留缓存**　2026-12-26 用户在[第 18.3 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-cache-rollback)确认全部接受时直接保留验证完成后的状态。四个候选全部接受且未触发停止条件时，核对主模型已缓存 X、A、B、C、D，无多余的状态恢复或重复前向。额外生成的 E 只作为下一轮输入。

<a id="tp-04ao3"></a>

**TP-04AO3｜MTP 的 KV 页回退**　2026-12-26 用户在[第 18.3 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-cache-rollback)确认按有效前缀调整 KV 长度和页面引用。覆盖同页截断、刚好到页边界和跨页回退。核对保留页映射、尾页长度和后续写入位置。按[资源所有权](../docs/tp/QWEN35_PROCESS_MIGRATION.md#resource-ownership)检查无效后缀独占页的归还时机及共享引用，避免提前复用或重复回收。

<a id="tp-04ao4"></a>

**TP-04AO4｜MTP 卷积历史恢复**　2026-12-26 用户在[第 18.3 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-cache-rollback)确认由 Qwen3.5 执行器恢复卷积窗口快照。覆盖首个候选被拒绝和接受部分候选后被拒绝的情况。用同一输入前缀核对卷积窗口内容与顺序，后续候选滚动写入的值不得残留。

<a id="tp-04ao5"></a>

**TP-04AO5｜MTP 递归状态恢复**　2026-12-26 用户在[第 18.3 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-cache-rollback)确认由 Qwen3.5 执行器恢复递归矩阵快照。核对各线性注意力层恢复的矩阵与有效前缀对应，覆盖处理完 X 和接受部分候选后的回退位置。验证批次换序时不会选取其他请求的快照。

<a id="tp-04ao6"></a>

**TP-04AO6｜MTP 临时快照容量**　2026-12-26 用户在[第 18.3 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-cache-rollback)确认复用线程后端快照机制，容量由执行器结合显存开销确定。记录执行器上报的[预测上限](#tp-04an2)、本轮候选数、快照数量和显存占用。核对可回退位置均有对应状态，未确认的候选快照不会进入跨请求前缀缓存。

<a id="tp-04ao7"></a>

**TP-04AO7｜MTP 回退后的缓存一致性**　2026-12-26 用户在[第 18.3 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-cache-rollback)确认以普通 Decode 处理同一有效输入前缀后的状态为准。从正式进程入口对照同一有效前缀下的 KV、卷积历史和递归状态，核对后续输入及续算结果。模拟部分状态未恢复的情况，检查[进度确认规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-cache-progress)能阻止错误续算和发布不一致的前缀缓存。

<a id="tp-04ao7a"></a>

**TP-04AO7a｜MTP 缓存对照证据检查**　[Python 夹具](../test/distributed/run_mtp_cache.py)模拟跨页、拒绝、部分接受、异历史跳过、矩阵转置、四类张量数值差异、已确认 KV 被改写、缺失或损坏记录。仅验证证据识别与报告。

<a id="tp-04ao7b"></a>

**TP-04AO7b｜稠密单卡 MTP 逐层对照**　[Python 对照工具](../test/distributed/run_mtp_cache.py)调用正式单卡进程，分别用短输入、跨页和跨分块输入对照普通解码。检查每个已提交位置的三类实际缓存、后续输入和采样。未发生回退时保留未覆盖标记。

<a id="tp-04ap1"></a>

**TP-04AP1｜基本解码优先**　2026-12-26 用户确认[先保障基本解码，再按余量安排 MTP](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-budget)。按[图 116](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-budget)核对同批多个请求都能推进一步、但余量不足以满足所有预测上限的情况。检查基本解码机会得到保留，MTP 请求没有为同一个输入额外执行一次普通 Decode。

<a id="tp-04ap1a"></a>

**TP-04AP1a｜预测调度的主机检查**　通过 --mtp-budget-only 检查启动下限、额外验证的真实扣账、提交前撤回、多卡额度交集、单请求及连续批处理的输出连续性。检查器使用确定的模拟回执，GPU 候选计算和缓存恢复仍须独立验收。

<a id="tp-04ap1b"></a>

**TP-04AP1b｜多请求预测扣账判读**　[后台用例](../test/distributed/run_mtp_rounds.py)分别修改请求序号、预测扣账前后余额、实际提交宽度、候选、保留区间、广播和缓存位置。核对目录 20261228T155304Z_mtp_rounds_046e0c95 中的原始记录和判定原因。合成数据不代表多卡已经实际完成验证。

<a id="tp-04ap1c"></a>

**TP-04AP1c｜并发解码与预测恢复**　同一副本内对照三个贪心请求的独立与并发输出。每轮只允许 3 个位置时，三请求同批 Decode 必须各执行一步。允许 5 个位置时，要求看到三个请求同批执行，其中至少一项追加验证且至少一项保持普通 Decode。两种情况均须看到上述普通解码请求后来恢复预测，逐步核对设备输入、有效前缀、主模型页数、预测位置和实际交付。推理错误、缺少同批或恢复证据均不得通过。

<a id="tp-04ap2"></a>

**TP-04AP2｜本轮预算不足时的普通 Decode 回退**　2026-12-26 用户确认[按轮选择解码方式](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-round-fallback)。设预测上限为 4，其他条件满足时，分别给同一请求 5、4、3、2、1、0 个主模型位置。前四种情况分别验证 4、3、2、1 个候选。只给 1 个位置时执行普通 Decode 并计 1，给 0 个位置时跳过本轮，计 0 且进度不变。与加载时[缺少必要能力](#tp-04am6)和[未启用 MTP](#tp-04am7)的情形分开核对。

<a id="tp-04ap2a"></a>

**TP-04AP2a｜普通 Decode 后自动恢复 MTP**　2026-12-26 用户确认[每轮重新检查恢复条件](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-round-fallback)。按[图 117](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-round-fallback)验证资源恢复且状态就绪时自动启用预测。另覆盖主模型预算已恢复、预测资源仍不足或预测状态落后于有效前缀的情况。只要基本解码可执行，就继续普通 Decode，直到满足恢复条件。

<a id="tp-04ap2b"></a>

**TP-04AP2b｜解码方式切换时的生成连续性**　2026-12-26 用户确认[切换期间保留请求进度与采样语义](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-round-fallback)。从正式进程入口连续切换解码方式，核对请求保持 `RUNNING + DECODE`、用户配置不变，无重复 Prefill。普通 Decode 处理 X 并输出 Y 后，按[缓存进度](../docs/tp/QWEN35_PROCESS_MIGRATION.md#hybrid-cache-progress)核对主模型已处理到 X，下一轮从 Y 续算。检查失效候选不会提交，采样状态连续，输出无重复提交或遗漏，触发停止条件后不再续算。

<a id="tp-04ap3"></a>

**TP-04AP3｜MTP 启动预算下限**　2026-12-26 用户在[第 18.4 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-startup-budget)确认启用 MTP 后沿用[普通 Decode 的启动校验公式](#tp-04l26c)。按[图 118](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-startup-budget)设置最大并发数为 8、L 为 2、每请求预测上限为 4。分别核对显式和自动配置的有效值。每轮上限为 8 时不满足下限，为 9、10、37 时均满足该项校验。保持并发上限和 L 不变，在执行器支持范围内改变预测上限，核对启动门槛始终为 9。运行时的[基本解码优先](#tp-04ap1)、[按轮回退](#tp-04ap2)和[自动恢复](#tp-04ap2a)分别验证。

<a id="tp-04ap4"></a>

**TP-04AP4｜MTP 预测资源独立管理**　2026-12-26 用户确认[预测资源独立管理](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-budget)。在主模型验证数量相同的情况下，对照预测计算记录、KV 页、临时快照和工作区占用，检查预测位置不重复扣减[主模型预算](#tp-04l12g)。主模型预算充足但预测资源受限时，核对[候选数动态缩减](#tp-04an3)仍然生效。

<a id="tp-04ap5"></a>

**TP-04AP5｜按接受概率和耗时调整验证规模**　2026-12-26 用户确认[第 18.4 节的后续优化方向](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-budget)。参考 DeepInfer 的变长验证机制，在[基本解码优先](#tp-04ap1)和资源上限内，结合候选接受概率与实测耗时选择每个请求参与验证的候选数 K。与仅按可用资源决定验证规模的方案对照，记录 K、接受数量、实际耗时与有效输出吞吐量，核对[计数规则](#tp-04l12g)保持一致。

<a id="tp-04aq1"></a>

**TP-04AQ1｜TP 组的 MTP 验证输入**　2026-12-26 用户确认[第 18.5 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-tp-graph)。从正式进程入口以 Eager 运行 TP2、TP4。改变批次顺序和每请求的预测数量，按请求 UUID、资源代次及生成步对照各卡的上轮输出和候选序列。核对主模型输入逐位置相同，单个请求验证 4 个候选时，整个副本按 5 个位置[计入预算](#tp-04l12g)。

<a id="tp-04aq2"></a>

**TP-04AQ2｜TP 组的 MTP 接受结果**　2026-12-26 用户确认[第 18.5 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-tp-verify)。覆盖首个拒绝、中途拒绝、全部接受和中途停止。分别核对通过一致性验证的各卡独立计算路径和[Rank 0 广播路径](#tp-04ob3)。同次执行各卡使用的候选与有效输出 ID 必须完全相同。检查分歧时停止受影响的续算，正常时[只回报一次](#tp-04o2a)。随机采样的分布验证见 [TP-04AN8](#tp-04an8)。

<a id="tp-04aq3"></a>

**TP-04AQ3｜TP 组的 MTP 有效缓存进度**　2026-12-26 用户确认[第 18.5 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-tp-verify)。按[图 119](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-tp-verify) 拒绝 C，逐卡核对本卡 KV、卷积历史和递归状态与普通 Decode 处理完 X、A、B 时的对应分片一致，下一轮都从 F 续算。改变各卡进度反馈顺序，核对[公共进度只更新一次](#tp-04g2)，无额外逐层或逐轮屏障。

<a id="tp-04aq3a"></a>

**TP-04AQ3a｜多卡预测记录判读**　[Python 夹具](../test/distributed/run_mtp_tp.py)覆盖各卡记录交错、根卡以外的词表 ID、拒绝、候选尾部不一致、末次输出偏差、错误保留位置、代次、缺失与重复记录。模拟不执行集合通信。

<a id="tp-04aq3b"></a>

**TP-04AQ3b｜稠密 TP 贪心预测对照**　[正式生成对照](../test/distributed/run_mtp_tp.py)覆盖 TP2、TP4 的单候选、跨页、跨分块和前缀开关，逐卡核对验证输入、主模型接受数、末次实际广播输出和两套 KV 的有效位置。独立记录同一并行配置下的生成比对等级、退出与清理。

<a id="tp-04aq4"></a>

**TP-04AQ4｜MTP 验证图的捕获范围**　2026-12-26 用户确认[第 18.5 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-tp-graph)。先用 Eager 记录有效输出和缓存进度，再核对预热时各卡捕获的操作及固定地址。检查预测使用 Eager，接受判断、缓存提交与回退、结果回报留在图外。MTP 验证规格与普通 Decode 规格分别管理，预热状态不进入正式请求。

<a id="tp-04aq4a"></a>

**TP-04AQ4a｜MTP 验证槽复用记录判读**　[Python 检查器](../test/distributed/run_mtp_rounds.py)在 `20261229T014609Z_mtp_rounds_49c7a8ec` 复核原 34 项，新增同批三槽和 6 种错误记录，41 项退出码 0。

<a id="tp-04aq4b"></a>

**TP-04AQ4b｜MTP 验证槽独占与复用**　[稠密执行器](../src/distributed/qwen35_executor.cpp)按本卡并发上限设置验证槽。每轮 15 个位置的三项设备检查要求每卡同批三个不同请求同时占槽，核对使用序号、验证长度、实际保留进度和逐请求输出。普通解码和没有预测历史的请求不借槽。

<a id="tp-04aq4c"></a>

**TP-04AQ4c｜验证段 KV 页表与拷贝记录判读**　[Python 模拟](../test/distributed/run_mtp_cache.py)在 `20261229T015422Z_mtp_cache_d8a4c262` 覆盖跨页、满页、回退后重新分配，以及记录缺失、映射变动、拒绝位置写错等 14 类故障。原 21 项同时通过。

<a id="tp-04aq4d"></a>

**TP-04AQ4d｜验证段预分配与设备写页**　[C++ 执行器](../src/distributed/qwen35_executor.cpp)在验证前核对可写页。单卡 `--mtp-cache-only` 的 6 个设备用例需逐位对照每层 K、V 入池前后的 FP16 数据，并验证回退后的有效缓存。未执行设备检查，验证图捕获另验。

<a id="tp-04aq4e"></a>

**TP-04AQ4e｜多位置验证输入记录判读**　[Python 模拟](../test/distributed/run_mtp_cache.py)在 `20261229T020205Z_mtp_cache_687b5946` 核对跨页后按保留长度续算，拒绝缺失、截断、首项不符、被拒候选不符及使用旧位置的证据。与原 38 项合计 44 项模拟通过。

<a id="tp-04aq4f"></a>

**TP-04AQ4f｜设备端验证输入与位置准备**　[C++ 稠密前向](../src/models/qwen3_5.cpp)使用设备位置行。[单卡验收](../test/distributed/run_mtp_cache.py)从主模型实际使用的固定区回读完整验证输入，按已确认采样和验证回执逐段核对。此项只验收输入，无权替代写页和图回放检查。

<a id="tp-04aq4g"></a>

**TP-04AQ4g｜验证投影与批次采样行判读**　[Python 记录对照](../test/distributed/run_mtp_scores.py)在 `20261229T020954Z_mtp_scores_018dbfcb` 覆盖不等宽分片、混合单步、整段与单行覆盖、截断、失效代次和数值告警。模拟通过只证明记录判读。

<a id="tp-04aq4h"></a>

**TP-04AQ4h｜验证投影的固定存储与批次转换**　[C++ 执行器](../src/distributed/qwen35_executor.cpp)每个验证槽复用独立的 FP16 词表投影，直接转换到当前批次连续的 FP32 采样行。三个并发请求使用 5 或 15 个 Token 预算。设备检查需要对照实际分片、每行结果及生成序列，未运行。

<a id="tp-04aq4i"></a>

**TP-04AQ4i｜等长多请求预测顺序判读**　[Python 判读](../test/distributed/run_mtp_scores.py)以实际提交顺序为准，每张卡独立检查等长多请求的预测与验证，允许不同卡交错。`20261229T021657Z_mtp_scores_6c118cee` 中新增 15 项覆盖两轮换序、提前验证、缺失、重复、混排误入及身份或宽度不符。

<a id="tp-04aq4j"></a>

**TP-04AQ4j｜等长批次先预测后验证**　[C++ 稠密进程执行器](../src/distributed/qwen35_executor.cpp)在等长多请求纯验证时先核对所有缓存，再依次生成候选并按原顺序执行主模型验证。逐卡核对预测顺序、生成结果、各自回退位置和分数行，单请求和混排保留原路径。此项不包含验证图捕获。

<a id="tp-04aq4k"></a>

**TP-04AQ4k｜验证前向工作区记录判读**　[Python 判读](../test/distributed/run_mtp_process.py)独立按单卡模型维度计算 FP16 逻辑字节数，核对各验证步的宽度、容量和复用次序。`20261229T022607Z_mtp_process_e8f3c7a4` 中新增 14 项覆盖短尾、零验证、容量漂移、身份越界、缺失与重复。

<a id="tp-04aq4l"></a>

**TP-04AQ4l｜稠密验证前向工作区复用**　[C++ 执行器](../src/distributed/qwen35_executor.cpp)只为启用预测的实例预留一份本卡工作区，[稠密模型](../src/models/qwen3_5.cpp)串行复用中间张量，请求独占隐状态。通过正式入口核对稳定地址和实际输出，未覆盖 CUDA Graph 捕获。

<a id="tp-04aq4m"></a>

**TP-04AQ4m｜验证段两种 KV 布局的证据检查**　在 [Python 缓存专项](../test/distributed/run_mtp_cache.py) 中按源布局解析页记录，保留错位、别名、覆盖和拒绝后缀检查。本次模拟目录 `20261229T023427Z_mtp_cache_0f10157d` 共 44 项通过，其中 17 项为页映射模拟。

<a id="tp-04aq4n"></a>

**TP-04AQ4n｜稠密验证按原始布局直接写页**　[稠密模型](../src/models/qwen3_5.cpp)的非融合验证保留按位置排列的 K、V，融合路径沿用按头排列。[CUDA 写页](../src/devices/cuda/attention/fastllm-attention.cu)只向已保留的页追加。单卡 6 例要求核对写页前后逐位一致及生成输出。

<a id="tp-04aq4o"></a>

**TP-04AQ4o｜逐位置递归证据判读**　[Python 进程专项](../test/distributed/run_mtp_process.py)的 `work_reuse`、`work_partial`、`work_fused` 分别模拟变长复用、部分缺行和路径未命中。`20261229T024019Z_mtp_process_9834231e` 中共 40 项模拟通过。

<a id="tp-04aq4p"></a>

**TP-04AQ4p｜稠密验证逐位置递归复用**　[C++ 模型](../src/models/qwen3_5.cpp)逐行借用固定缓冲区的卷积、BA 和递归结果，执行原单步 CUDA C++ 算子。[进程专项](../test/distributed/run_mtp_process.py)的 `row_short` 与 `row_cross` 需要真机核对实际路径、输出和保留范围。

<a id="tp-04aq4q"></a>

**TP-04AQ4q｜原生分页验证段镜像与设备读取**　以 [C++ 页池检查器](../tools/src/tp_paged_cache_check.cpp) 中的 `ft_paged_mirror_current` 和 `ft_paged_mirror_device` 核对原生分页后端的单请求多位置入口。两例均需对照独立计算的因果均值，保留全部 64 个输出。模型端逐层实测仍见 [TP-04AQ4n](#tp-04aq4n)。

<a id="tp-04aq4r"></a>

**TP-04AQ4r｜原生分页验证段过期镜像拒绝**　[Python 报告](../test/distributed/run_ft_paged_cache.py)要求所有四个拒绝用例恰好出现一次。显式保证同源时，只要主机表与本层请求记录不符就拒绝。未声明同源时仍使用设备表。

<a id="tp-04aq4s"></a>

**TP-04AQ4s｜原生分页多位置图跨页回放**　[分页检查](../tools/src/tp_paged_cache_check.cpp)对原生后端单次捕获，逐次改写物理页序、页数与尾长。三次回放保留 1536 个元素并核对因果均值。

<a id="tp-04aq4t"></a>

**TP-04AQ4t｜FlashInfer 多位置图跨页回放**　使用 [分页检查报告](../test/distributed/run_ft_paged_cache.py) 的 `--cuda --flashinfer` 路径。设备须支持 FlashInfer，单独记录真实路径与误差，不能以原生后端代替。

<a id="tp-04aq5"></a>

**TP-04AQ5｜MTP 验证图的匹配与回放**　2026-12-26 用户确认[第 18.5 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-graph-selection)。保持请求数为 4，分别使用每请求 5 个和 3 个验证位置。核对全组选择对应的验证图，普通 Decode 的 Graph 4 不参与匹配。批次换序后更新本卡映射，检查各卡确实回放并遵循[集合通信顺序](#tp-04al3)，逐请求与相同输入的 Eager 验证结果对照。

<a id="tp-04aq5a"></a>

**TP-04AQ5a｜验证图逐卡能力与共同规格判读**　[Python 启动报告](../test/distributed/run_mtp_graph_plan.py)覆盖异构上限、非共同能力、关闭补齐、伪造交集和越界规格。`20261228T190941Z_mtp_graph_plan_98bfb3f0` 退出码 0，只检查启动报告。

<a id="tp-04aq5b"></a>

**TP-04AQ5b｜验证图选图与进程组计划**　[C++ 计划检查](../test/distributed/decode_graph_plan_check.cpp)验证 4 个请求每项 5 或 3 个位置，拒绝非法能力、长度和帧后缀。缺少精确规格时保留原始验证输入，实际捕获和回放另见 TP-04AQ4、TP-04AQ5。

<a id="tp-04aq5c"></a>

**TP-04AQ5c｜单请求验证图执行记录判读**　[判读入口](../test/distributed/run_mtp_graph.py)在 `20261229T030412Z_mtp_graph_30de66c7` 完成 31 个模拟用例，覆盖规格缺失、生命周期、错位、重复或丢失回放及缩短候选时的路径核对。仅为记录模拟。

<a id="tp-04aq5d"></a>

**TP-04AQ5d｜稠密单请求验证图与变长回退**　[进程对照](../test/distributed/run_mtp_graph.py)对每种 TP 规模分别覆盖无验证、候选缩短、单候选、跨页、分块五个场景。逐卡检查选择和实际回放次数，与普通 Eager 的真实生成对照。复用 TP-04AQ6b 原有用例并额外核验验证图，不重复累计执行数。

<a id="tp-04aq5e"></a>

**TP-04AQ5e｜等长多请求验证图记录判读**　[Python 专项检查](../test/distributed/run_mtp_batch_graph.py)在 `20261229T031454Z_mtp_batch_graph_042388dd` 退出码 0。核对不同请求排列、规格声明、阶段边界、重复和丢失的回放、非共同规格及错误槽位。此结论仅适用于模拟记录。

<a id="tp-04aq5f"></a>

**TP-04AQ5f｜两请求和四请求等长验证图及三请求回退**　[常驻在线入口](../test/distributed/run_generation_rounds.py)在 TP1、TP2、TP4 分别以 2、3、4 个请求运行，要求在同一实例中观察 5 和 3 两个验证宽度，三请求禁用验证补齐。实际捕获、换序、保留与生成结果须通过设备检查。

<a id="tp-04aq6"></a>

**TP-04AQ6｜MTP 验证前的 Eager 回退**　2026-12-26 用户确认[第 18.5 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-graph-selection)。覆盖不同请求的 K 分别为 4 和 2、某卡无兼容图及缓冲区不满足回放条件。允许回退且全组均未提交验证时，核对原候选及验证位置，确认只执行一次，避免误走[普通 Decode](#tp-04ap2)。已有卡可能提交时，沿用[图失效处理](#tp-04al5)，核对没有单卡切换或重复提交。

<a id="tp-04aq6a"></a>

**TP-04AQ6a｜验证回退与普通图证据判读**　[Python 夹具](../test/distributed/run_mtp_graph.py)核对完整接受、拒绝后普通回放、漏算、重复覆盖、卡间步号分歧、预测历史和实际回放输入。只验证证据判读。

<a id="tp-04aq6b"></a>

**TP-04AQ6b｜验证回退与普通图设备对照**　[正式进程入口对照](../test/distributed/run_mtp_graph.py)以相同设备组及输入对照普通 Eager 与开启预测和普通图的生成，覆盖仅够普通解码、单候选、跨页和分块。逐卡核对实际验证保留范围、普通回放次数与设备槽。单独统计两类路径，不将普通图回放记为验证图回放。

<a id="tp-04aq7"></a>

**TP-04AQ7｜MTP 预测阶段的图捕获评估**　2026-12-26 用户确认[第 18.5 节的后续评估方向](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-tp-graph)。以只捕获主模型验证前向为对照，分析候选间的依赖、图外状态更新和额外显存开销。按同一生成配置评估扩大捕获范围的收益。

<a id="tp-04aq8"></a>

**TP-04AQ8｜MTP 变长验证图评估**　2026-12-26 用户确认[第 18.5 节的后续评估方向](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-tp-graph)。以各请求按实际候选数量执行 Eager 为对照，核对变长输入的请求边界、验证结果和有效缓存进度，评估可复用规格及收益。

<a id="tp-04aq9"></a>

**TP-04AQ9｜MTP 验证图的填充隔离评估**　2026-12-26 用户确认[第 18.5 节的后续评估方向](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-tp-graph)。对照未填充的 Eager 批次，检查填充位置不参与真实请求的候选接受、随机数消耗、缓存提交和输出。普通 Decode 的[填充隔离](#tp-04ak2)单独验收。

<a id="tp-04aq10"></a>

**TP-04AQ10｜MTP 验证图的捕获规格评估**　2026-12-26 用户确认[第 18.5 节的后续评估方向](../docs/tp/QWEN35_PROCESS_MIGRATION.md#mtp-tp-graph)。在相同模型、请求、预测配置及缓存条件下，对照 Eager 与不同预热规格的实际执行路径，分别记录预热时间、显存占用、验证图命中率、端到端延迟及有效输出吞吐量。[图 120](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-mtp-graph-selection) 的选图条件与具体规格列表分别核对。

<a id="tp-04ar1"></a>

**TP-04AR1｜故障组回收与资源隔离**　2026-12-26 用户确认[第 19.1 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#worker-group-recovery)。从正式进程入口触发[组级故障](#tp-04s7)，分别覆盖旧 Worker 未全部退出、超时仍未收齐退出状态和进程已回收但资源安全性不明。核对协调器未创建替代组，未将[隔离资源](#tp-04ab1)计入可用容量，并报告失败原因。

<a id="tp-04ar1a"></a>

**TP-04AR1a｜空闲会话的故障交接**　[常驻会话专项](../test/distributed/run_session_io.py)增加四项主机控制用例。直接在服务读取处等待，核对没有新请求时能收到故障、迟登记仍能观察失败、正常退出不误报、重建不继承旧通知，并检查子进程、描述符和健康组身份。2026-12-28 的 9 组 206 项 Python 模拟仅覆盖既有会话与入口兼容性，未启动 C++ 进程。

<a id="tp-04ar2"></a>

**TP-04AR2｜受影响 TP 组的自动重建**　2026-12-26 用户确认[第 19.1 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-worker-group-recovery)。以 TP4 的 Worker 2 异常退出为例。确认旧组已回收且重建所需资源可安全使用后，核对原协调进程自动创建完整的四个 Worker，按原配置建立新会话。检查[旧会话迟到应答](#tp-04l3f)不会改变新组状态。恢复期间[健康独立副本继续服务](#tp-04s10)。

<a id="tp-04ar2a"></a>

**TP-04AR2a｜空闲组重建控制流程**　通过[会话专项](../test/distributed/run_session_io.py)主机模式分别验证首次成功、加载失败后恢复、尝试耗尽、同一协调进程多次故障、关闭时中止和健康组拒绝重建。每次重启前核对旧组全部退出，按实际创建次数计数。控制模式只使用真实子进程和握手，加载失败由检查器注入。2026-12-28 的 8 组 180 项 Python 兼容模拟未执行此 C++ 检查。

<a id="tp-04ar3"></a>

**TP-04AR3｜进程组自动重建次数限制**　2026-12-26 用户确认[第 19.1 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-worker-group-recovery)。分别模拟部分 Worker 创建失败、权重加载失败和通信初始化失败。记录每次重建的起止时间、进程身份、清理结果和故障报告，核对每次尝试前均已完成[上一组的安全回收](#tp-04ar1)。达到上限后仍清理最后一次创建的资源，停止自动重建。具体次数和间隔与[指令重试](#tp-04q9)分开配置。

<a id="tp-04ar4"></a>

**TP-04AR4｜重建后恢复接单**　2026-12-26 用户确认[第 19.1 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#worker-group-recovery)。延迟一张卡完成初始化，检查故障组未提前接单。对照[全组启动条件](#tp-04m1)，核对新组分片匹配、通信可用、缓存池初始化完成，启用 CUDA Graph 时按配置重新预热。恢复接单后从正式入口提交新请求，核对新组的实际生成结果。

<a id="tp-04ar4a"></a>

**TP-04AR4a｜空闲组恢复与副本路由模拟**　2026-12-28 [后台专项](../test/distributed/run_worker_recovery.py)经正式模型工厂验证 TP1、TP2、普通 DP、慢回调、旧成员存活、错误身份、容量变化、重建失败和关停。证据 20261228T055953Z_worker_recovery_ecfe8844，28 项通过。另有 52 组共 1172 项模拟及兼容性回归通过。模拟协调器启动真实子进程，未执行原生编译、权重重载或 GPU 推理，实机见 [TP-04AR4](#tp-04ar4)。

补充三项专用模拟。用进程文件描述符使本用例创建的子进程退出，复用设备专项的身份核验和三级输出比对流程，固定合成输出。证据 20261228T060422Z_worker_recovery_f9b8587d，共 31 项模拟通过，另有 5 组 108 项兼容回归通过。

<a id="tp-04ar4b"></a>

**TP-04AR4b｜空闲组重载后真实生成**　[设备专项](../test/distributed/run_worker_recovery.py)只使用新启动的协调器。分别使单卡 Worker 和双卡组的末卡退出，检查原协调器未变、全组替换、启动与退出证据、输入及采样参数一致、流式输出和最终结果一致，再按项目三级规则判定重建前后生成。实机报告待补。

<a id="tp-04s10c"></a>

**TP-04S10c｜健康副本在重载期间独立生成**　[设备专项](../test/distributed/run_worker_recovery.py)使用普通 DP2，每副本一张卡。要求另一副本在故障组恢复前完成独立请求并保持身份。重建后原副本再次接单，逐次记录生成结论和进程清理证据。实机报告待补。

<a id="tp-04as1"></a>

**TP-04AS1｜未执行请求保留原队列**　2026-12-26 用户确认[第 19.2 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-requests-during-recovery)。在故障组已有排队请求 D、E 时触发 Worker 异常退出，核对恢复期间未将它们下发给故障组，队列顺序、等待时间及请求 UUID 均保留。新组就绪后核对实际准入和生成结果。另检查已被抢占的请求不会仅凭排队状态丢失执行历史。

<a id="tp-04as2"></a>

**TP-04AS2｜未对外输出的 Prefill 重算**　2026-12-26 用户确认[第 19.2 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-requests-during-recovery)。在 C 已预填充 4096 个 Token 时触发组故障，核对新组从完整输入重新计算，结果与无故障对照一致。分别检查输入缺失、已输出或输出情况不明时明确报错。细化[旧资源隔离](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-unknown-finishing)与重算资格的衔接，验证同一次提交仍可取消，旧批次不重发、已收尾对象不重新激活、[旧会话迟到反馈](#tp-04l3f)不影响新执行。

<a id="tp-04as3"></a>

**TP-04AS3｜Decode 中断反馈**　2026-12-26 用户确认[第 19.2 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-requests-during-recovery)。让 A、B 在不同生成步遭遇同一 TP 组故障，分别检查流式和非流式输出。核对客户端收到明确错误，已发出的 Token 不重复，部分结果不作为正常完成返回。重建成功后不自动恢复这两个请求。

<a id="tp-04as4"></a>

**TP-04AS4｜收尾请求的故障清理**　2026-12-26 用户确认[第 19.2 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#requests-during-recovery)。在请求已因正常停止或取消进入收尾后触发组故障。核对原结束原因不变，旧资源未确认安全时持续隔离，迟到反馈不会导致[重复归还](#tp-04s15)。确认所有参与卡完成清理后再结束请求。

<a id="tp-04as5"></a>

**TP-04AS5｜故障期间的新请求路由**　2026-12-26 用户确认[第 19.2 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#requests-during-recovery)，[第 19.3 节](../docs/tp/QWEN35_PROCESS_MIGRATION.md#coordinator-recovery)沿用同一规则。分别在 Worker 组故障和协调进程崩溃时发送新请求。有健康副本时核对实际路由和生成结果，无可用副本时核对客户端收到服务不可用。故障副本恢复接单前不参与新请求分配。[健康副本已有请求的持续服务](#tp-04s10)独立验收。

<a id="tp-04as6"></a>

**TP-04AS6｜恢复期间的取消和超时**　2026-12-26 用户确认[第 19.2 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#requests-during-recovery)。在等待原组恢复期间，对首次排队和允许重算的请求分别触发取消与超时。核对取消只命中目标 UUID，等待恢复不会重置期限，新组就绪与取消或超时同时发生时遵守[结束事件裁决规则](../docs/tp/QWEN35_PROCESS_MIGRATION.md#finish-reason-priority)。

<a id="tp-04as7"></a>

**TP-04AS7｜重建最终失败时结束等待**　2026-12-26 用户确认[第 19.2 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-requests-during-recovery)。分别覆盖[旧组无法安全回收](#tp-04ar1)和[重建次数耗尽](#tp-04ar3)。核对等待准入及等待重算的请求均能收到明确错误，不无限等待，不重复通知已结束的请求。资源安全性未确认时，不能因客户端已收到错误就恢复可用额度。

<a id="tp-04as1a"></a>

**TP-04AS1a｜故障组请求交接主机检查**　[原生控制用例](../tools/src/tp_check.cpp)在初始化、分块计算或收尾时注入失败。重建后核对优先级和入队顺序、取消与原时限、完整输入的新代、无交付证据时拒绝重算、Decode 不重发以及收尾原因保留。用受控后端验证 C++ 调度，不覆盖 GPU 进程退出及模型重载。

<a id="tp-04as3a"></a>

**TP-04AS3a｜在途请求的服务回执模拟**　2026-12-28 [恢复专项](../test/distributed/run_worker_recovery.py) 20261228T061456Z_worker_recovery_3a1f47e7 中新增 6 项。模拟重建成功后重算、逐步交付后中断、收尾时保留长度原因，以及错误组序号、非法资源代次、输出记录不符。该次专项合计 37 项，同轮另有 1172 项兼容模拟。仅检查 Python 服务的应答与故障记录，未运行原生检查或设备推理。

<a id="tp-04as2a"></a>

**TP-04AS2a｜在途故障注入与进度判定模拟**　2026-12-28 [专项](../test/distributed/run_inflight_recovery.py) 20261228T063519Z_inflight_recovery_1a5f6cee 使用四个模拟进程场景和七个合成进度场景，检查注入位置、请求身份、重算区间和原请求重放。另有 304 项兼容模拟。未使用原生协调器或设备。

<a id="tp-04as2b"></a>

**TP-04AS2b｜分块 Prefill 中途故障后重算**　[设备专项](../test/distributed/run_inflight_recovery.py)在分块前向后终止本次专用会话的一个 Worker，核对原 UUID 已完成部分输入但尚未采样、新代从零覆盖原输入，重算和重建后的独立提交分别与无故障生成比较。仅覆盖 1025 Token 输入，不替代 [4096 Token 进度及禁止重算条件](#tp-04as2)。

<a id="tp-04as3b"></a>

**TP-04AS3b｜流式 Decode 中断后停止生成**　[设备专项](../test/distributed/run_inflight_recovery.py)在第二个流式 Token 时注入组故障，核对已交付内容、逐步采样记录及中断错误，验证未重新执行原请求，新组能接受后续提交。多请求和非流式场景仍见 [TP-04AS3](#tp-04as3)。

<a id="tp-04as6a"></a>

**TP-04AS6a｜等待重建的停止回执模拟**　2026-12-28 [重建专项](../test/distributed/run_recovery_failure.py) 20261228T062958Z_recovery_failure_d10c2429 中的 10 个停止场景。模拟协调器收到测试端放行信号前禁止新组就绪。核对首次等待和 Prefill 的取消、原始期限、恢复后的新请求，以及提前超时、错误时限、未发送取消、异常输出、旧组未回收和错误组序号。另有 12 项最终失败检查，分项结论见 [TP-04AS7a](#tp-04as7a)。

<a id="tp-04as6b"></a>

**TP-04AS6b｜等待重建的调度主机检查**　[原生控制检查](../tools/src/tp_check.cpp)让模拟装载任务等到控制线程交付停止结果后才能完成。分别注入运行中 Prefill 取消和等待项到期，核对新组只接收剩余项。另查取消与时限同时满足时保留取消原因。该项不启动真实 GPU。

<a id="tp-04as7a"></a>

**TP-04AS7a｜重建最终失败的服务反馈模拟**　2026-12-28 [服务专项](../test/distributed/run_recovery_failure.py) 20261228T062321Z_recovery_failure_4c9dd518。四个并发提交分别处于等待、预填充、解码和收尾，倒序返回，核对每个 UUID 的步数、原原因和已转交片段。另查未登记、回收失败、普通 DP 健康副本继续服务及八种坏帧。只覆盖模拟协调器与正式 Python 入口。

<a id="tp-04as8"></a>

**TP-04AS8｜运行中请求的透明恢复**　2026-12-26 用户确认[第 19.2 节的后续讨论方向](../docs/tp/QWEN35_PROCESS_MIGRATION.md#requests-during-recovery)。后续评估如何核对已对外输出的位置，恢复模型缓存和采样进度，避免生成内容重复或缺失。与首版未输出 Prefill 的从头重算分开评估。

<a id="tp-04as9"></a>

**TP-04AS9｜已接收请求的跨副本迁移**　2026-12-26 用户确认[第 19.2 节的后续讨论方向](../docs/tp/QWEN35_PROCESS_MIGRATION.md#requests-during-recovery)。后续评估已接收请求切换副本时的执行归属、输入与状态转移、取消及结果去重。首版新到达请求的[健康副本路由](#tp-04as5)单独验收。

<a id="tp-04at1"></a>

**TP-04AT1｜协调进程故障检测与副本隔离**　2026-12-26 用户确认[第 19.3 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-coordinator-recovery)。从正式进程入口分别触发协调进程异常退出、连接中断但进程仍在运行和正常停服。核对 Python 服务停止向失联副本提交新请求，未将断连直接视为进程已退出，正常停服不触发重启。确认未新增守护进程。

<a id="tp-04at2"></a>

**TP-04AT2｜协调进程故障后的整组回收**　2026-12-26 用户确认[第 19.3 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-coordinator-recovery)。以 TP4 为例，记录故障前的进程组和四个 Worker 身份。覆盖 Worker 自行退出、残留 Worker 被回收、回收超时和资源安全性不明。核对 Python 服务只处理所属进程组，无法安全回收时停止重建并上报。客户端收到错误不能代替回收确认。

<a id="tp-04at3"></a>

**TP-04AT3｜新会话与副本重建**　2026-12-26 用户确认[第 19.3 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-coordinator-recovery)。核对新旧会话、协调进程和 Worker 的身份及设备、Rank、模型与并行配置。检查重建期间未复用失效连接，旧消息无法改变新会话的请求、结果和资源记录。

<a id="tp-04at3a"></a>

**TP-04AT3a｜普通 DP 重建流程**　2026-12-28 的 `20261228T050556Z_dp_recovery_d6e38e88` [重建测试](../test/distributed/run_dp_recovery.py)。通过本机模拟进程核对 TP1 和 TP2 新旧身份、候选就绪前不可接单、旧负载回调失效、启动失败后回收、已提交和未提交请求的不同处理、无健康副本、取消与停服。未模拟真实显存或集合通信。

<a id="tp-04at4"></a>

**TP-04AT4｜副本就绪后恢复路由**　2026-12-26 用户确认[第 19.3 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-coordinator-recovery)。延迟一张卡初始化，分别模拟权重校验失败、通信不可用和必要预热未完成。核对上述阶段均未向新副本提交请求，旧会话的就绪应答无效。新会话就绪后从正式入口验证实际路由与生成结果。

<a id="tp-04at5"></a>

**TP-04AT5｜协调进程自动重启上限**　2026-12-26 用户确认[第 19.3 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#fig-coordinator-recovery)。连续触发协调进程创建失败和部分 Worker 加载失败，核对每次尝试及对应的清理记录。达到上限后检查最后一次创建的进程均被处理，故障副本保持隔离并报告失败。具体上限和间隔留待配置设计。

<a id="tp-04at5a"></a>

**TP-04AT5a｜普通 DP 重建配置**　2026-12-28 的 `20261228T050556Z_dp_recovery_d6e38e88` [重建测试](../test/distributed/run_dp_recovery.py)。校验普通进程 DP 的成对参数、边界、非整数和并行模式。未确定项目默认次数或间隔。

<a id="tp-04at6"></a>

**TP-04AT6｜确定未提交的请求保留**　2026-12-26 用户确认[第 19.3 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#coordinator-recovery)。在 Python 已接收但尚未提交时触发协调进程故障。分别验证使用健康副本、等待原副本恢复和恢复最终失败的结果。核对原请求 UUID、取消关系和时限仍有效，取消或超时后不会再次提交。

<a id="tp-04at7"></a>

**TP-04AT7｜已提交或提交情况不明的请求**　2026-12-26 用户确认[第 19.3 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#coordinator-recovery)。在发送中断、已进入 C++ 队列、Prefill 尚未输出、Decode 已流式输出时分别触发协调进程故障。核对客户端收到中断信息，已有内容不重复发送，任何副本都未自动重放原请求。与[协调进程存活时可重算的 Prefill](#tp-04as2)对照。

<a id="tp-04at8"></a>

**TP-04AT8｜已完成响应的保护**　2026-12-26 用户确认[第 19.3 节设计](../docs/tp/QWEN35_PROCESS_MIGRATION.md#coordinator-recovery)。在最终响应已经发出但旧进程仍有清理工作时触发协调进程故障。核对原结果不变，客户端只收到一次终止通知，后续故障仅按副本恢复流程处理。

<a id="tp-04at9"></a>

**TP-04AT9｜请求状态持久化**　2026-12-26 用户确认[第 19.3 节的后续讨论方向](../docs/tp/QWEN35_PROCESS_MIGRATION.md#coordinator-recovery)。后续评估需要保留的请求输入、调度进度及对外输出记录，核对持久化时机、恢复一致性与运行开销。与[请求透明恢复](#tp-04as8)分开讨论。

<a id="tp-04at10"></a>

**TP-04AT10｜协调进程热备**　2026-12-26 用户确认[第 19.3 节的后续讨论方向](../docs/tp/QWEN35_PROCESS_MIGRATION.md#coordinator-recovery)。后续评估故障时如何确认原协调进程已停止控制本副本，以及备用进程如何取得一致的请求与资源记录。首版继续由现有 Python 服务按需创建新会话。

<a id="tp-04au1"></a>

**TP-04AU1｜删除前保留可回滚的 Git 版本**　在删除前记录可回滚的 Git 提交、构建及部署配置。核对可以定位并检出保留版本，区分重新部署旧版本和[运行中禁止自动回退](#tp-04j4)的要求。

<a id="tp-04au2"></a>

**TP-04AU2｜旧线程调度与线程级 TP 移除**　依据[依赖清单](#tp-04a)逐项核对旧请求调度、线程级 TP 及其调用方，确认不再有入口可创建旧后端。与进程后端复用的部分按[公共组件保留范围](#tp-04au5)单独核对。

<a id="tp-04au3"></a>

**TP-04AU3｜后端选择参数与旧配置退出**　核对命令行帮助、生成的配置和各入口不再提供后端选择。覆盖连字符和下划线两种旧参数及配置文件中的旧线程选项，检查有明确错误，未静默忽略。仍能正常设置 TP 卡数和设备。

<a id="tp-04au4"></a>

**TP-04AU4｜旧后端专属构建和打包项移除**　核对构建目标、编译源文件列表、安装规则和发行包清单，确认没有旧线程后端专属依赖。保留公共算子及基础组件的构建和安装规则。

<a id="tp-04au5"></a>

**TP-04AU5｜共用组件与进程内部线程保留**　从进程推理入口核对公共计算路径和生成结果。依据[协调进程的线程分工](#tp-04l27)，核对服务通信、调度与控制、GPU Worker 通信仍能正常完成各自职责。

<a id="tp-04au6"></a>

**TP-04AU6｜移除后的干净构建**　记录删除后的提交、构建配置、命令和退出码。在干净目录中核对编译与链接结果，确认不依赖旧对象文件、旧库或历史构建缓存。

<a id="tp-04au7"></a>

**TP-04AU7｜移除后的发行包安装**　使用[干净构建](#tp-04au6)的产物生成发行包，在没有旧版包和本地源码覆盖的环境中安装。记录包版本、安装结果及实际加载的原生库和进程程序路径。

<a id="tp-04au8"></a>

**TP-04AU8｜移除后的正式入口验证**　按[依赖清单](#tp-04a)从已安装发行包逐入口核对 CLI、HTTP、WebUI、工具调用、Python 和 C/C++ 接口。逐入口保留进程身份、请求、输出及异常证据，不以单个入口通过推断其他入口通过。

<a id="tp-04au9"></a>

**TP-04AU9｜移除后的 Qwen3.5 回归**　按[单卡、生命周期和扩展范围](../docs/tp/QWEN35_PROCESS_MIGRATION.md#model-validation)复测清单内的 Qwen3.5 组合。各模型类型、并行配置与功能保留独立结果，迁移期间的旧版对照仅作参考。

<a id="tp-04au10"></a>

**TP-04AU10｜移除后的 Qwen3 回归**　通过新发行包复测清单内的 Qwen3 组合，核对实际生成结果、连续请求及资源回收。保留原基线、配置和本次输出。

<a id="tp-04au11"></a>

**TP-04AU11｜移除后的 Qwen2 MoE 回归**　通过新发行包复测清单内的 Qwen2 MoE 组合，记录模型执行路径、实际生成结果及请求结束后的资源清理情况。

<a id="tp-04au12"></a>

**TP-04AU12｜移除后的普通 DP 回归**　通过正式入口提交多副本请求，按已保留的路由配置核对副本选择、逐请求输出和完成后的资源归还。

<a id="tp-04au13"></a>

**TP-04AU13｜移除后的 Attention DP/EP 回归**　在保留的 Attention DP/EP 配置下核对实际参与计算的副本和专家组、逐请求生成结果及清理记录。保留各组合的独立证据。

<a id="tp-04au14"></a>

**TP-04AU14｜移除后的 PD 回归**　按已保留的 PD 部署组合核对请求分配、缓存传递、生成结果和资源归还。本次结果关联删除后的发行版本，历史测试记录保留原适用范围。

</details>

<a id="ep-01"></a>

<details>
<summary>EP-01｜前缀缓存命中/未命中输出一致性｜未通过</summary>

2026-12-16 用户回传的[热缓存单请求](#repo-10c)与[清空后并发 8](#repo-10d)共 90 条，
其中 40 条未命中请求全部与关闭缓存时的基线逐 token 一致。复用 1,023 个 token 的
50 条请求均在第 99 个生成位置首次与基线不同，基线选 20，命中选 3。Eager 与 CUDA Graph
各复现 25 条，均按 Top-5 接受，未执行容差级。单请求和并发 8 均可复现。
输出分歧与 11 月一致。此次尚未核对更早的 logits 差异、每条序列不同位置数或首个差异算子。
同日用户明确跳过此问题，保留记录，不继续采集或修改推理代码。后续更名回归转至 [REPO-07D](#repo-07d)。

七个诊断与复验子步骤保留如下；本次仅整理文档，不恢复已回退的诊断代码。

原始需求与历史记录：

- [ ] **Attention DP/EP：批次不变模式下，前缀缓存命中与未命中的输出不一致**

记录日期：2026-11-21。
实现：专家 Gate/Up、Down 批次不变 GEMM 已实现；前缀命中差异尚未修复，临时诊断已回退。
验证：专家算子和部分无缓存生成已通过；缓存相关完整生成仍 FAIL，证据见下文。
下一步：先讨论最小验证方案，再定位首差；本次状态整理不恢复诊断代码或启动 GPU 测试。

## 问题范围

模型为 Qwen1.5-MoE-A2.7B-Chat，FP16，四张 V100-SXM2-32GB，Attention DP=4 / EP=4。
开启批次不变模式，每请求输入 1024 Token、输出 128 Token，贪心生成、禁用 EOS 提前结束。
当前专家 GEMM 算子验证及部分无缓存完整生成用例已通过，但完整生成验收仍有失败。

最小关注用例：

- `prompt1024_output128_graph0_hot_c1_simultaneous`
- `prompt1024_output128_graph0_cold_c8_simultaneous`

完整矩阵日志中，Graph 开启时也出现对应缓存场景失败。现有详细诊断针对上述两个 Eager 用例。

## 2026-11-20 历史证据

- 热缓存、单请求：5 个请求均复用 1023 Token，全部与无缓存单请求基准不同。
- 每轮冷启动、并发 8：20 个未命中请求全部与基准一致；20 个复用 1023 Token 的请求全部不同。
- 上述 25 个命中请求都从第 99 个生成 Token 开始分歧：实际 Token 为 3，基准为 20；
  每个完整输出序列有 29 个位置不同。
- 同一轮、同一 rank 的命中/未命中请求，在相同输入 Token 历史下比较已保存的 logits：
  5 轮 × 4 个 rank × 第 2、79 步，共 40 组比较全部存在数值差异。
- 第 2 步最大绝对差约为 0.038，平均绝对差约为 0.007，151934 个元素不同；
  第 79 步最大绝对差约为 0.041，平均绝对差约为 0.006，151935 个元素不同。
  完整精度以服务器 logits 对比目录中的 `diagnosis.json` 为准。
- 各轮、各 rank 在同一采样位置的上述差异统计相同。第 2、79 步选出的 Token 仍相同，
  第 99 步才出现输出 Token 分歧。第 2 步是已保存位置中最早观察到差异的位置，
  不能据此断定它就是首次发生数值差异的步骤。

这里的 `cold` 指每轮开始前清空缓存，缓存功能仍启用；四个 rank 各有一个活动请求槽位。
并发 8 时，后续排队的相同 Prompt 请求可以复用前面请求刚保存的前缀，因此一轮包含
4 个未命中请求和 4 个命中请求。请求编号不代表实际准入先后。

## 待讨论与验证

- [ ] 优先验证用户提出的假设：目前只完成专家 Gate/Up、Down GEMM 的不变性处理，
  其他环节在“完整计算 1024 个输入 Token”与“恢复 1023 个 Token 的 KV 后计算最后 1 个 Token”
  两种条件下可能产生差异。该假设尚未证实，不能直接认定具体算子或缓存复制错误。
  实现：专家处理已落地，其他环节未因该假设直接替换。验证：现有日志证明两条路径有差异，
  尚不能证明具体原因。下一步：确定同输入条件下的最小对照方案。
- [ ] 比较恢复的 KV 与对应原始 KV，并定位最后一个输入 Token 在两条路径中
  首次出现差异的层或算子；保持同输入、同权重、同位置及正式执行路径。
  实现：此前临时前缀逐层诊断已回退，当前没有保留该次诊断入口。
  验证：缺少已确认的 KV 对比及逐层首差结果。下一步：讨论后再决定恢复或重做采集支持。
- [ ] 检查诊断采集是否影响结果，先核对重放，再做逐层归因。
  实现：尚未完成该项对照。验证：缺少采集开启/关闭及重放的一致性结论。
  下一步：与诊断方案一起设计对照，确认采集本身不改变待定位现象。
- [ ] 依据实际首差决定最小修复范围。继续遵循“先解决已定位的 MoE 差异，再逐步完成
  全链路验证”的顺序，复用现有 CUDA Graph 流程，不预先替换整条链路。
  实现：前缀问题的修复尚未实施。验证：尚无对应修复版本的通过结果。
  下一步：定位具体差异后确定最小改动，不根据未证实的假设扩大替换范围。
- [ ] 明确测试名称与缓存口径，区分“每轮缓存从空开始”和“每个请求都不命中”。
  实现：本文已说明 cold 的含义，已有诊断输出记录逐请求复用长度；测试命名和报告口径
  尚未全面核对。验证：已观察到 cold 并发 8 同时包含命中和未命中请求。
  下一步：核对后续脚本与报告是否准确表达这两种条件。
- [ ] 后续诊断和验收脚本各自最多 50 个 case，全部后台运行，保存进程标识、日志和退出码。
  实现：规则及本轮分批后台验收入口已落实；旧完整不变性矩阵仍需按上限组织独立批次。
  验证：本轮调度器的 CPU 检查通过，服务器已有部分批次结果；后续诊断尚未验收。
  下一步：每次新增或恢复脚本时核对展开用例数、后台启动及失败证据。
- [ ] 修复后复验原始第 99 个 Token 分歧用例，再分批完成不同长度、并发、准入顺序、
  Eager/Graph 和缓存状态的完整生成验收；HF 对齐与性能结论继续独立判定。
  实现：生成验收脚本已有，前缀修复尚未完成。验证：旧扩展矩阵 FAIL，尚无修复后完整 PASS。
  下一步：修复后先复验最小失败场景，再按每脚本最多 50 项完成矩阵。

## 服务器证据位置

以下是用户服务器上的路径，当前本地工作区不保证存在。结论来自用户粘贴的服务器输出，
没有通过 SSH 读取远端文件。

- 完整生成验收目录：
  `/home/project/vllm_fastllm/test/distributed/results/20261120T101108Z_moe_invariant_background_23a493e9/20261120T101108Z_moe_batch_invariant_d4e2a5f0`
- 缓存命中与首次 Token 分歧诊断：
  `/home/project/vllm_fastllm/test/distributed/results/20261120T164429Z_moe_prefix_diagnosis_81476bc6`
- 同 rank、同历史 logits 对比：
  `/home/project/vllm_fastllm/test/distributed/results/20261120T170204Z_moe_prefix_logits_1a0b0d42`

用户已删除 `prompt1024_output128_graph0_off_c1_baseline.json`。后续读取已有结果时，
可使用失败用例保存的比较记录，以及冷启动并发 8 中未命中且与基准一致的请求作对照，
不要再把该已删除文件设为必需输入。

## 实施状态

2026-11-20 曾临时新增前缀逐层诊断支持及脚本，随后按用户要求全部回退；
这些临时修改未提交、未推送，不能认为服务器已有该诊断入口。
后续先讨论验证方案，再决定是否重新实现。此前已提交的专家批次不变实现和性能汇总保留。

</details>

## 全链路批次不变性补齐

<a id="ep-02"></a>

<details>
<summary>EP-02｜全链路批次不变性｜未通过</summary>

**当前状态（2026-11-27）**：实现：部分实现（专家 GEMM）；验证：未通过；验收：未通过。
**下一步**：定位后逐步补齐，复验完整 Token。

原始需求与历史记录：

- [ ] **在已完成的 MoE 专家 GEMM 基础上，逐步验证并补齐其余环节的批次不变性。**
  实现：当前新增的固定计算配置只接入路由专家的 Gate/Up、Down GEMM；不能据此称
  整个 MoE 或整个模型已完成批次不变性。路由、共享专家、Q/K/V 投影、Attention、
  Attention 输出投影、最终词表投影，以及归一化、RoPE、激活、残差和专家求和、
  KV 写入与前缀恢复等环节仍复用现有实现，尚未完成全链路验证与必要修复。
  验证：专家算子和部分无缓存完整生成已通过；缓存命中/未命中的完整输出仍有分歧。
  未单独替换的模块不等于已证明不满足不变性，也不能假定其已通过所有场景。
  下一步：继续按“先解决已定位的 MoE 差异，再逐步完成全链路验证”的顺序，使用正式
  输入逐层定位首差；满足要求的实现继续复用，确认差异后再补齐对应环节，
  不预先替换全部算子。复用现有 CUDA Graph 捕获与回放流程，保留缓冲与调用结构约束。
  最终验收：同模式、同请求在并发 1/4/8、不同准入顺序、Eager/Graph 及缓存
  关闭/冷/热状态下完整生成 Token 一致；HF 对齐作为独立验收，不混为同一结论。

</details>

## Attention DP/EP 交付进度与剩余验收

<details>
<summary>2026-11-21 服务器进度与验收阶段说明</summary>

2026-11-21 根据用户回传结果整理。当前首版范围为四卡 V100、Qwen1.5-MoE-A2.7B-Chat、
FP16；以下区分已确认结果与尚缺当前版本服务器报告的项目，不把“有测试脚本”视为通过。

已确认的进度：

- 服务器构建已通过，MoE 专家批次不变 GEMM 验证已通过。
- 1024 输入、128 输出、关闭前缀缓存、并发 1/4、Eager/Graph 的最小完整生成验收已通过。
- 扩展生成矩阵已返回 FAIL，已知阻塞是上述前缀缓存复用一致性问题；
  当前未取得完整服务器汇总，不能准确给出全部通过/失败 case 数量。
- 已测同一长度和输出数下、关闭缓存、并发 1/4、Eager/Graph 的旧/新路径性能。
  并发 1 的有效加速比分别为 1.199、1.179；并发 4 标记不可直接比较。
  这些是现有版本的局部结果，后续修复版本仍需按影响范围复测。
- HTTP、小模型及既有 TP/DP 回归、HF 对齐与其余生命周期结果待核对。
  已收到的本轮部分结果见下方；缺少报告不等于确定没有运行，HF 历史失败继续单独保留。

剩余工作按四个验收阶段管理；阶段数量不代表固定测试运行次数，修复后的新失败需要继续定位：

</details>

<a id="ep-01-stage"></a>

<details>
<summary>EP-01｜前缀缓存命中/未命中输出一致性｜未通过</summary>

**当前状态（2026-11-27）**：实现：部分实现（前缀未修复）；验证：未通过；验收：未通过。
**下一步**：先讨论最小诊断，定位首差。

这是 EP-01 的阶段一验收条件，与前缀问题共用状态。

原始需求与历史记录：

1. [ ] **收敛已知缓存一致性问题。** 先讨论最小验证方案，定位并修复具体差异，复验
   1024→128 的缓存命中/未命中场景及并发 1/4/8、Eager/Graph。既有第 79 个 Token
   用例与本次第 99 个 Token 用例均保留；仅在影响专家实现时补跑对应算子验证。
   实现：原专家差异已处理，前缀差异未修复。验证：无缓存最小矩阵通过，缓存矩阵失败。
   下一步：先讨论并定位前缀路径首差。

</details>

<a id="ep-03"></a>

<details>
<summary>EP-03｜完整正确性与回归矩阵｜未通过</summary>

**当前状态（2026-11-27）**：实现：部分实现（已有脚本）；验证：未通过（仅局部 PASS）；验收：未通过。
**下一步**：修复后拆分 165 项矩阵，每脚本 ≤50。

原始需求与历史记录：

2. [ ] **完成正确性与回归矩阵。** 固定修复版本，覆盖 512/1024/1792 输入、128 输出、
   并发 1/4/8、Eager/Graph、缓存 off/cold/hot、三种准入方式，每组合至少 5 轮。
   原计划为 162 个组合加 3 个长度基准，共 165 个独立 case。先拆分测试入口，
   每个脚本含基准在内最多 50 个 case，全部后台运行；分组报告必须能核对完整覆盖。
   核对并补齐受影响的小模型、原有 TP/DP 回归及独立 HF 对齐报告，不用批次一致性
   PASS 覆盖 HF 失败或其他未通过项目。
   实现：既有生成矩阵和本轮回归入口已有；165 项完整不变性矩阵的合规分批仍待落实。
   验证：只有局部通过及已知失败，缺少固定修复版本的完整覆盖报告。
   下一步：先核对本轮报告，修复后按分批清单补齐全部组合。

</details>

<a id="ep-04"></a>

<details>
<summary>EP-04｜服务与生命周期验收｜未验收</summary>

**当前状态（2026-11-27）**：实现：部分实现（已有入口/测试）；验证：部分通过；验收：未验收。
**下一步**：核对 HTTP、取消、超时等缺项。

原始需求与历史记录：

3. [ ] **完成服务与生命周期验收。** 核对正式 HTTP/CLI 入口、SSE、并发队列、断连、
   取消、超时、EOS、上下文边界、空闲 rank、Graph 捕获/回放、部分前缀命中、LRU、
   缓存清理、worker 故障及退出后的资源释放；先核对现有报告，再补缺失或受修复影响的用例。
   实现：已有正式入口和相关测试。验证：本轮候选生命周期两项通过；旧路径部分前缀
   数值检查失败，HTTP 及其余范围待核对。下一步：读取本轮分项结果，针对未通过或缺证项补验。

</details>

<a id="ep-05"></a>

<details>
<summary>EP-05｜性能与最终交付｜未通过</summary>

**当前状态（2026-11-27）**：实现：部分实现（已有报告入口）；验证：未通过（部分组 FAIL）；验收：未通过。
**下一步**：补缺失报告，修复版本重新对比。

原始需求与历史记录：

4. [ ] **补齐性能与交付材料。** 在通过功能验收的版本上测量约定矩阵，至少 5 轮，
   报告 Median、P95、CV、吞吐、TTFT/逐 Token 延迟、显存和实际执行路径；
   仅对满足可比条件的旧/新输出计算加速比。汇总固定 Git 版本、环境、运行命令、
   原始报告、已知限制和最终验收结论，并更新 `docs/performance/`。
   实现：性能比较、结构化报告和持续汇总入口已实现。验证：已有 1024→128、缓存关闭、
   并发 1/4 的历史局部结果；本轮 512 输入的 off/cold/hot 三组 PASS，1024 off/cold 和
   1792 off/cold 四组因旧路径子项失败而 FAIL，候选四组各六项均 PASS；前三组已确认
   输出一致性失败，1792 cold 的旧路径原始原因待补充。1024 hot、1792 hot 及最终报告待回传。
   下一步：核对本轮测量，功能修复后按影响范围复测，汇总最终版本证据。

</details>

Attention DP/EP 的 `load` 路由统一见 [RT-01](#rt-01)，固定 Split-K 见 [EP-09](#ep-09)，
按需分发见 [EP-10](#ep-10)～[EP-13](#ep-13)；状态统一维护在主表，详情保留范围与证据。
这些后续事项不自动扩大上述首版验收范围。

### 本轮优先事项（2026-11-21）

<a id="ep-06"></a>

<details>
<summary>EP-06｜HTTP、小模型、TP/DP、HF 回归｜未验收</summary>

**当前状态（2026-11-27）**：实现：部分实现（已有脚本）；验证：部分通过；验收：未验收。
**下一步**：核对剩余分项报告并复验失败项。

原始需求与历史记录：

- [ ] 按用户要求，先补齐 HTTP、小模型、TP/DP 回归、独立 HF 对齐及剩余生命周期检查。
  已准备分批后台入口 `test/distributed/run_attention_ep_acceptance_v100.sh`；每份独立脚本
  最多 48 项，包含旧路径及适用的真实模型批次不变模式。当前仅取得部分服务器 GPU 结果，
  尚未完成整组验收，不将脚本准备完成记为这些验收事项完成。
  实现：分批后台入口已提交并用于服务器运行。验证：本地调度检查通过，服务器部分 PASS、
  部分 FAIL，明细见下文。下一步：核对剩余报告并完成必要修正和复验。

</details>

<a id="ep-07"></a>

<details>
<summary>EP-07｜性能与交付材料汇总｜未通过</summary>

**当前状态（2026-11-27）**：实现：已实现（汇总入口）；验证：未通过（3 组 PASS / 4 组 FAIL）；验收：未通过。
**下一步**：核对 2 组缺报及完整测量数值。

原始需求与历史记录：

- [ ] 使用同一入口汇总当前版本性能及交付材料。原始结果保存到 `test/distributed/results/`，
  持续性能汇总保存到 `docs/performance/runs/`。前缀缓存问题保留待讨论；当前性能与服务验收
  不能关闭该问题，修复后的最终交付结论仍需对应版本复测与完整矩阵证据。
  实现：性能与交付材料汇总逻辑已提交。验证：本轮已回传三组性能 PASS、四组 FAIL，
  其中三组已确认旧路径 Eager/Graph 输出分歧，1792 cold 仅确认旧路径失败项，原始原因待补充；
  其余两组状态及完整性能数值待核对。
  下一步：收集本轮报告，区分当前版本结果与修复后的最终交付结果。

</details>

本轮服务器回传（2026-11-21，依据用户粘贴输出，未通过 SSH 读取）：

<a id="ep-08"></a>

<details>
<summary>EP-08｜Decode 分页容量边界用例修正｜未验收</summary>

**当前状态（2026-11-27）**：实现：已实现（测试修正）；验证：部分通过（35 项 Python）；验收：未验收。
**下一步**：服务器复跑 Eager/Graph 两批。

原始需求与历史记录：

- [ ] 复验稠密 Decode 分页 KV 容量边界（Eager/Graph）。原 `reject_kv_limit` 仍按
  连续 KV 的 256 MiB 上限预期拒绝，实际分页路径成功，导致断言失败。已将测试改为
  显式配置每页 4 Token、2 页，分别检查容量 7/8 成功、9 拒绝；检查实际页池配置、
  输出数值及失败清理。35 项纯 Python 回归检查已通过，日志位于
  `test/distributed/results/20261121T033814Z_decode_pool_cpu_ad6a9d1c/`。
  当前待服务器 GPU 验收，原始 FAIL 证据保留，不直接改判 PASS。
  实现：测试修正已提交并推送至 `sk`（`0ed9bdda`），不修改运行时容量限制。
  验证：35 项 Python 检查通过；旧 Eager/Graph 两组均确认因同一旧断言失败，新版本 GPU
  结果尚未回传。下一步：当前验收结束且服务器更新后，后台复跑两个 Decode 批次。

</details>

<details>
<summary>2026-11-21 服务器原始回传：运行目录、分项结果与失败证据</summary>

- 运行目录：`test/distributed/results/20261121T023739Z_attention_ep_acceptance_12648c88/`。
- `layer_ep1` 已 PASS；`layer_ep2` 已开始，但尚未取得该批最终结果。
- `decode_graph0`、`decode_graph1`：提取出的失败项均为 `reject_kv_limit`；原生返回
  `exit=0; status=PASS`，与旧连续 KV 超过 256 MiB 应拒绝的预期不符。
  Graph 组证据位于本次目录下 `decode_graph1/reports/20261121T025138Z_decode_67e4ffe3/summary.json`。
- 普通 DP/TP 回归四组 `dense_dp2_tp1_eager`、`dense_dp4_tp1_graph`、
  `dense_dp2_tp2_eager`、`dense_dp2_tp2_graph` 已收到 PASS 输出；这是普通稠密回归结果，
  不能替代 Attention DP/EP 全链路验收。
- 本轮四个 HF 批次均已回传 FAIL，具体阶段与已取得明细见下文；此前关于
  `hf_legacy_part2` 已通过的反馈被后续明确 FAIL 日志更正。HTTP、完整小模型结果待核对；
  九组性能已收到以下七组结果；1024 hot、1792 hot 尚未回传，不能由运行顺序推断其 PASS。
- `performance_p512_off`、`performance_p512_cold`、`performance_p512_hot`：已收到批次 PASS
  输出，具体延迟、吞吐及旧/新路径加速比仍待读取完整报告。
- `performance_p1024_off`：批次 FAIL。模型为 Qwen1.5-MoE-A2.7B-Chat、FP16，
  Attention DP=4 / EP=4，输入 1024 Token、输出 128 Token，关闭前缀缓存；
  覆盖 Eager/Graph × 并发 1/4/8，旧路径与候选各 6 项、每项重复 5 轮。
  旧路径 `legacy` 为 4 PASS / 2 FAIL；批次不变候选 `candidate` 为 6 PASS / 0 FAIL。
  旧路径失败明细：
  - `perf_prompt1024_output128_graph1_cache_off_concurrency4`：第 1 轮、第 1 个请求，
    第 79 个生成 Token 首次分歧，Graph 为 20、Eager 为 3，双方 rank 均为 0；
    该首个不同请求的输出长度均为 128，共 48 个 Token 位置不同。
  - `perf_prompt1024_output128_graph1_cache_off_concurrency8`：第 2 轮、第 1 个请求，
    第 79 个生成 Token 首次分歧，Graph 为 20、Eager 为 3，双方 rank 均为 0；
    该首个不同请求的输出长度均为 128，共 48 个 Token 位置不同。
  两项原因为 `benchmark modes used different output histories`，重现原始旧路径的
  第 79 个 Token 分歧；上述 48 是记录的首个不同请求的差异数，不能当作整组差异总数。
  外层旧/新比较对应两项为 `legacy_status=FAIL`、`candidate_status=PASS`，因此加速比
  不可直接比较；外层 FAIL 是源用例失败的传播，不是另外两个独立推理故障。
  实现：旧/新路径性能比较入口已有，本次仅更新记录，未修改运行时或放宽断言。
  验证：候选本组 Eager/Graph 对照及相关工作量、路径检查通过；该性能组未单独验收
  不同并发之间的输出一致性，不能替代完整批次不变性矩阵，也不能覆盖前缀缓存或 HF 失败。
  下一步：收集后续批次及最终汇总，保留旧路径失败证据；只对满足可比条件的结果计算
  加速比，功能修复后按影响范围复测。
  证据位于本次运行目录下
  `performance_p1024_off/reports/20261121T050010Z_moe_batch_performance_d9a916af/`：
  `legacy/summary.json`、`candidate/summary.json` 和外层 `summary.json`；
  两个失败用例的逐请求证据为 `legacy/` 下与上述完整 case 名同名的 `.json` 文件。
- `performance_p1024_cold`：批次 FAIL。模型、精度、并行配置、输入输出长度及并发矩阵
  同上述 1024 off 组；前缀缓存开启，每轮开始清空，轮内允许复用新建立的缓存。
  旧路径 `legacy` 为 4 PASS / 2 FAIL，批次不变候选 `candidate` 为 6 PASS / 0 FAIL。
  旧路径失败明细：
  - `perf_prompt1024_output128_graph1_cache_cold_concurrency4`：第 2 轮、第 1 个请求，
    第 79 个生成 Token 首次分歧，Graph 为 20、Eager 为 3，双方 rank 均为 0；
    该首个不同请求的输出长度均为 128，共 48 个 Token 位置不同。
  - `perf_prompt1024_output128_graph1_cache_cold_concurrency8`：第 5 轮、第 1 个请求，
    第 79 个生成 Token 首次分歧，Graph 为 20、Eager 为 3，双方 rank 均为 0；
    该首个不同请求的输出长度均为 128，共 48 个 Token 位置不同。
  两项原因为 `benchmark modes used different output histories`，与 off 组呈现相同的
  第 79 个 Token 分歧；48 仅是首个不同请求的差异位置数，不是整组总数。
  外层比较的两项 FAIL 均为 `legacy_status=FAIL`、`candidate_status=PASS`，
  源用例失败使对应加速比不可直接比较，不另计为独立推理故障。
  实现：本次只补充用户回传证据，未修改性能测试、推理实现或验收断言。
  验证：候选通过的是相同 cold 配置下 Eager/Graph 的对照及相关工作量、路径检查；
  本组不比较 cold 与 off 的输出，也未单独验收跨并发输出一致性，不能据此关闭前缀
  命中/未命中第 99 个 Token 分歧。此次摘要没有逐请求复用量，尚不能把两类分歧归为同根因。
  下一步：收集其余性能结果及最终汇总；缓存状态之间的一致性
  继续按独立完整生成验收处理，保留旧路径 FAIL 和不可比标记。
  证据位于本次运行目录下
  `performance_p1024_cold/reports/20261121T052603Z_moe_batch_performance_7ad6a75e/`：
  `legacy/summary.json`、`candidate/summary.json` 和外层 `summary.json`；
  两个失败用例的逐请求证据为 `legacy/` 下与上述完整 case 名同名的 `.json` 文件。
- `performance_p1792_off`：批次 FAIL。模型、精度及并行配置同上述组，输入改为
  1792 Token、输出 128 Token，关闭前缀缓存；覆盖 Eager/Graph × 并发 1/4/8。
  旧路径 `legacy` 为 4 PASS / 2 FAIL，批次不变候选 `candidate` 为 6 PASS / 0 FAIL。
  两个旧路径失败用例为：
  - `perf_prompt1792_output128_graph1_cache_off_concurrency4`
  - `perf_prompt1792_output128_graph1_cache_off_concurrency8`
  两项均在第 1 轮、第 2 个请求、第 3 个生成 Token 首次分歧；Graph 为 20、Eager 为 3，
  双方 rank 均为 1，实际路径分别为 `decode_cuda_graph` 与 `eager`。
  该首个不同请求的输出长度均为 128，有 125 个 Token 位置不同；125 不是整组差异总数，
  也不表示第 3 个位置之后每个 Token 都不同。错误仍为
  `benchmark modes used different output histories`，但首次分歧位置从此前 1024 输入的
  第 79 个 Token 提前到第 3 个；仅凭这些摘要不能确认具体根因或归因于 Graph 本身。
  外层比较对应两项为 `legacy_status=FAIL`、`candidate_status=PASS`，加速比不可直接比较；
  外层 FAIL 是源用例失败的传播，不新增独立故障计数。
  实现：本次仅记录用户回传的验证结果，未修改推理实现、测试或断言。
  验证：候选本组六项 Eager/Graph 对照及相关检查通过，结论仅覆盖该性能组；
  不替代跨并发、跨缓存状态的完整生成验收或 HF 对齐。
  下一步：补齐 1024 hot 的报告状态，收集后续性能结果及最终汇总；保留本次失败证据，
  仅对满足可比条件的结果计算加速比，功能修复后按影响范围复测。
  证据位于本次运行目录下
  `performance_p1792_off/reports/20261121T062022Z_moe_batch_performance_69e9f29c/`：
  `legacy/summary.json`、`candidate/summary.json` 和外层 `summary.json`；
  两个失败用例的逐请求证据为 `legacy/` 下与上述完整 case 名同名的 `.json` 文件。
- `performance_p1792_cold`：批次 FAIL。输入 1792 Token、输出 128 Token，开启前缀缓存且
  每轮开始清空；模型、精度、并行配置及并发矩阵同上述性能组。
  已收到候选汇总：`candidate` 六项全部 PASS；外层比较为 4 PASS / 2 FAIL。
  外层报告明确以下两项为 `legacy_status=FAIL`、`candidate_status=PASS`：
  - `perf_prompt1792_output128_graph1_cache_cold_concurrency4`
  - `perf_prompt1792_output128_graph1_cache_cold_concurrency8`
  两项比较原因均为 `outputs/cache/workload differ or a source case failed; speedup not comparable`，
  对应加速比不可用；该文字是外层可比性判定，不能当作旧路径的原始失败断言。
  实现：本次仅更新验证记录，未修改测试、推理实现或断言。
  验证：候选本组检查全部通过，已确认两个旧路径失败子项；用户本次未贴出 legacy
  原始失败明细，具体原因、首次分歧轮次、请求、Token 位置及差异数量尚未确认。
  不沿用 1792 off 的第 3 个 Token / 125 个差异位置，也不沿用 1024 组的第 79 个 Token。
  本组候选 PASS 不替代跨缓存状态、跨并发的完整生成验收或 HF 对齐。
  下一步：读取该组 `legacy/summary.json` 的原始 `reason`，必要时核对对应逐请求证据，
  再补齐失败归类；继续收集两个 hot 组状态和最终汇总。
  证据位于本次运行目录下
  `performance_p1792_cold/reports/20261121T064903Z_moe_batch_performance_594f3e4b/`，
  候选与外层结果分别为 `candidate/summary.json`、`summary.json`；旧路径原始明细待提取。
- `hf_legacy_part1` 已回传四项结论：`exact`、`top5`、`top5_near_tie` PASS，`numeric` FAIL。
  证据位于本次目录下 `hf_legacy_part1/reports/20261121T025402Z_moe_full_2c45725e/`。
  已收到四个完整推理数值用例的失败明细：Graph=0/1 × Prefix=0/1 均在 `request0`、
  `step=1`（从 0 计数，即第二个输出位置）、输入历史长 26 时有 15 个 logits 超阈值；
  四组此步实际路径均为 `eager`，最大绝对误差为 0.116。用例累计平均绝对误差为 0.009，
  失败这一步的平均绝对误差为 0.010；展示值保留三位小数，原始精度以报告为准。
  生成对齐通过只说明本组独立生成的 Token/文本一致，不代表完整词表数值验收通过。
  当前严格门槛为 `abs(FT - HF) <= 0.05 + 0.01 * abs(HF)`。日志的 `worst_vocab_id=481`
  是绝对误差最大元素：FT=12.689、HF=12.805、差值=0.116、允许误差=0.178，
  该元素本身未超阈值；15 个失败元素需从原始 logits 中另行筛出，不能把此 ID 当作超差样本。
  实现：尚未修改 HF 数值路径或放宽阈值。验证：已确认数值超差，尚未定位到具体算子；
  当前失败发生在首个请求的比较途中，后续检查不能据此算通过。
  下一步：提取实际超阈值的词表 ID、FT/HF 值与对应容差，再定位共同 Eager 路径差异；
  不将其直接归因为 Graph、前缀缓存或此前旧 KV 容量断言，也不将生成 PASS 覆盖 numeric FAIL。
- `hf_candidate_part1`：`exact`、`top5`、`top5_near_tie` PASS，`numeric` FAIL。
  四个 Graph/Prefix 组合均在 `request0 step=0`（首个输出位置）、输入历史长 25、
  实际 `eager` 路径出现 5 个 logits 超阈值，最大绝对误差 0.076，平均绝对误差 0.009。
  最大差值元素 ID=109990，FT=-0.124、HF=-0.047，允许误差约 0.050，该元素确实超阈值。
  证据位于本次目录下
  `hf_candidate_part1/reports/20261121T030535Z_moe_full_0edb7070/`。
- `hf_legacy_part2`：`exact`、`top5`、`top5_near_tie` PASS，`numeric` FAIL。
  四个 Graph/Prefix 组合均在 `request0 step=0`、输入历史长 31、实际 `eager` 路径出现
  65962 个 logits 超阈值，最大绝对误差 0.614，平均绝对误差 0.071。
  最大差值元素 ID=3056，FT=1.097、HF=0.483，允许误差约 0.055。证据位于本次目录下
  `hf_legacy_part2/reports/20261121T031706Z_moe_full_cedbc145/`。
- `hf_candidate_part2`：`exact` FAIL，`top5`、`top5_near_tie` PASS，`numeric` FAIL。
  generation 的 6 个失败项均为本组第 4 个请求（`request003`），首次 Token 分歧在
  第 5 个输出位置；覆盖 Graph=0/1 下 Prefix=0 的 cold/warm，以及 Prefix=1 的 cold。
  每项的 `failed_elements=1` 表示策略判定失败，不是完整输出只差一个 Token；
  最大绝对误差 1.298、平均绝对误差 0.062 属于生成对齐日志，不能与另一请求的 numeric
  误差混为同一比较范围。严格 Top-5 通过只说明首次分歧时双方所选 Token 互在对方 Top-5，
  不证明后续整条输出一致或实际近同分。
  numeric 的四个 Graph/Prefix 组合均在 `request0 step=1`、输入历史长 32、实际 `eager`
  路径出现 46783 个 logits 超阈值；最大绝对误差 0.350，用例累计平均绝对误差 0.030，
  失败这一步平均绝对误差 0.053。最大差值元素 ID=5360，FT=-2.241、HF=-2.592，
  允许误差约 0.076。上述展示值统一保留三位小数，完整精度以原始报告为准。证据位于本次目录下
  `hf_candidate_part2/reports/20261121T033002Z_moe_full_29c031f6/`。
  验证：已收到三组失败明细；候选第二组生成失败已确认是实际 Token 分歧，其余两组生成
  对齐通过。各组 numeric 首次失败位置不同，不能仅凭首次超差数量或最大误差比较旧/新精度。
  线索：候选第二组的失败清单未包含 Prefix=1 的两个 warm 请求；须读取相应 PASS 行、
  完整 Token 和实际前缀复用量，才能判断是否还存在同请求冷/热输出不同。
  实现：尚未针对这些 HF 失败修改代码或放宽阈值。下一步：优先读取候选第二组
  `request003` 第 5 个 Token 的双方选择、logits 与 Top-5 证据，并比较其冷/热输出；
  numeric 单独按相同输入历史定位逐层首差。批次不变性与 HF 一致性仍分别验收，
  目前不能断定 HF 差异就是“其他模块未补齐批次不变性”造成。
- `lifecycle_legacy`：`joint_lifecycle` FAIL，原因为
  `AssertionError: partial prefix changed actual logits`；`worker_failure_reaps_group` PASS。
  证据位于本次目录下 `lifecycle_legacy/reports/20261121T024434Z_moe_full_f7242e65/summary.json`。
  用户补充的误差统计为：最大绝对误差 0.025，平均绝对误差 0.004，超阈值元素 1600 个；
  此处展示值保留三位小数，完整精度以服务器原始 JSON 为准。
- `lifecycle_candidate`：`joint_lifecycle` 与 `worker_failure_reaps_group` 均 PASS；
  本用例已比较的 logits 最大/平均绝对误差均为 0.000，超阈值元素为 0。
  候选模式执行到了后续 LRU 淘汰和末尾清缓存步骤；这一组已取得通过结果。
- 该失败发生在旧路径、Graph/Prefix 开启时：先缓存输入 `[4, 5, 6]`，再为 `[4, 5, 7, 8]`
  复用两个前缀 Token；清缓存后重算相同请求，并固定后续输入 Token 历史，比较三步完整 logits。
  本检查实际阈值是 `abs(actual - expected) <= 0.008 + 0.008 * abs(expected)`；
  与真实模型 HF 数值对齐使用的阈值不同，不能混淆，也不能为通过而直接放宽。
- 旧路径断言后面的 LRU 淘汰和末尾清缓存检查没有执行到，尚未取得这些步骤的验收结果。
  本次候选模式通过的是“输入 4 Token、复用 2 Token、生成 3 Token”的短前缀场景，
  不能替代此前“输入 1024 Token、复用 1023 Token、生成 128 Token”的失败用例复验。
  旧路径差异尚未定位到具体算子或缓存恢复环节，也不能认定与第 99 个 Token 分歧同根因。

</details>

## 全项目准确性比对规则

<a id="qa-01"></a>

<details>
<summary>QA-01｜全项目准确性判定与 WARNING 迁移</summary>

**规则更新（用户确认，2026-11-28）**：生成按 `exact` → `top5` → `top5_near_tie`
逐级比较，任一通过即接受该请求；未通过单项为 WARNING，后续未执行为 SKIP。
三项均未通过才准确性整体 FAIL，不执行 numeric。执行异常、缺少证据和未完成仍 FAIL。
不同请求可在不同等级接受，整批必须全部完成且通过；历史报告不覆盖。
仅有张量输出的算子采用其专属检查，不强套 Token Top-K，不自动追加到生成验收。

**本次实现范围**：Python 共享生成比较器、HF 生成入口、逐请求报告与根汇总、
批次验收行数、PD Token ID 入口。C++/CUDA 推理、采样、KV 和通信没有改动。
真实生成只运行一次矩阵，不再启动 numeric 参考进程；旧 topk/exact 参数为三级规则
兼容别名。PD HTTP 仅有 Token ID，exact 不同时先记录 WARNING；缺候选证据作为
未能完成比较处理，不伪造 Top5 PASS。该剩余范围见 PD-06。

**已验证范围**：见 QA-02；服务器真实模型与其他独立入口的迁移仍单列，当前状态以主表为准。
2026-11-26 的“前三项任一失败仍整体 FAIL、numeric 最后仅警告”规则已被本次用户指令替代；
旧规则运行报告仅作历史证据保留。

</details>

<a id="qa-02"></a>

<details>
<summary>QA-02｜三级生成判定、汇总及退出码的 CPU 回归</summary>

**约定范围与证据（2026-11-28）**：只验证 Python 比较与编排，模型/native/HTTP 执行使用替身，
不编译、不访问 GPU。5 份独立后台脚本共 45 个测试方法全部通过、退出码均 0，
每份展开的独立用例不超过 50。覆盖逐级短路、三级均失败、WARNING、无 numeric、
缺证据、未完成、中断、执行错误、混合接受等级和批次报告数量；完成代码 Review，
修正上层验收器仍按旧 47 行而非新 39 行计数的问题后补充回归通过。
结果均有命令、PID、stdout/stderr、退出码和 Markdown/CSV/JSON/XLSX：

- `test/distributed/results/20261128T131408Z_test_generation_alignment_b189f674`：14 个方法。
- `test/distributed/results/20261128T131408Z_test_qwen_moe_generation_alignment_bf024cd0`：8 个方法。
- `test/distributed/results/20261128T131408Z_test_qwen_moe_alignment_all_0ca66e40`：8 个方法。
- `test/distributed/results/20261128T131408Z_test_pd_generation_acceptance_04c962d3`：4 个方法。
- `test/distributed/results/20261128T132013Z_test_attention_ep_acceptance_f10a61a8`：11 个方法。

该范围不等于全项目入口迁移完成，不替代服务器编译、GPU 或 PD 候选证据验收。

</details>

## PD 分离实现清单

迁移后的验证范围见 [PD 测试命令与 protocol 说明](../docs/pd_disaggregation/TESTING.md)。

### 本次 C++/CUDA 版本四项验证（2026-11-27 确认）

依据：用户明确确认截图列出的四项均已验证通过；以下结论属于本次 C++/CUDA 版本，
与 2026-11-26 迁移前的 Python 版本 PASS 分开记录。确认日期不代替实际运行时间。
本次原始报告目录、Git 提交、产物加载路径和设备环境尚未回传，后续补充归档；
不从旧版报告推定本次环境或退出码。此次只更新待办，本地未编译、未复跑。
四个阶段各自验收成功；PD 完整功能、模型输出、部署矩阵和性能结论仍按对应事项管理。

<a id="pd-v01"></a>

<details>
<summary>PD-V01｜C++/CUDA 编译与加载｜验收成功</summary>

**当前状态（2026-11-27）**：实现：已实现；验证：已通过（用户确认）；验收：验收成功。
**下一步**：关联模型与生命周期验收见 PD-01。

- [x] **C++/CUDA 编译与加载：验收成功。**
  编译与加载：原生扩展和模型执行器编译成功，运行时成功加载本次构建产物。
  依据：用户本次确认；范围限于本项构建/加载检查或现有测试矩阵。

</details>

<a id="pd-v02"></a>

<details>
<summary>PD-V02｜协议与逻辑映射（protocol）｜验收成功</summary>

**配对修复后的回归证据（用户回传，2026-11-27）**：
`test/distributed/results/20261127T151030Z_pd_protocol_9144c29a`，41/41 PASS，退出码 0，
用户展示的 `stderr.log` 为空。范围为控制、映射及模拟完成事件，不代表真实 CUDA IPC
或模型生成通过；本地未代跑。服务器实际 Git 提交及扩展摘要待从本轮报告 metadata 补充。

原验收记录：

- [x] **协议与逻辑映射（protocol）：验收成功。**
  protocol：41 个现有用例全部通过。覆盖 TP 逻辑映射、八种策略基本选取、MoE 配置、身份/范围校验、完成判断、取消、容量预算及历史 KV 保留。传输完成事件仍为模拟，真实 GPU 内容由 PD-V04 验证。
  依据：用户本次确认；范围限于本项构建/加载检查或现有测试矩阵。

</details>

<a id="pd-v03"></a>

<details>
<summary>PD-V03｜Router 重试边界（router）｜验收成功</summary>

**配对修复后的回归证据（用户回传，2026-11-27）**：
`test/distributed/results/20261127T151030Z_pd_router_64534fa5`，20/20 PASS，退出码 0，
用户展示的 `stderr.log` 为空。完整服务/PD 两种路径均通过；400/401/404 仅尝试一次，
429/500/503、连接中断及未响应的部分输出尝试两次，取消或已响应后不自动重试。
报告中的预期 HTTP/连接异常是拒绝路径证据，case 结果均为 PASS。
范围为正式 Router 与 HTTP 故障注入，不包含 KV 执行或真实 GPU 故障；本地未代跑。
服务器实际 Git 提交及扩展摘要待从本轮报告 metadata 补充。

原验收记录：

- [x] **Router 重试边界（router）：验收成功。**
  router：20 个现有用例全部通过。覆盖完整服务/PD 两种模式下的 HTTP 错误、连接中断、部分输出、取消和已响应边界；允许重试和禁止重试的行为符合用例断言。
  依据：用户本次确认；范围限于本项构建/加载检查或现有测试矩阵。

</details>

<a id="pd-v04"></a>

<details>
<summary>PD-V04｜真实 GPU 传输（ipc）｜验收成功</summary>

**当前状态（2026-11-27）**：实现：已实现；验证：已通过（24/24）；验收：验收成功。
**下一步**：真实模型与 D→P 集成见 PD-22。

- [x] **真实 GPU 传输（ipc）：验收成功。**
  ipc：24 个现有用例全部通过。覆盖实际 GPU 的 pull / push、KV 分片切分与合并、接收内容精确一致、错误交接拒绝后目标不变、取消后停止后续提交及在途访问结束后释放。逻辑 TP 分片检查不等于相同卡数的真实模型部署验收。
  依据：用户本次确认；范围限于本项构建/加载检查或现有测试矩阵。

</details>

<a id="pd-v05"></a>

<details>
<summary>PD-V05｜非 PD 单请求生成基线（普通 TP1）</summary>

**验收对象**：Qwen1.5-MoE-A2.7B-Chat 普通 TP1 完整服务，经正式 Router 生成一个
非流式请求；检查实际输出 Token 数、Token 范围、模型标识、usage、结束原因及非空文本，
保存请求与输出，作为后续 PD 对照的基线。该对象不包含 PD、流式、并发、随机采样或性能验收。

**用户服务器证据（2026-11-27）**：用户回传 `full_tp1_greedy_output32` 为 PASS，
退出码 0；实际 Prompt 25 Token、输出 32 Token，`finish_reason=length`。
Prompt 为“请用一句话介绍北京。”；报告对应固定 seed、贪心生成和忽略 EOS 停止的配置。
用户同时提供了实际生成文本；本次只检查生成与输出结构，不把文本通顺或固定长度通过
当作 PD exact、模型参考实现一致性或自然 EOS 停止语义通过。

测试通过服务器结果目录中的 `check.py` 调用正式 HTTP Router（8001），后端为
`full0` 完整服务（8300）。既有服务启动身份为 `96e58929e1464a1bb7a3de1366ccc474`；
具体基线目录、Git 提交及生成的完整报告仍保存在用户服务器，本地未代跑，尚未取得这些文件。
末尾 Transformers 的无 PyTorch/TensorFlow/Flax 提示来自 Tokenizer 客户端环境；
本次 FT 原生生成已成功，不将此提示当成功能失败。

</details>

<a id="pd-v06"></a>

<details>
<summary>PD-V06｜PD 生成正确性：pull、TP1→TP1、Graph/Prefix 关闭</summary>

**验收对象**：Qwen1.5-MoE-A2.7B-Chat，P 使用 GPU 3、D 使用 GPU 2，各为普通
DP1×TP1；通过 8000 PD Router 与 8001 基线 Router 比较实际输出 Token，要求现有
15 个 generation 用例全部 PASS、退出码 0。Graph 和 Prefix Cache 均关闭；本轮未开启
D→P 回传，多轮用例只覆盖携带完整历史输入的生成。其他传输模式和部署组合独立验收。
最初 P=GPU 1、D=GPU 2 的部署因不支持 P2P 失败；调整只更换 P 的物理 GPU，失败证据保留如下。

**通过证据（用户回传，2026-11-27）**：运行目录
`test/distributed/results/20261127T075011Z_pd_generation_63771bdb`，监督进程 PID 6565；
用户回传退出码 0、汇总 PASS，15 个 case 均 PASS，实际输出 Token ID 的 exact 比较全部通过。
部署为 P 使用 GPU 3、D 使用 GPU 2，基线仍为 GPU 0 上的完整服务。覆盖：

- Prompt 长度 1、128、511、512、513，各含流式与非流式，10 个 case 均生成 8 个 Token。
- 仅首 Token：25 Token 输入，生成 1 个 Token；固定种子采样：25 Token 输入，生成 8 个 Token。
- 并发 2、4；以及携带完整历史输入的 3 轮对话。

本次未开启 D→P 回传；多轮通过不扩展为回传复用通过。报告中的单次延迟不是性能验收，
未包含故障注入、Graph/Prefix 开启、push、其他并行规模或 Attention DP/EP 组合。
判定依据是用户服务器报告，本地未复跑、未编译。原始报告和逐 case 证据仍在服务器，
具体 Git 提交待补充；不因这些信息尚未复制到本地而扩大本项已约定的验收条件。

**首次失败历史证据（用户回传，2026-11-27）**：运行目录
`test/distributed/results/20261127T064714Z_pd_generation_85f9dca6`，监督进程 PID 5617；
部署目录 `test/distributed/results/20261127T063957Z_pd_generation_deploy_4ef26f4b`。
用户回传退出码 1，15 个用例均为 `HTTPError: HTTP Error 503: Service Unavailable`。
启动测试前 full/P/D 和两个 Router 的健康检查通过；随后 D 的健康接口返回 503、
`healthy=false`、`load=0`，已完成拷贝批次和字节数均为 0。该计数只说明没有记录到
成功完成的传输，不能据此断言从未提交传输或确定 GPU 故障原因。

本次没有得到可用的 PD 输出 exact 对照结果，按功能故障记 FAIL，不能归为数值 WARNING。
用户贴出的 D 服务 stderr 为空，Router stderr 只有 Tokenizer 环境提示，未取到原生
stderr/stdout 内容。当前生成测试未保存 HTTPError 的响应正文，服务健康响应也未给出
详细失败原因；下一步提取内部诊断、首个失败 case 的堆栈和实际原生日志，再定位及修复。
结果来源是用户服务器回传；本地未代跑、未编译，服务器 Git 提交仍待补充。

**补充诊断（用户回传，2026-11-27 06:56:48 UTC）**：D 的 `/internal/evidence`
返回 200，`healthy=true`，启动编号仍为 `89d80f8d1dc84262aa3d6be1eb4c4cae`；
监听进程 PID 5295、原生 worker PID 5473。请求记录已为空，GPU 拷贝计数仍为 0，
`eager_decodes=0`，KV 池 16 页全部空闲。首次失败堆栈指向调用 PD Router 的
`actual = request(...)`，不是基线 Router 请求。P/D 原生日志路径已找到，用户贴出的
日志内容为空。当前健康恢复不能覆盖之前 FAIL，也不能证明已修复；现有代码会在交接
记录过期且释放后删除对应传输任务，可能一并清除影响健康判断的失败记录。下一步仅
复现首个请求并立即保存 HTTP 错误正文及 P/D 内部记录，避免原始异常再次随清理丢失。

**单请求复现定位（用户回传，2026-11-27）**：诊断退出码 1，Router 转发前 P、D
均健康；请求 `07b65c5c507f4a7d81d882e6156d4c01`、交接
`d2ba680c44124f66925abe84e98615ac` 在 D 内部记录中保存错误：
`RuntimeError: GPU pair lacks P2P; CPU fallback disabled`。P 的 `prefill_done=true`、
错误为空；D 未完成任何 GPU 拷贝，未执行 Decode。C++ 传输后端在提交拷贝前查询
接收 GPU 对来源 GPU 的 P2P 访问能力，不支持时触发该拒绝；这不是输出数值差异。
本次部署为 P 使用物理 GPU 1、D 使用物理 GPU 2，之前已通过的 IPC 验证使用 GPU
0、1，不能将那一对设备的通过结论扩展到任意组合。下一步核对服务器拓扑、设备 UUID
及实际映射，选择支持 P2P 的组合重新部署，再验证同一 TP1→TP1 配置。CPU 中转仍属
PD-23 后续范围，本轮不取消能力检查或绕过拒绝。诊断目录保存在用户服务器
`PD_PROBE_DIR` 中，具体目录名尚未回传；本地仅核对源码和记录证据，未编译、未代跑。

**拓扑确认（用户回传，2026-11-27）**：`nvidia-smi topo -p2p r/w` 均显示 GPU
0↔1、2↔3 为 `OK`，其他跨组组合为 `TNS`（Topology not supported）。`topo -m`
显示组内为 `PHB`、跨组为 `SYS`，与 GPU 1→2 的能力检查拒绝一致。GPU 2 的 UUID
为 `GPU-8810ca4f-27b1-f7af-c2ab-5248d3b67bb8`，GPU 3 为
`GPU-c5f9bbcc-53cf-9ec4-3eeb-749bb3534b0c`。后续复验部署安排为：完整基线继续
使用 GPU 0、D 继续使用 GPU 2，仅将 P 从 GPU 1 迁至 GPU 3；P、D 仍各为普通
DP1×TP1，传输模式和生成配置保持原范围。服务仍需看见双方 GPU，不能只给 P 暴露
GPU 3 而隐藏 D 的 GPU 2。当时该安排尚未执行、尚未获得新的生成报告，拓扑查询成功
不代表 PD 生成验收成功。

**P 迁移准备中止（用户回传，2026-11-27）**：目录
`test/distributed/results/20261127T072458Z_pd_p_gpu3_a97071bb` 的迁移脚本退出码为 1，
原因是按 CLI 参数匹配到两个候选进程；脚本在发送 SIGTERM 前主动拒绝，没有停止
旧 P，也没有启动新 P。仅凭这些参数不能区分实际服务与可能携带相同参数的启动包装
进程。后续迁移脚本须同时匹配当前网络命名空间中 TCP 8100 的监听 PID 和 P 服务参数，
仅在得到唯一匹配时停止旧服务；仍在新的独立日志目录执行，不覆盖本次失败证据。

**部署调整就绪（用户回传，2026-11-27 07:46:44 UTC）**：修正后的迁移脚本在
`test/distributed/results/20261127T074013Z_pd_p_gpu3_0097369e` 保存日志，按 TCP 8100
监听 PID 定位并停止旧 P 5294，启动新 P 6390。用户显存信息显示 GPU 1 已空闲、GPU 3
已分配模型显存；P、D 的健康接口均返回 200、`healthy=true`，PD Router 中两者也均
健康。新 P 的启动编号为 `a268ede421fc43569f37e24280c3f548`，与 Router 登记一致；
D 的启动编号仍为 `89d80f8d1dc84262aa3d6be1eb4c4cae`。模型标识保持一致。
该健康检查只确认迁移后服务和路由就绪；当时尚无新部署生成结果，之后的 15 个 exact 用例证据见上文。

</details>

<a id="pd-v07"></a>

<details>
<summary>PD-V07｜PD 生成正确性：push、TP1→TP1、Graph/Prefix 关闭</summary>

**验收对象**：继续使用 Qwen1.5-MoE-A2.7B-Chat，P=GPU 3、D=GPU 2，各为普通
DP1×TP1；Graph 和 Prefix Cache 均关闭，不开启 D→P 回传。通过使用 `push` 的 Router
与同模型同配置的完整服务基线比较实际输出 Token，要求现有 15 个 generation 用例
全部 exact PASS、退出码 0。与 PD-V06 分开记录，使用新的运行目录。

**通过证据（用户回传，2026-11-27）**：用户回传 `push_p_tp1_d_tp1_graph0_cache0`
的退出码 0、汇总 PASS，15 个 case 均 PASS，实际输出 Token ID 的 exact 比较全部通过。
覆盖 Prompt 长度 1、128、511、512、513 的流式/非流式生成（10 个 case，各输出 8 个
Token），仅首 Token（25 输入、1 输出）、固定种子采样（25 输入、8 输出），并发 2、4，
以及携带完整历史输入的 3 轮对话。部署沿用本轮 P=GPU 3、D=GPU 2 和完整服务基线配置。

该多轮用例未开启 D→P 回传，不代表回传复用验收；单次延迟不作为性能验收。
Graph/Prefix 开启、其他并行规模、Attention DP/EP、故障注入与压力仍独立验证。
结果来源为用户服务器汇总，本地未代跑、未编译；本次输出未包含运行目录、监督进程 PID
及 Git 提交，待补充，不借用前次 pull 的目录或编号，也不因此扩大本项既定验收条件。

</details>

<a id="pd-v08"></a>

<details>
<summary>PD-V08｜真实服务生命周期：push、TP1→TP1、Graph/Prefix 关闭</summary>

**计划对应关系**：原 13 步计划的第 8 步“取消与资源释放”。本轮为复用现有部署而提前执行；原第 7 步仍为“并行模式组合”，编号不变，其余组合继续待验。

**验收对象（2026-11-27 提议的下一验证阶段）**：复用当前 Qwen1.5-MoE-A2.7B-Chat
的 P=GPU 3、D=GPU 2、普通 TP1→TP1 部署，Graph/Prefix 关闭，使用 push Router。
隔离测试期间不运行其他客户端请求；执行 `lifecycle` 的 7 个用例，要求全部 PASS、退出码 0：

- 拒绝错误启动身份和已过期请求，不修改目标请求记录。
- 登记后、P 源数据就绪、D 接收准备、传输完成四个阶段的取消；重复取消可收敛，资源占用解除。
- 客户端收到首个输出后断连，请求释放，Router 不重新发起请求。

使用独立运行目录，保存服务证据、命令、PID、日志与报告。测试模式必须与 Router 的
实际模式一致；不能仅改变测试标签。该对象不包含 GPU/rank 破坏性故障、所有在途取消
时机、失联租约恢复或压力验收，也不以正常生成 PASS 代替上述检查。

**通过证据（用户回传，2026-11-27）**：运行目录
`test/distributed/results/20261127T083126Z_pd_lifecycle_5bd2155c`。
用户先回传 7 个用例日志 PASS，随后回传 `exit_code=0` 和 `summary.md` 汇总 PASS。
`old_boot`、`expired` 均为 `rejected=true`、`target_unchanged=true`；
`announce_only`、`source_ready`、`target_ready`、`transfer_ready` 均为
`cancelled=true`、`released=true`；`client_disconnect` 为 `released=true`、`retries=0`，
请求 ID 为 `41e6275b1a1546a485eb00f602fec3f1`。共 7/7 PASS，符合本项既定通过标准。
结果来自用户服务器，本地未代跑、未编译。此次验收只覆盖上述 push TP1→TP1 场景，
不扩展到 pull、其他配置或 GPU/rank 破坏性故障；实际 Git 提交及完整报告保留在服务器，待补充归档。

</details>

<a id="pd-v09"></a>

<details>
<summary>PD-V09｜真实服务生命周期：pull、TP1→TP1、Graph/Prefix 关闭</summary>

**计划对应关系**：同属原计划第 8 步，与 PD-V08 按传输模式分别验收，不是原计划第 9 步“真实服务管理”。

**验收对象（2026-11-27 提议）**：在 PD-V08 完成后，保持相同模型、P/D GPU 和
Graph/Prefix 配置，使用 pull Router，在独立结果目录执行同一组 7 个生命周期用例。
通过标准和隔离要求同 PD-V08；模式为 pull，不能复用 push 报告作为本项验收。

**通过证据（用户回传，2026-11-27）**：用户根据本次 `pd_pull_launch` 返回的目录读取
结果，回传 `exit_code=0`、`summary.md` 汇总 PASS，7 个 case 均为 PASS。
`old_boot`、`expired` 均为 `rejected=true`、`target_unchanged=true`；
`announce_only`、`source_ready`、`target_ready`、`transfer_ready` 均为
`cancelled=true`、`released=true`；`client_disconnect` 为 `released=true`、`retries=0`，
请求 ID 为 `247c9cc69b3e4b5c8afe1be7bce8f2d5`。本次 `transfer_ready` 的交接 ID 为
`50b7a05f581d4c2b95f35626e82e5d20`，与 push 运行分别记录。

该证据来自用户服务器，本地未代跑、未编译。回传未显示具体运行目录、监督进程 PID
和 Git 提交，待补充归档，不借用 push 的目录。通过范围为本项约定的 pull TP1→TP1、
Graph/Prefix 关闭的 7 个拒绝、取消和断连用例，不扩展到其他配置或 GPU/rank 破坏性故障。

</details>

<a id="pd-v64"></a>

<details>
<summary>PD-V64｜第 8 步混合部署 pull 取消与资源释放</summary>

**用户授权范围（2026-11-28）**：暂停第 7 步后，用户同意继续第 8 步并要求服务器命令。
复用 P=普通 TP1/GPU3/8100、D=Attention DP2/EP2/GPU0,2/8200、原 pull Router=8000，
Graph/Prefix/回传关闭；full=GPU1/8300 与其 Router=8001 保留，本轮不调用 full 生成。
本项执行现有生命周期入口的 7 个用例：错误 boot、过期请求拒绝；登记后、P 源就绪、
D 接收准备、传输完成四阶段取消（含重复取消）；收到首 Token 后客户端断连且不重试。
通过标准为 7/7 PASS、子进程退出码 0，并核查服务身份/配置/worker 不变、健康空闲、
本轮新请求均释放、控制消息收尾、未调用 full 的请求和执行状态不变。

C++ 负责正式协议、配对、取消与资源管理，CUDA 负责原生计算与 KV 传输；Python
仅复用现有测试入口、后台编排、收集证据及报告。正式入口调用方式和 7 项断言保持原样。
只从 V63 已保存脚本提取白名单辅助函数定义，不执行 V63 主流程；校验源摘要，使用
V63 最新完成快照核对部署。现有生命周期脚本复制到本轮结果目录，保存摘要，避免
修改仓库源码；没有 git 更新、模型重启、编译、候选接口或第 7 步补证。

命令使用独立启动锁、公共 PD 锁、已有目录/活跃任务检查；后台记录 PID、完整命令、
stdout/stderr、退出码、GPU/CUDA/架构/提交信息及 Markdown/CSV/JSON/XLSX 报告。
不与其他客户端并行发请求。该项不包含所有在途取消时机、rank/GPU 破坏性故障或性能。
已有 TP1→TP1 的 PD-V08/V09 不重复执行。

本地 Review、Python AST 与 Bash 语法检查已完成；后台 CPU 模拟检查目录
`test/distributed/results/20261128T152319Z_pd_step8_command_cpu_481cee76`，12/12 PASS、退出码 0。
覆盖两种模式与 7 项清单、报告失败保留、未释放阻止 push、已取消但已释放的记录、
worker/full 变化、超时清理、部分报告、独立导入与避免候选依赖。未编译、未运行 GPU；
以上仅为当时代理本地检查，服务器执行证据见下。

**验收来源（用户服务器回传，2026-11-28）**：
`test/distributed/results/20261128T152653Z_pd_v64_v65_lifecycle_19cb2d3f/pull`，
`exit_code=0`、`summary.md` 为 PASS，7/7 通过。错误 boot 和过期请求均
`rejected=true`、`target_unchanged=true`；四阶段取消均 `cancelled=true`、
`released=true`；首输出后断连 `released=true`、`retries=0`，请求 ID 为
`1d413592acfd457dba276e5514e48c23`。传输完成后取消的 transfer 为
`36c7edd40ac14808afd27d0fd2824309`。

总流程的 `preflight`、`pull_lifecycle`、`pull_released_and_healthy` 均 PASS，
pull stderr 为空。本项 7 项约定范围验收成功；不代表全部在途取消时机、故障、性能或
第 7 步生成准确性通过。原 TP1→TP1 报告保留；本项已结束，不重复启动。

</details>

<a id="pd-v65"></a>

<details>
<summary>PD-V65｜第 8 步混合部署 push 取消与资源释放</summary>

**用户授权范围（2026-11-28）**：接续 PD-V64，复用同一 P/D、输入及执行配置，
只新建临时 8002 push Router。运行同样 7 个生命周期用例，模式与实际 Router 一致；
要求本组 7/7 PASS、退出码 0，服务健康空闲、身份不变、请求释放、full 未被调用。
本组与 pull 分别保存退出码及四格式报告，不能借用另一种模式的通过结论。

pull 用例出现 FAIL 但后续核查确认服务健康、资源已释放时，可以继续本组采证，
总报告保留 pull FAIL 并返回非零；若 pull 后未释放、服务不健康或身份变化则不启动本组。
清理只针对本轮拥有的测试子进程和临时 Router，不停止原 P/D/full 或 8000/8001 Router。
超时或错误均保留日志；原始 V63 结果不覆盖，第 7 步保持暂停。

后台命令、本地 12 项 CPU 检查及范围限制同 PD-V64。

**验收来源（用户服务器回传，2026-11-28）**：
`test/distributed/results/20261128T152653Z_pd_v64_v65_lifecycle_19cb2d3f/push`，
`exit_code=0`、`summary.md` 为 PASS，7/7 通过。错误 boot 和过期请求均拒绝且
目标记录不变；四阶段取消均完成释放；首输出后断连 `released=true`、`retries=0`，
请求 ID 为 `0efd1d0afe47481083fd00b4685beab8`。传输完成后取消的 transfer 为
`c65ceb6081774092bd0fdf7da13c579d`。

总流程 `push_router_ready`、`push_lifecycle`、`push_released_and_healthy`、
`temporary_process_cleanup` 均 PASS，总退出码 0；主流程、pull、push 的 stderr
均为空。Router 首次 Connection refused 后正常就绪；框架探测提示未导致本轮失败。
临时进程清理完成，原模型服务身份与健康核查通过、未调用 full 的状态保持不变。
本组与 PD-V64 合计 14/14 通过，本轮约定范围完成，不重复启动；第 7 步继续暂停，
4 个未决生成 case 保持待验，不以本轮生命周期通过代替生成准确性或完整故障验收。

</details>

<a id="pd-v10"></a>

<details>
<summary>PD-V10｜生成正确性：pull、TP1→TP1、Graph 开启 / Prefix 关闭</summary>

**计划对应关系**：原计划第 6 步的新配置；不改变 PD-V06/V07 和 PD-V08/V09 已通过范围。

**验收对象（2026-11-27 下一步安排）**：沿用同一模型、Prompt Token ID 和采样设置，
P 使用物理 GPU 3，D 使用物理 GPU 2，非 PD 对照服务使用 GPU 0；均为普通 DP1×TP1。
D 与对照服务实际开启 Decode CUDA Graph，Prefix Cache 和回传保持关闭。
复用现有 Router；服务重启后先确认健康状态及启动身份已更新，再后台运行 pull 的
15 个生成用例，保存独立结果目录。

**通过标准**：15/15 实际输出 Token ID exact PASS、退出码 0；保存配置及测试前后
原生状态，确认 D、对照服务 Graph 已启用、发生成功捕获且回放计数增加。
测试 profile 只是标签，不能代替真实 Graph 配置与执行证据。P 只做 Prefill，
不要求 P 的 Decode Graph 回放计数增加。本项不覆盖 Prefix 开启、其他并行组合、
性能或计算与传输重叠验收。

**通过证据（用户回传，2026-11-27）**：生成结果目录为
`test/distributed/results/20261127T092455Z_pd_generation_9ee24cc1`；
服务切换及 Graph 核查目录为
`test/distributed/results/20261127T091938Z_pd_graph_pull_2d2d0701`。
用户回传生成测试退出码 0、15/15 exact PASS，以及包含 Graph 核查的总退出码 0。
`graph_check.json` 中，full 为 `passed=true`、`captures=20`、`replay_increase=140`；
D 为 `passed=true`、`captures=21`、`replay_increase=161`。
本轮覆盖 1/128/511/512/513 Token 的流式与非流式、首 Token、固定种子采样、
并发 2/4 和提供完整历史的三轮对话；回传未开启，多轮输出通过不代表历史 KV 回传验收。
证据来自用户服务器，本地未代跑、未编译；具体 Git 提交及完整报告保留在服务器，待归档。
本项记录生成正确性和实际 Graph 使用，不据此推断性能提升或逐层传输重叠。

</details>

<a id="pd-v11"></a>

<details>
<summary>PD-V11｜生成正确性：push、TP1→TP1、Graph 开启 / Prefix 关闭</summary>

**计划对应关系**：同属原计划第 6 步，与 PD-V10 按传输模式分别验收。

**验收对象**：PD-V10 后保持相同模型服务、设备与 Graph/Prefix 配置，使用现有 push
Router；若复用 pull Router，则在上一轮测试完成后改为 push 并重启该 Router。
独立运行 15 个生成用例，保存新目录；通过标准同 PD-V10，另采本次 Graph 回放证据，
不能复用 pull 的报告作为 push 验收。

**通过证据（用户回传，2026-11-27）**：本次流程与 Graph 核查目录为
`test/distributed/results/20261127T093414Z_pd_graph_push_eee5da0e`，
生成测试目录为 `test/distributed/results/20261127T093414Z_pd_generation_da5b03c5`。
用户回传 15/15 exact PASS、生成测试退出码 0，以及包含 Graph 核查的总退出码 0。
`graph_check.json` 中，full 为 `passed=true`、`captures=40`、`replay_increase=140`；
D 为 `passed=true`、`captures=42`、`replay_increase=161`。
其中 `captures` 为核查时的累计计数，`replay_increase` 为本次测试前后差值；
本轮复用已开启 Graph 的模型服务和现有 push Router，未将 pull 的回放增量当作 push 证据。
覆盖相同的长度边界、流式/非流式、首 Token、固定种子、并发和三轮完整历史输出。
Prefix Cache、回传仍关闭；通过范围不扩展到 Prefix 开启、其他并行组合、回传复用或性能。
证据来自用户服务器，本地未代跑、未编译；实际 Git 提交和完整报告保留在服务器，待归档。

</details>

<a id="pd-v12"></a>

<details>
<summary>PD-V12｜生成正确性：pull、TP1→TP1、Graph/Prefix 开启</summary>

**计划对应关系与验收对象（2026-11-27）**：仍为原计划第 6 步，沿用同一模型、
Prompt Token ID 与采样设置，普通 DP1×TP1；P=GPU 3、D=GPU 2、对照=GPU 0。
三个模型服务开启 Prefix Cache 与 CUDA Graph，复用现有 pull Router 和对照 Router；
关闭 D→P 回传。保存各服务启动命令、GPU 映射、启动身份和测试前后状态。

**通过标准**：现有 15 个 generation 用例全部实际输出 Token ID exact PASS、退出码 0；
D/对照服务实际发生 Graph 捕获和回放；三个服务的 Prefix Cache 均已启用，P/对照
有实际前缀复用证据。普通 Prefill 使用命中/复用 Token 计数增量；P 的长 Prompt
准备路径也可用本次新请求的 `local_reused` 正值证明，不能只看配置开关。
D 接收外部 KV 后进行 Decode，不要求它产生本地前缀命中。

结果保存新目录，不覆盖关闭缓存的证据；上述核查失败时总流程返回非零状态。
该范围不代表所有缓存淘汰/容量场景、Attention DP/EP 前缀一致性、回传复用或性能验收。

**通过证据（用户回传，2026-11-27）**：流程目录为
`test/distributed/results/20261127T095024Z_pd_prefix_pull_8202d2ce`，生成测试目录为
`test/distributed/results/20261127T095458Z_pd_generation_34dceace`。
用户回传生成退出码 0、15/15 exact PASS，以及包含执行核查的总退出码 0。
`runtime_check.json` 的 `generation_passed`、full/p/d 的 `passed` 均为 true：

- full：`captures=20`，`replay_increase=140`，`prefix_hits_increase=9`，
  `reused_tokens_increase=3456`，`new_request_local_reused=0`。
- P：`captures=0`，`replay_increase=0`，`prefix_hits_increase=2`，
  `reused_tokens_increase=512`，`new_request_local_reused=2944`。
- D：`captures=21`，`replay_increase=161`；三个前缀复用相关指标均为 0。

P 仅执行 Prefill，本项不要求 Decode Graph 回放；D 导入外部 KV，本项不要求本地
前缀命中。两个零值均符合事先约定的验收范围。P 的统计计数与请求级复用记录分别
保留，不把它们误记为同一项计数。15 个用例覆盖既定长度边界、流式/非流式、首 Token、
固定种子采样、并发和完整历史多轮；未开启 D→P 回传，不代表回传复用验收。
证据来自用户服务器，本地未代跑、未编译；实际 Git 提交与完整报告留在服务器，待归档。

</details>

<a id="pd-v13"></a>

<details>
<summary>PD-V13｜生成正确性：push、TP1→TP1、Graph/Prefix 开启</summary>

**计划对应关系与验收对象**：原计划第 6 步。PD-V12 后保持模型服务配置，使用现有
push Router；独立运行相同 15 个 generation 用例，另采本轮 Graph 与前缀复用证据。
通过标准及范围边界同 PD-V12，不把 pull 的报告或计数增量当作 push 验收。

**通过证据（用户回传，2026-11-27）**：流程目录为
`test/distributed/results/20261127T100456Z_pd_prefix_push_4922f5ca`，生成测试目录为
`test/distributed/results/20261127T100456Z_pd_generation_dcb378fa`。
用户回传生成退出码 0、15/15 exact PASS，以及包含执行核查的总退出码 0。
`runtime_check.json` 的 `generation_passed`、full/p/d 的 `passed` 均为 true：

- full：`captures=40`，`replay_increase=140`，`prefix_hits_increase=12`，
  `reused_tokens_increase=4864`，`new_request_local_reused=0`。
- P：`captures=0`，`replay_increase=0`，`prefix_hits_increase=2`，
  `reused_tokens_increase=768`，`new_request_local_reused=3456`。
- D：`captures=42`，`replay_increase=161`；三个前缀复用相关指标均为 0。

本轮复用 PD-V12 的模型服务与现有 8002 push Router，另采测试前后增量及新请求记录；
`captures` 是累计计数，回放/前缀增量为本轮证据，不复用上一轮 pull 的统计作为通过依据。
P 的 Graph 回放为 0、D 的本地前缀命中为 0 均符合本项约定。
覆盖既定 15 个长度边界、流式/非流式、首 Token、固定种子、并发和完整历史多轮用例。
回传未开启；本项不扩展到 Graph 关闭 / Prefix 开启、其他并行组合、回传复用或性能。
结果来自用户服务器，本地未代跑、未编译；实际 Git 提交与完整报告留在服务器，待归档。

</details>

<a id="pd-v14"></a>

<details>
<summary>PD-V14｜生成正确性：pull、TP1→TP1、Graph 关闭 / Prefix 开启</summary>

**计划对应关系与验收对象**：原计划第 6 步，补齐既有
Eager/Graph × Prefix off/on × pull/push 矩阵中尚未验证的 Eager + Prefix 组合。
沿用同一模型、Prompt Token ID、采样设置及 P=GPU 3、D=GPU 2、对照=GPU 0，
均为普通 DP1×TP1；三个模型服务关闭 CUDA Graph，保持 Prefix Cache 开启，回传关闭。

**通过标准**：15 个 generation 用例全部实际输出 Token ID exact PASS、退出码 0；
保存服务配置及本轮执行证据，确认 Eager 路径、P/对照实际前缀复用。D 不要求本地前缀命中。
使用新的运行目录，不以已通过的 Graph 配置报告代替本项。

**通过证据（用户回传，2026-11-27）**：流程目录为
`test/distributed/results/20261127T101405Z_pd_eager_prefix_pull_54fffc35`，生成测试目录为
`test/distributed/results/20261127T101859Z_pd_generation_52018cc1`。
用户回传生成退出码 0、15/15 exact PASS，以及包含执行核查的总退出码 0。
`runtime_check.json` 的 `generation_passed`、full/p/d 的 `passed` 均为 true；
三个服务均为 `graph_enabled=false`、`captures=0`、`replay_increase=0`：

- full：`eager_decode_increase=140`，`prefix_hits_increase=9`，
  `reused_tokens_increase=3456`，`new_request_local_reused=0`。
- P：`eager_decode_increase=0`，`prefix_hits_increase=2`，
  `reused_tokens_increase=512`，`new_request_local_reused=2944`。
- D：`eager_decode_increase=161`；三个前缀复用相关指标均为 0。

P 仅执行 Prefill，不要求 Decode 计数增加；D 导入外部 KV，不要求本地前缀命中。
P 的原生前缀统计与请求级复用记录分别保留，不合并成同一计数。
本轮重启三个模型服务以关闭 Graph，保留原 GPU 映射及现有 Router；执行证据单独采集。
15 个用例覆盖既定长度边界、流式/非流式、首 Token、固定种子、并发和完整历史多轮。
回传未开启，本项不代表 D→P 复用、其他并行组合、缓存压力或性能验收。
证据来自用户服务器，本地未代跑、未编译；服务器实际 Git 提交待补充，完整报告待归档。

</details>

<a id="pd-v15"></a>

<details>
<summary>PD-V15｜生成正确性：push、TP1→TP1、Graph 关闭 / Prefix 开启</summary>

**计划对应关系与验收对象**：原计划第 6 步，PD-V14 后保持模型服务配置，使用现有
push Router；独立运行 15 个 generation 用例，另采 Eager 配置和前缀复用证据。
通过标准与范围边界同 PD-V14，pull/push 分别验收。

**通过证据（用户回传，2026-11-27）**：流程目录为
`test/distributed/results/20261127T102733Z_pd_eager_prefix_push_45ab68f6`，生成测试目录为
`test/distributed/results/20261127T102733Z_pd_generation_d53f2af8`。
用户回传生成退出码 0、15/15 exact PASS，以及包含执行核查的总退出码 0。
`runtime_check.json` 的 `generation_passed`、full/p/d 的 `passed` 均为 true；
三个服务均为 `graph_enabled=false`、`captures=0`、`replay_increase=0`：

- full：`eager_decode_increase=140`，`prefix_hits_increase=12`，
  `reused_tokens_increase=4736`，`new_request_local_reused=0`。
- P：`eager_decode_increase=0`，`prefix_hits_increase=2`，
  `reused_tokens_increase=768`，`new_request_local_reused=3584`。
- D：`eager_decode_increase=161`；三个前缀复用相关指标均为 0。

本轮复用 PD-V14 的模型服务和现有 8002 push Router，保持普通 DP1×TP1、P=GPU 3、
D=GPU 2、对照=GPU 0；独立采集本轮计数增量和新请求记录，不复用 pull 结果作为通过依据。
P 只执行 Prefill，Decode 计数不增加；D 导入外部 KV，不要求本地前缀命中。
P 的原生前缀统计与请求级复用记录分别保留，不合并成同一计数。
15 个用例覆盖既定长度边界、流式/非流式、首 Token、固定种子、并发和完整历史多轮。
回传未开启；本项不代表 D→P 复用、其他并行组合、缓存压力或性能验收。
证据来自用户服务器，本地未代跑、未编译；服务器实际 Git 提交待补充，完整报告待归档。

</details>

<a id="pd-v16"></a>

<details>
<summary>PD-V16｜第 7 步准备：非 PD TP2 离线基线</summary>

**约定范围（2026-11-27）**：用户同意按四卡实际拓扑逐项验证。完整服务先使用物理
GPU 1、3，普通 DP1×TP2，关闭 Graph/Prefix 和回传，模型、Prompt ID、采样及 EOS
设置保持既有测试约定。TP 组内跨 NUMA，需实际执行确认通信可用。
15 个基线 case 共保存 21 次请求和输出，包含并发与三轮完整历史对话。
输出完整、退出码 0、实际 TP2/NCCL 执行证据齐全后，本项才可验收；基线录制不等于 PD exact 通过。

**服务器验收证据（用户回传，2026-11-27）**：

- 部署与核查目录：`test/distributed/results/20261127T110624Z_pd_tp2_reference_c16a8cfe`。
- 录制目录：`test/distributed/results/20261127T111045Z_pd_generation_ce70244e`。
- 15/15 基线用例 PASS，录制退出码及包括 TP2/NCCL 核查的总退出码均为 `0`。
  覆盖 Prompt 长度 1、128、511、512、513 的流式/非流式输出、首 Token、固定种子采样、
  并发 2/4 及三轮完整历史请求；保存 21 次实际请求的输出。
- `runtime_check.json` 的 `passed=true`，`generation_exit_code=0`，
  `nccl_calls_increase=[3864,3864]`；正式 TP2 模型生成及两个 rank 的 NCCL 调用均有证据。
- 已生成完整基线：
  `test/distributed/results/20261127T111045Z_pd_generation_ce70244e/reference.json`，
  部署目录的 `reference.path` 指向该文件，供同配置 PD-V17 使用。

本次只验收 GPU 1、3 上、Graph/Prefix/回传关闭的非 PD TP2 基线录制与组内通信。
不代表 P=[0,2] 的 TP 组、TP2→TP2 KV 交接或 PD 输出 exact 已通过，也不代表性能验收。
依据为用户服务器回传，本地未代跑；服务器实际 Git 提交待从本次部署目录补充。

**实现与验证边界**：Python 测试入口新增 `--record-reference` 和 `--reference-record`，
通过原有正式 HTTP Router/完整服务录制，再对同配置 D 的输出进行 exact 比较。
基线关联模型、TP/DP、Graph、Prefix、KV 存储/分页配置，保存完整请求、响应及部署证据。
核心推理、路由和 KV 传输仍使用现有 C++/CUDA，不修改第三方代码。
本地完成代码 Review、语法/差异检查；8 个纯 Python 基线文件单测通过，报告位于
`test/distributed/results/20261127T104503Z_pd_reference_unit_53f88a30`。
这些单测模拟部署证据，验证文件往返、TP 不匹配、未完成/报告错误、请求不匹配、重复读取、
服务重启和失败录制拒绝，不加载原生扩展、不执行 GPU，不替代服务器验收。本地未编译。
运行顺序与参数见[四卡第 7 步说明](../docs/pd_disaggregation/TESTING.md#四卡机器的第-7-步先录制基线再执行-pd)。

</details>

<a id="pd-v17"></a>

<details>
<summary>PD-V17｜第 7 步：pull、TP2→TP2、Graph/Prefix 关闭</summary>

**约定范围（2026-11-27）**：普通 DP1×TP2 → DP1×TP2，P 的 rank 0/1 分别在物理
GPU 0、2，D 的 rank 0/1 分别在 GPU 1、3。相同头分片按 0→1、2→3 传输；
P、D 各自 TP 组内通信也须通过实际执行验证。不能按 P=[0,1]、D=[2,3] 部署，
该组合所需的跨组 GPU 对不支持当前直接 P2P 传输。

先取得 PD-V16 的完整 TP2 基线并停止完整服务，再将四卡分配给 P、D。
用同一 15 个生成 case 与离线基线逐 Token exact 比较，并确认实际 TP2 rank、Eager 模式、
Prefix 关闭及 KV 传输执行证据；任一功能故障或 exact 差异仍判 FAIL。
**服务器验收证据（用户回传，2026-11-27）**：

- 部署与核查目录：`test/distributed/results/20261127T112413Z_pd_tp2_pull_8ef60e43`。
- 生成对照目录：`test/distributed/results/20261127T112756Z_pd_generation_69ce6efa`。
- 离线基线：`test/distributed/results/20261127T111045Z_pd_generation_ce70244e/reference.json`，
  即 PD-V16 已验收的完整 TP2 输出；本次未同时保留完整模型服务占卡。
- 15/15 exact PASS，生成退出码及包括 TP/NCCL、KV 传输核查的总退出码均为 `0`。
  覆盖 Prompt 长度 1、128、511、512、513 的流式/非流式输出、首 Token、固定种子采样、
  并发 2/4 及三轮完整历史请求；每个实际输出 Token ID 与基线一致。
- `runtime_check.json` 中 P 的 `nccl_calls_increase=[504,504]`，
  D 的 `nccl_calls_increase=[3864,3864]`；P、D 的 `passed` 均为 `true`。
- D 的传输增量为 `completed_batches=1008`、`copied_bytes=1290338304`；
  `transfer.passed=true`，总 `passed=true`，确认正式路径发生实际 KV 传输。

本次只验收上述四卡部署、Graph/Prefix/回传关闭的 TP2→TP2 pull；不是由 TP1 或逻辑
分片 IPC 结果推定。多轮用例传入完整历史，不代表 D→P 回传复用；push、其他执行配置、
故障、压力、性能及计算/传输重叠独立验收。依据为用户服务器回传，本地未代跑；
服务器实际 Git 提交待从本次部署目录补充。

当前拓扑无法覆盖独占 GPU 的 TP1↔TP2 直接交接及任意 DP 配对，TP2↔TP4 还超出四卡数量；
这些范围保留待验，不通过修改正式传输后端或测试中转规则来绕过限制。

</details>

<a id="pd-v18"></a>

<details>
<summary>PD-V18｜第 7 步：push、TP2→TP2、Graph/Prefix 关闭</summary>

**约定范围（2026-11-27）**：沿用 PD-V17 的模型和物理 GPU 分配，P=[0,2]、D=[1,3]，
两端普通 DP1×TP2，关闭 Graph/Prefix、回传和自定义 AllReduce。复用现有 P/D，
通过已配置为 push 的 Router 发起请求，仍使用 PD-V16 的完整 TP2 离线基线。

**通过标准**：15 个生成用例全部 exact PASS，生成和核查总退出码为 0；确认两端实际
rank、执行配置与启动身份，P/D 各 rank 的 NCCL 调用有增量，P 端有实际推送的
完成批次及字节增量。记录本轮测试前后计数，不将 pull 遗留计数当作 push 证据。
保存独立日志、生成报告和部署/传输证据；出现功能故障或 exact 差异仍判 FAIL。

**服务器验收证据（用户回传，2026-11-27）**：

- 部署与核查目录：`test/distributed/results/20261127T114107Z_pd_tp2_push_77d55ec5`。
- 生成对照目录：`test/distributed/results/20261127T114107Z_pd_generation_9e1e6bf8`。
- 复用 PD-V16 的离线基线：
  `test/distributed/results/20261127T111045Z_pd_generation_ce70244e/reference.json`。
  通过已有 `8002` push Router 使用同一 P/D 部署，未额外启动完整模型服务占卡。
- 15/15 exact PASS，生成退出码及包括 TP/NCCL、push 传输核查的总退出码均为 `0`。
  覆盖 Prompt 长度 1、128、511、512、513 的流式/非流式输出、首 Token、固定种子采样、
  并发 2/4 及三轮完整历史请求；实际输出 Token ID 与完整 TP2 基线一致。
- `runtime_check.json` 中 P 的 `nccl_calls_increase=[504,504]`，
  D 的 `nccl_calls_increase=[3864,3864]`；P、D 的 `passed` 均为 `true`。
- 推送统计来自 P 端（`transfer.side="p"`）：本轮增量为 `completed_batches=1008`、
  `copied_bytes=1290338304`，`transfer.passed=true`、总 `passed=true`。
  该结果没有将 D 端上一轮 pull 的累计传输计数作为本轮 push 证据。

本次只验收上述四卡部署、Graph/Prefix/回传关闭的 TP2→TP2 push。多轮用例携带完整
历史，不代表 D→P 回传复用；其他执行配置、异构 TP、故障、压力、性能与计算/传输
重叠仍独立验收。依据为用户服务器回传，本地未代跑；服务器实际 Git 提交待从
本次部署目录的 `git_commit.txt` 补充。当前状态见主表。

</details>

<a id="pd-v19"></a>

<details>
<summary>PD-V19｜第 7 步准备：非 PD TP2 离线基线，Graph 开启 / Prefix 关闭</summary>

**约定范围（2026-11-27 后续验证安排）**：完整服务使用物理 GPU 1、3，普通
DP1×TP2，开启 Decode CUDA Graph，关闭 Prefix Cache、回传与自定义 AllReduce。
模型、固定 Prompt Token ID、采样、分页大小及容量沿用前一组 TP2 配置。
确认现有请求和控制任务已经结束后，停止占用 GPU 1、3 的 D 及其原生子进程，
P 和 Router 保持运行；完整服务通过现有 `8001` 对照 Router 录制基线。
验证命令从现有服务启动信息恢复内部 Token，不要求 SSH 重连后保留旧终端变量，
不打印 Token 内容。新建独立结果目录，保留此前的 Eager 基线及报告。

**通过标准**：原有 15 个完整服务用例录制成功，生成完整的 `reference.json`；
确认普通 TP2 的实际 rank 和设备、Graph 开启、Prefix 关闭及启动身份未变化。
两个 rank 均需有本轮 Graph 捕获、回放及 NCCL 调用增量，录制和总退出码均为 0。
保存原生命令、PID、标准输出/错误、退出码、部署快照、运行核查及生成报告。

本项是基线录制与 Graph/NCCL 执行核查，不报告 PD exact 通过；只有该基线通过后，
才停止完整服务并恢复同配置 D，分别验收 TP2→TP2 pull/push。

**首次启动失败证据（用户回传，2026-11-27）**：

- 目录：`test/distributed/results/20261127T115358Z_pd_tp2_graph_reference_38245d65`。
- 总退出码 `1`，`AttributeError: module 'os' has no attribute 'pidfd_open'`。
  启动编排脚本直接依赖了该 Python 环境没有的接口，在发送 SIGTERM 之前退出。
  此次 D 尚未停止，完整 Graph TP2 服务及 15 个基线用例均未启动；显存占用不能
  作为已经完成服务切换的证据。该结果不影响 PD-V16～V18 已验收范围。
- 后续兼容命令先校验 D 的 PID、`/proc` 启动时间、监听端口和服务启动身份，再用
  `os.kill(pid, signal.SIGTERM)` 停止 D，保留原有原生进程树退出等待与测试判定。
  从失败目录复制脚本到新运行目录后仅替换该段，不覆盖原失败日志，也不手工提前 kill。
- 当时兼容命令仅做静态替换检查与 Python 语法检查；本地未发送信号、未编译或
  运行 GPU 测试。后续服务器复验结果见下文，原失败证据保留。

**复验通过证据（用户回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T120109Z_pd_tp2_graph_reference_a2084106`。
- 录制目录：`test/distributed/results/20261127T120542Z_pd_generation_b0b6e70d`。
- 后续基线：`test/distributed/results/20261127T120542Z_pd_generation_b0b6e70d/reference.json`。
  用户回传了 `reference.path`；录制退出码 `generation_exit_code=0`，编排总退出码 `0`，
  汇总为 `TP2 Graph 基线：PASS`。
- 日志确认已停止旧 D（PID `13200`），在物理 GPU 1、3 启动完整 Graph TP2 服务；
  P 和 Router 保持运行，随后通过现有对照 Router 录制基线。
- 两个 rank 均为 `capture_increase=20`、`replay_increase=140`、
  `nccl_calls_increase=4344`，各 rank 及总 `passed` 均为 `true`。

本次验收范围为非 PD TP2 Graph 基线录制及两个 rank 的实际 Graph/NCCL 执行核查。
依据为用户服务器回传，本地未代跑；该基线自身不代表 PD exact 通过，同配置 pull、
push 分别见 [PD-V20](#pd-v20)、[PD-V21](#pd-v21) 的验收证据，其他部署组合仍独立待验。
实际服务器 Git 提交待从本次编排目录的 `git_commit.txt` 补充。
当前状态见主表。

</details>

<a id="pd-v20"></a>

<details>
<summary>PD-V20｜第 7 步并行组合：pull、TP2→TP2、D Graph 开启 / Prefix 关闭</summary>

**约定范围（2026-11-27）**：P 使用物理 GPU 0、2，普通 DP1×TP2，保持现有
Eager Prefill；D 使用物理 GPU 1、3，普通 DP1×TP2，开启 Decode CUDA Graph。
双方关闭 Prefix Cache、回传与自定义 AllReduce，复用端口 8000 的 pull Router。
完整服务基线使用 [PD-V19](#pd-v19) 的 `reference.json`，与 D 的模型、TP、Graph、
Prefix 及分页配置一致；原 15 个生成用例和 21 条请求均走正式入口。

**切换要求**：确认服务空闲、基线完整、完整服务的 PID/启动时间/启动身份及
原生进程树后，用 SIGTERM 停止 GPU 1、3 上的完整服务；等待原生子进程退出，
再启动 D。P 和 Router 保持运行，不要求 `os.pidfd_open`。D 及 Router 确认新
启动身份后才提交测试；新建独立结果目录，保留基线与历史日志。

**通过标准**：15 个实际输出 Token ID 对照均为 exact PASS，生成退出码为 0；
P/D 每个 rank 均有本轮 NCCL 调用增量，D 每个 rank 均有 Graph 捕获与回放增量；
D 端本轮 `completed_batches` 和 `copied_bytes` 增量均大于 0。前后部署配置与
启动身份保持一致，综合退出码为 0。保存生成报告及实际执行证据。

本项 Python 脚本只负责部署编排、调用既有测试入口与核查证据；推理、调度和
KV 传输继续使用正式 C++/CUDA 路径。命令已做静态 Review 和语法检查，本地
未编译、未启动服务或发送进程信号。

**验证证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T121407Z_pd_tp2_graph_pull_881d9ec3`。
- 生成目录：`test/distributed/results/20261127T121900Z_pd_generation_2e79bbf1`。
- 基线：`test/distributed/results/20261127T120542Z_pd_generation_b0b6e70d/reference.json`。
- 日志确认停止完整服务（PID `14718`）并在物理 GPU 1、3 启动 Graph TP2 D；
  P 和 Router 保持运行。生成退出码和编排总退出码均为 `0`，15/15 用例均为
  exact PASS，比较对象为实际输出 Token ID。
- 覆盖 Prompt 长度 1、128、511、512、513 的流式/非流式、仅首 Token、固定种子
  采样、并发 2/4 及三轮完整历史；多轮用例不代表已开启 D→P 回传复用。
- P 的 `nccl_calls_increase=[504,504]`，D 的 `nccl_calls_increase=[4368,4368]`；
  D 的 `capture_increase=[21,21]`、`replay_increase=[161,161]`，P/D `passed=true`。
- 拉取证据来自 D 端本轮增量（`side="d"`）：`completed_batches=1008`、
  `copied_bytes=1290338304`，传输及综合 `passed=true`。

本次只验收上述四卡部署、P Eager / D Graph、Prefix/回传关闭的 TP2→TP2 pull。
同配置 push 另见 [PD-V21](#pd-v21)；异构 TP、回传、压力、故障与性能分别保留待验，未据此宣称计算与
传输重叠或加速。依据为用户服务器回传，本地未代跑；实际服务器 Git 提交待从
本次编排目录的 `git_commit.txt` 补充。当前状态见主表。

</details>

<a id="pd-v21"></a>

<details>
<summary>PD-V21｜第 7 步并行组合：push、TP2→TP2、D Graph 开启 / Prefix 关闭</summary>

**约定范围（2026-11-27）**：沿用 [PD-V20](#pd-v20) 的四卡部署，P=[0,2]、D=[1,3]，
双方为普通 DP1×TP2。P 使用 Eager Prefill，D 开启 Decode CUDA Graph；Prefix Cache、
回传、自定义 AllReduce 关闭。复用现有端口 8002 的 push Router 与 P/D，不重启模型。
以 [PD-V19](#pd-v19) 的离线基线执行原 15 个正式入口生成用例（共 21 条请求），
沿用固定 Prompt Token ID 和采样配置，D 的模型/TP/Graph/Prefix/分页配置必须与基线一致。

**通过标准**：15/15 实际输出 Token ID 对照均为 exact PASS，生成退出码为 0；
P/D 两个 rank 均有本轮 NCCL 调用增量，D 两个 rank 均有本轮 Graph 回放增量。
允许复用已捕获的 Graph，但各 rank 必须存在有效捕获记录；分别保存捕获累计值、
捕获增量和回放增量，不强制为了验证重新捕获。推送证据取 P 端本轮
`completed_batches` 和 `copied_bytes` 的正增量，不能引用 D 端上一轮 pull 的计数。
前后部署配置和启动身份不变，综合退出码为 0；生成报告及原生执行证据归入新目录。

Python 脚本只负责读取服务信息、调用已有正式测试入口与核查证据，核心流程仍由
C++/CUDA 实现。命令从现有 Router 启动信息恢复内部 Token，不要求旧 SSH 环境变量，
不输出 Token。已做静态 Review、Python 语法和 shell 语法检查；本地未编译或运行
GPU 测试，实际执行证据来自下列用户服务器回传。

**验证证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T122616Z_pd_tp2_graph_push_a8fc8797`。
- 生成目录：`test/distributed/results/20261127T122617Z_pd_generation_9fb03ddd`。
- 基线：`test/distributed/results/20261127T120542Z_pd_generation_b0b6e70d/reference.json`。
- 日志确认复用现有 P、D 和端口 8002 的 push Router，未重启模型服务。
  生成退出码和编排总退出码均为 `0`，15/15 用例均为 exact PASS，比较对象为实际输出 Token ID。
- 覆盖 Prompt 长度 1、128、511、512、513 的流式/非流式、仅首 Token、固定种子
  采样、并发 2/4 及三轮完整历史；多轮用例不代表已开启 D→P 回传复用。
- P 的 `nccl_calls_increase=[504,504]`，D 的 `nccl_calls_increase=[4368,4368]`。
  D 的 `capture_increase=[21,21]`、累计 `captures=[42,42]`、
  `replay_increase=[161,161]`；P/D 的 `passed` 均为 `true`。
- 推送证据来自 P 端本轮增量（`side="p"`）：`completed_batches=1008`、
  `copied_bytes=1290338304`；传输及综合 `passed=true`。

本次只验收上述四卡部署、P Eager / D Graph、Prefix/回传关闭的 TP2→TP2 push。
其他配置、异构 TP、回传、压力、故障与性能分别保留待验，未据此宣称计算与传输
重叠或加速。依据为用户服务器回传，本地未代跑；实际服务器 Git 提交待从本次
编排目录的 `git_commit.txt` 补充。当前状态见主表。

</details>

<a id="pd-v22"></a>

<details>
<summary>PD-V22｜第 7 步准备：非 PD TP2 离线基线，Graph/Prefix 均开启</summary>

**约定范围（2026-11-27）**：在物理 GPU 1、3 上启动普通 DP1×TP2 完整服务，
开启 Decode CUDA Graph 和 Prefix Cache，关闭回传与自定义 AllReduce；模型、
固定 Prompt Token ID、采样、EOS、分页大小和 KV 容量沿用前轮。通过现有端口
8001 的完整服务 Router 录制 15 个用例、21 条请求，供后续同配置 PD 对照使用。

**切换要求**：使用独立编排脚本，不再依赖历史脚本的逐字替换；检查 Python
语法，在新的独立目录保存本轮脚本，不覆盖旧脚本及日志。核对 D 服务
身份、设备、Graph/Prefix 配置、空闲状态和进程树后，仅向 D 主进程发送 SIGTERM；
等待原生子进程退出后，再在同两张卡启动完整服务。保留 P=[0,2] 和所有 Router，
不依赖 `os.pidfd_open`，不强制 kill。内部 Token 从 D 的启动信息恢复，不输出密钥。

**通过标准**：15 个完整服务用例 PASS，录制与编排总退出码为 0；两个 rank 的
Graph 捕获、回放、NCCL 调用、前缀命中和复用 Token 数均有本轮正增量。
基线包含全部 21 条请求、完成标识、与本轮服务一致的配置和匹配的报告摘要；
服务配置、启动身份在录制前后不变。保存原始生成报告、前后服务证据、
`runtime_check.json`，全部检查通过才写出 `reference.path`。

实现边界：Python 只负责部署编排、录制与证据检查；模型计算、缓存与调度仍由
正式 C++/CUDA 流程执行。首次命令在本地模板上做过脚本生成、Python AST、shell
语法及差异 Review；这不能证明服务器历史脚本与模板逐字一致。本地未编译、
未运行 GPU 测试或发送进程信号。当前状态见主表。
本项仅验收非 PD 基线与实际执行路径，不代表同配置 PD exact 通过；后续 pull、
push、其他组合、回传与性能分别验收。

**准备失败证据（用户回传，2026-11-27）**：

- 替换生成器预期找到 `assert state['enabled'] and not state['prefix_cache']['enabled']`
  一次，实际匹配为 0，报“旧脚本与预期不符；未启动任务或停止服务”。
- 失败发生在生成本轮脚本期间，尚未进入后台启动与服务切换；本次命令未停止 D，
  未启动完整服务或 15 个基线用例。这是编排命令依赖历史脚本文字导致的准备失败，
  不能据此判断 TP2、Graph 或 Prefix 功能失败，也不影响 PD-V01～V21 的既有验收。
- 后续使用独立脚本重新准备，不通过删除匹配检查或盲目放宽替换来继续执行。
  用户尚未提供本次目录路径及独立日志文件，现有证据为终端回传。

**修正命令（2026-11-27）**：已准备完整独立编排脚本，仅复用仓库正式录制入口及
原固定 Prompt 数据；不读取或替换历史运行脚本。增加切换锁防止本脚本重复并行
切换，检查 P/D 的实际设备和执行配置、端口监听者、PID 启动时间、服务启动身份
与空闲状态，确认 D 原生进程树退出后才启动完整服务。仍使用新日志目录、后台
运行与退出码记录，保持原验收标准。独立脚本与包装命令已完成静态 Review、
Python AST 与 shell 语法检查；本地未执行编排、发送信号、编译或运行 GPU 测试，
服务器复验结果见下文，首次准备失败证据保留。

**复验通过证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T124222Z_pd_tp2_prefix_reference_47bbafab`。
- 录制目录：`test/distributed/results/20261127T124645Z_pd_generation_e2766d6d`。
- 后续基线：`test/distributed/results/20261127T124645Z_pd_generation_e2766d6d/reference.json`，
  用户已回传对应 `reference.path`。
- 日志确认停止旧 D（PID `15125`），在 GPU 1、3 启动 Graph+Prefix 完整 TP2 服务；
  P 和 Router 保持运行。15/15 基线用例均为 PASS，包含流式/非流式、固定种子、
  并发 2/4 和三轮完整历史；录制与编排总退出码均为 `0`。
- 两个 rank 均为 `capture_increase=20`、`replay_increase=140`、
  `nccl_calls_increase=4344`、`prefix_hits_increase=9`、`reused_tokens_increase=3456`。
  以上为各 rank 的本轮增量，不将两个 rank 的同一逻辑 Token 复用累计为两倍。
- 各 rank 的 `passed=true`；`archive_complete=true`，综合 `passed=true`。

本次验收非 PD TP2 Graph/Prefix 基线录制及实际执行核查，不代表同配置 PD exact
或 D→P 回传通过。下一轮使用此基线进行对应 PD 对照；其他部署、压力、故障与
性能分别验收。依据为用户服务器回传，本地未代跑；实际服务器 Git 提交待从
本次编排目录的 `git_commit.txt` 补充。当前状态见主表。

</details>

<a id="pd-v23"></a>

<details>
<summary>PD-V23｜第 7 步并行组合：TP2→TP2 pull，P/D Prefix 开启，P Eager / D Graph</summary>

**约定范围（2026-11-27）**：P 使用物理 GPU 0、2，普通 DP1×TP2、Eager 和
Prefix Cache；D 使用 GPU 1、3，普通 DP1×TP2、Decode CUDA Graph 和 Prefix Cache。
复用 8000 pull Router，回传和自定义 AllReduce 保持关闭。以 PD-V22 的
`test/distributed/results/20261127T124645Z_pd_generation_e2766d6d/reference.json`
作为离线对照；D 的模型、TP、Graph/Prefix、KV 布局及页大小须与基线一致，
固定 Prompt、采样、EOS 和输出长度沿用正式 15 个生成用例。

**切换要求**：独立脚本先核对 PD-V22 完整基线、当前 full/P 配置、端口监听者、
启动身份、空闲状态、原生进程树和可见 GPU 顺序。向已确认的旧 full、P 主进程
发送 SIGTERM，等待其原生子进程退出后，启动开启 Prefix 的新 P、D；不依赖
`pidfd_open`，不强杀，不修改历史脚本或报告。保持 Router 进程，等待其更新服务
启动身份。后台运行，独立结果目录保存命令、PID、日志和最终退出码；内部 Token
从已有服务恢复，不打印密钥。

**通过标准**：正式生成入口 15/15 exact PASS，生成与编排总退出码为 0，保存
Markdown/CSV/JSON/XLSX 报告；测试前后服务配置与启动身份不变。P/D 各 rank
NCCL 调用有正增量，D 各 rank Graph 捕获和回放有正增量，D 端拉取的完成批次
与字节数有正增量。P 前缀复用须有实际证据：各 rank 原生复用计数有正增量，
或本轮新交接请求的 `local_reused` 为正；分别保存原生计数及请求证据，不重复
累计 TP rank 的同一逻辑 Token。D 接收 P 的 KV，不要求 D 原生前缀命中增加。

实现边界：Python 仅负责服务器部署编排、调用现有生成测试及证据检查；核心
推理、调度、缓存和传输仍使用正式 C++/CUDA 实现。已完成静态 Review、Python AST
和 Shell 语法检查；本地未编译、未执行服务切换或 GPU 测试。本项不覆盖 D→P
回传、其他并行模式、压力、故障或性能，当前状态见主表。

**通过证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T125754Z_pd_tp2_prefix_pull_ca741983`。
- 生成目录：`test/distributed/results/20261127T130159Z_pd_generation_0a6a580d`。
- 用户回传 15/15 exact PASS，覆盖 Prompt 长度 1、128、511、512、513 的流式与
  非流式生成、首 Token、固定种子采样、并发 2/4 和三轮完整历史。生成退出码与
  编排总退出码均为 `0`，`generation_passed=true`，综合 `passed=true`。
- P 两个 rank 均为 NCCL 调用增加 `504` 次、原生前缀命中增加 `2` 次、复用
  `512` Token；Graph 捕获与回放增量为 `0`，符合 Eager 配置。服务级新请求
  `local_reused=2944`，单独保留，不重复累计两个 TP rank 的同一逻辑 Token。
- D 两个 rank 均为 NCCL 调用增加 `4368` 次、Graph 捕获增加 `21` 次、回放增加
  `161` 次。原生前缀命中、复用计数及请求 `local_reused` 均为 `0`；D 接收 P 的
  KV，符合本项约定，不据此判定前缀功能失败。
- D 端本轮完成拉取 `1008` 个批次、`1290338304` 字节；P、D、transfer 各项
  `passed=true`。前后实际执行证据由本轮 `runtime_check.json` 与服务快照保存。

本次仅验收上述 TP2 pull/Graph/Prefix 组合，不扩大为全部并行组合或 D→P 回传
验收；本轮多轮请求仍提供完整历史。下一步复用当前 P/D 与 8002 push Router
验证同配置推送。依据为用户回传，本地未代跑；服务器实际 Git 提交仍待从本轮
`git_commit.txt` 补充。当前状态见主表。

</details>

<a id="pd-v24"></a>

<details>
<summary>PD-V24｜第 7 步 TP2→TP2 push / Graph+Prefix</summary>

**范围与部署**：复用 PD-V23 已通过的部署，P=[0,2]、D=[1,3]，两端均为
普通 DP1×TP2、Prefix 开启，P 使用 Eager，D 使用 Graph。使用现有 8002 push
Router，不停止或重启任何模型服务。回传保持关闭；离线对照使用 PD-V22 的
`test/distributed/results/20261127T124645Z_pd_generation_e2766d6d/reference.json`。

**通过标准**：正式生成入口 15/15 exact PASS，生成及编排退出码为 0，保存
Markdown/CSV/JSON/XLSX 用例报告。测试前后配置、模型标识及服务启动身份不变；
P/D 各 rank 的 NCCL 调用有正增量；D 已有有效 Graph 捕获且本轮各 rank 回放
有正增量，允许复用此前捕获的 Graph。P 保持 Eager，Graph 捕获/回放不得增加。
P 前缀复用须有各 rank 原生复用增量或本轮请求 `local_reused` 证据，不重复累计
TP rank 的同一逻辑 Token。P 端本轮推送的完成批次与字节数须有正增量；
D 接收远端 KV，不要求 D 原生前缀命中增加。

**实现与执行边界**：Python 只编排现有生成测试与收集证据，核心推理、调度、
缓存和传输仍走正式 C++/CUDA 路径。命令自动从现有 Router 恢复内部 Token，
不输出密钥；后台执行，使用独立运行目录保存命令、PID、日志、快照与最终退出码。
已完成静态 Review、Python AST 和 Shell 语法检查；本地未编译、未运行 GPU 测试。
本项不覆盖 D→P 回传、其他并行模式、压力、故障或性能。当前状态见主表。

**通过证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T131334Z_pd_tp2_prefix_push_8e6734f9`。
- 生成目录：`test/distributed/results/20261127T131334Z_pd_generation_4f2bb1bd`。
- 15/15 正式入口用例均为 exact PASS；覆盖 Prompt 长度 1、128、511、512、513
  的流式/非流式生成、仅首 Token、固定种子采样、并发 2/4 及三轮完整历史。
  生成退出码及编排总退出码均为 `0`，`generation_passed=true`、综合 `passed=true`。
- P 两个 rank 均为 NCCL 增加 `504` 次、前缀命中增加 `2` 次、原生复用增加
  `768` Token，Graph 捕获及回放增量为 `0`，符合 Eager 配置。服务级本轮新请求
  `local_reused=3328`，与原生统计分别记录，不把 TP rank 的同一逻辑 Token 重复累计。
- D 两个 rank 均为 NCCL 增加 `4368` 次、Graph 捕获增加 `21` 次（累计各 `42` 次）、
  回放增加 `161` 次；D 前缀命中、原生复用及本轮请求 `local_reused` 均为 `0`。
  D 接收远端 KV，符合本项约定，不据此判定前缀功能失败。
- 实际推送取 P 端本轮增量（`side="p"`）：完成 `1008` 个传输批次、
  `1290338304` 字节；P、D、transfer 各项 `passed=true`。

本次仅验收上述四卡部署的 TP2 push、P Eager / D Graph、双端 Prefix 组合。
本轮多轮请求提供完整历史，不代表 D→P 回传通过；其余并行模式、压力、故障及
性能独立验收。依据为用户回传，本地未代跑。服务器实际 Git 提交仍待从本轮
`git_commit.txt` 补充；Graph 关闭 / Prefix 开启的 TP2 基线见 PD-V25，后续
对应 pull/push 分别验收。当前状态见主表。

</details>

<a id="pd-v25"></a>

<details>
<summary>PD-V25｜第 7 步准备：TP2 Eager+Prefix 离线基线</summary>

**范围**：为 TP2→TP2 的 Graph 关闭 / Prefix 开启组合录制非 PD 基线。
在物理 GPU 1、3 运行普通 DP1×TP2 完整服务，关闭 CUDA Graph、自定义 AllReduce
和回传，开启 Prefix；模型、固定 Prompt ID、采样、EOS、页大小与 KV 容量沿用
此前配置。经现有 8001 Router 执行 15 个基线 case，保存 21 条实际请求与响应。

**切换边界**：核对 PD-V24 的成功记录及当前 P/D 配置、启动身份、设备、空闲状态
和 D 原生进程树后，只向 8200 的 D 主进程发送 SIGTERM；等其子进程退出，才在
同两张卡启动 8300 完整服务。P=[0,2] 与 Router 保持运行；不依赖 `pidfd_open`，
不强杀。后台执行并使用独立目录，保存脚本、完整命令、PID、日志和退出码。
基线录制结束后保留完整服务，后续 PD 切换另行执行；不覆盖历史基线与脚本。

**通过标准**：15/15 完整服务用例 PASS，生成与编排退出码为 0，保存
Markdown/CSV/JSON/XLSX 报告；两个 rank 均有本轮 Eager Decode、NCCL 调用、
前缀命中和复用 Token 正增量，Graph 捕获/回放不增加。基线完成标识、21 条记录、
报告摘要及实际服务配置匹配；完整服务录制前后配置与启动身份不变，P 未重启或
更改配置。全部通过才生成 `reference.path`。本项不是 PD 输出 exact 验收。

**实现边界**：Python 只负责服务切换编排、调用现有正式测试入口及核查证据；
计算、调度、KV 缓存及通信仍使用 C++/CUDA。新命令为完整独立脚本，不依赖服务器
历史脚本的逐字替换；从已有 D 启动信息恢复内部 Token，不输出密钥。已做静态
Review、Python AST 与 Shell 语法检查，本地未编译、未执行服务切换或 GPU 测试。
当前状态见主表；后续对应 pull/push、其他并行模式及性能分别验收。

**通过证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T132131Z_pd_tp2_eager_prefix_reference_f947d7a0`。
- 录制目录：`test/distributed/results/20261127T132544Z_pd_generation_7cf4454a`。
- 15/15 正式完整服务基线用例 PASS，覆盖 Prompt 长度 1、128、511、512、513 的
  流式/非流式生成、仅首 Token、固定种子采样、并发 2/4 及三轮完整历史。
  录制退出码与编排总退出码均为 `0`。
- 两个 rank 均为 Eager Decode 增加 `140` 次、NCCL 调用增加 `3864` 次、
  前缀命中增加 `9` 次、复用增加 `3456` Token；Graph 捕获和回放增量均为 `0`。
  各 rank 的复用量分别记录，不重复累计同一逻辑 Token。
- 两个 rank 的 `passed=true`，基线完整性 `archive_complete=true`、
  P 保持不变 `p_unchanged=true`，综合 `passed=true`。
- 已保存后续对照文件：
  `test/distributed/results/20261127T132544Z_pd_generation_7cf4454a/reference.json`。

本次验收仅覆盖非 PD TP2 Eager+Prefix 基线与实际执行核查，不代表同配置 PD
生成 exact 通过。结果来自用户服务器，本地未代跑；服务器实际 Git 提交仍待从
本轮 `git_commit.txt` 补充。基线已用于同配置 TP2→TP2 pull（PD-V26）与
push（PD-V27），两种模式分别验收。当前状态见主表。

</details>

<a id="pd-v26"></a>

<details>
<summary>PD-V26｜第 7 步 TP2→TP2 pull / Eager+Prefix</summary>

**范围与部署**：P=[0,2]、D=[1,3]，两端均为普通 DP1×TP2，关闭 Graph 和
自定义 AllReduce，开启 Prefix，关闭 D→P 回传。通过现有 8000 pull Router
执行 15 个正式入口 exact 用例，对照 PD-V25 的
`test/distributed/results/20261127T132544Z_pd_generation_7cf4454a/reference.json`。

**切换边界**：核对 PD-V25 成功证据、基线完整性、当前完整服务和 P 的配置及
启动身份、GPU 映射和空闲状态后，只停止 8300 完整服务。等待其原生子进程退出，
将原启动参数中的角色、实例名、端口和日志路径改为 D，在 GPU 1、3 启动 8200；
保留其他配置。P 和 Router 不重启；不依赖 `pidfd_open`，不强杀进程。

**通过标准**：15/15 正式生成用例 exact PASS，生成及编排退出码均为 0，保留
Markdown/CSV/JSON/XLSX 报告。P/D 配置及启动身份在测试期间不变；两端各 rank
的 NCCL 调用有正增量，Graph 捕获及回放增量均为 0，D 各 rank 的 Eager Decode
有正增量。P 前缀复用须有各 rank 原生复用增量或本轮新请求 `local_reused`
证据，不重复累计 TP rank 的同一逻辑 Token；D 接收远端 KV，不要求 D 原生前缀
命中增加。D 端本轮拉取的完成批次和字节数须有正增量。

**实现边界**：Python 仅编排服务切换、调用已有正式生成测试及收集运行证据；
推理、调度、缓存和传输继续使用 C++/CUDA。完整独立命令从现有服务恢复内部
Token，不输出密钥；后台执行并保存完整命令、PID、日志、快照和退出码。
已完成静态 Review、Python AST 和 Shell 语法检查，本地未编译、未代跑。
本项不覆盖同配置 push、D→P 回传、其他并行模式、压力、故障或性能；当前状态见主表。

**通过证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T133704Z_pd_tp2_eager_prefix_pull_bf362f21`。
- 生成目录：`test/distributed/results/20261127T134159Z_pd_generation_a7210d1b`。
- 15/15 正式入口用例 exact PASS，覆盖 Prompt 长度 1、128、511、512、513 的
  流式/非流式生成、仅首 Token、固定种子采样、并发 2/4 及三轮完整历史。
  生成退出码与编排总退出码均为 `0`，`generation_passed=true`。
- P 两个 rank 均为 NCCL 增加 `504` 次、前缀命中增加 `2` 次、原生复用增加
  `512` Token；Eager Decode、Graph 捕获和回放增量均为 `0`，符合只执行
  Prefill 的职责。服务级本轮新请求 `local_reused=1664`，与各 rank 原生统计
  分别记录，不重复累计同一逻辑 Token。
- D 两个 rank 均为 Eager Decode 增加 `161` 次、NCCL 增加 `3864` 次，Graph
  捕获和回放增量均为 `0`；前缀命中、原生复用及本轮请求 `local_reused` 均为 `0`。
  D 接收远端 KV，符合约定，不要求本地前缀命中增加。
- 实际拉取取 D 端本轮增量（`side="d"`）：完成 `1008` 个传输批次、
  `1290338304` 字节；P、D、transfer 及综合 `passed` 均为 `true`。

本次仅验收上述四卡部署的 TP2 pull / Eager+Prefix 组合，多轮请求提供完整历史，
不代表 D→P 回传或性能通过。依据为用户服务器回传，本地未代跑；服务器实际
Git 提交仍待从本轮 `git_commit.txt` 补充。同配置 push 单独验收见 PD-V27。
当前状态见主表。

</details>

<a id="pd-v27"></a>

<details>
<summary>PD-V27｜第 7 步 TP2→TP2 push / Eager+Prefix</summary>

**范围与部署**：沿用 PD-V26 的 P=[0,2]、D=[1,3]，两端为普通 DP1×TP2，
Graph 和自定义 AllReduce 关闭，Prefix 开启，D→P 回传关闭。通过现有 8002
push Router 执行 15 个正式入口 exact 用例，继续使用 PD-V25 离线基线
`test/distributed/results/20261127T132544Z_pd_generation_7cf4454a/reference.json`
及相同 Prompt ID，不重新录制基线、不重启模型服务。

**执行前核对**：PD-V26 已通过；当前 P/D 配置、启动身份、GPU/rank 映射与该次
记录一致，Router 明确配置 push 且关闭回传。模型服务和现有 Router 没有在途请求，
离线基线的完成标识、21 条请求、15 个用例及报告摘要完整有效。

**通过标准**：15/15 用例 exact PASS，生成与编排退出码为 0，保留
Markdown/CSV/JSON/XLSX 报告。测试期间 P/D 配置与启动身份不变；两端各 rank
的 NCCL 增量为正，D 各 rank 的 Eager Decode 增量为正，所有 rank 的 Graph
捕获/回放增量为 0。P 前缀复用有各 rank 原生复用增量或本轮新请求
`local_reused` 证据；D 接收远端 KV，不要求其本地前缀命中增加。
push 的实际完成批次与传输字节数取 **P 端本轮正增量**。

**实现边界**：Python 仅负责前置核对、调用已有正式测试入口及汇总证据；推理、
调度、缓存和传输继续使用 C++/CUDA。完整独立命令从现有 Router 恢复内部
Token，不输出密钥；后台执行，保存命令、PID、日志、配置快照与退出码。
已完成静态 Review、Python AST 和 Shell 语法检查，本地未编译、未代跑。
本项不覆盖其他并行模式、D→P 回传、压力、故障或性能；当前状态见主表。

**通过证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T135547Z_pd_tp2_eager_prefix_push_719489b7`。
- 生成目录：`test/distributed/results/20261127T135547Z_pd_generation_aee05aa0`。
- 15/15 正式入口用例 exact PASS，覆盖 Prompt 长度 1、128、511、512、513 的
  流式/非流式生成、仅首 Token、固定种子采样、并发 2/4 及三轮完整历史。
  生成退出码与编排总退出码均为 `0`，`generation_passed=true`。
- P 两个 rank 均为 NCCL 增加 `504` 次、前缀命中增加 `2` 次、原生复用增加
  `768` Token；Eager Decode、Graph 捕获和回放增量均为 `0`，符合只执行
  Prefill 的职责。服务级本轮新请求 `local_reused=3584`，与各 rank 原生统计
  分别记录，不重复累计同一逻辑 Token。
- D 两个 rank 均为 Eager Decode 增加 `161` 次、NCCL 增加 `3864` 次；Graph
  捕获和回放增量均为 `0`，前缀命中、原生复用及本轮请求 `local_reused` 均为 `0`。
  D 接收远端 KV，符合本项约定，不要求本地前缀命中增加。
- 实际推送取 P 端本轮增量（`side="p"`）：完成 `1008` 个传输批次、
  `1290338304` 字节；P、D、transfer 及综合 `passed` 均为 `true`。

本次仅验收上述四卡部署的 TP2 push / Eager+Prefix 组合；多轮请求携带完整历史，
不代表 D→P 回传或性能通过。依据为用户服务器回传，本地未代跑；服务器实际
Git 提交仍待从本轮 `git_commit.txt` 补充。至此当前 TP2→TP2 部署的 D Graph
开关 × 双端 Prefix 开关 × pull/push 八种配置均已分别通过；P 保持 Eager。
普通 DP、异构 TP、Attention DP/EP 及其他范围继续单独验收，当前状态见主表。

</details>

<a id="pd-v28"></a>

<details>
<summary>PD-V28｜第 7 步准备：普通 DP2×TP1 离线基线</summary>

**约定范围（2026-11-27）**：由 TP2 组合转入普通 DP 验证。先在物理 GPU 1、3
部署一个完整服务，内部包含两个独立 TP1 副本（DP2×TP1），采用正式 `load`
调度，关闭 Graph、Prefix、自定义 AllReduce 和 D→P 回传。模型、Prompt ID、
采样、EOS、KV 页大小与容量沿用既有约定，经完整服务 Router 录制 15 个用例、
21 条请求与响应。已有 DP1×TP2 基线不能直接作为 DP2×TP1 的配置匹配对照。

**切换边界**：在服务器确认无在途请求后，停止占用 GPU 1、3 的现有 D，等待其
原生子进程退出，再启动完整 DP2 服务；当前 P 和 Router 保留。独立命令核对 PD-V27
成功记录、当前配置与启动身份、进程树和空闲状态；从 D 恢复内部 Token，不输出密钥。
新服务仅暴露 GPU 1、3 的 UUID，服务内逻辑设备为 0、1，分别供两个 TP1 副本使用。
命令后台运行，保存 PID、完整命令、日志、退出码和前后快照；不依赖 `pidfd_open`，
不强杀进程，不修改历史脚本。录制结束后保留完整服务，后续切回 PD 另行执行。

**通过标准**：15 个录制用例全部 PASS、退出码为 0，保存完整基线及
Markdown/CSV/JSON/XLSX 报告；实际配置为两个各含一个 rank 的独立副本，两个
副本的本轮 Eager Decode 均有正增量，Graph 捕获/回放均不增加。保存并发请求及
分发证据，确认两个副本实际工作；测试期间服务配置和启动身份不变。录制完成
标识、21 条记录和报告摘要须有效。本项只验收基线及副本执行，不代表 PD exact
或所有负载策略行为通过。

**后续 PD 边界**：该服务器只支持 GPU 0↔1、2↔3 的跨卡 P2P。基线验收时的旧路径中，Router 分别
选择 P/D 服务，各服务内部再独立选择副本；不能依靠两边相同的副本顺序或负载
策略保证每次都配到可通信 GPU。普通 DP 的 PD 生成验收须先核对候选与实际
配对路径，不能通过测试专用固定副本、跳过 P2P 检查或串行化并发来宣称正式 DP
调度通过。后续配对修复及其验收安排见 PD-V29/PD-V30。不可覆盖的组合继续保留待验；CPU 中转仍属后续功能。

**实现边界**：复用现有 C++ 调度与 CUDA 推理，Python 仅用于服务切换编排、正式
测试入口调用和证据保存。已完成命令 Review、Python AST 及 Shell 语法检查，
未本地编译、未执行服务切换或 GPU 测试；当前状态见主表。

**通过证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T141200Z_pd_dp2_reference_b341c743`。
- 生成目录：`test/distributed/results/20261127T141843Z_pd_generation_c92b3f35`。
- 15/15 正式完整服务录制用例 PASS；覆盖 Prompt 长度 1、128、511、512、513
  的流式/非流式生成、仅首 Token、固定种子采样、并发 2/4 和三轮完整历史。
  生成退出码与编排总退出码均为 `0`。
- DP 副本 0 位于物理 GPU 1，副本 1 位于物理 GPU 3；两个副本的本轮
  Eager Decode 均增加 `70` 次，Graph 捕获与回放增量均为 `0`，各自 `passed=true`。
  本次证据确认两个副本均实际执行，不把 Decode 次数当作请求数或负载评分。
- `archive_complete=true`、`p_unchanged=true`、综合 `passed=true`；基线文件为
  `test/distributed/results/20261127T141843Z_pd_generation_c92b3f35/reference.json`。

本项依据用户回传记录验收，本地未代跑。范围仅为上述非 PD 基线及双副本执行，
不代表普通 DP 的 P→D exact、负载策略全量行为、回传或性能通过；服务器实际
Git 提交仍待从本轮 `git_commit.txt` 补充。后续 PD 组合继续遵守上述 P2P 边界。

</details>

<a id="pd-v29"></a>

<details>
<summary>PD-V29｜第 7 步普通 DP2×TP1→DP2×TP1 pull：范围与服务器证据</summary>

**约定范围**：P 的两个独立 TP1 副本位于 GPU 0、2，D 的两个独立 TP1
副本位于 GPU 1、3；服务内部使用 `load`，Graph/Prefix/回传关闭。使用
PD-V28 的普通 DP2 基线，验证正式入口的 15 个生成用例，包括并发 2/4；输出
Token ID exact 一致，并分别记录各副本实际执行和 KV 传输证据。

**修复前发现（2026-11-27）**：旧路径由 P/D 分别选择本地副本，直到提交传输才检查
P2P。相同 `load` 配置和游标不能保证并发时总能配成 0→1、2→3；0→3、2→1 不可达。
该结论来自静态核对，没有启动失败的 GPU 用例；不记为服务器 FAIL。

**本轮实现**：Router 选服务后，由 P 查询 D 拓扑、筛选可达 P 候选并选定 P 副本；
D 在与该 P 可达的候选中选择 D 副本。双方按请求/交接身份保留同一配对，再执行
原有 Prefill/接收流程。预留计入待处理负载，不提前申请 KV；没有可行组合明确拒绝。
按实际 head 映射检查需要的边，支持 TP 对应边而不要求全互通。准备与传输再次核对
已绑定布局、GPU UUID 和 head 范围；取消、过期和重复交接不得改变或恢复已失效配对。

核心实现为 C++，拓扑查询使用 CUDA Runtime；Python 仅承载 HTTP、数据对象和测试。
模块职责见 [原生迁移说明](../docs/pd_disaggregation/NATIVE_MIGRATION.md)，验证顺序见
[测试说明](../docs/pd_disaggregation/TESTING.md#普通-dp-配对修复后的回归顺序)。
CPU 中转、跨服务拓扑搜索和历史 KV 回传的额外可达性不由本项覆盖。

本轮已 Review 并静态检查，未本地编译或切换服务器服务。用户已回传新核心构建成功；
前置配对控制测试补齐输入后复验 35/35 PASS、退出码 0，失败及复验记录见 PD-V30。
随后用户回传 protocol 41/41、Router 20/20 回归通过，两项退出码均为 0，证据分别
归入 PD-V02/PD-V03。前置控制回归与下述正式模型部署、生成分别记录。
PD-V28 的原版本验收成功保留；不能用配对控制测试替代正式 DP 并发生成验收。

**通过证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T152421Z_pd_dp2_pull_40c17100`。
- 生成目录：`test/distributed/results/20261127T153031Z_pd_generation_11cadb36`。
- 使用 PD-V28 的 `20261127T141843Z_pd_generation_c92b3f35/reference.json`；
  15/15 正式入口生成用例 exact PASS，覆盖 Prompt 长度 1、128、511、512、513
  的流式/非流式、仅首 Token、固定种子采样、并发 2/4 及三轮完整历史。
  生成退出码与编排总退出码均为 `0`，`stderr.log` 为空。
- 21 个实际请求中，P 两个副本的 `requests_by_replica=[11,10]`，D 同为 `[11,10]`；
  D 两个副本的 Eager Decode 增量为 `[81,80]`，确认双副本均实际执行。
  Decode 次数与请求数分开记录，不把上述分布推断为所有负载条件下的调度行为。
- D 本轮 `completed_batches=504`、`copied_bytes=1290338304`；`dp2_pull_runtime`
  为 PASS，`runtime_check.json` 中 `passed=true`。
- 本轮运行核查读取两端交接记录，检查请求/交接身份与 `pair` 一致、GPU UUID 对应
  P=[0,2] / D=[1,3]、配对只走 0→1 和 2→3；同时检查请求无错误、已解除占用及
  D 接收完成。上述核查通过，不以 HTTP 返回成功替代实际配对与传输证据。

本项依据用户回传记录验收，本地未编译、未代跑。本轮多轮用例提供完整历史，
不代表 D→P 回传验收；push、其他 Graph/Prefix 配置、负载策略全量语义、压力、
故障及性能分别保留待验。服务器实际 Git 提交尚未从本轮元数据取得，不推测提交号。
本组合的当前状态见主表，同配置 push 另列 PD-V31。

</details>

<a id="pd-v30"></a>

<details>
<summary>PD-V30｜第 2 步补充：35 个副本配对控制用例</summary>

**约定范围**：独立 `pairing` 测试注入 GPU 拓扑和控制 RPC，实际调用正式 C++ 的
Service/NativeReplica 选择与绑定逻辑。覆盖 pull/push、三种内部策略、长 Prompt、
并发预留、TP 对应边/拆分/合并/复制 head、UUID 重映射、模型不兼容、错误 manifest、
重复/变更交接、旧启动身份、取消/过期以及未配对 DP 的拒绝。

**通过标准**：35 个 case 全部 PASS、退出码 0；可达候选中的负载选择与配对一致，
预留不分配 KV，不可达/错误交接不提交拷贝，不改变已有配对；取消后不重新进入计算。
输出 Markdown、CSV、JSON、XLSX，记录启动信息与独立运行目录。

**首次服务器结果（用户回传，2026-11-27）**：新 `fastllm_pd_core` 构建成功；运行目录
`test/distributed/results/20261127T145511Z_pd_pairing_e91ac459`，退出码 1，35/35 FAIL，
均为 `KeyError: 'top_k'`。共用测试请求只传了 Token ID、输出长度和 EOS，遗漏正式请求
校验要求的 `top_k`、`seed`、`temperature`、`top_p`，各 case 在进入配对检查前失败。

**首次失败后的修复**：在共用请求构造中补齐 `temperature=0.0`、`top_k=0`、`top_p=1.0`、
`seed=20261126`，保留正式服务校验；仍为 35 个 case。本次仅修改 Python 测试输入，
无需重新编译 C++。已完成 Review、语法及请求字段静态核对；未本地编译或复跑原生测试。
首次失败证据保留，复验使用独立新目录；输入修复本身不作为测试 PASS 依据。

**服务器复验结果（用户回传，2026-11-27）**：运行目录
`test/distributed/results/20261127T150628Z_pd_pairing_f8f1c50b`，35/35 PASS，退出码 0，
用户展示的 `stderr.log` 为空。pull/push、三种副本策略、长 Prompt、分片拓扑及拒绝、
并发预留、重复/变更交接、取消/过期及准备竞争均通过。并发用例记录 concurrency=4、
requests=8、allocations=0；预留用例记录 reservations=4、prefill_calls=0。
本项依据用户服务器结果验收，本地未代跑；实际 Git 提交及原生扩展摘要待从该次
`summary.json` 的 metadata 补充，不以本地 HEAD 代替服务器版本。

该脚本不包含实际 CUDA 拷贝、模型计算或跨进程集成；已有协议/Router 回归证据分别见
PD-V02/PD-V03，真实模型组合仍由 PD-V29 验证。当前状态见主表。

</details>

<a id="pd-v31"></a>

<details>
<summary>PD-V31｜第 7 步普通 DP2×TP1→DP2×TP1 push：范围与服务器证据</summary>

**约定范围**：复用 PD-V29 的 P=[0,2]、D=[1,3]，双方普通 DP2×TP1、内部 `load`，
Graph/Prefix/回传关闭；push Router 须加载包含配对功能的当前核心。
使用 PD-V28 的离线基线执行同一组 15 个正式入口生成用例。

**通过标准**：15/15 Token ID exact PASS；两端请求/交接身份及 `pair` 一致，只走
实际可达 GPU 对；两个副本均实际承接请求，D 有实际 Decode；推送统计取 P 端本轮
`completed_batches`、`copied_bytes` 增量，不能沿用 pull 的 D 端统计。运行期间配置
与启动身份保持一致，结束后请求占用解除，生成和核查总退出码均为 0。

继续使用正式 C++ 配对/调度、CUDA IPC 与 Python HTTP 接口；编排和证据核查为
Python 测试职责。后台运行并新建独立结果目录，不覆盖 PD-V29 的服务器证据。
本项不覆盖回传、其余执行配置、故障或性能；当前状态见主表。

**首次服务器结果（用户回传，2026-11-27）**：编排目录
`test/distributed/results/20261127T155143Z_pd_dp2_push_6a10b0b6`；生成目录
`test/distributed/results/20261127T155148Z_pd_generation_783705e6`。
15/15 正式入口生成用例 exact PASS、生成退出码 0；覆盖约定的长度、流式/非流式、
仅首 Token、固定种子、并发与三轮完整历史。该生成范围已通过，不因后续核查失败
改写为生成失败。运行核查 `dp2_push_runtime` 返回 FAIL、总退出码 1，原因为
`RuntimeError: d 请求失败或尚未释放`；`runtime_check.json` 仅记录生成退出码，
当时尚无完整配对、双副本执行与传输增量的通过结论；后续复核见下文。

**脚本问题与复核安排**：提供给服务器的核查脚本把 `error`、`released` 和
`prefill_done` 合在一个断言中，并对 P、D 同时要求 `prefill_done=true`，报错不能
区分错误、未释放和 Prefill 标记。静态核对正式 C++ 路径：P 完成计算设置
`prefill_done`；pull 的 D 会轮询并同步该标记，push 的 D 则通过完成通知设置
`complete`（证据字段为 `completed`），不设置 `prefill_done`。
修正核查语义为：双方无错误且已释放；P 的 Prefill 完成；push 双方交接完成；
继续检查原定的两端身份/配对、实际 GPU、双副本执行与 P 端传输增量。
错误与缺失证据仍判 FAIL，不将其降级为 WARNING。

使用本次已保存的 `before.json`、`after.json`、GPU UUID、生成报告与原始报告，
在独立新目录后台复核；原始 FAIL 和快照保持不变，不重启服务、不重复发起模型生成。
本地仅进行代码 Review、脚本语法与文档差异检查，未编译或代跑服务器测试。

**服务器历史证据复核（用户回传，2026-11-27）**：独立目录
`test/distributed/results/20261127T155925Z_pd_dp2_push_recheck_3250c239`，
`dp2_push_saved_evidence` PASS、退出码 0、标准错误为空。
该次仅复核上述原运行的保存快照与生成报告，`evidence_only=true`；没有重新生成或
再次推送 KV。复核结果如下：

- P、D 两端各副本承接请求均为 [10,11]；两端请求/交接身份、配对和实际 GPU 对应一致。
- P 的 21 次交接全部 `prefill_done=true`、`completed=true`、`released=true`。
- D 的 21 次交接全部 `completed=true`、`released=true`，无请求错误；
  `prefill_done=true` 的数量为 0，与 push 完成通知路径一致，证实原核查断言不适用。
- D 的两个副本 Eager Decode 增量为 [80,81]。
- P 端本轮推送增量为 504 批、1290338304 字节；两端配置与启动身份未变，收尾状态正常。

结合原运行的 15/15 exact PASS，本项约定范围具备完整通过证据；当前状态见主表。
原运行退出码 1 和 FAIL 报告保持原样，与复核退出码 0 分别记录，不将复核伪装成重新运行模型。
本项不覆盖 Graph/Prefix 开启、回传、故障或性能。

</details>

<a id="pd-v32"></a>

<details>
<summary>PD-V32｜第 7 步准备：普通 DP2×TP1 Graph 基线</summary>

**约定范围（2026-11-27）**：接续 PD-V31，模型与固定 Prompt ID 沿用 PD-V28，
在物理 GPU 1、3 上部署完整服务，内部两个独立 TP1 副本、`load` 调度，开启
Decode CUDA Graph，关闭 Prefix、自定义 AllReduce 和 D→P 回传。复用现有
8001 完整服务 Router，通过正式生成入口录制 15 个用例、21 条请求与响应。
本项仅为非 PD 基线和实际 Graph 验证，不代表同配置 PD exact 通过。

**服务切换**：确认 P/D 空闲、配置与现有基线相符，核对端口监听进程和启动身份，
从当前服务环境恢复认证而不输出密钥；仅停止 8200 D，等待其原生子进程退出，
再用同一对物理 GPU 启动 8300 完整服务。P 和已有 Router 保留；P 仍是 Eager。
新服务仅暴露 GPU 1、3 的 UUID，内部设备为 0、1。保留原启动参数，只调整角色、
端口、日志目录和 Graph；不修改第三方代码，不依赖 `pidfd_open`，不强杀。

**通过标准**：15/15 录制用例 PASS、生成和编排核查退出码均为 0；基线完整标记、
21 条记录、配置和报告摘要有效，保存 Markdown/CSV/JSON/XLSX。两个副本各自
Graph 捕获与回放均有正增量，Prefix 保持关闭；原始前后快照、启动命令、GPU
分配及 PID 记录齐全。测试期间完整服务的配置与启动身份不变、请求无错误且
收尾释放；P 的服务与原生 worker 身份保持不变且无在途请求。不能只凭配置开关
认定 Graph 已实际执行，也不以基线录制替代 PD 对照。

**实现边界**：复用 C++ 调度、CUDA Graph 模型执行和 Python 服务薄接口；本次
Python 脚本仅负责服务切换、调用正式录制入口与核查保存的证据。命令后台运行，
新建独立结果目录，失败返回非零并保留已生成证据；结束后保留完整服务供检查，
不在本步骤自动切回 D。本地仅 Review、Python AST/Shell 语法及文档差异检查，
未编译、未启动服务或测试；当前状态见主表。

**服务器结果（用户回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T160834Z_pd_dp2_graph_reference_005febc3`。
- 录制目录：`test/distributed/results/20261127T161347Z_pd_generation_d9ceda41`；
  后续对照文件为该目录下的 `reference.json`，路径已保存至编排目录的 `reference.path`。
- 15/15 正式完整服务录制用例 PASS，覆盖约定的 Prompt 长度、流式/非流式、
  首 Token、固定种子采样、并发 2/4 及三轮完整历史；录制退出码为 0。
- 两个副本分别新增 Graph 捕获 10 次、回放 70 次，逐副本 `passed=true`；
  `archive_complete=true`、`p_unchanged=true`，整体 `passed=true`。
- `dp2_graph_reference_runtime` PASS，总退出码为 0；用户展示的编排与完整服务
  标准错误日志均为空。

本项依据用户服务器回传结果验收，本地未编译或代跑。此次验证范围为非 PD 基线录制、
双副本 Graph 实际执行、基线完整性及 P 保持不变；没有进行 PD exact 对照或 D→P 回传。
服务器实际 Git 提交尚未从本轮元数据取得，不以本地 HEAD 代替。对应普通 DP2 的
P Eager / D Graph、Prefix 关闭的 PD 对照证据另列 PD-V33/V34，当前状态见主表。

</details>

<a id="pd-v33"></a>

<details>
<summary>PD-V33｜第 7 步普通 DP2 pull / D Graph：范围与服务器证据</summary>

**约定范围（2026-11-27）**：P=[0,2]、D=[1,3]，两端普通 DP2×TP1、内部 `load`；
P 保持 Eager，D 开启 Decode CUDA Graph，Prefix 与回传关闭。使用 PD-V32 的
`20261127T161347Z_pd_generation_d9ceda41/reference.json` 和相同 Prompt ID，通过
现有 8000 pull Router 执行 15 个正式入口 exact 用例。

**服务切换**：核对基线完整性、服务配置/空闲状态及进程启动身份；仅停止 8300 完整
服务并等待其原生子进程退出，在物理 GPU 1、3 启动 D。D 进程可见顺序为物理
[1,3,0,2]，前两卡用于两个模型副本，其余卡供直接访问 P 的 KV。P 和 Router 保留，
不依赖 `pidfd_open`、不强杀；认证从服务环境恢复，不写入日志。

**通过标准**：15/15 Token ID exact PASS，生成和总退出码均为 0；仅统计本轮
21 次交接，两端身份及 `pair` 一致，只走 0→1、2→3；两个副本均承接请求，双方无错误
且占用解除，P Prefill 完成、D 接收完成。D 两个副本的 Graph 捕获/回放均有正增量，
P 捕获/回放增量为 0；D 本轮拉取批数和字节数均增加。配置与服务/native worker 身份
保持不变，P 与 pull Router 未重启。不得沿用 push 的 P 端传输统计或将历史请求混入。

**实现与证据**：正式核心为 C++ 调度/交接与 CUDA IPC/Graph；Python 仅做服务切换、
调用正式生成脚本及证据核查。复制 PD-V32 编排脚本至新目录，仅导入其工具函数，不
执行旧测试或文本替换历史脚本。后台任务保存 PID、命令、日志、退出码、前后快照、
GPU 分配、基线与工具脚本摘要；正式生成与运行核查分别保存四格式报告。
本地已完成 Review、Python AST/Shell 语法及差异检查；未编译、未切换服务或运行测试。
本项不涵盖 push、前缀复用、D→P 回传、故障、压力或性能，当前状态见主表。

**服务器结果（用户回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T162513Z_pd_dp2_graph_pull_43247f61`。
- 生成目录：`test/distributed/results/20261127T162931Z_pd_generation_712d616a`。
  15/15 正式入口 Token ID exact PASS，生成退出码 0；覆盖约定的 Prompt 长度、
  流式/非流式、首 Token、固定种子、并发 2/4 和三轮完整历史。
- P/D 两端本轮请求分配均为 [11,10]；P 的 Graph 捕获/回放增量均为 [0,0]，
  D 的捕获增量为 [11,10]、回放增量为 [81,80]，两个 D 副本均实际执行 Graph。
- D 本轮实际拉取 504 批、1290338304 字节；`dp2_graph_pull_runtime` PASS，
  整体 `passed=true`、总退出码 0。约定的配对、双端身份一致性、21 次交接完成释放、
  配置与进程身份稳定等检查通过；用户展示的编排与 D 标准错误日志为空。

本项按用户服务器回传结果记录，本地未编译或代跑；服务器实际 Git 提交尚未从本轮
元数据取得，不以本地 HEAD 代替。多轮用例提供完整历史，不代表 D→P 回传复用通过。

</details>

<a id="pd-v34"></a>

<details>
<summary>PD-V34｜第 7 步普通 DP2 push / D Graph：范围与服务器证据</summary>

**约定范围（2026-11-27）**：接续 PD-V33，P=[0,2]、D=[1,3]，两端普通 DP2×TP1、
内部 `load`；P 保持 Eager，D 开启 Decode CUDA Graph，Prefix 与回传关闭。
复用现有模型服务及 8002 push Router，不重启或新增服务。仍使用 PD-V32 的
`20261127T161347Z_pd_generation_d9ceda41/reference.json` 与相同 Prompt ID。

**通过标准**：15/15 正式入口 Token ID exact PASS，生成和总退出码均为 0；只统计本轮
21 次交接，两端请求与配对一致，只走 0→1、2→3，两个副本均实际承接请求。
P/D 均无错误、交接完成且占用解除；只有 P 要求 Prefill 完成，不以 D 的
`prefill_done` 判断 push 成败。D 两个副本的 Graph 捕获/回放均有正增量，P 对应增量
均为 0；实际推送批数及字节数取 P 端本轮增量。服务、原生 worker 身份及配置稳定。

**实现与证据**：正式核心继续使用 C++ 调度/交接和 CUDA IPC/Graph；Python 仅恢复
认证、调用正式生成入口及核查证据。将 PD-V31 旧脚本复制到新目录，只导入工具函数，
不运行其服务重启或旧核查逻辑。认证不写日志；后台任务保存独立目录、PID、完整命令、
日志、退出码、基线摘要、GPU 分配与前后快照；生成和运行核查分别输出四格式报告。
本地已 Review、Python AST/Shell 语法及差异检查，未编译或运行测试。
本项不包含前缀复用、回传、故障、压力或性能，当前状态见主表。

**服务器结果（用户回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T164336Z_pd_dp2_graph_push_42e2c0a2`。
- 生成目录：`test/distributed/results/20261127T164337Z_pd_generation_06cd5ba8`。
  15/15 正式入口 Token ID exact PASS，生成退出码 0；覆盖约定的 Prompt 长度、
  流式/非流式、首 Token、固定种子、并发 2/4 和三轮完整历史。
- P/D 两端本轮请求分配均为 [10,11]；P 的 Graph 捕获/回放增量均为 [0,0]，
  D 的捕获增量为 [10,11]、回放增量为 [80,81]，两个 D 副本均实际执行 Graph。
- P 本轮实际推送 504 批、1290338304 字节；`dp2_graph_push_runtime` PASS，
  整体 `passed=true`、总退出码 0。约定的可达配对、双端身份一致性、21 次交接
  完成释放、配置与进程身份稳定等核查通过；用户展示的编排标准错误日志为空。

本项按用户服务器回传结果记录，本地未编译或代跑；服务器实际 Git 提交尚未从本轮
元数据取得，不以本地 HEAD 代替。多轮用例提供完整历史，不代表 D→P 回传复用通过。

</details>

<a id="pd-v35"></a>

<details>
<summary>PD-V35｜第 7 步准备：普通 DP2×TP1 Graph+Prefix 基线</summary>

**约定范围（2026-11-27）**：接续 PD-V34，录制完整服务的普通 DP2×TP1、内部 `load`、
Graph/Prefix 均开启、回传关闭的非 PD 离线基线。使用 PD-V32 的相同 Prompt ID 和模型，
从正式 8001 Router 调用 15 个录制用例，生成完整 21 条请求/响应归档。

**服务切换**：先核对 PD-V34 通过结果、PD-V32 基线摘要、现有服务配置及空闲状态。
仅向 8200 D 的已确认进程发送 SIGTERM，等待其原生子进程退出；物理 GPU 1、3
改为完整服务，进程仅可见这两卡，内部为两个 TP1 副本。继承现有参数，将角色、端口、
实例名及日志目录改为完整服务配置，并开启 `--prefix-cache true`；P 与三个 Router
保持运行。不强杀、不使用 `pidfd_open`，认证从进程环境恢复且不写日志。

**通过标准**：15/15 录制用例 PASS、录制及总退出码为 0；基线完整标记、21 条请求、
配置和报告摘要有效。两个副本各自 Graph 捕获、回放、前缀命中和复用 Token 均有正增量；
本轮请求无错误且占用解除，模型 worker 与服务配置/身份稳定，P 与 Router 未重启。
不以开关开启替代实际执行证据，不以录制 PASS 替代 PD exact 验收。

**实现与证据**：正式核心为 C++ 调度、CUDA Graph 和前缀缓存；Python 仅做服务切换、
调用正式录制入口与证据核查。复制 PD-V32 脚本到本次独立目录，仅导入工具函数，
不执行旧主流程或替换历史脚本。后台任务保存 PID、完整命令、标准输出/错误、退出码、
基线与工具脚本摘要、GPU 分配、前后快照，录制与运行核查分别输出 Markdown/CSV/JSON/XLSX。
本地仅 Review、Python AST/Shell 语法及文档差异检查，未编译、未切换服务或运行测试。
录制后保留完整服务供核查；下一项再切回 D 并验证对应 pull/push。当前状态见主表。

**验收来源（用户明确确认，2026-11-27）**：用户在执行本项命令后回复“已经全部pass”。
按此前约定范围，确认 15 个非 PD 录制用例及双副本 Graph/前缀复用、基线完整性、
P/Router 保持不变的运行核查通过，主表标记“验收成功”。本轮尚未回传详细运行目录、
报告和具体计数，不编造捕获、回放、缓存命中数或服务器 Git 提交；后续取本次成功运行
保存的 `reference.path` 定位归档，并按既定摘要与配置校验后用于 PD 对照。
本地未编译或代跑；本项不代表对应 PD exact、D→P 回传、压力或性能通过。

</details>

<a id="pd-v36"></a>

<details>
<summary>PD-V36｜第 7 步普通 DP2 pull / D Graph / 双端 Prefix：验收范围</summary>

**约定范围（2026-11-27）**：接续 PD-V35，P=[0,2]、D=[1,3]，两端普通 DP2×TP1、
内部 `load`；P Eager、D Graph，双端 Prefix 开启、回传关闭。通过现有 8000 pull Router
运行 15 个正式生成 exact 用例，对照已通过的 PD-V35 离线归档，共覆盖 21 条请求。

**服务切换**：先确认最新 PD-V35 流程成功、归档摘要/配置/完整性、当前完整服务启动身份
及全部服务空闲。重启旧 P 以启用 Prefix；停止 GPU 1、3 上的完整服务并切回 D。
仅向已核实监听 PID 发送 SIGTERM，等待原生子进程退出后加载新模型；不强杀、不使用
`pidfd_open`，三个 Router 保持运行。认证从当前服务环境恢复，不输出令牌。

**通过标准**：15/15 exact PASS，生成及总退出码为 0；两端双副本均有请求，配对只走
GPU 0↔1、2↔3，各请求身份及配对一致、无错误且占用解除。P Prefill 和 D 接收均完成；
P 不要求以 `completed` 表示拉取源释放。两个 P 副本分别有本轮请求 `local_reused`
或原生缓存复用 Token 正增量；记录原生命中及复用计数，不能只检查 Prefix 开关。
D 两副本 Graph 捕获/回放均有正增量，P 捕获/回放不增加。D 本地前缀命中不作为必要
条件，因为本轮接收 P 的 KV。D 实际拉取批次与字节均有正增量，测试期间模型 worker、
服务配置和启动身份稳定、三个 Router 未重启。

**实现与证据**：正式核心为 C++ 配对、调度和前缀复用，CUDA Graph/IPC 执行计算与传输；
Python 仅做服务切换、调用正式测试入口及证据核查。复制 PD-V32 编排脚本仅导入工具函数，
不执行旧测试、不改写历史结果。后台独立目录保存 PID、命令、日志、退出码、基线摘要、
GPU 分配、前后快照及运行核查；生成与运行核查分别输出 Markdown/CSV/JSON/XLSX。
本地仅静态 Review、Python AST/Shell 语法与差异检查，未编译、未切换服务器或代跑测试。
本项不覆盖 D→P 回传、其他并行模式、故障、压力或性能。当前状态见主表。

**验收来源（用户明确确认，2026-11-27）**：用户在执行本项命令后回复“全部pass”。
按已约定范围确认 15 个 exact 用例及双副本前缀复用、D Graph、配对、完成释放、实际
KV 拉取和 Router 保持不变核查通过，主表标记“验收成功”。本轮尚未回传详细运行目录、
报告和具体计数，不编造各副本请求数、复用 Token 数、捕获/回放次数、传输字节或服务器
Git 提交；结果来自用户确认，本地未编译、未代跑。此结论不扩大至同配置 push、
其他组合或第 7 步整体验收。下一项同配置 push 可复用现有 P、D 服务。

</details>

<a id="pd-v37"></a>

<details>
<summary>PD-V37｜第 7 步普通 DP2 push / D Graph / 双端 Prefix：验收范围</summary>

**约定范围（2026-11-27）**：接续 PD-V36，P=[0,2]、D=[1,3]，两端普通 DP2×TP1、
内部 `load`；P Eager、D Graph，双端 Prefix 开启、回传关闭。复用现有 P、D 和 8002
push Router，不重启模型或 Router。使用上一轮 pull 记录的 PD-V35 离线基线和相同
Prompt ID，运行 15 个正式生成 exact 用例，共覆盖 21 条请求。

**通过标准**：生成及总退出码为 0、15/15 exact PASS；P/D 双副本均有请求，配对只走
GPU 0↔1、2↔3，各请求交接身份和配对一致、无错误、完成且占用解除。P 必须 Prefill
完成；push 的 D 不要求 `prefill_done` 为真，使用接收完成证据。两个 P 副本分别有
本轮请求本地复用或原生缓存复用 Token 正增量；D 两副本 Graph 捕获/回放正增量，
P 捕获/回放不增加。记录 D 本地缓存计数，但不要求命中正增量。P 实际推送批次、
字节均有本轮正增量；测试期间配置、启动身份、原生 worker 和服务 PID 保持稳定。

**实现与证据**：正式核心为 C++ 配对、调度及前缀复用，CUDA Graph/IPC 执行计算与传输；
Python 仅做前置核对、调用正式生成入口与证据核查。认证从现有服务环境恢复，不写日志。
复制旧 push 编排脚本仅导入工具函数，不执行旧主流程、不修改历史脚本或结果。
后台独立目录记录 PID、命令、日志、退出码、基线/工具脚本摘要、GPU 分配、前后快照、
运行核查和 Markdown/CSV/JSON/XLSX 报告；失败保留原始证据并返回非零状态。
本地仅静态 Review、Python AST/Shell 语法及差异检查，未编译、未启动服务器测试。
本项不覆盖 D→P 回传、其他并行模式、压力、故障或性能。当前状态见主表。

**验收来源（用户明确确认，2026-11-27）**：用户在执行本项命令后回复“全部pass了”。
按已约定范围确认 15 个 exact 用例及双副本前缀复用、D Graph、配对、完成释放、P 端
实际 KV 推送和服务保持不变核查通过，主表标记“验收成功”。本轮尚未回传详细运行目录、
报告和具体计数，不补写各副本请求数、前缀复用量、Graph 次数、传输字节或服务器 Git 提交。
结果来自用户确认，本地未编译、未代跑；本项不代表普通 DP Eager/Prefix 组合、其他
并行模式或第 7 步整体验收。下一项先录制普通 DP2×TP1、Graph 关闭 / Prefix 开启的
非 PD 基线，再验证对应 pull/push。

</details>

<a id="pd-v38"></a>

<details>
<summary>PD-V38｜第 7 步普通 DP2 Eager/Prefix 非 PD 基线：验收范围</summary>

**约定范围（2026-11-27）**：接续 PD-V37，将 GPU 1、3 的 D 切换为完整服务，
普通 DP2×TP1、内部 `load`、Graph 关闭、Prefix 开启、回传关闭。GPU 0、2 的 P
和三个 Router 保持运行，复用 8001 对照入口。运行 15 个正式基线录制用例，保存
21 条请求及其实际输出，供后续同配置 PD pull/push exact 对照使用。

**通过标准**：15/15 录制 PASS、录制及总退出码为 0；两个完整服务副本分别有
Eager Decode、前缀命中及复用 Token 正增量，Graph 关闭且捕获/回放增量为 0。
基线包含完整请求、响应、配置及报告摘要；本轮请求无错误且占用解除，模型 worker、
配置与启动身份保持稳定，P 和 Router 未重启。完整服务不以 PD 交接的 `completed`
字段判断生成完成，以正式输出、报告及释放证据为准。

**实现与证据**：C++ 执行正式调度、缓存和生成控制，CUDA 执行 Eager 推理；Python
仅用于服务切换、调用录制入口及证据核查。只向已核实的 D 监听进程发送 SIGTERM，
等待原生子进程退出后加载完整服务，不使用 `pidfd_open`。认证从现有服务环境恢复，
不输出或保存令牌；旧脚本仅复制并导入工具函数，不执行旧主流程或修改历史结果。
后台独立目录保存 PID、命令、日志、退出码、前后快照及运行核查，生成与核查报告
分别输出 Markdown/CSV/JSON/XLSX。命令已完成静态 Review、Python AST/Shell 语法
和差异检查；本地未编译、未切换服务或代跑测试。本项是非 PD 基线录制，
不代表对应 PD exact 或第 7 步整体验收通过。当前状态见主表。

**验收来源（用户明确确认，2026-11-27）**：用户在执行本项命令后回复“全部pass”。
按已约定范围确认 15 个正式录制用例、双副本 Eager/前缀复用、Graph 关闭、基线
完整性及 P/Router 保持不变核查通过，主表标记“验收成功”。本轮尚未回传详细运行
目录、报告及具体计数，不补写各副本 Eager 次数、缓存命中/复用量或服务器 Git 提交。
结论来自用户确认，本地未编译、未代跑。本项仅为非 PD 基线验收；下一项用该基线
验证同配置普通 DP pull，再验 push，不扩大为对应 PD exact 或第 7 步整体验收通过。

</details>

<a id="pd-v39"></a>

<details>
<summary>PD-V39｜第 7 步普通 DP2 pull、Eager/Prefix：验收范围</summary>

**约定范围（2026-11-27）**：P、D 均为普通 DP2×TP1、内部 `load`、Graph 关闭、
Prefix 开启、回传关闭；P 使用物理 GPU 0、2，D 使用物理 GPU 1、3。仅将 PD-V38
的完整服务切换为 D，P 和三个 Router 保持运行，复用 8000 pull Router 和 PD-V38
离线基线，运行 15 个正式生成 exact 用例（21 条请求）。

**通过标准**：15/15 exact PASS，生成及总退出码为 0；两个 P/D 副本均承接请求，
P 各副本有本轮实际前缀复用证据，D 各副本有 Eager Decode 正增量；两端 Graph
均关闭，捕获/回放增量为 0。每次交接的请求和配对一致，只走 0→1、2→3 可达 GPU
组合；请求无错误、双方占用解除、D 接收完成，D 本轮 KV 拉取批次及字节数有正增量。
不要求 D 前缀命中增量为正，不把 P 的 `completed` 字段作为 pull 生成完成条件。
模型配置、worker 和启动身份在测试期间稳定，P 自切换前起及三个 Router 均未重启。

**实现与验证**：核心配对、调度、缓存及交接控制由 C++ 执行，CUDA 负责 Eager
推理和 IPC 搬运；Python 仅编排服务切换、调用正式测试入口并核查证据。认证从现有
服务恢复，不输出令牌；停止前核实完整服务监听 PID、启动时间及空闲状态，SIGTERM
后等待其原生子进程退出，不停止 P 或 Router。后台独立目录保存命令、PID、日志、
退出码、基线摘要、前后证据及运行核查；生成和核查报告均包含 Markdown/CSV/JSON/XLSX。
命令完成静态 Review、Python AST/Shell 语法检查；本地未编译或代跑。本项不覆盖
同配置 push、D→P 回传、其他并行模式及压力/故障/性能；当前状态见主表。


**验收来源（用户明确确认，2026-11-27）**：用户在执行本项命令后回复“全部pass”。
按已约定范围确认 15 个 exact 用例、双副本前缀复用、D Eager 执行、两端 Graph 关闭、
配对、完成释放、D 端实际 KV 拉取及 P/Router 保持不变核查通过，主表标记“验收成功”。
本轮尚未回传详细运行目录、报告及具体计数，不补写各副本请求数、前缀复用量、
Eager 次数、传输字节或服务器 Git 提交。结论来自用户确认，本地未编译、未代跑。
本项验收时，普通 DP2 基础八种配置已通过七种，计划下一项验证 Eager/Prefix push；
后续结果与当前剩余范围以主表为准。

</details>

<a id="pd-v40"></a>

<details>
<summary>PD-V40｜第 7 步普通 DP2 push、Eager/Prefix：验收范围</summary>

**约定范围（2026-11-27）**：接续 PD-V39，P、D 均为普通 DP2×TP1、内部 `load`、
Graph 关闭、Prefix 开启、回传关闭；P 使用物理 GPU 0、2，D 使用物理 GPU 1、3。
复用现有模型服务和 8002 push Router，不重启服务、不编译。通过最近一次通过的
PD-V39 记录定位 PD-V38 离线基线及相同 Prompt ID，运行 15 个正式生成 exact 用例
（21 条请求）；本组合为普通 DP2 基础八种配置的最后一项。

**通过标准**：生成及总退出码为 0、15/15 exact PASS；P/D 双副本均承接请求，
每次交接的请求与配对一致，仅走 GPU 0→1、2→3；双方请求无错误、交接完成且占用解除。
P 必须 Prefill 完成；push 的 D 不要求 `prefill_done` 为真，使用接收完成证据。
两个 P 副本分别有本轮本地复用或原生前缀复用 Token 正增量；两个 D 副本分别有
Eager Decode 正增量，两端 Graph 均关闭且捕获/回放增量为 0。记录 D 前缀计数，
不要求 D 命中正增量。实际 KV 推送取 **P 端**本轮批次、字节正增量；配置、启动身份、
原生 worker、P/D 与 push Router 进程身份保持稳定。

**实现与证据**：核心配对、调度、缓存及交接控制由 C++ 执行，CUDA 负责 Eager 推理
和 IPC 搬运；Python 仅核对前置配置、调用正式生成入口和汇总执行证据。认证从
现有服务环境恢复，不输出令牌；复制旧脚本仅导入工具函数，不执行旧主流程。
后台独立目录保存命令、PID、日志、退出码、基线与工具脚本摘要、前后快照及运行核查；
生成和核查报告均包含 Markdown/CSV/JSON/XLSX，不覆盖历史结果。命令经过静态
Review、Python AST/Shell 语法和差异检查；本地未编译、未代跑服务器测试。
本项不覆盖其他并行模式、D→P 回传、压力、故障或性能；当前状态见主表。

**验收来源（用户明确确认，2026-11-27）**：用户在执行本项命令后回复“全部pass”。
按已约定范围确认 15 个 exact 用例、双副本前缀复用、D Eager 执行、两端 Graph 关闭、
配对、完成释放、P 端实际 KV 推送及服务保持不变核查通过，主表标记“验收成功”。
本轮尚未回传详细运行目录、报告及具体计数，不补写各副本请求数、前缀复用量、
Eager 次数、传输字节或服务器 Git 提交。结论来自用户确认，本地未编译、未代跑。
本项完成了当前四卡部署下普通 DP2×TP1、load、P Eager、回传关闭的基础八种配置：
D Graph 开关 × 双端 Prefix 开关 × pull/push；其他并行模式及第 7 步整体仍按各自范围验收。

</details>

<a id="pd-e07"></a>

<details>
<summary>PD-E07｜2026-11-29 新服务器环境、任务与拓扑核查</summary>

用户已更换服务器，先后台采集主机/boot 身份、Git 版本与工作区状态、GPU 型号/UUID/
显存/计算能力、拓扑和 P2P 读写能力、驱动/Toolkit/编译器/Python/NCCL，以及进程、
监听端口、模型和历史归档是否存在。命令保留 PID、完整命令、日志、查询结果和退出码。
本项为环境信息采集，不发生成请求、不重启或停止服务、不更新代码、不编译。
采集成功不表示空闲、可部署或 CUDA IPC 已通过；缺项与查询失败如实保留，回传后确定卡位。
旧 UUID、PID 和部署快照不作为新机当前身份；历史结果目录随 Git 同步不会自动迁移。

**用户服务器回传（2026-11-29）**：目录
`test/distributed/results/20261129T012937Z_pd_new_server_check_ab1e80d9`，主机
`2a6281df198c`（C.63100518），boot 为 `0b84ffba-5e50-4c50-9a7e-bf67e9266858`。
各查询 `query_exit_code=0`，采集结束；本次粘贴未展示独立 `exit_code` 文件，不补写其值。
Git 为 master/`7c06b8542a22bcd864454a1aacf5f0195e3044ed`，仅结果目录未跟踪。

- 4×Tesla V100-SXM2-32GB，计算能力 7.0，各空闲 32495 MiB；未见 GPU 计算进程，
  8000/8001/8002/8100/8200/8300 均未监听，仅代表该次快照。
- GPU0/1/2 位于 NUMA0、互联 PHB、P2P 读写互相 OK；GPU3 位于 NUMA1、跨组 SYS，
  与其余卡 P2P 读写均 TNS；无 NVLink。旧 P=GPU3、D=GPU0/2 分配不能沿用。
  混合部署候选为 P=GPU0、D=GPU1/2、full=GPU3，须经实际 IPC 和模型运行再确认。
- GPU UUID 依次为 `GPU-d0c99089-b4a2-96e7-34c6-71e57ffec92f`、
  `GPU-922f6bd8-8701-aa6c-d8b5-494b0962c4a3`、
  `GPU-108b3618-6b1e-8655-4c4c-c12c1bcbb3b2`、
  `GPU-466c0fc2-f339-372c-7622-5dde2ac7bf0b`。
- 驱动 580.178.04，默认 nvcc 13.0.88，GCC 13.3，CMake 3.28.3，Python 3.12.16。
  CUDA 13 已移除 Volta 离线编译及库支持，见
  [NVIDIA CUDA 13.0 发布说明](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html)。
  系统可见 CUDA 12 与 13 的 runtime/cuBLAS，尚未证明 CUDA 12 编译器与头文件完整。
- 系统已有 `/lib/x86_64-linux-gnu/libnccl.so` 及 `.so.2`，版本、CUDA 构建变体与 SM70
  支持仍待核对；Python 未安装 nvidia-nccl-cu12 不等于系统 NCCL 不存在。
- 当前 venv 缺 transformers、tokenizers、numpy、openpyxl。模型路径、旧 CMakeCache、
  V44 reference.json 和 V64/V65 历史目录均存在；存在性不代替完整性校验。

本项按环境采集范围验收成功，不代表新机可立即构建或 GPU IPC 已通过。下一条命令仅补查
CUDA 12 nvcc/架构清单、头文件、NCCL 包版本与依赖；不编译、不安装、不修改 Git 或服务。

</details>

<a id="pd-e08"></a>

<details>
<summary>PD-E08｜第 8 步启动准备：部署前只读核查</summary>

2026-11-29 第 8 步可行范围获用户授权后，先核对新机服务启动条件。范围为 10 项：
V71 已完成归档、GPU0/1/2 UUID 与任务/端口空闲、V66 四个原生产物各自摘要与动态库、
模型配置/权重分片存在性、本地 Tokenizer 运行、P=GPU0 普通 TP1 与 D=GPU1/2 普通 TP2
正式参数验证及设备规划。规划使用三张卡的 UUID 显式保持双方可见，不裁剪对端 GPU。
GPU3 不参加；模型文件检查不是逐张量校验，动态库检查不是模型加载/前向或 NCCL 验收。

Python 仅负责只读检查、后台编排和报告，设备分配复用正式入口的参数校验与规划函数；
Tokenizer 仅本地加载、离线编码固定 Prompt。Router 需要 transformers/Tokenizer，不能
以此前无需这些依赖的 IPC PASS 推断服务已可启动。缺项保留 FAIL 与非零退出码，再按
实际结果补齐；不下载/安装、不更新 Git、不启动/停止模型服务、不触发编译或 GPU 推理。
阶段锁、公共 PD 锁和已有阶段目录防重复，命令/PID/查询日志/退出码与四格式报告均归
本次独立结果目录。命令已做 Review、Python AST/Bash 语法检查，本地未编译或代跑。


**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T030659Z_pd_e08_step8_preflight_e0299134`，
总退出码 1，完成 10/10 检查，7 PASS/3 FAIL。已通过 V71 归档、GPU/端口空闲、PD 扩展与
worker 产物、模型分片存在性、P TP1 与 D TP2 设备规划；两项 generate 协调器动态依赖检查
和 Tokenizer 查询失败。Git 为 `7c06b8542a22bcd864454a1aacf5f0195e3044ed`，三张目标卡
各空闲 32495 MiB，仅代表当次快照。本轮没有运行生命周期用例，V66/V69～V71 既有通过保留。

**检查条件纠正**：原后台命令错误地要求四个产物的 ldd 输出都含 libcudart.so.12。
核对服务器提交对应的 CMake，与当前工作区一致：两个 generate 协调器只链接进程控制库，
CUDA 依赖要求应保留给 PD 扩展和 GPU worker；协调器不直接链接 CUDA 不是失败。
用户随后补贴本轮两份 ldd 原文：两个协调器只列标准动态库，全部解析，没有 `not found`；
这两项原 FAIL 来自代理命令的统一 CUDA Runtime 检查误判，不要求重新编译。Tokenizer
stderr 明确为 `ModuleNotFoundError: No module named 'transformers'`，这是实际依赖缺项。

下一步仍属第 8 步启动准备：命令在独立 `pd_e08_dependency_recheck` 目录复制原检查并
修正 CUDA 条件，继续保留真实缺库与 CUDA13 混入检查，PD 扩展和 worker 仍须 CUDA12。
先检查已有任务与 GPU/端口空闲，再下载固定版本 wheel（优先 aria2、SHA256 校验；未安装
aria2 时明确记录原因后使用 Python 下载），通过 pip `--no-index --only-binary` 从本地
补齐 Tokenizer 依赖。固定 transformers 4.57.6、huggingface-hub 0.36.2、tokenizers 0.22.2；
其他满足约束的已安装依赖由 pip 复用，记录安装前后清单及 wheel/安装清单。随后复核原
10 项并输出 Markdown/CSV/JSON/XLSX；历史脚本、报告与退出码保持原样。该命令已完成
依赖元数据及 CPython3.12 Linux wheel 适配检查、AST/Bash 语法检查与 Review；本地未
下载/安装依赖、未编译或代跑；以下为用户随后回传的服务器结果。该准备阶段不启动模型
服务、不更新 Git，不将本项当作生命周期或 TP2 NCCL 验收。

**服务器复核回传（2026-11-29）**：新目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T031952Z_pd_e08_dependency_recheck_a5973ea1`，
用户贴出总报告 PASS 与全部 10/10 PASS。产物依赖、Tokenizer 本地编码、GPU/端口空闲、
模型文件和 P TP1/D TP2 规划均通过；依赖安装清单为该目录的 `install.json`。Git 仍为
`7c06b8542a22bcd864454a1aacf5f0195e3044ed`，CUDA12.6/SM70，GPU0/1/2 UUID 不变。
按约定的部署前核查范围验收成功，来源为用户回传，并非代理执行；本次未单独贴出
`exit_code` 和 `stderr.log`，不推断已核查其内容。原 FAIL 历史保留，10 项无需重跑。
下一阶段进入第 8 步普通 TP1→TP2、Eager/Prefix/回传关闭的 pull/push 生命周期，各 7 项；
模型加载、TP2 组内通信及实际生命周期仍须在真实运行中验证。

</details>

<a id="pd-v72"></a>

<details>
<summary>PD-V72｜第 8 步普通 TP1→TP2 pull 生命周期</summary>

2026-11-29 PD-E08 用户回传 10/10 PASS 后，本组按以下约定在用户服务器执行；回传证据见下文。
P=GPU0 普通 TP1，D=GPU1/2 单副本 TP2；双方显式可见相同的 GPU0/1/2 UUID，
FP16、Eager、Prefix/回传关闭、页长 128、KV Token 预算 2048；使用 V66 原生产物。
GPU3 不参与，原第 7 步继续暂停。正式入口执行 7 项：old_boot、expired、announce_only、
source_ready、target_ready、transfer_ready、client_disconnect。分别验证拒绝、四阶段
取消、重复取消和首 Token 后断连；transfer_ready 是传输完成后取消，不代表在途精确取消。

共享编排先读取 E08 总退出码与 PASS 报告，核对已有任务、目标卡/端口空闲与原生摘要；
只提取 E08 的只读辅助函数，不重跑依赖安装和完整 10 项准备矩阵。新建独立
`pd_v72_v73_tp1_tp2_lifecycle` 结果目录，阶段锁/公共 PD 锁与目录检查防重；启动本轮
P/D 与 pull Router，正式服务身份、单副本 rank 数、分页布局和执行配置检查通过后，
调用现有生命周期入口。另保存运行前后快照并验证 worker/boot 不变、释放/健康、D 两个
rank 的实际 NCCL 增量、D 拉取增量及 P 未推送；原始请求和各 case 证据独立保留。

pull 7 项与运行核查均通过后才进入 V73；两方向分别保存 Markdown/CSV/JSON/XLSX、
命令、日志与退出码，共 14 项生命周期，编排另有 8 项门槛/汇总检查，均不超过 50 项。
任务结束以 pidfd 仅清理本轮后代进程并回收，记录计划停止的服务退出码；需要强制结束或
有残留时清理判 FAIL。Python 只负责服务入口、测试与编排；推理、KV、协议、调度和资源
管理复用 C++，GPU 计算/IPC 为 CUDA，TP2 组内通信为 NCCL。未修改功能源码或 `.sh`，
未更新 Git。命令已 Review、AST/Bash 语法检查，修正了复核阶段覆盖运行前快照的问题并
再次静态检查；本地未编译、未运行模型/测试。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T033329Z_pd_v72_v73_tp1_tp2_lifecycle_dc45e337`。
用户先贴出 1/8（仅 preflight PASS）的中间报告，标题 FAIL 是未完成报告的保守状态；
该快照无总退出码、无 pull/push 报告，不能据此确认任务已经失败或仍存活，未重复启动。
随后同一目录回传总报告 PASS、8/8 编排核查全部 PASS，pull 与 push 各 7/7 全部 PASS。
pull 的错误 boot、过期拒绝、四阶段取消、首 Token 后断连均通过；双 rank 通信、D 拉取、
服务身份与释放核查通过。本项按约定范围验收成功，来源为用户服务器回传。总退出码及
两个子组退出码文件本次未单独贴出，不声称代理读取过这些文件，也不编造计数增量。
Git 仍为 `7c06b8542a22bcd864454a1aacf5f0195e3044ed`，CUDA12.6/SM70；本组已完成，
下一组为反向 P=GPU1/2 普通 TP2、D=GPU0 普通 TP1 的同配置生命周期，各方向独立验收。

</details>

<a id="pd-v73"></a>

<details>
<summary>PD-V73｜第 8 步普通 TP1→TP2 push 生命周期</summary>

与 V72 同一次后台任务，复用其 P/D 服务并新增 8002 push Router；7 项生命周期范围、
GPU 配置、执行模式与报告要求相同。独立验证 P 推送增量、D 未拉取、D 双 rank 实际
NCCL 执行、服务身份不变与请求释放；不把 pull 通过代替 push 通过。只有 V72 的生命
周期与运行核查均通过才发送 push 测试请求；未执行、异常和非零退出均保留实际状态。
**服务器回传（2026-11-29）**：与 V72 同目录，用户贴出 push 7/7 全部 PASS；P 推送、
D 双 rank 通信、服务身份与释放核查通过，process_cleanup PASS，总报告 8/8 PASS。
本项按约定范围验收成功，来源为用户服务器回传。两组共 14 项生命周期通过，8 项是另行
统计的编排与运行核查，不能混作 8 项生命周期。本次未单独贴退出码文件；本轮进程清理
已由报告确认通过，后续新任务仍应实时检查空闲，避免重复启动。反向 TP2→TP1 与其余
配置、真实在途取消、超时及压力等保留待验；不扩大为第 8 步全量或第 7 步生成验收通过。

</details>

<a id="pd-v74"></a>

<details>
<summary>PD-V74｜第 8 步普通 TP2→TP1 pull 生命周期</summary>

2026-11-29 用户在 V72/V73 完整 PASS 后要求执行下一步。按既定顺序验证反向配置：
P=GPU1/2 单副本 TP2、D=GPU0 TP1，双方保持 GPU0/1/2 UUID 可见；GPU3 不参与。
仍为 V66 产物、CUDA12.6/SM70、FP16、Eager、Prefix/回传关闭、页长 128、KV 预算
2048 Token。范围为现有 7 项拒绝/四阶段取消/首 Token 后断连；不覆盖在途精确取消、
真实超时、数值准确性或性能，不恢复第 7 步。

命令只读核查 V72/V73 原目录总退出码、两个子组退出码、8/8 与各 7/7 PASS 及清理记录，
然后将该目录保存的 runner 复制到独立 `pd_v74_v75_tp2_tp1_lifecycle` 目录。逐项精确替换
卡位、配置证据、标题和运行断言，记录原/新脚本 SHA256；原报告和代码不变。阶段锁、
公共 PD 锁、已有目录与后台实时 GPU/端口检查防重；本轮先验证 P 双 rank 的 NCCL 增量、
D 单 rank 的 Eager Decode 增量、D 拉取/P 未推送、身份不变及释放，pull 通过后才进入 V75。

复用正式 C++ 协议/调度/KV/生命周期和 CUDA GPU 计算/IPC，TP2 组内通信为 NCCL；Python
仅负责服务入口、测试和后台编排。复用原 8 项编排及每方向 7 项报告、日志/PID/退出码、
四格式输出与 pidfd 清理；读取历史记录不会重跑旧组。完整命令已 Review、Python AST、
Bash 语法及反向配置/断言/前后快照静态检查；本地未编译、未运行模型或服务器任务，
功能源码、`.sh` 与 Git 均未更新。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T034621Z_pd_v74_v75_tp2_tp1_lifecycle_e708c52f`。
用户贴出总报告 PASS、8/8 编排与运行核查全部 PASS，pull 与 push 各 7/7 PASS、两个
子组退出码均为 0。pull 的拒绝、四阶段取消、首 Token 后断连、P 双 rank 实际 NCCL、
D 单 rank Eager、D 拉取/P 未推送、身份与释放核查通过。本项按约定范围验收成功，来源
为用户服务器回传；没有代理执行结果，不编造尚未贴出的 NCCL/Eager/传输增量数值。
总退出码文件本次未单独出现在总报告之前，不声称已直接读取；依据完整 PASS 报告记录
验收。Git 仍为 `7c06b8542a22bcd864454a1aacf5f0195e3044ed`、CUDA12.6/SM70，
P=[1,2]、D=[0]，配置不变；本组完成后续不重跑。

</details>

<a id="pd-v75"></a>

<details>
<summary>PD-V75｜第 8 步普通 TP2→TP1 push 生命周期</summary>

与 V74 同一次后台任务，复用同一 P/D，新增 push Router；同配置独立执行 7 项生命周期，
并验证 P 双 rank 实际 NCCL、D 单 rank 实际 Eager Decode、P 推送/D 未拉取、身份不变、
释放及本轮进程清理。V74 的生命周期与运行核查均通过才提交本组请求；失败/未执行保留
实际状态，不能以 pull 通过代替 push。

**服务器回传（2026-11-29）**：与 V74 同目录，push 7/7 PASS、子组退出码 0；
push_runtime 与 process_cleanup 均 PASS，总报告 8/8 PASS。P 推送、D 未拉取、
P 双 rank NCCL、D 单 rank Eager、服务身份与释放核查通过。本项按约定范围验收成功，
来源为用户服务器回传；本轮进程清理已通过，后续新任务仍需实时确认空闲。与 V72/V73
合计 TP1↔TP2、Eager/Prefix/回传关闭的四组合 28 项生命周期通过，不扩大为第 8 步
全部范围、第 7 步生成准确性或性能验收。下一组为普通 TP1→普通 DP2×TP1：需分别
保留双副本实际参与、取消/断连和独立释放的证据，不能将单副本通过扩大为 DP2 全部通过。

</details>

<a id="pd-v76"></a>

<details>
<summary>PD-V76｜第 8 步普通 TP1→DP2×TP1 pull 生命周期</summary>

2026-11-29 用户要求在 V74/V75 通过后继续。P=物理 GPU0 TP1，D=物理 GPU1/2
两个独立 TP1 副本，普通进程 DP2、load 路由；P 可见顺序 0/1/2，D 可见顺序 1/2/0，
保持三卡可见供正式 IPC 查询，GPU3 不参与。复用 V66 产物、CUDA12.6/SM70、FP16、
Eager、Prefix/回传关闭、页长 128、KV 预算 2048 Token。

本方向 11 项：old_boot、expired、announce_only 各一次；source_ready、target_ready、
transfer_ready、client_disconnect 各连续两次。实际配对证据须证明每个配对/断连场景
覆盖 D 副本 0/1，物理 UUID 与 head 范围一致；非目标副本的执行状态和页占用不变，
所有请求已释放、每个副本 KV 空闲页回到总页数。断连须收到实际首 Token，两个 D
副本均记录 Eager Decode 增量；另核查 D 拉取/P 未推送、身份与 worker 不变。
这是顺序执行的副本隔离检查，不代表并发取消、精确在途取消、真实超时或性能通过。

完整 inline 命令复用 V74/V75 保存的 runner，在新结果目录替换编排函数；执行前核查
上轮完整报告与退出码、清理记录、阶段/公共锁、已有目录、实时任务/GPU/端口。
只调用规划 API 生成设备计划，实际模型启动另行记录；不把 P/D serve 的
`--parallel-plan` 当成只读预览。Python 负责测试与编排，正式协议、调度、KV 和资源
管理仍用 C++，GPU 模型与 IPC 用 CUDA；没有修改功能源码或 `.sh`，不更新 Git。
两方向共 22 项生命周期，另有 8 项编排核查；复用四格式报告和 pidfd 清理。
命令交付时已 Review、Python AST 与 Bash 语法检查；本地未编译、未运行模型。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T041414Z_pd_v76_v77_tp1_dp2_lifecycle_fc7c250d`。
用户回传 pull 11/11 PASS、子组退出码 0，总编排报告 8/8 PASS。四个配对/断连场景的
两次执行均分别选择 D 副本 0、1；所有行的 unused_replicas_unchanged 与
all_pages_released 均为 True。两条断连请求均 retries=0，选中副本的 Eager Decode
分别 +3；该计数不表示客户端收到 3 个 Token。pull_runtime PASS，D 拉取、P 未推送、
身份与释放核查通过；未贴原始增量文件，不编造传输字节或批次数。本项按约定范围验收
成功，依据为用户服务器回传。Git 仍为 `7c06b8542a22bcd864454a1aacf5f0195e3044ed`，
CUDA12.6/SM70、P=[0]、D=[[1],[2]]、load、Eager/Prefix/回传关闭，配置与计划相符。

</details>

<a id="pd-v77"></a>

<details>
<summary>PD-V77｜第 8 步普通 TP1→DP2×TP1 push 生命周期</summary>

与 V76 同轮、同一 P/D 模型服务，V76 生命周期与运行核查通过后启动 8002 push Router。
独立执行同样 11 项，保存每个配对/断连场景的双副本覆盖、非目标副本不变及 KV 归还证据；
验证 P 推送/D 未拉取和两个 D 副本实际 Eager Decode，最后核查本轮进程正常清理。
任何用例失败保留原始证据并返回非零；没有最终退出码时不能把中途汇总当作最终结论。
本项不覆盖第 7 步生成准确性；V62/V63 仍暂停，不重判历史输出。

**服务器回传（2026-11-29）**：与 V76 同目录，push 11/11 PASS、子组退出码 0。
四个配对/断连场景均覆盖 D 副本 0/1；非目标副本不变、所有 KV 页归还，两条断连均
retries=0、选中副本 Eager Decode 各 +3。push_runtime 与 process_cleanup 均 PASS，
总报告 8/8 PASS；本项按约定范围验收成功，来源为用户回传。总退出码文件本次未单独
贴出，不声称代理读取过该文件。与 V76 共 22 项生命周期通过；累计本机 V72～V77
六组合共 50 项，分多轮独立执行，不是单脚本 50 项。后续建议验证反向普通 DP2×TP1→TP1
双源副本，仍属于第 8 步；本次未启动新测试。并发取消、在途取消、真实超时及其余配置
仍待验，不扩大为第 8 步全量通过。

</details>

<a id="pd-v78"></a>

<details>
<summary>PD-V78｜第 8 步普通 DP2×TP1→TP1 pull 生命周期</summary>

2026-11-29 用户在 V76/V77 通过后要求执行下一步。P=物理 GPU1/2 两个独立普通
TP1 副本，DP2、load 路由；D=物理 GPU0 单副本 TP1。P 可见顺序 1/2/0，D 为
0/1/2，GPU3 不参与；复用 V66 产物、CUDA12.6/SM70、FP16、Eager、Prefix/回传
关闭、页长 128、KV 预算 2048 Token。

pull 单独 11 项：old_boot、expired、announce_only 各一次；source_ready、
target_ready、transfer_ready、client_disconnect 各两次。四个配对/断连场景均须
实际覆盖 P 副本 0/1，核对双端相同 request/transfer/pair、GPU UUID 与完整 head
范围；source_ready、transfer_ready、client_disconnect 还须 P 的 prefill_done
为真，后两者须 D completed。断连收到实际首 Token 后关闭，D Eager Decode 增加，
无重试；每次取消/断连后未选中 P 副本状态与占用不变，所有副本 KV 页全部归还。
独立运行核查保持身份、配置和 worker 不变，并验证 D 拉取/P 未推送。

完整 inline 命令只读核查 V76/V77 总/子组退出码、8/8 与各 11/11 报告、coverage
及正常清理，校验归档 runner 摘要后复制到新的结果目录。按函数精确修改卡位、角色
与断言；阶段锁/公共锁、已有目录和后台实时 GPU/端口/任务检查防重。复用报告、
日志、PID、退出码、四格式输出和 pidfd 清理；没有新增 `.sh`、更新 Git 或重新编译。
Python 仅负责测试与编排，正式调度、协议、KV 和生命周期仍由 C++ 执行，GPU
计算与传输由 CUDA 执行。命令已 Review，Python AST、Bash 语法、生成脚本差异与
角色/配置/前后快照静态检查通过；以上为命令交付时记录，本地未编译、未运行 GPU。
本范围不代表并发取消、精确在途取消、真实超时、负载策略完整性能或第 7 步生成验收。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T043013Z_pd_v78_v79_dp2_tp1_lifecycle_2981aa6a`。
用户贴出 pull 11/11 PASS、子组退出码 0，总报告 8/8 PASS；四个配对/断连场景
均分别选择 P 副本 0、1，D 均为副本 0。source_ready、transfer_ready、
client_disconnect 共六项的 source_prefill_done 均为 True；target_ready 不要求
P 已计算，不能将其空值写成 Prefill 已通过。全部 11 项 unused_replicas_unchanged
和 all_pages_released 均为 True；两条断连均 retries=0、D Eager Decode 各 +3。
pull_runtime PASS，双端身份/配置/worker、D 拉取/P 未推送及释放核查通过，传输
原始计数未贴出，不编造批次或字节。本项按约定范围验收成功，依据为用户服务器回传。
Git 仍为 `7c06b8542a22bcd864454a1aacf5f0195e3044ed`，CUDA12.6/SM70，
P=[[1],[2]]、D=[0]、load、Eager/Prefix/回传关闭，配置与计划一致。

</details>

<a id="pd-v79"></a>

<details>
<summary>PD-V79｜第 8 步普通 DP2×TP1→TP1 push 生命周期</summary>

V78 生命周期与运行核查均通过后，复用同一 P/D 新增 8002 push Router，独立执行
同样 11 项双源副本用例，改核查 P 推送/D 未拉取；最后清理本轮进程并保留清理证据。
两方向共 22 项生命周期，另有 8 项编排/运行核查，共 30 项，未超过单脚本 50 项。
任一用例失败保留证据并返回非零；中途汇总不代替最终退出码。第 7 步仍暂停。

**服务器回传（2026-11-29）**：与 V78 同目录，push 11/11 PASS、子组退出码 0。
四个配对/断连场景均覆盖 P 副本 0/1；三个需计算场景各两次均 source_prefill_done=True，
未选中副本不变、所有 KV 页归还。两条断连均 retries=0、D Eager Decode 各 +3；
push_runtime、process_cleanup 均 PASS，总报告 8/8 PASS。本项按约定范围验收
成功，来源为用户回传；总退出码文件本次未单独贴出，不声称代理读取过该文件。
与 V78 共 22 项生命周期通过；V76～V79 普通 TP1↔DP2×TP1 共 44 项，加 V72～V75
普通 TP1↔TP2 共 28 项，本机八组合累计 72 项，分轮执行，不是单脚本用例数。
后续 Attention DP2/EP2→普通 TP1 已由用户回传 V80/V81 通过，仍属第 8 步，详见对应证据。
普通 DP 的未选中副本状态断言不能直接套用共享 EP 组，须按实际共享通信职责调整。
并发/在途取消、真实超时及其他配置保留待验；第 7 步不恢复。

</details>

<a id="pd-v80"></a>

<details>
<summary>PD-V80｜第 8 步 Attention DP2/EP2→普通 TP1 pull 生命周期</summary>

2026-11-29 用户在 V78/V79 通过后要求执行下一步。P=物理 GPU1/2，共享 EP2 组、
Attention DP2/TP1、load 路由；D=GPU0 普通 TP1。P 可见顺序 1/2/0，D 为 0/1/2；
复用 V66 四个产物，CUDA12.6/SM70、FP16、Eager、Prefix/回传关闭。P 使用 MoE
协调器和连续 KV，不传普通分页参数；D 使用 TP 协调器，分页 128、预算 2048 Token。

pull 单独 11 项：old_boot、expired、announce_only 各一次，source_ready、target_ready、
transfer_ready、client_disconnect 各两次。四个配对/断连阶段均须实际覆盖 P 副本 0/1，
双端 request/transfer/pair、UUID、head 范围及连续到分页布局一致；三个需计算阶段各
两次须 Prefill 完成，断连须实际收到首 Token、D Eager Decode 增长且无重试。

共享 EP 组的 Hold rank 仍参与专家计算/通信及持久 KV 预留，不能要求所有执行状态不变。
每项检查未选中 P 的私有请求状态和前缀缓存不变、P 活动请求字段归零、传输预算归还、
D 页全部归还、服务健康且控制消息排空。P 预算空闲不是连续 KV 逐元素或物理释放证明；
持久预留允许保留到停机，最终要求原生 shutdown 成功、两个 rank 的请求/持久 KV/
工作区/前缀设备字节归零。共享 EP 组身份及双源 Prefill 完成作为正式路径执行证据，
现有 AllReduce 计数不覆盖直接 EP 集合通信，不把该计数写成 EP 通信量。

命令先检查 V78/V79 总/子组退出码、8/8 与 11/11 报告、双副本覆盖、清理及 runner
摘要，然后复制并精确适配归档 runner。阶段锁、公共锁、已有目录与实时 GPU/端口/任务
检查防重复启动。后台记录 PID、完整命令、stdout/stderr、退出码、Markdown/CSV/JSON/XLSX，
只清理本轮创建的进程。没有 Git 更新、重新编译或新增 `.sh`；Python 仅用于测试与编排，
正式调度/协议/KV/生命周期为 C++，GPU 计算与传输为 CUDA。

命令已 Review，Python AST、Bash 语法、配置/证据字段和生成脚本差异静态检查通过；
以上为命令交付时记录，本地未编译、未运行 GPU。本范围不覆盖并发/传输在途取消、真实超时、
性能或第 7 步生成准确性。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T045142Z_pd_v80_v81_ep2_tp1_lifecycle_1d51cf6e`。
用户贴出 pull 11/11 PASS、子组退出码 0，总报告 8/8 PASS。四个配对/断连场景均
分别覆盖 P 副本 0、1，目标均为 D 副本 0；三个需计算场景共六项 Prefill 完成，
target_ready 不要求 P 计算，空值不作为 Prefill 证据。全部 11 项未选中请求状态不变、
请求释放、D 页归还和 P 传输预算空闲均 True；两条断连 retries=0、D Eager Decode
各 +3。pull_runtime PASS，包含共享 EP 组身份、双源 Prefill 完成和 D 拉取方向检查。
本项按约定范围验收成功，依据为用户服务器回传，不是代理本地运行。Git 仍为
`7c06b8542a22bcd864454a1aacf5f0195e3044ed`，CUDA12.6/SM70，配置与计划一致。
原始运行计数未贴出，不编造 NCCL 次数、传输批次或字节。

</details>

<a id="pd-v81"></a>

<details>
<summary>PD-V81｜第 8 步 Attention DP2/EP2→普通 TP1 push 生命周期</summary>

V80 生命周期与运行核查通过后，复用同一 P/D，在 8002 启动 push Router，独立执行
相同 11 项，要求 P 推送且 D 不拉取。最后核查原生 EP 正常卸载、全部本轮进程退出，
保存 shutdown 及清理证据；缺失或失败返回非零。与 V80 共 22 项生命周期，另有 8 项
编排/运行/清理检查，共 30 项，不超过单脚本 50 项。原 V78/V79 的验收成功与历史
证据保留，第 7 步继续暂停。

**服务器回传（2026-11-29）**：与 V80 同目录，push 11/11 PASS、子组退出码 0。
四个配对/断连场景均覆盖 P 副本 0/1，三个需计算阶段共六项 Prefill 完成；全部请求
释放、未选中请求状态不变、D 页归还、P 传输预算空闲。两条断连 retries=0，D Eager
Decode 各 +3。push_runtime、process_cleanup 均 PASS，总报告 8/8 PASS；按本轮
已交付命令，process_cleanup 包含原生 EP 正常卸载及两个 rank 的请求/持久 KV/工作区/
前缀设备字节归零检查。用户未单独贴出总退出码文件和 shutdown 原文，不声称代理读取过
这些文件；按完整 PASS 报告的约定范围验收成功，不追加门槛或重跑。
本机 V72～V81 十组合累计 94 项生命周期通过；本轮没有并发取消、在途取消或性能结论。
后续同拓扑 D CUDA Graph 的 V82/V83 已回传各 11/11 生命周期 PASS，D 正常卸载
首次失败已通过 E09 独立补验收尾；历史失败证据保留，V80/V81 结论不变。

</details>

<a id="pd-v82"></a>

<details>
<summary>PD-V82｜第 8 步 Attention DP2/EP2→普通 TP1、D Graph pull 生命周期</summary>

2026-11-29 用户在 V80/V81 通过后要求执行下一步。保持 P=物理 GPU1/2 Attention
DP2/EP2、Attention TP1、load、Eager、连续 KV；D=GPU0 普通 TP1，新增 CUDA Graph，
分页 128、预算 2048 Token。两端 Prefix/回传关闭，CUDA12.6/SM70、FP16，复用 V66
产物；GPU3 不参与。P 的分页参数限制和共享 EP 组检查沿用 V80，不传 D 的分页参数。

pull 单独 11 项，沿用 V80 的三项服务级检查及四个配对/断连阶段各两次；四个阶段须
覆盖 P 副本 0/1。三个需计算阶段的实际 Prefill、配对 UUID/head/layout、P 请求私有
状态隔离、D 页归还与 D 拉取方向检查保留。断连每次须实际收到首 Token、无重试，
D 捕获与 warmup 各增加 1、回放增加至少 1、Eager Decode 不增加；整组两条断连
累计捕获与 warmup 各 +2。其他控制场景不因没有 Decode 而强求 Graph 回放。

复用正式 Python Graph 证据校验函数检查配置、计数合法性及无回退；每项前后 D 必须
没有活动 Graph、Graph 工作区归零、活动/缓存页和前缀设备字节为零，分页预算全部归还。
P 保持 Eager，两个源副本各三个需计算场景完成 Prefill；共享 EP 通信不套用普通 DP
全部执行计数不变断言。生命周期通过不代表第 7 步生成准确性或第 8 步全量通过。

完整 inline 命令检查 V80/V81 总/子组退出码、8/8 与各 11/11 报告、coverage、清理、
EP 卸载记录和 runner 摘要后，在新目录精确适配副本参数与断言。继承阶段/公共锁、
已有目录防重、实时 GPU/端口/任务检查、后台日志/PID/命令/退出码、四格式报告和本轮
进程清理；不更新 Git、不编译、不新增 `.sh`。正式调度/协议/KV/生命周期为 C++，
GPU 计算/传输为 CUDA，Python 仅负责入口适配、测试和编排。

命令已 Review；Python AST、Bash 语法、生成脚本差异、配置与 Graph 状态/计数语义
静态核查通过。以上为命令交付时记录，本地未编译、未执行模型或 GPU 测试。
本范围不含并发/传输在途取消、真实超时、Graph 捕获进行中强制打断或性能验收。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T050530Z_pd_v82_v83_ep2_tp1_graph_lifecycle_f5cbd2b9`。
pull 11/11 PASS、子组退出码 0，pull_runtime PASS。四个配对/断连阶段分别覆盖
P 副本 0/1；需计算阶段 Prefill 完成，全部请求释放、D 页/Graph 释放和 P 传输预算
归还通过。两次断连各 captures +1、replays +3、warmups +1、eager_decodes +0、
retries=0。Graph 的实际执行与请求级释放已通过，不因后续停机记录缺失撤销这些结果。
总编排报告唯一失败为 process_cleanup：RuntimeError: 缺少唯一D正常卸载证据。
用户随后回传总退出码 1，原总 FAIL 保留，当时 D 正常卸载范围尚未验收。
后续 E09 同拓扑单请求正常停机补验已由用户回传 4/4 PASS，补齐共同收尾范围；
本项按原生命周期报告与独立补验组合验收成功，未重跑原 11 项，原报告不改写。

</details>

<a id="pd-v83"></a>

<details>
<summary>PD-V83｜第 8 步 Attention DP2/EP2→普通 TP1、D Graph push 生命周期</summary>

V82 生命周期和运行核查通过后复用同一 P/D，在 8002 启动 push Router，执行相同
11 项，验证 P 推送/D 不拉取。两条断连须各新增捕获且实际回放，取消后 Graph 和工作区
清理；模型继续驻留供后续请求使用。最后检查 P 原生 EP 正常卸载，并新增 D 原生
shutdown 检查：状态 PASS、shutdown_complete、Graph 执行模式、请求 KV 为空、
Graph 无活动/工作区、卸载后计数及 KV 资源归零，保存两端独立卸载证据。这里只要求
Graph/KV 等被记录的资源归零，不将仍存在于卸载快照的通信上下文工作区解释为泄漏。

V82/V83 共 22 项生命周期，另有 8 项编排/运行/清理检查，共 30 项，未超过 50 项；
任一失败保留证据并返回非零；V80/V81 已验收范围保留，不重复运行历史 Eager 组合，
第 7 步继续暂停。

**服务器回传（2026-11-29）**：与 V82 同目录，push 11/11 PASS、子组退出码 0，
push_runtime PASS。双源覆盖、实际 Prefill、请求释放、D 页/Graph 归还全部通过；
两条断连各捕获 +1、回放 +3、warmup +1、Eager Decode +0、retries=0。
总报告 8 项中 7 PASS，唯一 FAIL 为 process_cleanup 缺少唯一 D 正常卸载证据。
原运行已执行 22/22 生命周期通过，当时收尾独立未通过，不把它解释成 Graph 回放失败，
也不能仅凭缺少文件断言存在 GPU 资源泄漏。

**源码定位与服务器日志核对（2026-11-29）**：命令收尾向服务发送 SIGTERM；
`tools/fastllm_pytools/process_tp.py:344` 将其转换为 SystemExit。普通 TP 的
`tools/fastllm_pytools/qwen3_process_session.py:448` 在异常退出时直接走 _dispose，
不调用正常 close；正常 close 才在同文件第 443 行保存 shutdown.json。该机制与本轮
要求 D 正常卸载记录的收尾断言不匹配，命令交付时未识别这一差别。Attention EP
退出逻辑不同，P 正常卸载检查先于 D 检查；当前报错发生在后者，不能把 P 的结果
替代 D 卸载证据。

用户后续回传总退出码 1，P/D 服务退出码均 143；cleanup 记录 9 个 PID，forced=[]、
remaining=[]。D 原生目录只有 command、ready 及两个空日志，shutdown.json 数量为 0；
路径与原命令匹配，原生程序确实以 --cuda-graph 1 启动。外层 forced 为空只说明
测试收尾未追加强杀，不代表普通 TP 内部异常回收执行了正常卸载握手。
D HTTP 日志有四次 InterruptedError 后写回已断连接引发 BrokenPipe，与四条主动断连
场景一致；不能把这些日志改写为本轮 Graph 计算失败。日志异常处理另行待办。

正常停机机制已定位：仅改正式 PD Python 服务入口，在服务已确认排空且收到 SIGTERM
时，先正常退出模型上下文，再传播原 143；其他异常及未排空路径不改。改动与单请求
补验记录见 E09；不改历史报告、不重跑已通过 22 项，不修改 C++/CUDA 或全局会话类。
后续 E09 已由用户回传 4/4 PASS，共同 P/D 正常卸载与进程清理检查通过；本项按
原 push 生命周期/运行报告与独立共同收尾补验组合验收成功，未声称重新执行 push 整组。

</details>

<a id="pd-v84"></a>

<details>
<summary>PD-V84｜第 8 步普通 TP1→TP1、D Graph pull 生命周期</summary>

2026-11-29 E09 收尾后，用户要求继续下一步。P=物理 GPU1 普通 TP1 Eager、
D=物理 GPU0 普通 TP1 Graph，双端分页 KV（页长 128、预算 2048 Token）、FP16、
Prefix/回传关闭。P 可见顺序 1/2/0、D 为 0/1/2，实际模型仅用 GPU1/0；
GPU2 不部署模型，GPU3 不参加。复用 V66 产物、CUDA12.6/SM70 及已同步停机修正。

本方向 7 项：old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect；复用正式生命周期入口。四个配对/断连阶段核对
P/D 副本均 0、物理 UUID、完整 head 与分页 128 布局；需计算的三个阶段要求实际
P Prefill 完成。每项核对身份、请求/控制排空、KV 页归还；断连收到实际首 Token 后
要求 D 新增 Graph 捕获/warmup 各 1、实际回放且无 Eager 回退、Graph 工作区释放。
独立 runtime 检查本方向统计增量、P 三次 Prefill、D 拉取/P 未推送和服务身份保持。

完整 inline 命令核对 E09 总退出码、4/4 PASS、Graph 与正常卸载/清理记录，校验其
runner 固定摘要后复制并精确适配。保留已审查代码差异/修复摘要与 V66 产物核查；
后台实时检查 GPU/端口/任务，阶段锁和公共锁防重复。无需再次更新 Git、编译或改动
功能源码，不新增 .sh；只在新独立结果目录保存 runner、命令、PID、日志与报告。
Python 负责测试/编排，正式调度/协议/KV/资源管理由 C++ 执行，GPU 计算和 IPC 为 CUDA。
命令已 Review，外层/生成脚本 AST、Bash 语法、函数差异、卡位、计数与断言静态核查
通过；以上为命令交付时记录，本地未编译、未加载原生扩展或运行模型。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T060055Z_pd_v84_v85_tp1_tp1_graph_lifecycle_a224a00c`。
用户回传总报告 PASS、8/8 全部 PASS；pull 7/7 PASS、子组退出码 0。四个配对/断连
阶段均 P/D 副本 0，三个需计算阶段 source_prefill_done=true；全部请求、P/D 页与
D Graph 已释放，未使用状态不变。断连 retries=0、captures +1、replays +3、
warmups +1、eager_decodes +0，实际 Graph 和无回退检查通过。pull_runtime PASS，
按既定检查包含 D 拉取/P 未推送、P 三次 Prefill 和身份保持；未贴传输统计原文，
不编造传输批次或字节数。Git 为 `5a1a94c3c2bf6e7160226a7f61e6fd4559020161`、
CUDA12.6/SM70，配置及修复摘要与计划一致。本项按约定范围验收成功，来源为用户
服务器回传；本组完成，不重跑。

</details>

<a id="pd-v85"></a>

<details>
<summary>PD-V85｜第 8 步普通 TP1→TP1、D Graph push 生命周期</summary>

V84 生命周期与运行核查均通过后，复用同一 P/D 模型服务，新增 8002 push Router，
独立执行相同 7 项，改核查 P 推送/D 不拉取；再次要求断连实际 Graph 与 KV/工作区释放。
最后按 E09 修正路径 SIGTERM 排空 P/D，要求两个普通 TP 原生 shutdown 均 PASS、
shutdown_complete=true、请求 KV 和 Graph 资源清零，外层退出码均保留 143；
仅以 pidfd 清理本轮进程，出现强杀或残留则 FAIL。卸载不将仍存在的通信上下文工作区
当作本项要求清零的 Graph/KV 资源。

两方向共 14 项生命周期，另有 8 项编排/运行/卸载核查，共 22 项，未超 50 项；
总/子报告分别生成 Markdown/CSV/JSON/XLSX，失败保留证据与非零退出码。
本组不覆盖生成准确性、并发取消、精确传输在途取消、真实超时或性能；第 7 步仍暂停。
原 V08/V09 Eager 与 V82/V83 Attention 源端 Graph 组合已通过，不重复执行。
**服务器回传（2026-11-29）**：与 V84 同目录，push 7/7 PASS、子组退出码 0，
push_runtime 与 process_cleanup 均 PASS，总报告 8/8 PASS。断连 retries=0，
D Graph 捕获 +1、回放 +3、warmup +1、Eager Decode +0；全部请求、P/D 页与
D Graph 已释放，三个需计算阶段均 Prefill 完成。cleanup 记录 8 个 PID，
forced=[]、remaining=[]；按既定 process_cleanup 检查，P/D 正常卸载和外层
退出码 143 均通过。本次未单独贴总退出码、P/D shutdown 与服务退出码原文，
不声称代理读取过这些文件。按完整 PASS 报告与实际用例/清理证据，本项验收成功。

两方向共 14 项生命周期完成；累计本机 V72～V85 十四组合 130 项，E09 四项另计。
V84/V85 回传时，108 项 Graph 扩展批次剩余 94 项，不代表第 8 步全量剩余数；
当时建议的普通 TP1→TP2、P Eager/D Graph、Prefix/回传关闭 pull/push 各 7 项，
随后已由 V86/V87 验收成功。当前剩余范围以主表及 PD-28 盘点为准。

</details>

<a id="pd-v86"></a>

<details>
<summary>PD-V86｜第 8 步普通 TP1→TP2、D Graph pull 生命周期</summary>

2026-11-29 用户要求继续下一步。P=物理 GPU0 普通 TP1 Eager、D=物理 GPU1/2
普通 TP2 Graph；两端可见 GPU 顺序均 0/1/2，分别选逻辑设备 0 与 1,2；GPU3 不参与。
FP16、双端分页 128、预算 2048 Token，Prefix/回传关闭。复用 V66 产物、CUDA12.6/SM70
与已同步的 E09 停机修正，不更新 Git、不编译、不修改功能源码、不写 .sh。

沿用已通过 V84/V85 的后台编排，在新独立结果目录复制固定摘要 runner 并作精确适配。
启动前核查前组总退出码、8/8 PASS、两方向 7/7 PASS 与配对覆盖、P/D 正常卸载及清理；
阶段锁与公共锁避免重复，保留实时 GPU/端口/任务、源码差异与产物摘要核查。原报告不改，
已通过矩阵不重跑。本方向 7 项为 old_boot、expired、announce_only、source_ready、
target_ready、transfer_ready、client_disconnect；断连收到实际首 Token 后取消。
逐项核对身份、请求排空、P 单 rank/D 双 rank KV 页归还；四个配对阶段验证物理 UUID、
源完整 head、目标两分片无重叠连续覆盖与分页布局。需计算的三个阶段要求 P Prefill 完成。
断连要求 D 两 rank 实际 Graph 捕获/回放、无 Eager 回退、工作区释放；runtime 分别保存
两个 rank 的 Graph 与 NCCL 增量，并核查 D 拉取/P 未推送。

Python 仅用于服务入口和测试编排；正式调度、协议、KV 与资源管理由 C++ 实现，
模型计算、Graph 与 IPC 由 CUDA 路径执行。外层命令、生成 runner 的 Python AST、
Bash 语法与函数差异已静态核查，双 rank 断言已 Review；本地未编译、未运行原生或 GPU
测试。以上为命令交付时记录，后续服务器结果如下。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T071003Z_pd_v86_v87_tp1_tp2_graph_lifecycle_c205a32b`。
总报告 PASS、8/8 全部 PASS；pull 7/7 PASS、子组退出码 0。配置为 P=GPU0 TP1 Eager、
D=GPU1/2 TP2 Graph，分页 128/2048 Token，Prefix/回传关闭，与命令一致。四个配对阶段
P/D 副本索引均 0；需计算的三个阶段 Prefill 完成；全部请求、P/D 页与 D Graph 释放检查
通过。断连 retries=0，Graph 捕获 +1、回放 +3、warmup +1、Eager Decode +0。
pull_runtime PASS，按既定 runner 检查包含 D 双 rank Graph 增量一致、两 rank NCCL
计数增加、D 拉取/P 未推送及身份保持；本次没有单独贴 runtime 原文，不编造 NCCL 次数
或传输字节数。Git 为 `5a1a94c3c2bf6e7160226a7f61e6fd4559020161`、CUDA12.6/SM70，
源摘要与既定配置一致。本项按用户服务器回传约定范围验收成功，未由代理本地代跑。

</details>

<a id="pd-v87"></a>

<details>
<summary>PD-V87｜第 8 步普通 TP1→TP2、D Graph push 生命周期</summary>

V86 的生命周期与 runtime 均通过后，复用同一 P/D，启动临时 push Router，独立执行
相同 7 项并核查 P 推送/D 未拉取。最后 SIGTERM 排空，检查 P 单 rank、D 双 rank
正常卸载 PASS、shutdown_complete=true，全部请求 KV 与 Graph 资源归零，服务退出码
保留 143；pidfd 只管理本轮进程，强杀或残留均 FAIL。通信上下文工作区不混同于本项
必须释放的 KV/Graph 工作区。

两方向共 14 项生命周期，另 8 项编排/运行/清理核查，共 22 项；生成 Markdown、CSV、
JSON、XLSX、PID、完整命令、日志与退出码，失败保留部分报告并返回非零。
不包含生成准确性、并发取消、精确传输在途取消、真实超时或性能；第 7 步仍暂停。
**服务器回传（2026-11-29）**：与 V86 同目录，push 7/7 PASS、子组退出码 0，
push_runtime 与 process_cleanup 均 PASS。断连 retries=0，Graph 捕获 +1、回放 +3、
warmup +1、Eager Decode +0；需计算的三个阶段 Prefill 完成，全部请求与 KV/Graph
释放检查通过。cleanup 记录 9 个 PID，forced=[]、remaining=[]；按既定收尾断言，
P 单 rank/D 双 rank 正常卸载与服务退出码 143 检查通过。总退出码、原始 runtime、
P/D shutdown 和服务退出码文件本次未单独贴出，不声称读取过这些原文。本项按用户
完整 PASS 报告及实际子组/清理证据验收成功，本组完成，不重跑。

V86/V87 回传时，本机十六组合累计 144 项生命周期通过，E09 四项另计；108 项 Graph
扩展批次当时剩余 80 项。此后建议的普通 TP2→TP1 D Graph pull/push 各 7 项，
已由 V88/V89 验收成功。当前剩余范围以主表及 PD-28 盘点为准。

</details>

<a id="pd-v88"></a>

<details>
<summary>PD-V88｜第 8 步普通 TP2→TP1、D Graph pull 生命周期</summary>

2026-11-29 用户要求继续下一步。P=物理 GPU1/2 普通 TP2 Eager、D=物理 GPU0
普通 TP1 Graph；双端可见顺序均 0/1/2，分别选择逻辑设备 1,2 与 0，GPU3 不参与。
双端 FP16、分页 128、预算 2048 Token，Prefix/回传关闭。复用 V66 产物与已同步的
E09 停机修正；无 Git 更新、编译、功能源码或 .sh 改动。

从 V86/V87 已通过目录 `20261129T071003Z_pd_v86_v87_tp1_tp2_graph_lifecycle_c205a32b`
核对总退出码 0、8/8 PASS、两个子组各 7/7 PASS、配对覆盖、P/D 正常卸载与清理，
再校验固定 runner 摘要并在新目录精确适配。阶段锁、公共锁及后台 GPU/端口/任务核查
避免重复；保留已审查代码差异、修复摘要、产物摘要与依赖检查。仅 Markdown 的 Git
更新不因提交号变化误报；未知代码差异仍拒绝启动。

pull 独立 7 项：old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect。四个配对阶段核查源两 rank 的 UUID、连续无重叠
head 分片与目标完整 head，双方分页布局一致；三个需计算阶段要求真实 Prefill 完成。
逐项检查身份、请求排空、P 两 rank/D 单 rank 页归还；断连必须实际 D Graph 捕获、
回放且无 Eager 回退，并释放工作区。runtime 保存 P 两 rank NCCL 增量、D Graph
增量，核查 D 拉取/P 未推送及 P 三次实际 Prefill。

Python 负责服务入口和测试编排，正式调度/协议/KV/资源管理为 C++，模型计算、Graph
和 IPC 为 CUDA。命令与生成 runner 已 Review，通过 Python AST、Bash 语法、函数
差异及卡位/双 rank 断言静态检查。本地未编译、未加载原生扩展或执行 GPU 测试；
以上为命令交付时记录，后续服务器结果如下。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T072923Z_pd_v88_v89_tp2_tp1_graph_lifecycle_b5743ad7`。
总报告 PASS、8/8 全部 PASS；pull 7/7 PASS、子组退出码 0。配置为 P=GPU1/2 TP2 Eager、
D=GPU0 TP1 Graph，分页 128/2048 Token，Prefix/回传关闭。四个配对阶段 P/D 副本
均为 0；三个需计算阶段 Prefill 完成；全部请求、P/D 页及 D Graph 释放检查通过。
断连 retries=0，Graph 捕获 +1、回放 +3、warmup +1、Eager Decode +0。
pull_runtime PASS，按既定 runner 包含 P 两 rank NCCL 增加、D 拉取/P 未推送及
身份保持核查；源 head 分片与目标覆盖由生命周期断言核查。runtime 统计原文未贴出，
不编造 NCCL 次数或传输字节数。Git 为 `5a1a94c3c2bf6e7160226a7f61e6fd4559020161`、
CUDA12.6/SM70，修复与生命周期源摘要一致。本项依据用户服务器报告验收成功，未本地代跑。

</details>

<a id="pd-v89"></a>

<details>
<summary>PD-V89｜第 8 步普通 TP2→TP1、D Graph push 生命周期</summary>

V88 生命周期和 runtime 均通过后，复用模型服务并启动临时 push Router，独立执行
相同 7 项，改查 P 推送/D 未拉取。最终 SIGTERM 排空，要求 P 两 rank Eager 与
D 单 rank Graph 正常卸载、KV/Graph 资源清零、服务保留退出码 143；pidfd 只管理
本轮进程，强杀或残留均 FAIL。通信上下文工作区不作为 KV/Graph 工作区误判。

两方向 14 项生命周期加 8 项编排/运行/清理核查，共 22 项；后台保存 PID、完整命令、
stdout/stderr、退出码及 Markdown/CSV/JSON/XLSX 报告，失败保留已执行结果。
不含生成准确性、并发取消、精确传输在途取消、真实超时或性能；第 7 步继续暂停。
**服务器回传（2026-11-29）**：与 V88 同目录，push 7/7 PASS、子组退出码 0；
push_runtime、process_cleanup 均 PASS，总编排 8/8 PASS。断连 retries=0，Graph
捕获 +1、回放 +3、warmup +1、Eager Decode +0；三次需计算阶段 Prefill 完成，
全部请求及 P/D KV、D Graph 释放检查通过。cleanup 记录 9 个 PID，forced=[]、
remaining=[]；按既定收尾断言，P 两 rank/D 单 rank 正常卸载及服务退出码 143 检查
通过。总退出码、原始 runtime、shutdown 及服务退出码本次未单独贴出，不声称读取
这些原文；依据用户完整 PASS 报告与子组/清理证据，本项验收成功，完成后不重跑。

V88/V89 回传时，本机累计 158 项生命周期，108 项 Graph 扩展批次完成 42 项；
此为历史进度。后续 V90/V91 已通过，当前状态以主表及 PD-28 剩余量盘点为准。

</details>

<a id="pd-v90"></a>

<details>
<summary>PD-V90｜第 8 步普通 TP1→DP2×TP1、D Graph pull 生命周期</summary>

2026-11-29 用户要求继续下一步。P=GPU0 普通 TP1 Eager，D=GPU1/2 两个独立 TP1
Graph 副本，普通进程 DP2、load 路由；P 可见顺序 0/1/2，D 为 1/2/0，均保留三卡
可见供正式 IPC 查询，GPU3 不参与。双端 FP16、分页 128、预算 2048 Token，
Prefix/回传关闭。复用 V66 产物、CUDA12.6/SM70 和已同步的 E09 停机修正。

完整 inline 命令核对 V88/V89 的总退出码、8/8 PASS、子组各 7/7 PASS、配对覆盖、
正常卸载和清理；校验固定 runner 摘要后在新目录适配。保留阶段/公共锁与已有目录
检查，后台确认任务、GPU、端口空闲，以及产物和已审查代码一致。设备规划与模型启动
分别记录，D 两副本物理 UUID 须为 GPU1/2，模式为普通 DP2×TP1、load。

每方向 11 项：old_boot、expired、announce_only 各一次，source_ready、target_ready、
transfer_ready、client_disconnect 各两次。每个配对/断连场景必须实际覆盖 D 副本 0/1；
核对 P/D 配对一致、UUID、完整 head 和分页布局，未选中 D 副本状态与页占用不变。
需计算阶段要求 P 实际 Prefill；runtime 要求本方向六次完成，两个 D 副本各对应三次。
两条断连分别要求选中副本 Graph 捕获/warmup +1、实际回放、无 Eager 回退并释放工作区；
两个副本各自校验，不将一个副本的通过扩大为另一个通过。逐项检查请求排空和所有
副本的 KV 页归还；pull runtime 核查 D 拉取/P 未推送、身份保持及各副本 Graph 增量。

Python 用于服务入口和测试编排；正式调度/协议/KV/资源管理为 C++，计算、Graph 与
IPC 为 CUDA。命令及生成 runner 已 Review，Python AST、Bash 语法、配置/覆盖/卸载
断言及函数差异静态检查通过；本地未编译、未加载原生扩展或运行 GPU 测试。
命令交付阶段仅准备命令及更新 TODO，没有功能源码、.sh、Git 同步或代为启动操作。

**服务器回传（2026-11-29）**：用户报告目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T074400Z_pd_v90_v91_tp1_dp2_graph_lifecycle_2a5a1a96`，
pull 11/11 PASS、子组退出码 0，pull_runtime PASS，总编排 8/8 PASS。四个配对/断连
场景分别覆盖 D 副本 0/1；需计算场景 P 实际 Prefill 完成，未选中副本不变，所有请求、
P/D KV 页和 D Graph 工作区均释放。两个断连各 retries=0、Graph 捕获 +1、回放 +3、
warmup +1、Eager Decode +0。配置为 P=GPU0 TP1 Eager，D=GPU1/2 普通 DP2×TP1
Graph、load，Prefix/回传关闭；Git 为 `5a1a94c3c2bf6e7160226a7f61e6fd4559020161`，
CUDA12.6/SM70。本项依据用户完整 PASS 报告验收成功；共同收尾证据见 V91。
本次仅登记服务器结果，未在本地编译或执行 GPU 测试。

</details>

<a id="pd-v91"></a>

<details>
<summary>PD-V91｜第 8 步普通 TP1→DP2×TP1、D Graph push 生命周期</summary>

V90 生命周期和 runtime 均通过后，复用模型并启动临时 push Router，独立执行相同
11 项，改查 P 推送/D 未拉取。最后 SIGTERM 排空；P 单会话与 D 两个独立会话均须
正常卸载、KV/Graph 归零、服务保留退出码 143。D 的两份原生 shutdown 分别检查，
汇总保存副本索引、原始文件路径和完整卸载证据；缺任一份则 FAIL。pidfd 仅管理本轮
进程，强杀或残留均 FAIL，不混淆通信上下文工作区与必须释放的 KV/Graph 工作区。

两方向共 22 项生命周期，另 8 项编排/运行/清理核查，共 30 项；全部后台运行并记录
PID、完整命令、stdout/stderr、退出码和 Markdown/CSV/JSON/XLSX，失败保留部分报告。
仅为顺序执行的双副本隔离与生命周期验收，不覆盖生成准确性、并发/精确在途取消、
真实超时或性能；第 7 步仍暂停。

**服务器回传（2026-11-29）**：与 V90 同目录，push 11/11 PASS、子组退出码 0；
push_runtime、process_cleanup 均 PASS，总编排 8/8 PASS。四个配对/断连场景分别
覆盖 D 副本 0/1，非目标副本不变；需计算场景 Prefill 完成，所有请求及 KV/Graph
释放通过。两个断连各 retries=0、Graph 捕获 +1、回放 +3、warmup +1、Eager Decode +0。
cleanup 记录 10 个 PID，forced=[]、remaining=[]；按既定收尾断言，P 单会话及 D 两个
独立原生会话正常卸载、资源归零及服务退出码 143 检查通过。总退出码、原始 runtime、
shutdown 和服务退出码本次未单独贴出，不声称读取这些原文；依据用户完整 PASS 报告
与子组/清理证据，本项验收成功，原报告保留，完成后不重跑。
本轮仅更新 TODO，未修改功能代码、编译或启动下一任务；当前累计与剩余量见主表及 PD-28。

</details>

<a id="pd-v92"></a>

<details>
<summary>PD-V92｜第 8 步普通 DP2×TP1→TP1、D Graph pull 生命周期</summary>

2026-11-29 用户要求继续。P=GPU1/2 两个独立普通 TP1 Eager 副本，load 路由；
D=GPU0 普通 TP1 Graph。P 可见顺序 1/2/0，D 为 0/1/2，GPU3 不参与。
双端 FP16、分页 128、预算 2048 Token，Prefix/回传关闭；复用 V66 产物与停机修正。

完整 inline 命令先核对 V90/V91 总/子组退出码、8/8 编排及各 11/11 生命周期 PASS、
双目标覆盖、正常卸载、清理和固定 runner 摘要，再于新目录适配。保留阶段/公共锁、
重复目录及实时任务/GPU/端口空闲检查；产物、已审查源码与设备规划通过后才启动模型。
每方向 11 项：old_boot、expired、announce_only 各一次；source_ready、target_ready、
transfer_ready、client_disconnect 各两次，逐场景要求 P 副本 0/1 均覆盖。校验配对
UUID/head/分页布局、未选中 P 副本状态不变、请求与全部 KV 页释放。每方向两个 P
副本须各完成三次实际 Prefill；两次断连分别要求 D Graph 捕获/warmup +1、实际回放、
Eager Decode +0 并释放工作区。pull 核查 D 拉取/P 未推送，身份及配置保持。

正式调度/协议/KV/资源管理为 C++，计算、Graph、IPC 为 CUDA；Python 仅用于服务
入口与测试编排。命令及生成 runner 已 Review，Python AST、Bash 语法、函数差异、
配置/双源覆盖/正常卸载与既有保护保留的静态核查通过。本地未编译或执行 GPU 测试；
命令交付阶段未修改功能源码、.sh 或执行 Git 同步。

**服务器回传（2026-11-29）**：用户报告目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T081610Z_pd_v92_v93_dp2_tp1_graph_lifecycle_fec5f05c`，
pull 11/11 PASS、子组退出码 0；pull_runtime PASS，总编排 8/8 PASS。四个配对/断连
场景分别覆盖 P 副本 0/1，目标均为 D 副本 0；需计算场景双源实际 Prefill 完成，未选中
P 副本状态不变，所有请求、P/D KV 页和 D Graph 工作区均释放。两个断连各 retries=0、
Graph 捕获 +1、回放 +3、warmup +1、Eager Decode +0。配置为 P=GPU1/2 普通
DP2×TP1 Eager、load，D=GPU0 TP1 Graph，Prefix/回传关闭；Git 为
`5a1a94c3c2bf6e7160226a7f61e6fd4559020161`，CUDA12.6/SM70。
本项依据用户完整 PASS 报告验收成功；共同收尾证据见 V93。

</details>

<a id="pd-v93"></a>

<details>
<summary>PD-V93｜第 8 步普通 DP2×TP1→TP1、D Graph push 生命周期</summary>

V92 生命周期及 runtime 通过后复用模型，启动临时 push Router，独立执行相同 11 项，
改查 P 推送/D 未拉取。共同收尾 SIGTERM 排空，分别核查 P 两个独立原生会话和 D
单会话的正常卸载、KV/Graph 归零及服务退出码 143；P 两份证据缺任一份则 FAIL。
pidfd 只管理本轮进程，强杀或残留均 FAIL，保留异常与历史结果。
两方向 22 项生命周期加 8 项编排/运行/清理，共 30 项；后台记录 PID、完整命令、
stdout/stderr、最终退出码及 Markdown/CSV/JSON/XLSX，失败尽量保留已执行报告。
范围为顺序执行的双源副本生命周期，不含生成准确性、并发/精确在途取消、真实超时
或性能；第 7 步继续暂停。

**服务器回传（2026-11-29）**：与 V92 同目录，push 11/11 PASS、子组退出码 0；
push_runtime、process_cleanup 均 PASS，总编排 8/8 PASS。四个配对/断连场景均覆盖
P 副本 0/1，需计算场景 Prefill 完成，未选中 P 不变，全部请求与 KV/Graph 释放通过；
两个断连各 retries=0、Graph 捕获 +1、回放 +3、warmup +1、Eager Decode +0。
cleanup 记录 10 个 PID，forced=[]、remaining=[]；按既定收尾断言，两个独立 P 会话
及 D 单会话正常卸载、KV/Graph 归零和服务退出码 143 检查通过。总退出码、原始
runtime、shutdown 及服务退出码本次未单独贴出，不声称读取这些原文；依据用户完整
PASS 报告与子组/清理证据，本项验收成功，原报告保留，完成后不重跑。
本轮仅登记服务器结果，未修改功能代码、编译或启动下一任务；当前累计与剩余量见主表
及 PD-28 剩余量盘点。

</details>

<a id="pd-v94"></a>

<details>
<summary>PD-V94｜第 8 步普通 TP1→Attention DP2/EP2、D Graph pull 生命周期</summary>

2026-11-29 用户要求继续。P=GPU0 普通 TP1 Eager，D=GPU1/2 Attention DP2/EP2、
Attention TP1、load、Graph；P 可见顺序 0/1/2，D 为 1/2/0，GPU3 不参与。
FP16，P 分页 128/预算 2048 Token，D 连续 KV，Prefix/回传关闭；复用 V66 产物与
已同步停机修正。正式调度/协议/KV/资源管理为 C++，计算/Graph/IPC 为 CUDA，
Python 仅用于服务入口及测试编排。

完整 inline 命令核对 V92/V93 总/子组退出码、8/8 编排与各 11/11 生命周期 PASS、
双源覆盖、正常卸载及清理；校验其 runner 和随任务保存的 V90/V91 模板摘要后在新目录
适配。保留重复目录、阶段/公共锁、实时任务/GPU/端口空闲、产物/代码及设备规划检查。
每方向 11 项：3 项服务级检查一次，source_ready、target_ready、transfer_ready、
client_disconnect 四场景各两次，实际覆盖 D 副本 0/1；校验配对 UUID/完整 head、
分页到连续 KV、P 六次实际 Prefill 和每个 D 目标三次配对。未选中 D 核查请求状态及
传输预算不变；共享 EP 组 worker 身份、两个 rank 的 Graph 计数另行一致性检查。

Attention 固定 KV 与 Graph 在模型生命周期内保留，不能套用普通 TP 的请求结束即
释放 Graph 断言：对应实现见 [qwen3_layer.cu:975](../src/distributed/qwen3_layer.cu#L975)
的 ReserveMoeKV、[第 1421 行 StepMoe](../src/distributed/qwen3_layer.cu#L1421)、
[第 1568 行 EndRequest](../src/distributed/qwen3_layer.cu#L1568) 与
[第 1756 行 Clear](../src/distributed/qwen3_layer.cu#L1756)。
逐项要求活动请求字段归零、传输预算归还；首次 Decode
全组各捕获/warmup 一次，后续断连及 push 复用，两个 rank 回放增加、Eager Decode
不增加，已有 Graph/固定 KV 缓存大小保持且受正式上界约束。报告区分请求释放、
模型缓存保留与正常卸载清零，不把未选中 Attention rank 参与 EP 回放误判为隔离失败。

命令交付阶段：命令及生成 runner 已 Review，Python AST、Bash 语法、函数差异、参数、
用例数量及既有保护保留的静态核查通过；本地未编译或运行 GPU 测试，未修改功能源码、
.sh 或执行 Git 同步。

**服务器回传（2026-11-29）**：用户报告目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T083834Z_pd_v94_v95_tp1_ep2_graph_lifecycle_29e26e97`，
pull 11/11 PASS、子组退出码 0，pull_runtime PASS，总编排 8/8 PASS。四个配对/断连
场景均覆盖 D 副本 0/1，未选中副本请求状态不变；请求 KV、传输预算和 P 页释放均通过。
已贴原始 runtime：P 实际 Prefill 6 次、双目标各 3 次；分页到连续 KV，D 拉取增加
96 批/3145728 字节，P 传输增量为 0。共享 EP 组两个 worker 身份一致，Graph 捕获
+1、回放 +6、warmup +1、Eager Decode +0；首个断连捕获 1 次、回放 3 次，第二个
断连复用 Graph、回放 3 次，两次 retries 均为 0。计数按共享组两个 rank 检查，不能
当作仅目标副本执行；本报告未提供直接 EP 集合通信计数，不推断其通信量。
两 rank 在请求结束后均保留模型缓存：Graph workspace_bytes=6020514、
reserved_kv_bytes=402653184，供后续请求复用；活动请求与传输占用已释放。
配置与上述命令一致，Git 为 `5a1a94c3c2bf6e7160226a7f61e6fd4559020161`，
CUDA12.6/SM70。依据用户服务器结果，本项验收成功；共同卸载证据见 V95。

</details>

<a id="pd-v95"></a>

<details>
<summary>PD-V95｜第 8 步普通 TP1→Attention DP2/EP2、D Graph push 生命周期</summary>

V94 生命周期和 runtime 通过后复用模型并启动临时 push Router，独立执行同样 11 项，
检查 P 推送/D 未拉取及全组 Graph 继续复用。共同收尾先 SIGTERM 排空，再检查 P
普通 TP 会话和 D EP 组唯一正常卸载记录：D 两 rank 的活动请求、固定 KV、Graph
工作区及计数全部归零；P 页池/Graph 归零，两端服务保留退出码 143。pidfd 仅管理
本轮进程，强杀、残留或缺失卸载证据均 FAIL；不把通信上下文工作区误作模型缓存泄漏。
两方向 22 项生命周期加 8 项编排/运行/清理共 30 项，后台保存 PID、完整命令、日志、
最终退出码和 Markdown/CSV/JSON/XLSX，失败保留已执行报告。范围不含生成准确性、
并发/精确在途取消、真实超时或性能；第 7 步仍暂停。这是此前列明的 108 项 Graph
扩展批次的最后一组；该批次完成不代表第 8 步全部扩展范围结束。

**服务器回传（2026-11-29）**：与 V94 同目录，push 11/11 PASS、子组退出码 0，
push_runtime、process_cleanup 均 PASS，总编排 8/8 PASS。四个场景覆盖双目标副本，
每方向 P Prefill 6 次、双目标各 3 次；P 推送增加 96 批/3145728 字节，D 传输增量为 0。
已贴 runtime 证明复用同一 EP 组与 Graph：捕获/warmup 增量均 0、回放 +6、Eager
Decode +0，两 rank 模型缓存大小与 pull 后相同；两个断连各回放 +3、retries=0。

已贴 D 原始卸载记录来自本轮 `d/native/20261129T084007Z_pd_72c04182/ep/shutdown.json`：
ready 为 qwen_moe_attention_dp_ep、model_load_count=1、两个 rank；shutdown 为
PASS、shutdown_complete=true，两个 rank 的活动请求、固定 KV、Graph 工作区及
计数均归零，Prefix 关闭且缓存为 0。allreduce.workspace_bytes=388 属通信上下文，
不作为模型 Graph/KV 泄漏。cleanup 记录 9 个 PID，forced=[]、remaining=[]。
P 正常卸载和两端服务退出码 143 按既定 process_cleanup 断言检查通过；本次总退出码、
P shutdown 及服务退出码原文未单独贴出，不声称读取这些原文。依据用户完整 PASS
报告、子组退出码、原始 runtime、D shutdown 与清理证据，本项验收成功，完成不重跑。
本轮仅更新 TODO，未修改功能源码/.sh、编译或启动下一任务；累计与剩余范围见主表
及 PD-28 盘点。

</details>

<a id="pd-v96"></a>

<details>
<summary>PD-V96｜第 8 步普通 TP1→TP1、P Prefix 开启 pull 生命周期</summary>

2026-11-29 用户要求继续。首组仅开启 P Prefix：P=GPU1 普通 TP1 Eager，D=GPU0
普通 TP1，Graph 开启、Prefix 关闭，回传关闭；双端 FP16、分页 128、预算 2048 Token，GPU3
不参与。复用 V66 产物及已同步正常停机修正；无需 Git 更新或重新编译。
正式计算/Graph/IPC 为 C++/CUDA，调度、KV 与缓存资源管理为 C++，Python 仅负责
服务入口和测试编排。当前范围不要求 D 前缀命中，不扩大为双端缓存验收。

先核对 V94/V95 总/子组退出码与 PASS、双目标覆盖、正常卸载/清理及 runner 摘要，
再复用已通过 V84/V85 的确定摘要模板；仅在新结果目录生成 runner，不修改旧结果。
保留阶段锁/公共锁、重复目录、当前任务/GPU/端口空闲、产物与代码版本检查。
Prompt 由 E08 已验证 Token ID 循环到 257 个并保存，低于长 Prompt 阈值 512；
生命周期辅助代码仅在本轮归档副本中将两处 128 Token 截取调整为 257，正式接口不变。

每方向独立 9 项：prefix_prime、old_boot、expired、announce_only、source_ready、
target_ready、transfer_ready、client_disconnect、prefix_reuse_after_cancel。
首尾两项各通过 Router 正式入口生成 8 个实际 Token，核查输出长度/合法性、传输完成
及释放；不做生成准确性或性能比较。pull 首次缓存预热为冷启动，后续四次 Prefill
每次实际复用 256 Token、重算 1 Token；逐次核查原生 lookup/hit/reused 计数、完整
前缀目录与缓存大小稳定。取消后活动页及传输引用必须归零，有效缓存继续保留；可淘汰
缓存页计入可用页，不能把 free_pages 等于总页数解释成缓存内容已经消失。
D Graph 实际捕获/回放且无 Eager 回退，配对 UUID/head、身份、传输方向与请求释放
继续检查；正常卸载时再验证 P 前缀/页池与 D KV/Graph 资源归零。

命令及生成 runner 已 Review；修正正常请求 error 字段为空字符串的判定后再次检查，
Python AST、Bash 语法、生成代码、配置/用例展开与既有保护保留检查通过。
命令交付阶段本地未编译或运行模型/GPU，未写 .sh 或启动服务器任务。

**用户确认（2026-11-29）**：用户单独回传“第8步 PD-V96/V97 TP1→TP1 P Prefix
生命周期: PASS”。按事先确定的 pull/push 各 9 项与共同运行/正常卸载范围验收成功，
依据为本组明确确认，不再依赖 V98/V99 命令前置检查的间接线索。
原运行目录为
`/home/project/vllm_fastllm/test/distributed/results/20261129T085628Z_pd_v96_v97_tp1_prefix_lifecycle_b0f2100c`。
此前再次执行启动命令仅触发防重退出，未创建新任务；本组完成不重跑。
本次回传为 PASS 标题，未提供逐项表、退出码、runtime、shutdown 或清理日志原文；
不声称代理执行了测试或读到这些材料，不把计划计数写成实测值。

</details>

<a id="pd-v97"></a>

<details>
<summary>PD-V97｜第 8 步普通 TP1→TP1、P Prefix 开启 push 生命周期</summary>

V96 生命周期与 runtime 通过后复用相同模型及 P 前缀缓存，启动临时 push Router，
独立执行相同 9 项。五次 Prefill 均须命中 256 Token，P 推送增量为正、D 拉取增量为零；
缓存目录/大小保持、活动请求释放，取消后的末次正常请求仍可复用。共 18 项独立用例，
另 8 项编排/运行/清理，展开 26 项未超 50；后台记录 PID、完整命令、stdout/stderr、
最终退出码，报告包含 Markdown/CSV/JSON/XLSX，任何失败返回非零并保留已执行结果。
共同收尾使用 pidfd 仅清理本轮进程，SIGTERM 正常卸载、P 前缀/页池与 D KV/Graph
归零、服务退出码 143、无强杀/残留均为通过条件。
本组不含双端 Prefix、其他拓扑、并发/精确在途取消、真实超时、生成准确性或性能；
第 7 步继续暂停。2026-11-29 用户单独确认同组总报告 PASS，本项按既定 push 9 项
与共同收尾范围验收成功；证据来源及未回传原文的边界同 V96，两方向完成不重跑。

</details>

<a id="pd-v98"></a>

<details>
<summary>PD-V98｜第 8 步普通 TP1→TP1、P Prefix 开启/D Eager pull 生命周期</summary>

命令交付历史：2026-11-29 本组曾提前交付，用户澄清当时上一个 PASS 为 V94/V95，
随后校正为先 V96/V97；本组当时保留为后续候选。其后用户已确认本组 PASS，见下方。
本组命令直接读取服务器唯一 V96/V97 目录，核查总编排 8/8、两方向各 9/9、全部退出码、
缓存命中计数、实际 Graph、配对覆盖及正常卸载/清理。前组仍运行或未通过则直接
停止，不新建本组目录、不等待后台自动重试、不重跑前组；用户可在前组完成后执行。

P=GPU1、D=GPU0 普通 TP1，双端 Eager；仅 P Prefix 开启，D Prefix/回传关闭；
FP16、页长 128、预算 2048 Token、固定 257 Token，与 V96/V97 相同。保留每方向
缓存预热、7 项生命周期及取消后复用共 9 项；本组核查 D 的 Graph 捕获/回放/warmup
均为零且 Eager Decode 实际增加：首尾完整请求各至少 8 次、断连至少 1 次，每方向
至少 17 次。P 实际命中 256 Token、活动占用归零/有效前缀保留、传输方向及正常卸载
要求不变。正式计算/IPC 为 C++/CUDA，调度、KV/缓存与资源管理为 C++，Python 为
服务入口和测试编排；不含生成准确性、并发/精确在途取消、真实超时或性能。

仅使用摘要匹配的 V96/V97 runner 在新目录生成本组代码，保留公共/阶段锁、重复目录、
实时 GPU/端口/任务、产物与版本检查；不执行 Git 更新、编译或修改 .sh/功能源码。
命令与生成 runner 已 Review，Python AST、Bash 语法、配置、26 项展开及既有保护
保留的静态检查通过；命令准备阶段本地未运行 GPU/模型。

**用户确认（2026-11-29）**：用户明确贴出“第8步 PD-V98/V99 TP1→TP1 P Prefix/D Eager
生命周期: PASS”及“PD 验证：PASS”。按事先确定的两方向各 9 项生命周期与共同运行/
卸载范围，本项验收成功；不因回传简略而扩大或改变既定验收条件。
本次未提供运行目录、逐项表、子组/总退出码、runtime、shutdown 或清理日志原文；
不声称已读取这些材料，不将预期命中次数、Eager 次数、PID 数量写成实测值。
依据为用户明确确认，不是代理在本地或服务器执行。本组完成不重跑；V96/V97
随后也由用户单独确认，详见各自条目的证据说明。

</details>

<a id="pd-v99"></a>

<details>
<summary>PD-V99｜第 8 步普通 TP1→TP1、P Prefix 开启/D Eager push 生命周期</summary>

V98 生命周期及 runtime 通过后复用模型与缓存，独立执行相同 9 项并核查 P 推送、
D 未拉取；五次 Prefill 均实际命中 256 Token，Eager 执行、取消后保留复用与释放通过
后，SIGTERM 正常卸载并核查 P 前缀/页池及 D KV 归零、服务退出码 143、无强杀/残留。
两方向 18 项加 8 项编排/运行/清理共 26 项；后台记录 PID、完整命令、日志、最终
退出码与 Markdown/CSV/JSON/XLSX，失败保留部分报告并返回非零。
**用户确认（2026-11-29）**：同 V98，用户明确回传本组总报告 PASS 及 PD 验证 PASS，
按既定 push 9 项与共同收尾范围验收成功。本次仅有 PASS 标题，证据边界同 V98；
不编造未提供的目录、退出码或实测计数。两方向确认 18 项；V96/V97 的 D Graph
配置随后也由用户单独确认，其 18 项与本组分别计数，累计及剩余范围见主表。
已完成的 108 项 Graph 扩展批次不变，第 7 步继续暂停；完成项不重跑。

</details>

<a id="pd-v100"></a>

<details>
<summary>PD-V100｜第 8 步普通 TP1→TP2、P Prefix 开启 pull 生命周期</summary>

2026-11-29 用户明确回传“第8步 PD-V100 TP1→TP2 P Prefix pull 生命周期: PASS”。
按事先确定的 9 项生命周期及运行/正常卸载范围验收成功，依据为用户确认，非代理实跑。
配置：P=GPU0 TP1 Eager/Prefix 开启，D=GPU1/2 TP2 Graph 开启/Prefix 关闭，回传关闭；
FP16、页长 128、预算 2048 Token、固定 257 Token Prompt。
9 项为缓存预热、old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect、取消后缓存复用；另有 5 项编排检查。
约定范围包括 P 实际缓存命中与保留、D 双 rank Graph/NCCL、分片配对、D 拉取、
活动占用释放及正常卸载。生命周期增加 9 项，编排检查不重复计入该完成量。
本次仅提供 PASS 标题，未提供运行目录、逐项表、退出码、runtime、shutdown 或清理
日志原文；不编造实测次数、退出码或 PID 数量。完成不重跑；不扩大为第 7 步生成
准确性、第 8 步全量或性能验收通过。

</details>

<a id="pd-v101"></a>

<details>
<summary>PD-V101｜第 8 步普通 TP1→TP2、P Prefix 开启 push 生命周期</summary>

2026-11-29 用户明确回传“第8步 PD-V101 TP1→TP2 P Prefix push 生命周期: PASS”。
按事先确定的 9 项生命周期及运行/正常卸载范围验收成功，依据为用户确认，非代理实跑。
配置：P=GPU0 TP1 Eager/Prefix 开启，D=GPU1/2 TP2 Graph 开启/Prefix 关闭，回传关闭；
FP16、页长 128、预算 2048 Token、固定 257 Token Prompt，与 V100 独立启动和收尾。
9 项为缓存预热、old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect、取消后缓存复用；另有 5 项编排检查。
约定范围包括 P 实际缓存命中与保留、D 双 rank Graph/NCCL、分片配对、P 推送、
活动占用释放及正常卸载。生命周期增加 9 项，编排检查不重复计入该完成量。
本次仅提供 PASS 标题，未提供运行目录、逐项表、退出码、runtime、shutdown 或清理
日志原文；不编造实测次数、退出码或 PID 数量。完成不重跑；不扩大为第 7 步生成
准确性、第 8 步全量或性能验收通过。

</details>

<a id="pd-v102"></a>

<details>
<summary>PD-V102｜第 8 步普通 TP1→TP2、P Prefix 开启/D Eager pull 生命周期</summary>

2026-11-29 用户明确回传“第8步 PD-V102 TP1→TP2 P Prefix/D Eager pull 生命周期: PASS”。
按事先确定的 9 项生命周期及运行/正常卸载范围验收成功，依据为用户确认，非代理实跑。
配置：P=GPU0 TP1 Eager/Prefix 开启，D=GPU1/2 TP2 Eager/Prefix 关闭，回传关闭；
FP16、页长 128、预算 2048 Token、固定 257 Token Prompt，独立启动和收尾。
9 项为缓存预热、old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect、取消后缓存复用；另有 5 项编排检查。
约定范围包括 P 实际缓存命中与保留、D 双 rank Eager/NCCL、Graph 未启用、
分片配对、D 拉取、活动占用释放及正常卸载。生命周期增加 9 项，编排检查不重复计入。
本次仅提供 PASS 标题，未提供运行目录、逐项表、退出码、runtime、shutdown 或清理
日志原文；不编造实测次数、退出码或 PID 数量。完成不重跑；不扩大为第 7 步生成
准确性、第 8 步全量或性能验收通过。

</details>

<a id="pd-v103"></a>

<details>
<summary>PD-V103｜第 8 步普通 TP1→TP2、P Prefix 开启/D Eager push 生命周期</summary>

2026-11-29 用户明确回传“第8步 PD-V103 TP1→TP2 P Prefix/D Eager push 生命周期: PASS”。
按事先确定的 9 项生命周期及运行/正常卸载范围验收成功，依据为用户确认，非代理实跑。
配置：P=GPU0 TP1 Eager/Prefix 开启，D=GPU1/2 TP2 Eager/Prefix 关闭，回传关闭；
FP16、页长 128、预算 2048 Token、固定 257 Token Prompt，与 V102 独立启动和收尾。
9 项为缓存预热、old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect、取消后缓存复用；另有 5 项编排检查。
约定范围包括 P 实际缓存命中与保留、D 双 rank Eager/NCCL、Graph 未启用、
分片配对、P 推送、活动占用释放及正常卸载。生命周期增加 9 项，编排检查不重复计入。
本次仅提供 PASS 标题，未提供运行目录、逐项表、退出码、runtime、shutdown 或清理
日志原文；不编造实测次数、退出码或 PID 数量。完成不重跑；不扩大为第 7 步生成
准确性、第 8 步全量或性能验收通过。

</details>

<a id="pd-v104"></a>

<details>
<summary>PD-V104｜第 8 步普通 TP2→TP1、P Prefix 开启 pull 生命周期</summary>

2026-11-29 用户明确回传“第8步 PD-V104 TP2→TP1 P Prefix pull 生命周期: PASS”。
按事先确定的 9 项生命周期及运行/正常卸载范围验收成功，依据为用户确认，非代理实跑。
配置：P=GPU1/2 TP2 Eager/Prefix 开启，D=GPU0 TP1 Graph 开启/Prefix 关闭，回传关闭；
FP16、页长 128、预算 2048 Token、固定 257 Token Prompt，独立启动和收尾。
9 项为缓存预热、old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect、取消后缓存复用；另有 5 项编排检查。
约定范围包括 P 双 rank 实际缓存命中、缓存保留与 NCCL、源分片配对、D 拉取、
D Graph 实际执行、各 rank 活动占用释放及正常卸载。生命周期增加 9 项，编排检查不重复计入。
本次仅提供 PASS 标题，未提供运行目录、逐项表、退出码、runtime、shutdown 或清理
日志原文；不编造实测次数、退出码或 PID 数量。完成不重跑；不扩大为第 7 步生成
准确性、第 8 步全量或性能验收通过。

</details>

<a id="pd-v105"></a>

<details>
<summary>PD-V105｜第 8 步普通 TP2→TP1、P Prefix 开启 push 生命周期</summary>

2026-11-29 用户明确回传“第8步 PD-V105 TP2→TP1 P Prefix push 生命周期: PASS”。
按事先确定的 9 项生命周期及运行/正常卸载范围验收成功，依据为用户确认，非代理实跑。
配置：P=GPU1/2 TP2 Eager/Prefix 开启，D=GPU0 TP1 Graph 开启/Prefix 关闭，回传关闭；
FP16、页长 128、预算 2048 Token、固定 257 Token Prompt，与 V104 独立启动和收尾。
9 项为缓存预热、old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect、取消后缓存复用；另有 5 项编排检查。
约定范围包括 P 双 rank 实际缓存命中、缓存保留与 NCCL、源分片配对、P 推送、
D Graph 实际执行、各 rank 活动占用释放及正常卸载。生命周期增加 9 项，编排检查不重复计入。
首次仅提供 PASS 标题；随后 V106 只读排障补充本项目录
`test/distributed/results/20261129T101449Z_pd_v105_tp2_tp1_prefix_push_1dc25fa0`、
总退出码 0，test.pid=22127、supervisor.pid=22126 已不存在或不可读。
逐项表、runtime、shutdown 或清理日志原文尚未贴出，不编造实测次数。
完成不重跑；不扩大为第 7 步生成准确性、第 8 步全量或性能验收通过。

</details>

<a id="pd-v106"></a>

<details>
<summary>PD-V106｜第 8 步普通 TP2→TP1、P Prefix 开启/D Eager pull 生命周期</summary>

既定范围为 P=GPU1/2 TP2 Eager/Prefix 开启、D=GPU0 TP1 Eager/Prefix 关闭，
回传关闭；FP16、页长 128、预算 2048 Token、固定 257 Token Prompt。
包含 9 项生命周期及 5 项编排核查，要求 P 双 rank 缓存命中/保留与 NCCL、
源分片配对、D 拉取及实际 Eager、活动占用释放与正常卸载；不验生成准确性或性能。
9 项为缓存预热、old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect、取消后缓存复用。

2026-11-29 用户在续验命令后明确回传“第8步 PD-V106 TP2→TP1 P Prefix/D Eager pull
生命周期: PASS”，按上述既定范围验收成功，来源为用户确认，非代理实跑。
本次仅有 PASS 标题，未贴续验目录、逐项表、总/子组退出码、runtime、shutdown 或
清理日志原文；不编造实测次数、退出码或 PID。生命周期增加 9 项，编排检查不重复
计入；本机 V72～V106 累计 323 项，完成不重跑，不扩大为第 8 步全量验收。

以下为原启动失败与排障历史，原报告及退出码保留：
2026-11-29 用户首次回传总报告 FAIL，目录为
`test/distributed/results/20261129T101857Z_pd_v106_tp2_tp1_prefix_eager_pull_fd5f6dc6`。
已报告 2/5 项编排：preflight 为 `OSError: [Errno 98] Address already in use`，
process_cleanup 为 PASS。启动检查中止，未进入 model_services_ready、pull_lifecycle
或 pull_runtime；9 项生命周期尚未执行，pull/summary.md 不存在符合该执行阶段。
本轮未启动模型服务，cleanup PASS 不代表占用端口的其他进程已经退出。
报告 Git 为 5a1a94c3c2bf6e7160226a7f61e6fd4559020161，SM70/CUDA12.6。
随后用户回传只读排障结果，目录为
`test/distributed/results/20261129T103132Z_pd_v106_port_diag_9c504e17`：

- 原总退出码为 1；traceback 定位原 run.py 的 prepare 调用 E08 idle，在普通 bind 时失败。
- 原 listeners 中没有 8000、8002、8100、8200 监听；原 GPU jobs 为空，
  cleanup 的 pids、forced、remaining 均为空，stderr 为空。
- 当前四个测试端口的监听、全部 TCP 状态以及 GPU jobs 查询均退出 0 且无匹配记录。
- V105 总退出码 0；其 test/supervisor PID 22127/22126，以及 V106 的
  22590/22589 均已不存在或不可读。诊断未启动模型、发送请求或终止进程。

原辅助逻辑依次对四端口做普通 socket.bind 检查，未设置 SO_REUSEADDR。
原报告没有失败端口编号，也缺当时全部 TCP 状态；短暂占用或 TIME_WAIT 仅为可能，
不能由当前空闲反推历史原因，不判定为模型、KV 或 Eager 实现错误。
随后提供的新目录续验命令保留原 runner 字节与摘要，公共锁防重，后台最多等待端口可绑定
120 秒，再执行原完整 preflight；超时保留证据并非零退出，不停止任何其他进程。
仍执行既定 9 项生命周期与 5 项编排，原失败和退出码不变；代理仅检查命令语法及
模拟端口等待路径，未编译、未提交服务器任务。
后续 V107 旧启动命令要求唯一 V106 原目录通过；用户执行后在来源核查阶段退出，
该次未启动 V107 测试。随后提供引用续验目录并核查报告、退出码及运行/卸载证据的更正命令，
用户随后已明确确认 V107 总报告 PASS，验收范围见其条目；原失败不覆盖。V108 后续续验也已由用户确认成功，历史启动失败保留；V109 随后也已由用户确认成功，范围见其条目。

</details>

<a id="pd-v107"></a>

<details>
<summary>PD-V107｜第 8 步普通 TP2→TP1、P Prefix 开启/D Eager push 生命周期</summary>

既定配置为 P=GPU1/2 TP2 Eager/Prefix 开启、D=GPU0 TP1 Eager/Prefix 关闭、
回传关闭；FP16、页长 128、预算 2048 Token、固定 257 Token Prompt。
9 项生命周期为缓存预热、old_boot、expired、announce_only、source_ready、
target_ready、transfer_ready、client_disconnect、取消后缓存复用；另有 5 项编排。
验证 P 双 rank 缓存命中/保留、NCCL、源分片配对、P 推送、D 实际 Eager、活动占用
释放及正常卸载；不含生成准确性、并发/在途取消或性能验收。

2026-11-29 用户在更正命令后明确回传“第8步 PD-V107 TP2→TP1 P Prefix/D Eager push
生命周期: PASS”，按上述既定 9 项生命周期与运行/清理范围验收成功，依据为用户确认，
非代理实跑。本次仅有 PASS 标题，未贴运行目录、逐项表、总/子组退出码、runtime、
shutdown 或清理日志原文；不编造实测次数、退出码或 PID 数量。V106/V107 两方向
共 18 项完成，本机 V72～V107 累计 332 项，编排及 E09 独立补验不重复计入。
完成不重跑；不扩大为第 7 步生成准确性、第 8 步全量或性能验收通过。

以下为原来源核查退出及更正命令的历史记录：
2026-11-29 用户执行此前 V107 命令，终端异常明确指向 V106 原失败目录
`test/distributed/results/20261129T101857Z_pd_v106_tp2_tp1_prefix_eager_pull_fd5f6dc6`
“尚未完整通过”。旧 glob 未匹配包含 retry 的续验目录。此次在来源核查阶段退出，
发生于新目录创建和后台提交之前，未运行 V107 用例，不能记作生命周期失败，
也不影响用户已经确认的 V106 续验成功范围。

更正命令只选择唯一 V106 retry 目录，验证其 retry_of、总 5 项/子组 9 项报告与退出码、
正常卸载、缓存/NCCL/Eager 证据及原 runner 摘要。生成的 V107 测试逻辑与此前命令相同；
复用已审查的端口等待监护逻辑并修正标题和来源，后台最多等待 120 秒后仍执行完整
preflight。已有目录及公共锁防重复，原失败不改。命令已完成 AST、Bash 语法检查及
模拟来源选择/拒绝路径核查；代理未编译、未运行模型或提交服务器任务，验收依据为上述用户服务器确认。

</details>

<a id="pd-v108"></a>

<details>
<summary>PD-V108｜第 8 步普通 TP1→DP2×TP1、P Prefix 开启/D Graph pull 生命周期</summary>

既定配置为 P=GPU0 TP1 Eager/Prefix 开启，D=GPU1/2 两个独立 TP1 Graph 副本、
load、Prefix 关闭，回传关闭；FP16、页长 128、预算 2048 Token、固定 257 Token Prompt。
15 项生命周期包括 old_boot、expired、announce_only 三项服务级检查，以及缓存预热、
source_ready、target_ready、transfer_ready、client_disconnect、取消后缓存复用
六种场景各两次覆盖双目标。另有 5 项编排，核查 P 缓存命中/保留、双目标 Graph、
隔离、D 拉取、活动占用释放及正常卸载；不含生成准确性、并发/在途取消或性能。

2026-11-29 用户在新目录续验命令后明确回传“第8步 PD-V108 TP1→DP2×TP1 P Prefix
pull 生命周期: PASS”，按上述既定 15 项及运行/清理范围验收成功，依据为用户确认，
非代理实跑。本次仅有 PASS 标题，未贴续验目录、逐项表、总/子组退出码、runtime、
shutdown 或清理日志原文；不编造实测次数、退出码或 PID 数量。本机 V72～V108
累计 347 项，编排与 E09 独立补验不重复计入。完成不重跑，不扩大为第 8 步全量验收。

以下为首次启动失败及编排修正的历史记录：
2026-11-29 用户首次回传目录
`test/distributed/results/20261129T105945Z_pd_v108_tp1_dp2_prefix_pull_c7718fdd`：
总退出码 1；总报告 FAIL，仅 2/5 编排，preflight 为 `OSError: [Errno 98] Address already in use`、
process_cleanup PASS。模型服务就绪及 15 项生命周期未执行，pull/summary.md 不存在；
stderr 未显示内容。报告 Git 为 5a1a94c3c2bf6e7160226a7f61e6fd4559020161，CUDA12.6/SM70。
本次尚无 preflight.traceback、原始 TCP/监听快照或 cleanup.json 原文；不能确定具体
失败端口、真实监听者或 TIME_WAIT，不能把 V106 旧诊断直接当作 V108 的现场证据。

核对此前交付命令确认：V108/V109 旧监护程序直接启动 runner，没有端口等待；
V106/V107 后补的等待未同步到这两条已交付命令，是编排交付遗漏。原辅助函数对四个
固定端口立即普通 bind、遇到冲突便退出；它未提供具体失败端口，难以区分暂态与监听。
随后交付的 V108 独立 retry 目录命令保持 runner 字节/摘要与 15 项用例不变，先验证原
失败范围/清理和前项 V107 归档，公共锁与已有目录防重。后台记录四端口的 TCP 状态、
监听详情、绑定异常端口及查询命令/退出码；有监听则非零停止启动，无监听但绑定
冲突则限时等待，允许启动时仍执行原完整 preflight。不开启端口复用、不终止其他进程，
历史失败不覆盖。V109 命令同步改为只读取通过的 V108 retry 目录，并复用相同启动保护。
更正命令已完成 Python AST/Bash 语法检查及监听、暂态、超时、权限错误、查询失败的
模拟检查；代理未编译、未执行模型或 GPU 测试，V108 验收依据为上述用户服务器确认。
V109 同配置 push 的 15 项随后也已由用户明确确认通过，V108/V109 两方向共 30 项完成，不重跑。

</details>

<a id="pd-v109"></a>

<details>
<summary>PD-V109｜第 8 步普通 TP1→DP2×TP1、P Prefix 开启/D Graph push 生命周期</summary>

既定配置与 V108 相同，方向改为 push：P=GPU0 TP1 Eager/Prefix 开启，D=GPU1/2
两个独立 TP1 Graph 副本、load、Prefix 关闭，回传关闭；FP16、页长 128、预算 2048
Token、固定 257 Token Prompt。15 项为三项服务级拒绝/取消检查，以及缓存预热、
source_ready、target_ready、transfer_ready、client_disconnect、取消后缓存复用
六种场景各覆盖两个目标；另有 5 项编排。核查 P 缓存命中/保留、P 推送、双目标
Graph/隔离、活动占用释放及正常卸载；不含生成准确性、并发/在途取消或性能。

2026-11-29 用户在完整更新版命令后明确回传“第8步 PD-V109 TP1→DP2×TP1 P Prefix
push 生命周期: PASS”，按上述既定 15 项生命周期与运行/清理范围验收成功，依据为
用户确认，非代理实跑。本次仅有 PASS 标题，未贴运行目录、逐项表、总/子组退出码、
runtime、shutdown 或清理日志原文；不编造实测次数、退出码或 PID 数量。
V108/V109 两方向共 30 项完成，本机 V72～V109 累计 362 项；编排与 E09 独立补验
不重复计入。本批已交付用例完成不重跑，不扩大为第 8 步整体或性能验收通过。

以下为原来源核查退出及更正命令的历史记录：
2026-11-29 用户再次贴出旧 V109 启动命令及异常：来源 glob 不含 retry，选中
`test/distributed/results/20261129T105945Z_pd_v108_tp1_dp2_prefix_pull_c7718fdd`，
在 passed 来源检查时报告“尚未完整通过”。异常发生在新目录创建和后台提交之前，
该次未启动 V109，不计作生命周期失败，不影响 V108 已确认的续验成功范围。
重新提供完整更新版，并增加开头版本提示；测试逻辑和验收范围不变。

原启动命令的 V108 来源选择和端口等待均已更正：只选择唯一 V108 retry 目录，
验证原失败来源标识、总 5 项/子组 15 项报告及退出码、运行计数、双目标覆盖、
正常卸载与代码摘要。继承已审查的端口监护程序：记录 TCP 状态，有监听则非零退出，
无监听但绑定冲突则限时等待，之后仍执行完整 preflight。公共锁、阶段锁与已有目录
防重复，旧报告保持不变。完整命令已交付并完成语法及模拟来源检查；代理未编译、
未运行模型或提交服务器任务，验收依据为上述用户服务器确认。

</details>

<a id="pd-e09"></a>

<details>
<summary>PD-E09｜第 8 步 SIGTERM 正常卸载修正与单请求补验</summary>

V82/V83 的 22 项生命周期及两个 runtime 均通过，唯一收尾 FAIL 为 D 缺正常卸载记录。
用户回传总退出码 1、P/D 均 143、D 原生日志为空且没有 shutdown.json；旧报告原样保留。
根因是正式服务用 SystemExit 传播 SIGTERM，普通 TP 模型上下文因此走异常回收。
已做最小 Python 入口修正：仅当服务排空事件已置位且退出码为 128+SIGTERM 时，延后
传播该退出异常，让 ExitStack 正常关闭模型；随后仍以 143 退出。未排空、启动异常、
其他退出异常或正常卸载本身失败均不转成成功。C++/CUDA 计算、协议、KV、Graph
及全局 TP 会话实现不变；Python 的职责是服务启动/退出适配。

服务器命令先校验旧任务唯一失败、总/子组退出码、coverage、清理和脚本摘要，再做
实时 GPU/端口/任务检查。仅对已知摘要的 PD cli.py 应用同一修正，备份前后源码与差异，
原子替换并记录新摘要；若存在其他改动则停止，已应用时不重复修改。无需 Git 同步或编译。
原摘要 3224368250f30b8c9b4e8dd332c1963243cd640758df2434e52d782d3b78ec6a，
新摘要 1e25e7f0f32582bae53c501dc1dbafe943e20815d755e883f1607de3806c7be9。

独立补验范围 4 项：preflight、model_services_ready、graph_request、process_cleanup。
复用 P=GPU1/2 Attention DP2/EP2 Eager、D=GPU0 TP1 Graph，Prefix/回传关闭，
只发一次正式 pull 非流式请求，固定 Prompt/种子、禁用 EOS、输出 8 Token；核对实际
Token ID 完整性、唯一 P/D 配对、Prefill/传输完成、请求释放、D Graph 捕获 1/回放 8、
无 Eager 回退和正确传输方向。随后发送 SIGTERM，要求 P EP 与 D Graph 的原生正常
卸载记录和资源归零，同时外层 P/D 服务退出码仍为 143，所有本轮进程退出。
这是正常卸载补验，不是三级生成准确性比较、并发取消或性能验收；不重跑原 22 项。

命令后台运行，独立目录留存完整命令、PID、日志、退出码、JSON/CSV/Markdown/XLSX。
已完成代码 Review、Python AST、Bash 语法、生成脚本差异和服务修正字节一致性核查；
本地未编译、未运行模型或 GPU；以上为首次补验命令交付时记录。V82/V83 原报告的总 FAIL 始终保留，补验另记。

**首次补验回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T053634Z_pd_e09_shutdown_4772ecee`。
总报告 FAIL，已执行 2/4 项：preflight 因 `Git与E08准备报告不一致` 失败，
process_cleanup PASS，但 pids/forced/remaining 均为空；模型服务及 graph_request
均未执行，request_check.json、d.shutdown.json 缺失是尚未执行的结果，不是新的卸载失败。
用户本次未单独贴出总退出码，不编造该文件内容。报告 Git 为
`5a1a94c3c2bf6e7160226a7f61e6fd4559020161`，此前服务器已合并远端 sk；
代理提供的补验命令仍锁定 E08 的 `7c06b854...`，未适配这次已授权代码同步。

**同范围续验命令**：复用该次已归档 runner，验证固定摘要、仅上述启动失败、
原退出码与空清理记录后，新建 `pd_e09_shutdown_retry` 目录；保留原 FAIL 和所有归档。
不再要求新旧 Git 提交号相等，改核对：当前已提交代码与已审查的 sk 提交
`cc678e5cc159b877377f4707a055601f61395133` 在非 Markdown 文件上相同；
相对 E08，除已知 Python 入口修正、测试/项目记录外的非文档文件无变化；无未提交
代码差异；磁盘上 PD 入口摘要为已知修复版本。差异/提交号/摘要保存至 revision_check.json。
仍核查 V66 四个产物的原摘要及动态库、GPU/端口/已有任务空闲，复用两把锁防重复。
新旧 Git 不同本身不再阻断；未知源码变化仍停止，不能仅改写旧报告 Git 或删除版本门槛。

本轮仍仅 4 项、1 次正式 pull 生成 8 Token 后验证实际 D Graph 与 P/D 正常卸载，
不重跑旧 22 项。使用已同步修复，命令不更新 Git、不编译、不改写功能源码或 .sh；
后台 PID/命令/日志/退出码及四格式报告要求保持。命令 Review、外层和生成脚本 AST、
Bash 语法、函数差异与本地 Git/修复摘要只读核查已通过；本地未编译或运行模型，
以上为续验命令交付时记录，后续用户服务器结果如下。

**续验回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T054318Z_pd_e09_shutdown_retry_fa1d8d0b`。
用户回传总报告 PASS、4/4 全部 PASS：preflight、model_services_ready、graph_request、
process_cleanup。实际 Git 为 `5a1a94c3c2bf6e7160226a7f61e6fd4559020161`，
已审查代码对应 `cc678e5c...`，Python 入口修复摘要与预期一致，CUDA12.6/SM70。

单次正式 pull 生成 8 Token；D Graph captures=1、replays=8、warmups=1、
eager_decodes=0。D 拉取 24 批、786432 字节，P 两项传输计数均为 0。P 源副本 0
（GPU1）到 D 副本 0（GPU0），连续到分页 KV；双端 request/transfer/pair 一致、
released=true、error 为空，P prefill_done=true、D completed=true。pull 的
P completed=false 符合本方向的记录语义，不追加为失败。准确性明确 NOT_EVALUATED。

cleanup 记录 8 个 PID，forced=[]、remaining=[]。D 原生正常卸载原文已回传：
status=PASS、event=shutdown、shutdown_complete=true；KV active=false、容量/Token/
设备字节均为 0，Graph active=false、工作区及捕获/回放/warmup/Eager 计数归零，
前缀设备/池字节及页计数为 0。allreduce 工作区仍记 388 字节，不将其混写为所有
设备工作区归零；这不属于约定的 KV/Graph 清零范围，本轮进程最终均已退出。

process_cleanup 的既定检查还覆盖 P EP 正常卸载与两端外层退出码 143；
本次未单独贴出 P 卸载、P/D 退出码、总退出码或 stderr 原文，不声称直接读取这些文件。
按完整 PASS 报告与已贴实际执行/卸载证据，E09 约定范围验收成功，来源为用户服务器
回传；V82/V83 以原 22 项生命周期及本次共同收尾补验组合验收成功，原两次 FAIL
归档保持原样，不重跑原用例。本次只更新 TODO，未修改功能代码或启动新任务。

</details>

<a id="pd-e10"></a>

<details>
<summary>PD-E10｜主动断连后的 HTTP 日志处理</summary>

V82/V83 用户回传 D stderr 四次取消异常后，错误响应写入已关闭连接触发 BrokenPipe。
四条断连用例均收到实际输出、无重试、请求/Graph/KV 释放 PASS；日志与这些主动断连
场景一致，不据此否定已通过的资源检查。后续单独核对预期断连是否应简化日志，以及
如何保留真正的计算或资源管理错误。本轮不修改 HTTP Handler，不与 E09 停机修正混合。

</details>

<a id="pd-v66"></a>

<details>
<summary>PD-V66｜第 1 步新服务器四个原生目标编译（2026-11-29）</summary>

PD-E07 已回传，默认 CUDA 13 不适用于本机 SM70；先核对本地 CUDA 12 完整工具链与
NCCL/开发头文件，再按现场 GPU 架构及 CUDA/GCC/Python/NCCL 选择配置，在新构建目录
构建 fastllm_pd_core、fastllm_tp_generate、fastllm_moe_generate、fastllm_tp_worker。
保存源码提交、配置命令、日志、退出码与产物摘要；不直接复用旧 CMakeCache。
四个目标成功仅验收编译，实际加载、控制回归、真实 GPU IPC 与模型运行独立验证。
**工具链补查回传（2026-11-29）**：退出码 0，所有查询为 0；本次未贴运行目录，不编造目录。
`/usr/local/cuda-12.6/bin/nvcc` 为 12.6.85，架构清单包含 sm_70；CUDA 13 清单无 sm_70。
G++ 13.3，Python 3.12 开发头文件存在；NCCL 系统库与开发包为 2.28.3-1+cuda12.9，
`/usr/include/nccl.h` 版本对应，libnuma-dev 已安装。third_party 下 pybind11 头文件缺失。
NCCL 发行说明列明支持 CUDA 12.x/13.x，实际本机通信能力仍须运行验证：
[NVIDIA NCCL 2.28.3](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2283/release-notes/rel_2-28-3.html)。

**服务器命令已准备**：阶段锁与公共 PD 锁、防重复目录检查；独立会话后台启动，记录 PID、
完整命令、各步骤命令、stdout/stderr、退出码、summary.md/JSON 与四个产物 SHA256。
在本轮结果目录下载并校验 PyPI 的 pybind11 2.13.6 wheel，解包至 deps，通过本轮
PYTHONPATH 提供头文件；不写 third_party，不更改 venv 中现有包。优先 aria2c，缺失时明确
说明后使用 Python 下载；不通过 pip 从网络重新下载。固定 CUDA 12.6、SM70、G++ 和服务
Python；构建位于本次结果目录的 build 子目录，CUDA runtime/cuBLAS 显式指向 12.6。
CCCL 若旧目录是固定提交的完整干净 checkout 则复用，否则走既有 CMake 固定依赖流程。
系统 NCCL 保持现状；不更新主仓库或切换分支，不启动模型或旧测试。构建通过不能代替加载、
协议及真实 IPC；服务依赖 transformers/tokenizers/numpy/openpyxl 仍需随后准备。
本地完成命令 Review、双层 Python AST 与 Bash 语法检查，未下载 wheel、未编译或运行 GPU；
以上为命令交付时的准备记录，后续服务器结果见下。

**首次 warning 回传时的历史记录**：worker 编译出现 `-Wunused-result`，对应日志写入
未检查 write 返回值；当时尚缺运行目录、退出码及汇总，因此先只读查询已有构建。
没有重复启动，也未为该提示修改功能代码。

**最终验收依据（用户服务器回传，2026-11-29）**：
`test/distributed/results/20261129T014248Z_pd_v66_build_6dfa8814`，退出码 0，
`summary.md` 为 `PD-V66 编译：PASS`，阶段 `artifacts`；stdout 最后显示
`[100%] Built target fastllm_tp_worker` 及 `PD-V66 PASS exit_code=0`。
原构建监护进程已退出，与上述完成结果一致，不是仍在等待的任务。

四个原生目标编译与产物存在性的约定范围验收成功；产物位于上述目录的 `build/`。
stderr 保留未检查 write 返回值、枚举位运算弃用及部分虚函数覆盖警告，未导致本轮构建失败；
不据此修改或清理第三方代码。尚未回传 summary.json 中的产物摘要值，不补写具体 SHA256。
本轮没有执行原生加载、模型、协议或 GPU IPC 验收。后续明确指定此 build 的产物，
避免误加载旧 build-process-tp；补齐相应 Python 运行依赖后再分别验证。
旧服务器已通过范围和第 7 步暂停状态保持，本地仅记录用户证据，未代编译或代跑。

</details>

<a id="pd-v67"></a>

<details>
<summary>PD-V67｜新服务器 V66 原生 PD 扩展加载</summary>

2026-11-29 用户要求“执行下一步”。命令复用 V66 已成功的独立构建目录，先核对其
退出码、汇总和四个产物摘要；在实际 protocol 子进程中调用正式 `_core.load()`，
核对扩展路径/摘要、C++ 实现、ABI=1、CUDA 编译标记及进程映射的 CUDA12 Runtime。
包内旧扩展优先于环境变量时直接拒绝，不通过修改模块加载逻辑绕过。记录 native_load.json；
仅验收 PD 扩展加载，不替代另外三个模型执行器、NCCL 集合通信或真实 GPU 运行。

**验收来源（2026-11-29 用户服务器回传）**：总报告为“PD 新产物加载与协议：PASS”，
其中 native_load 为 PASS，明确记录新扩展路径、摘要、ABI、CUDA12 Runtime 已核对。
按本项加载范围验收成功；本次粘贴未包含运行目录、独立退出码文件及具体摘要值，
这些字段待后续归档，不编造或要求重跑已通过检查。

</details>

<a id="pd-v68"></a>

<details>
<summary>PD-V68｜新服务器 protocol 控制与映射回归</summary>

同一实际测试进程通过 V67 后，执行现有 check_protocol 正式入口的 41 个独立 case，
覆盖控制、映射与模拟完成事件；不加载模型、不做 GPU 数据搬运、不运行生成或 numeric。
本轮核对发现依赖均为 Python 标准库，XLSX 由仓库自带 writer 生成，无需先安装
transformers/tokenizers/numpy/openpyxl；这些包的后续模型/工具需求仍单独处理。
通过标准为子进程退出码 0、41 个唯一用例全部 PASS、报告中的原生路径与摘要等于 V66，
Markdown/CSV/JSON/XLSX 齐全。总流程保存阶段报告；V67 与本组独立列项，合计 42 项，
不把 protocol 汇总行当成一个原始 case。
命令使用启动锁/公共 PD 锁、已有阶段目录防重复、独立会话后台运行；15 分钟超时后仅终止
本轮测试进程组，保留 FAIL、PID、命令、日志和非零退出码。源码与依赖不改动，不新增 .sh。
命令交付时，本地仅完成代码 Review、双层 Python AST/Bash 语法检查，未执行原生/GPU 测试。
后续安排 GPU0/1/2 间实际 IPC，GPU3 不参与跨卡 PD；第 7 步保持暂停。

**验收来源（2026-11-29 用户服务器回传）**：总报告 protocol 为 PASS、41/41，独立
protocol 报告为 PASS 并展示全部 41 个用例：映射 12 项、路由策略 8 项、MoE 配置 6 项、
取消/完成/健康/历史/重试/容量/元数据与拒绝等 15 项均通过。控制与映射约定范围验收成功；
总报告保留“未运行真实 GPU IPC 或模型生成”的范围。具体运行目录与退出码文件本次未贴，
不补写未经回传的数值；可随下一轮归档补齐，无需重复执行此轮。

</details>

<a id="pd-v69"></a>

<details>
<summary>PD-V69｜第 4 步新服务器 GPU0/1 真实 IPC</summary>

2026-11-29 本轮范围：GPU0 与 GPU1，既有 IPC 入口的 24 个用例（12 个 pull/push
逻辑分片与布局搬运、12 个拒绝/取消场景），核对实际 GPU 内容、保护字节、迟到通知与释放。
逻辑 TP4 复用两张物理卡，不代表四卡模型部署；GPU0/2、GPU1/2 后续分别执行，GPU3 不参与。
本项属于原计划第 4 步，不替代第 8 步实际服务生命周期；第 7 步仍暂停。

通过标准：24 个唯一用例全部 PASS、测试与总退出码均为 0、GPU 所有者进程退出、
Markdown/CSV/JSON/XLSX 报告完整。复用 V66 独立构建的原生扩展并核对实际路径与摘要；
对测试分配夹具使用已有 library 参数明确选择 CUDA12.6，避免默认库查找选择 CUDA13。
仅在本次结果目录内生成 Python 编排文件，spawn 所有者进程沿用相同运行库选择；
C++ 调度/传输/释放、CUDA stream/同步及内容比较均复用现有实现，不修改仓库源码或 .sh。
启动锁、公共 PD 锁与已有阶段目录防止重复提交，GPU0/1 UUID 与占用检查不通过时停止；
后台记录完整命令、PID、环境、源码/产物摘要、日志和退出码，超时仅清理本轮进程组。
本地已完成命令 Review、Python AST 与 Bash 语法检查；未编译、未连接服务器或代跑 GPU。


**验收来源（2026-11-29 用户服务器回传）**：总报告“第4步 PD-V69 GPU0/1 IPC：PASS”，
列出全部 24/24 用例 PASS，包括 12 个传输组合与 12 个拒绝/取消场景。按本项范围验收成功。
本次未贴运行目录及独立退出码文件，留待归档，不编造数值或因此重跑；不扩展为其他卡对、
模型部署、性能或第 8 步服务验收。本地仅更新记录，未代跑。

</details>

<a id="pd-v70"></a>

<details>
<summary>PD-V70｜第 4 步新服务器 GPU0/2 真实 IPC</summary>

2026-11-29 本轮范围：复用 V66 原生产物与 CUDA12.6，在 GPU0/2 独立执行既有 24 个 IPC
用例，覆盖 pull/push 实际内容、布局、拒绝、取消和释放。通过标准沿用 V69；先核对已有
任务与本机 UUID/占用，不重复 GPU0/1。本项不扩大为模型或性能验收。

用户确认换机后的 P2P 记录后要求执行下一步，已准备完整服务器后台命令。命令核对 V69
总退出码 0、24/24 PASS、已交付编排的 SHA256 与测试依赖摘要，再将其复制到本轮独立
结果目录，仅调整验收编号、物理 GPU UUID/索引与说明文字。GPU0/2 通过 UUID 暴露给进程，
进程内逻辑编号仍为 0/1；正式 IPC 用例、传输后端、CUDA12.6、超时清理及报告流程不变。
保留阶段锁、公共 PD 锁和已有目录防重复；原 V69 目录不修改，不新增 .sh 或更新 Git。
本地完成编排差异 Review、双层 Python AST 和 Bash 语法检查，未编译、未代跑服务器测试。

**验收来源（2026-11-29 用户服务器回传）**：总报告“第4步 PD-V70 GPU0/2 IPC：PASS”，
完整列出 24/24 用例全部 PASS（12 个传输组合、12 个拒绝/取消场景）。按本项约定范围
验收成功，不重跑。运行目录与独立退出码文件本次未贴，留待归档，不编造数值；本地仅
记录用户证据，不扩展为 GPU1/2、模型、性能或第 8 步验收。

</details>

<a id="pd-v71"></a>

<details>
<summary>PD-V71｜第 4 步新服务器 GPU1/2 真实 IPC</summary>

2026-11-29 本轮范围：GPU1/2 独立执行同样 24 个 IPC 用例，通过标准沿用 V69；
在 V70 结束且资源释放后执行。两组各自保存报告，不合并为超过 50 个 case 的脚本。
GPU3 不参加本轮 P2P 传输验证，第 7 步继续暂停。

V70 回传通过后，已准备复用其后台编排的完整命令：先核对 V70 总退出码 0、24/24 PASS、
编排 SHA256 与测试依赖摘要，再复制到 V71 独立结果目录，仅调整编号及物理 GPU1/2
的 UUID、索引和说明。进程内逻辑设备仍为 0/1，复用 V66 产物、CUDA12.6、24 个用例、
超时清理及四种格式报告；阶段锁、公共锁与已有目录防止重复启动。原报告与源码不改，
不新增 .sh、不更新 Git。本地仅完成差异 Review、AST 与 Bash 语法检查，未编译或代跑。

**验收来源（2026-11-29 用户服务器回传）**：运行目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T024756Z_pd_v71_ipc_gpu12_963e46c6`。
用户同时展示总 `exit_code=0`、总报告“第4步 PD-V71 GPU1/2 IPC：PASS”，完整列出
24/24 用例 PASS（12 个传输组合、12 个拒绝/取消场景）；所拼接的 stderr.log 没有输出。
按本项约定范围验收成功，本轮三组卡对合计 72/72 PASS，不重跑。未单独贴出的 ipc 子目录
退出码与报告字段不另行编造；具体 PID、源码/产物摘要以该目录原始归档为准。
通过范围为实际跨进程 GPU 内容、拒绝、取消和释放，不扩展为真实 TP4 模型部署、
NCCL 集合通信、模型生成、性能或第 8 步实际服务验收。本地仅记录用户证据，未代跑。

</details>

<a id="pd-v41"></a>

<details>
<summary>PD-V41｜第 1 步新环境：四个原生目标编译（2026-11-28）</summary>

**验收范围与依据**：服务器重装后，用户回传“四个目标编译完成”，并展示
`build-process-tp/` 中 `_pd_core.so`、`fastllm_moe_generate`、
`fastllm_tp_generate`、`fastllm_tp_worker` 四个产物及最终 worker 构建成功输出。
本项只验收这四个目标编译成功；运行时加载、协议回归、真实 GPU 传输与模型生成
分别验证，不由编译结果推定通过。当前状态与下一步见主表。

**用户提供的环境**：服务器 C.62948395，4×V100-SXM2-32GB，CUDA Toolkit 12.6、
GCC 13.3.0、Python 3.12.16；实际加载路径及产物摘要待后续报告补充。
2026-11-28 用户回传环境检查目录
`/home/project/vllm_fastllm/test/distributed/results/20261128T025827Z_pd_environment_9bc59d89`，
检查时服务器 Git 为 `2b682f8fd89200a675caf64dafa90599fe839201`（不据此倒推编译时提交）。
四卡两两 NV2，P2P 读写矩阵均为 OK，均属 NUMA 0；每卡空闲 32495 MiB。
模型目录为 `/home/models/Qwen1.5-MoE-A2.7B-Chat`，服务端口检查无监听。
GPU UUID 已与旧环境不同，后续按新环境分配卡；异构 TP 的旧拓扑阻塞已解除，
可安排真实 TP1→TP2、TP2→TP1，但这些组合仍须独立验收，六卡组合仍受卡数限制。
2026-11-27 各项验收记录及原始证据保持原样；本地只更新记录，未编译或代跑测试。

</details>

<a id="pd-v42"></a>

<details>
<summary>PD-V42｜第 2 步新环境：协议与逻辑映射（2026-11-28）</summary>

**验收来源与范围**：用户执行新环境的 protocol 命令并查看结果后，明确回复
“全部pass”。按该脚本约定的 41 个控制与逻辑映射用例记录验收，覆盖原生 C++
核心调用、协议、分片映射、路由基本逻辑与模拟传输完成；不扩展为真实 GPU
传输、模型生成或 Attention DP/EP 验收。详细结果目录、退出码数值、服务器
Git 提交及实际加载扩展的路径和摘要未回传，不补写推测数据。本地未编译或代跑。

后续安排：继续原第 7 步尚未完成的 Attention DP/EP 组合；新拓扑与模型目录已核对。
副本证据修正已通过控制回归（PD-V43），随后在 GPU 0、1 建立 Attention DP2/EP2、Eager、Prefix 关闭的
非 PD 基线。已有前缀一致性问题保留为独立待办。
当前验收状态及下一步统一见主表；不重置此前普通 TP/DP 矩阵的验收结论。

</details>

<a id="pd-v43"></a>

<details>
<summary>PD-V43｜第 7 步准备：Attention 副本证据与基线配置回归</summary>

**发现与范围（2026-11-28，静态检查）**：Attention 单副本的 `cache` 命令返回
一个 rank 的状态，而其 `ready` 引用整个 EP 组，旧 evidence 因此返回全部 worker；
基线检查要求 worker 与状态数量相等，会在录制前失败。这是证据对应关系问题，
尚无本项服务器失败日志，不表述为已观察到模型计算失败。

**实现边界**：C++ 服务证据接口选择本副本的 worker、校验 rank/device 对应关系，
另存完整 EP 组与并行配置；不修改共享 ready、组内执行顺序、算子或调度。
Python 基线适配将 EP 配置纳入归档比对，普通 TP/DP 的配置格式保持兼容。

**通过标准**：`launch.py evidence` 的 9 个正式 C++ 接口控制用例全部 PASS、退出码 0，
验证普通 TP1/TP2、Attention EP2 两个 rank、EP4 末 rank、错误 rank/device 拒绝、
共享组信息不被修改及归档区分 EP 规模。原生状态为注入数据，不替代 GPU 或模型验收。
本地仅静态 Review、Python AST 与差异检查，未编译或运行 C++ 用例。
随后再进行 Attention DP2/EP2 的正式服务基线录制；当前状态统一见主表。

**验收来源（用户回传，2026-11-28）**：运行目录
`/home/project/vllm_fastllm/test/distributed/results/20261128T031357Z_pd_evidence_316ec485`，
退出码 0，9/9 用例 PASS，stderr 为空。普通 TP1/TP2 的 worker 与状态数量分别为
1/1、2/2；Attention EP2 两个 rank 与 EP4 末 rank 的单副本均为 1/1。
三项错误 rank/device 检查均拒绝，原生命令提交数为 0；归档正确区分普通 TP2、
Attention TP1 以及 EP 组规模。结论来自服务器回传，本地未编译、未代跑。
本次只验收副本证据与基线配置，不代表 EP4 真实部署、模型生成或 GPU 传输通过。

</details>

<a id="pd-v44"></a>

<details>
<summary>PD-V44｜第 7 步准备：Attention DP2/EP2、Eager、Prefix 关闭的非 PD 基线</summary>

**首次失败证据（历史，用户回传，2026-11-28）**：运行目录
`/home/project/vllm_fastllm/test/distributed/results/20261128T032342Z_pd_ep2_reference_c30464f5`，
退出码 1，`attention_ep2_reference_runtime` 报
`ModuleNotFoundError: No module named 'transformers'`。
错误发生在编排脚本导入 Tokenizer 阶段，尚未启动本次模型服务或执行 15 个基线用例；
不据此判断 Attention DP/EP 模型计算错误。保留原失败目录，补齐服务器 Python 依赖后
在独立新目录重跑同一范围。本地未编译、未执行服务器测试。

**验收证据（用户回传，2026-11-28）**：生成录制目录
`/home/project/vllm_fastllm/test/distributed/results/20261128T033907Z_pd_generation_536f636f`，
15/15 用例 PASS、退出码 0；总流程 `attention_ep2_reference_runtime` PASS、退出码 0。
`runtime_check.json` 中 rank 0、1 的 `eager_decode_increase` 均为 70、`passed` 均为 true，
`archive_complete=true`、总 `passed=true`。总编排目录未在本次输出中回传，不推测填写。
本次首 Token 与固定种子用例的 Prompt 均为 6 Token；后续复用本次归档输入，
不混用旧环境的 Prompt Token ID 或不同配置基线。
基线文件为上述生成目录的 `reference.json`。结论来自用户服务器结果，本地未代跑。
本项验收限非 PD 录制、双 rank Eager 与归档完整性，不证明 PD exact、回传、
前缀一致性或完整批次不变性已通过。当前状态及下一步统一见主表。

**约定范围（2026-11-28）**：新环境物理 GPU 0、1 上启动一个完整推理服务，
Attention DP=2、EP=2、Attention TP=1，内部 `load` 路由，FP16、连续 KV、
Eager、Prefix 关闭。不启用 `batch_invariant` 实验选项；现有 Attention 批次不变性
和前缀问题保持独立记录。本轮先保存同配置输出，不以基线录制证明这些问题已解决。

**通过标准**：正式完整服务经 Router 录制 15 个用例、21 个请求，全部 PASS、
退出码 0；每个 Attention rank 的单 worker、状态和共享 EP 组证据对应，
两个 rank 均有 Eager Decode 增量，Graph/Prefix 保持关闭；基线包含全部请求、
摘要一致，服务身份与配置在录制前后保持一致。另有 1 个运行核查对象，生成
Markdown、CSV、JSON、XLSX，保存启动命令、PID、配置、日志及退出码。

**实现边界**：复用 C++ 服务调度与 EP 组轮次协调、CUDA 模型计算；Python 仅负责
CLI/HTTP/Tokenizer、后台编排、归档与核查。不新增算子、不改变模型执行流程。
本地仅核对接口、Review 服务器命令及静态语法检查，未编译、未代跑 GPU。
该基线不替代 P→D 交接、PD exact 或不同并发配置之间的批次不变性验收。

</details>

<a id="pd-v45"></a>

<details>
<summary>PD-V45｜第 7 步：Attention DP2/EP2→Attention DP2/EP2 pull、Eager、Prefix 关闭</summary>

**服务器验收证据（2026-11-28，用户回传）**：生成报告 15/15 exact PASS，覆盖首 Token、
流式/非流式、固定种子、并发 2/4 及三轮完整历史请求；生成与总流程退出码均为 0，
`attention_ep2_pull_runtime` 核查 PASS。两端两个副本的本轮请求数均为 [11,10]；
P 的 Eager Decode 增量为 [0,0]，D 为 [81,80]；D 实际拉取增加 504 批、
1271660544 字节。按回传核查报告，配对、双副本执行及请求占用解除均通过。

- 总流程目录：`test/distributed/results/20261128T035344Z_pd_ep2_pull_49ec81cb/`。
- 生成目录：`test/distributed/results/20261128T035652Z_pd_generation_2d84d35a/`。
- 离线基线：PD-V44 的 `20261128T033907Z_pd_generation_536f636f/reference.json`。

结论来自用户服务器结果，本地未编译、未代跑 GPU。验收限本项既定 pull 配置；
多轮用例提供完整历史，未启用回传，不代表历史 KV 回传复用已通过。
本结果也不覆盖 push、Attention 前缀一致性、完整批次不变性或性能；下一项同配置
push 可复用当前 P、D 和离线基线。当前状态统一见主表。

**约定范围（2026-11-28）**：P 使用新环境物理 GPU 0、1，D 使用 GPU 2、3；
两端 Attention DP=2、EP=2、Attention TP=1，内部 `load`，FP16、连续 KV，
Graph/Prefix/回传均关闭。停止 PD-V44 的完整服务以释放显存，保留其离线基线：
`/home/project/vllm_fastllm/test/distributed/results/20261128T033907Z_pd_generation_536f636f/reference.json`。
沿用该基线保存的 Prompt Token ID，不重录基线、不增加并行矩阵。

**启动与实现边界**：P/D 服务均保留四卡可见以供 CUDA IPC 访问，分别把物理
0、1 和 2、3 排在可见列表前两位；正式 EP 规划仅选前两卡加载模型。
P/D 各自独立 EP 组，复用 C++ 调度、组轮次协调、配对及交接，CUDA 计算/IPC；
Python 仅用于正式 CLI/HTTP 接入、后台编排与证据核查，不改功能执行流程。

**通过标准**：复用 `generation` 的 15 个 exact 用例（21 个请求）；同配置
离线对照全部 PASS、退出码 0。另列 1 个运行核查对象，确认 P/D 两个 Attention
副本均承接请求，pair 与实际 UUID、共享 EP 组成员对应；D 两个 rank 均有 Eager
Decode 增量，Graph/Prefix 关闭；请求无错误、P Prefill 完成且源占用解除，
D 接收完成且生成后占用解除，D 本轮真实拉取的批数及字节数增加。
按角色判断阶段完成，不要求 pull 源端产生目标传输完成事件；不把 D 的
`prefill_done` 当作独立 Prefill 计算验收。核查等待异步清理完成后再判断释放。

**命令交付**：独立目录后台运行，保存启动命令、PID、服务及模型日志、完整
前后证据、最终退出码与 Markdown/CSV/JSON/XLSX；测试结束后保留 P/D 及
pull Router 供后续使用。仅静态语法检查与 Review，未本地编译或执行 GPU；
当前验收状态见主表。本项不替代 push、回传、前缀一致性或性能验收。

</details>

<a id="pd-v46"></a>

<details>
<summary>PD-V46｜第 7 步：Attention DP2/EP2→Attention DP2/EP2 push、Eager、Prefix 关闭</summary>

**服务器验收证据（2026-11-28，用户回传）**：15/15 exact 用例全部 PASS，覆盖首 Token、
流式/非流式、固定种子、并发 2/4 及三轮完整历史请求；生成与总流程退出码均为 0，
`attention_ep2_push_runtime` 核查 PASS。两端两个 Attention 副本的本轮请求数均为
[10,11]；P 的 Eager Decode 增量为 [0,0]，D 为 [80,81]；P 实际推送增加
504 批、1271660544 字节。按回传核查报告，双副本执行、配对、EP 组/服务身份稳定、
交接完成及占用解除均通过。仅切换 8000 Router 为 push，P、D 模型服务未重启。

- 总流程目录：`test/distributed/results/20261128T040931Z_pd_ep2_push_70e211c6/`。
- 生成目录：`test/distributed/results/20261128T040938Z_pd_generation_fcf4980d/`。
- 离线基线：PD-V44 的 `20261128T033907Z_pd_generation_536f636f/reference.json`。

结论来自用户服务器结果，本地未编译、未代跑 GPU。验收限本项既定 push 配置；
多轮用例提供完整历史，未启用回传，不代表历史 KV 回传复用、Attention 前缀一致性、
完整批次不变性或性能已通过。Router 日志中的 Transformers 无 PyTorch/TensorFlow/Flax
提示未导致本轮失败；本轮模型推理由 FT 原生后端执行。当前状态及下一步统一见主表。

**约定范围（2026-11-28）**：复用 PD-V45 的 P=[0,1]、D=[2,3]，两端各自独立
Attention DP2/EP2 组、Attention TP1、内部 `load`，连续 KV、Eager、Prefix/回传关闭。
复用 PD-V44 离线基线 `20261128T033907Z_pd_generation_536f636f/reference.json`
及其中的 Prompt Token ID；只把现有 8000 Router 从 pull 切为 push，不重启模型服务。

**通过标准**：正式生成入口的 15 个 exact 用例全部 PASS、退出码 0；另列 1 个运行核查，
确认两端均有 21 个新请求、两个 Attention 副本均执行，交接编号、请求与配对一致，
配对 UUID 与实际 GPU 对应；EP 组成员和服务启动身份不变。D 两个副本均有 Eager
Decode 增量，P 不执行 Decode，Graph/Prefix 保持关闭；等待本轮交接完成和占用解除，
核对 P 端本轮实际推送批数、字节数增量，不用 D 的 `prefill_done` 判断生成是否通过。

**实现与命令边界**：C++ 负责正式调度、配对、交接及生命周期，CUDA 负责模型计算和
IPC 数据搬运；Python 仅做 CLI/HTTP 适配、后台编排和证据检查。Router 切换前核查
端口监听 PID、进程启动身份、命令与在途请求，不使用不可用的 `pidfd_open`，不停止 P/D。
独立后台目录保存命令、PID、前后证据、生成报告位置、运行核查及最终退出码；报告输出
Markdown/CSV/JSON/XLSX。命令交付前完成 Review 与静态语法检查；服务器结果由用户回传，未本地编译或运行 GPU。
该项不覆盖新 pull 改造方案、Graph/Prefix 开启、回传、多并发批次不变性或性能验收。

</details>

<a id="pd-v47"></a>

<details>
<summary>PD-V47｜第 7 步准备：Attention DP2/EP2、Graph 开启、Prefix 关闭的非 PD 基线</summary>

**验收证据（2026-11-28，用户服务器回传）**：

- 总流程：`test/distributed/results/20261128T050046Z_pd_ep2_graph_reference_84b0cd0d/`，
  `exit_code=0`，`attention_ep2_graph_reference_runtime=PASS`。
- 录制目录：`test/distributed/results/20261128T051751Z_pd_generation_389a6f00/`，
  15/15 录制用例 PASS、生成退出码 0；保存 `reference.json`，后续按同配置进行 PD 对照。
- 两个 EP rank 均有真实 Graph 捕获增量 1、回放增量 140；
  `archive_complete=true`、`p_unchanged=true`、`passed=true`。
- 仅重启 8001 对照 Router 后，登记只剩健康的 `full_ep2_graph`，启动编号与 8300
  一致，原后台流程继续并完成。恢复目录为
  `20261128T051745Z_router_recover_5ebb55da/`，结果查看日志为
  `20261128T051857Z_status_e67b537d.log`，均位于上述总流程目录内。
- 本项只验收非 PD Graph 基线、双 rank 执行及归档；不代表 PD Graph exact 对照，
  也不代表 Router 更名清理缺陷已修复，PD-34 保留待修复。结果来自用户服务器，
  本地未编译或复跑模型。

**首次执行记录（2026-11-28，用户回传）**：
`test/distributed/results/20261128T042213Z_pd_ep2_graph_reference_977b8adb/`
的总退出码为 1，运行核查报 `D GPU 映射不是物理 2、3；未停止服务`。
失败位于停止服务之前，尚未录制基线。原因是交付命令直接比较
`CUDA_VISIBLE_DEVICES` 前两个字符串是否为 `2`、`3`；合法的 UUID 选择器也会
被该检查拒绝。服务器实际选择器尚未回传，此报错不能证明物理 GPU 分配错误。
修正命令在继承 D 环境的独立进程查询 CUDA UUID，结合 D 的 rank/device 证据与
`nvidia-smi` 的 UUID/卡号表核对实际分配；仅实际对应物理 2、3 才继续。
保留原脚本和失败报告，以新目录重跑相同范围；该修正不涉及功能代码或重新编译。

**历史重跑进度（2026-11-28，定位前用户回传）**：
`test/distributed/results/20261128T050046Z_pd_ep2_graph_reference_84b0cd0d/`
已通过 UUID 核对，D rank 0/1 分别对应物理 GPU 2/3；已停止旧 D（PID 5965），
启动完整 Graph 服务，P 和 PD Router 保留。当时回传日志未出现基线录制目录或退出码。
等待循环每 5 秒检查完整服务、对照 Router 及原生配置，最长 1800 秒；此前脚本只保存
最后异常而未打印中间原因，单凭该日志无法区分加载、Router 旧登记或配置核查失败。
当时仅安排采集健康响应、原生日志及就绪状态，未据此判定 GPU/Graph 失败或验收通过。

**就绪等待定位（2026-11-28，用户诊断回传）**：同一重跑目录下
`20261128T051236Z_diagnose_6220c397/` 显示 8300 完整服务 PID 7804 已健康，
实例 `full_ep2_graph`、启动编号 `8fa2392044f64050a64775de75373e41`，两个原生 rank
均 ready，Graph enabled=true、Prefix=false，尚无生成请求。8001 对照 Router
却同时登记 `full_ep2`（旧 boot、不健康）及 `full_ep2_graph`（当前 boot、健康），
两者均指向 8300。基线部署核查逐条校验 full 服务，旧记录与当前服务身份不符，
因此反复等待；不能把这段等待解释为仍在加载模型或 Graph 执行失败。
本轮提供仅重启 8001 的恢复命令，不停止完整服务、P 或 PD Router，不放宽身份校验。
若原后台编排尚未超时，登记恢复后可继续；若已超时，保留其失败结果，再单独恢复
录制，不能直接重跑包含停止 D/启动完整服务的旧脚本。登记清理缺陷单列 PD-34。

**约定范围（2026-11-28）**：继 PD-V46 后，保留 GPU 0、1 的 P 和现有 PD Router，
核查空闲、配置及进程身份后仅停止 8200 D，等待其原生 worker 退出。在 GPU 2、3
启动 8300 完整服务：Attention DP2/EP2、Attention TP1、内部 load、连续 KV、Graph 开启、
Prefix/回传关闭，不启用 batch_invariant 实验选项。复用兼容的 8001 对照 Router；
缺少时启动该 Router。沿用 PD-V44 的 Prompt Token ID，保持其余生成配置一致。

**通过标准**：15 个正式完整服务录制用例全部 PASS、退出码 0；21 个请求的输入、
输出及配置归档完整，报告摘要匹配。另列 1 个运行核查，确认两个 EP rank 均有实际
Graph 捕获和回放增量、组成员及服务启动身份稳定，P 的身份、原生状态及请求保持不变。
总流程和生成流程均成功后才记录本基线验收，不以录制成功代替 PD exact 对照。

**实现与命令边界**：C++ 负责服务调度及 EP 协调，CUDA 负责模型计算与 Graph；
Python 负责启动适配、后台录制和证据汇总。命令按参数构造新服务，不依赖对旧脚本文本
进行替换，不使用 pidfd_open；不停止 P 或 PD Router，不修改功能实现。
独立目录保存完整命令、PID、stdout/stderr、最终退出码、前后原生证据、归档位置及
Markdown/CSV/JSON/XLSX 报告。交付前进行静态 Review 与语法检查；未本地编译或运行 GPU。
当前状态统一见主表；服务器验收证据见本节开头，历史失败及恢复过程保留。

</details>

<a id="pd-v48"></a>

<details>
<summary>PD-V48｜第 7 步：Attention DP2/EP2 pull，D Graph 开启、Prefix 关闭</summary>

**重试验收证据（2026-11-28，用户服务器回传，非本地运行）**：

- 编排目录：`test/distributed/results/20261128T064956Z_pd_ep2_graph_pull_e8966b64`。
- 生成目录：`test/distributed/results/20261128T065306Z_pd_generation_f8495289`。
- 15 个正式入口用例全部 exact PASS，生成退出码 0；
  `attention_ep2_graph_pull_runtime` PASS，总退出码 0。
- P、D 两端各副本请求数均为 `[11,10]`；P 的 Graph 捕获、回放与 Eager Decode
  增量均为 `[0,0]`；D 双 rank 的 Graph 捕获增量为 `[1,1]`、回放增量为
  `[160,160]`，Eager Decode 增量为 `[0,0]`。
- D 端拉取增量为 504 批、1271660544 字节；运行核查报告 `passed: true`，
  约定的配对、双副本执行、完成及占用解除核查通过。
- 结论限于本项已约定的 pull / D Graph / Prefix 关闭组合；下一项验证同配置 push，
  不重录基线、不重启模型服务。此前编排失败证据保持原样，当前状态统一见主表。

**首次执行证据（2026-11-28，用户服务器回传）**：
`20261128T053142Z_pd_ep2_graph_pull_ba980dc8` 总退出码 1，
`attention_ep2_graph_pull_runtime` 报 `RuntimeError: 无法识别 8000 监听 PID`。
日志停在“停止 router，PID 7171；P 保持运行”，未进入完整服务切换或生成测试。
此结果保留为编排失败，不归因于 Graph、KV 传输或输出差异；PD-V47 的已验收基线不受影响。
当前只有异常信息，未取得当时 `ss` 原文和调用栈；不能断言 Router 一定已退出或端口一定空闲。

**恢复命令修正**：区分端口是否仍有监听与能否取得 PID；查询有监听但无 PID 时限时重查，
仍无法识别则非零退出并保留原始查询输出。发送停止信号前继续核对端口归属、启动身份及命令；
发送后等待原进程、相关 worker 和监听全部消失，不立即要求取得 PID，也不把“无 PID”当空闲。
重试先核对 P/完整服务与失败前证据一致、8200 空闲；8000 确认空闲时使用已保存的正式 Router
命令与现有认证恢复，再继续原 PD-V48 流程。未知占用不强杀、不绕过，原目录不覆盖，
重试目录保存脚本来源、摘要和逐次监听记录。仅调整 Python 编排；未改推理、Graph 或 KV 后端。
恢复命令交付前本地仅进行 Review、Python/Bash 语法检查，未编译或运行原生/GPU 测试；
服务器后续重试结果见本节开头。

**约定范围（2026-11-28）**：P 继续使用物理 GPU 0、1，Attention DP2/EP2、
Attention TP1、内部 load、Eager；停止物理 GPU 2、3 上的完整基线服务，使用原配置
启动 Graph D。两端 Prefix 与回传关闭；8000 PD Router 改为 pull，8001 对照 Router
不参与本轮离线对照，不重复加载完整服务。使用 PD-V47 已通过的
`20261128T051751Z_pd_generation_389a6f00/reference.json` 及其中的 Prompt Token ID。

**通过标准**：15 个正式入口 exact 用例全部 PASS、退出码 0；另列 1 个运行核查，
确认 P/D 各 21 个新请求、两个 Attention 副本均执行，配对及实际 GPU UUID 对应，
服务启动身份与 EP 组成员稳定；D 两个 rank 均有真实 Graph 捕获和回放增量，P 不进行
Decode；等待本轮交接完成及占用解除，确认 D 端实际拉取批数、字节数有增量。
生成与运行核查分别保存报告，两者通过才验收本项。

**实现与命令边界**：C++ 负责调度、EP 协调、交接及生命周期，CUDA 负责模型计算、
Graph 和 IPC；Python 负责启动适配、后台编排及证据汇总。命令仅复用已通过基线脚本
中的查询/校验助手，不执行原脚本主流程、不做字符串替换；复制助手源文件并保存摘要。
切换前核查服务配置、端口 PID、进程启动身份、空闲状态和 GPU UUID 映射；不依赖
pidfd_open，不强杀；保留 P，重启 8000 Router 清理本轮旧登记，但不据此宣称 PD-34 修复。
等待服务时保存并定期显示失败原因，超时及任何用例失败返回非零，保留原始证据。
独立后台目录保存命令、PID、stdout/stderr、最终退出码、前后证据及 Markdown/CSV/JSON/XLSX
报告；本地只做静态 Review 和语法检查，未编译或运行 GPU。本项不覆盖待讨论的统一 pull
改造、Prefix 开启、回传复用或性能；当前状态统一见主表。

</details>

<a id="pd-v49"></a>

<details>
<summary>PD-V49｜第 7 步：Attention DP2/EP2 push，D Graph 开启、Prefix 关闭</summary>

**验收证据（2026-11-28，用户服务器回传，非本地运行）**：

- 编排目录：`test/distributed/results/20261128T070505Z_pd_ep2_graph_push_1df4e90b`。
- 生成目录：`test/distributed/results/20261128T070510Z_pd_generation_22d7551e`。
- 15 个正式入口用例全部 exact PASS，生成退出码 0；
  `attention_ep2_graph_push_runtime` PASS，总退出码 0。
- P、D 两端副本请求数均为 `[10,11]`；P 的 Graph 捕获总数、捕获/回放增量及
  Eager Decode 增量均为 `[0,0]`。
- D 双 rank 的 Graph 捕获总数为 `[1,1]`，本轮捕获增量为 `[0,0]`，回放增量为
  `[161,161]`，Eager Decode 增量为 `[0,0]`。本轮复用已有 Graph，未新增捕获符合约定。
- P 端推送增量为 504 批、1271660544 字节；运行核查报告 `passed: true`，
  约定的双副本、配对、交接完成及占用解除检查通过。

结论限本项 Attention DP2/EP2、load、push / D Graph / Prefix 关闭组合，当前状态统一
见主表。多轮用例提供完整历史，未启用回传；不代表 Prefix 开启、历史 KV 回传复用、
完整批次不变性或性能已验收。Router 的 Transformers 后端提示未导致本轮失败。

**约定范围（2026-11-28）**：承接 PD-V48 已通过的部署：P 使用物理 GPU 0、1，
D 使用物理 GPU 2、3，两端 Attention DP2/EP2、Attention TP1、内部 load；
P 为 Eager，D 开启 Graph，两端 Prefix 与回传关闭。保留 P/D，仅将 8000 Router
从 pull 切换为 push；8001 不参与离线对照。复用 PD-V47 的
`20261128T051751Z_pd_generation_389a6f00/reference.json`，不重录基线。

**通过标准**：15 个正式入口 exact 用例全部 PASS、生成退出码 0；另列 1 个
`attention_ep2_graph_push_runtime` 用例，核查两端各 21 个新请求、两个副本均执行、
配对及物理 GPU UUID 对应、服务启动身份/配置与 EP 组成员稳定、交接完成及占用解除。
P 不进行 Decode；D 两个 rank 均有 Graph 回放增量且不回退 Eager。
已存在的 Graph 可复用，捕获总数应大于 0，捕获增量允许为 0，不要求每轮重新捕获。
实际 push 批数、字节数取 P 端本轮增量，均须大于 0。生成与运行核查分别保存报告，
两者均通过才验收本项。

**命令与实现边界**：C++ 负责调度、EP 协调、交接和生命周期；CUDA 负责模型、Graph
及 IPC；Python 负责后台编排、查询正式证据与报告。命令只加载 PD-V48 归档的查询助手，
不执行旧主流程、不做旧脚本文本替换。认证从运行中的 Router 恢复，不输出密钥。
切换前核对旧运行成功、离线基线完整、P/D 空闲及身份/配置未变；停止 Router 前核对
监听 PID、命令与启动时间，停止后等待原进程和端口监听均消失。有监听无 PID 时限时
重查，不能视为空闲；不依赖 pidfd_open、不强杀。保留原目录，另建独立运行目录，
保存命令、PID、stdout/stderr、退出码、前后证据及 Markdown/CSV/JSON/XLSX 报告。

本地仅进行静态 Review、Python/Bash 语法检查，未编译、未运行原生/GPU 测试；
当前状态统一见主表。本项不覆盖 Prefix 开启、回传、统一 pull 改造或性能验收。

</details>

<a id="pd-v50"></a>

<details>
<summary>PD-V50｜第 7 步准备：Attention DP2/EP2 Graph+Prefix 非 PD 基线</summary>

**复验通过证据（2026-11-28，用户服务器回传，非本地运行）**：

- 编排目录：`test/distributed/results/20261128T073114Z_pd_ep2_prefix_reference_c89175b5`。
- 生成目录：`test/distributed/results/20261128T073421Z_pd_generation_4314e258`；
  15 个基线录制用例全部 PASS、退出码 0，`reference.json` 归档完整。
- `attention_ep2_prefix_reference_runtime` PASS，总退出码 0；双 rank 的 Graph
  捕获均增加 1、回放均增加 140，Eager Decode 增量均为 0。
- 前缀命中增量分别为 9、7，复用 Token 增量分别为 2190、1674；
  `archive_complete`、`p_unchanged`、`pd_router_unchanged`、`passed` 均为 true。
- 前置核查允许 D 旧记录减少 21 条，均已释放且无错误；P/D 其他字段差异为空，
  两端 `deployment_check.json` 均通过。此为修正命令的复验结果，不改写首次失败现场。

本项限非 PD 基线与实际 Graph/前缀复用及归档核查；不替代后续 PD exact 对照，
也不关闭已有 Attention DP/EP 前缀一致性问题。当前状态统一见主表。

**首次编排失败（2026-11-28，用户服务器回传）**：

- 目录：`test/distributed/results/20261128T072227Z_pd_ep2_prefix_reference_52106785`。
- `attention_ep2_prefix_reference_runtime` FAIL，总退出码 1，原因为
  `RuntimeError: p 与上轮结束状态不同；未切换服务`。
- 失败发生在停止服务和启动生成之前，不是 Graph/Prefix 模型生成的失败证据。
  原命令将当前整份证据与 PD-V49 结束快照直接比较；服务会定期清理已经释放、满足
  过期条件的请求记录，整份快照相等不是合理的跨轮次前提。首次失败当时缺少字段差异证据，
  不能追认具体原因；后续修正命令的记录清理与其余字段核查证据见本节开头。

**编排修正**：前置快照比较及末尾 P 保持不变检查，都按请求/交接编号对齐历史记录；
仅允许旧记录在已释放且无错误时消失，新增记录、已有记录内容变化或未释放记录消失
继续拒绝。前置比较仍严格核对其余身份、配置、设备、组成员、健康、计数和资源状态。
保存每端的记录增删检查及其他变化字段，原失败报告不改写；独立目录后台复验。
只修正测试编排的两处比较，不改 C++/CUDA 功能或既定验收标准；本地仅静态检查，
未编译、未运行 GPU。

**约定范围（2026-11-28）**：承接 PD-V49 已通过的部署，停止物理 GPU 2、3 上的 D，
替换为同模型 Attention DP2/EP2、Attention TP1、内部 load 的完整服务；Graph 与 Prefix
均开启，回传和批次不变性开关保持关闭。物理 GPU 0、1 上的 P 及 8000 PD Router 保持
运行；重新启动 8001 对照 Router，避免旧实例登记干扰本次录制。

沿用 PD-V47 归档中的 Prompt Token ID 和生成参数，执行 15 个正式完整服务录制用例
（共 21 个请求），保存输出及配置；另列 `attention_ep2_prefix_reference_runtime`
核查双 rank 的 Graph 捕获/回放、前缀命中与复用 Token 增量，以及请求释放、归档完整性
和 P/PD Router 保持不变。生成与运行核查均返回 0，才验收本项。

**实现边界与执行**：C++ 负责调度和 EP 协调，CUDA 负责模型计算、Graph 与前缀缓存；
Python 仅负责服务切换、正式入口录制和证据核查。切换前检查旧运行成功、身份、配置、
空闲状态，并按 UUID 核实 D 的物理 GPU；停止时核对监听 PID、启动时间和命令，等待
原进程、worker 与端口全部释放，不依赖 pidfd_open。认证从现有进程恢复，不输出密钥。
只加载归档查询助手的函数定义，不执行旧测试主流程或对旧脚本做文本替换。

测试后台运行，新建独立目录保存命令、PID、stdout/stderr、退出码、前后证据和
Markdown/CSV/JSON/XLSX 报告；本地只做静态 Review、Python/Bash 语法检查，未编译。
本项录制成功不代表 PD exact 已通过，也不关闭已有 Attention DP/EP 前缀一致性问题；
对应 PD pull/push、其他执行配置及性能分别验收。当前状态统一见主表。

</details>

<a id="pd-v51"></a>

<details>
<summary>PD-V51｜第 7 步：Attention DP2/EP2 pull，P Eager / D Graph、双端 Prefix 开启</summary>

**验收证据（2026-11-28，用户服务器回传，非本地运行）**：

- 编排目录：`test/distributed/results/20261128T074703Z_pd_ep2_prefix_pull_cce92abb`。
- 生成目录：`test/distributed/results/20261128T075016Z_pd_generation_6c75361e`。
- 15 个正式入口用例全部 exact PASS，生成退出码 0；
  `attention_ep2_prefix_pull_runtime` PASS，总退出码 0。
- P、D 两端副本请求数均为 `[11,10]`；P 两个 rank 的 Graph 捕获/回放及 Eager
  Decode 增量均为 0。P 前缀命中增量为 `[9,6]`，原生复用 Token 增量为 `[2190,1163]`；
  本轮请求级 `local_reused` 分别为 `[2045,1023]`，与原生计数分别保留、不重复加总。
- D 两个 rank 的 Graph 捕获均增加 1、回放均增加 161，Eager Decode 增量为 0；
  D 的本地前缀命中/复用计数均为 0，符合本项不强制要求 D 本地命中的约定。
- D 本轮拉取 504 批、1271660544 字节；运行核查 `passed: true`，双副本、配对、
  阶段完成及占用解除核查通过。

结论限本配置的 PD 生成与运行核查；不覆盖同配置 push、回传或性能，不关闭已有
Attention DP/EP 前缀一致性问题。当前状态统一见主表。

**约定范围（2026-11-28）**：P 使用物理 GPU 0、1，D 使用物理 GPU 2、3；
两端 Attention DP2/EP2、Attention TP1、内部 load。重启 P 开启 Prefix，P 保持 Eager；
停止 GPU 2、3 的完整基线服务，改启相同 Graph+Prefix 配置的 D；8000 Router 切为 pull。
使用 PD-V50 已通过的 `20261128T073421Z_pd_generation_4314e258/reference.json`
及其 Prompt Token ID，不重录基线，8001 对照 Router 不参与离线对照。

**通过标准**：15 个正式入口 exact 用例全部 PASS、生成退出码 0；另列 1 个
`attention_ep2_prefix_pull_runtime` 核查两端各 21 个新请求、两个 Attention 副本均执行、
配对与实际 GPU UUID 对应、身份/配置/EP 组成员稳定，以及本轮阶段完成、占用解除。
P 不进行 Decode；两个 P 副本分别有原生复用 Token 增量或本轮请求 `local_reused`
正值，证明确实命中前缀；两类计数分别保留，不要求重复累加。D 双 rank 开启 Graph
和 Prefix，Graph 捕获总数及本轮回放增量大于 0，Eager Decode 增量为 0；D 不强制
要求本地前缀命中。D 端实际拉取批数和字节增量均大于 0。生成与运行核查均通过才验收。

**执行与实现边界**：C++ 负责调度/EP 协调、缓存及交接生命周期，CUDA 负责模型、Graph
和 IPC；Python 仅后台编排、调用正式测试入口与保存证据。复制并核对已通过脚本的查询
助手函数，不执行旧测试主流程，不使用易失配的脚本文本替换。服务切换前恢复认证、
核对配置/空闲/启动身份，并按 UUID 核实物理 GPU；仅允许已释放且无错误的历史记录
正常消失，其余字段变化继续拒绝并保存差异。停止服务时核对 PID、命令、启动时间，
等待原进程、worker 及监听全部退出，不依赖 pidfd_open、不强杀。

后台独立目录保存命令、PID、stdout/stderr、退出码、前后证据和 Markdown/CSV/JSON/XLSX
报告；所有 FAIL 保留并返回非零。本地仅静态 Review 和 Python/Bash 语法检查，未编译或
运行原生/GPU 测试。本项不实施待讨论的统一 pull 改造，不覆盖回传、性能或已有前缀
一致性问题的整体修复；当前状态统一见主表。

</details>

<a id="pd-v52"></a>

<details>
<summary>PD-V52｜第 7 步：Attention DP2/EP2 push，P Eager / D Graph、双端 Prefix 开启</summary>

**验收证据（2026-11-28，用户服务器回传，非本地运行）**：

- 编排目录：`test/distributed/results/20261128T080152Z_pd_ep2_prefix_push_36d92e16`。
- 生成目录：`test/distributed/results/20261128T080158Z_pd_generation_eee99220`。
- 15 个正式入口用例全部 exact PASS，生成退出码 0；
  `attention_ep2_prefix_push_runtime` PASS，总退出码 0。
- P/D 两端副本请求数均为 `[10,11]`。P 原生前缀命中增量 `[7,8]`、复用 Token
  增量 `[2182,2199]`；本轮请求级 `local_reused` 各为 1534，两类计数分别保留。
- P 两个 rank 的 Graph 捕获/回放及 Eager Decode 增量均为 0；D 各复用 1 次已有
  捕获，新增捕获为 0、回放各增加 161、Eager Decode 增量为 0。D 本地前缀命中
  和复用增量为 0，符合本项不强制要求 D 本地命中的约定。
- P 本轮推送 504 批、1271660544 字节；配对、完成释放与实际执行核查通过，
  `services_unchanged: true`、`passed: true`。

结论仅覆盖本配置的生成与运行核查，不覆盖 Eager/Prefix、回传或性能，不关闭已有
Attention DP/EP 前缀一致性问题；当前状态统一见主表。

**约定范围（2026-11-28）**：承接 PD-V51 已通过部署，P 使用物理 GPU 0、1，
D 使用物理 GPU 2、3；两端 Attention DP2/EP2、Attention TP1、内部 load、Prefix 开启。
P 保持 Eager，D 保持 Graph；回传及批次不变性开关关闭。P/D 模型服务不重启，
仅将 8000 Router 从 pull 切为 push，复用 PD-V50 已录制的
`20261128T073421Z_pd_generation_4314e258/reference.json`，不重复录制基线。

**通过标准**：15 个正式入口 exact 用例全部 PASS、生成退出码 0；另列 1 个
`attention_ep2_prefix_push_runtime` 核查两端各 21 个新请求、双副本均执行、配对与
物理 GPU UUID 对应、服务身份/配置与 EP 组稳定、本轮阶段完成及占用解除。P 双副本
分别有原生复用 Token 增量或请求级 `local_reused` 正值；P 不进行 Decode。D 两个
rank 均有 Graph 回放增量、不回退 Eager；允许复用已有 Graph，捕获总数大于 0，
不要求新增捕获。D Prefix 配置开启，不强制其本地命中。P 端本轮实际 push 批数与
字节增量均大于 0；确认 P/D 服务进程保持不变。生成与运行核查均通过才验收。

**实现与执行边界**：C++ 负责调度/EP 协调、前缀缓存和交接生命周期；CUDA 负责
模型、Graph 和 IPC；Python 仅负责后台编排、正式入口调用与证据核查。只加载上轮
归档的查询/校验函数，不执行旧主流程、不替换旧脚本文本。切换前按 UUID 核对物理
GPU，并核对基线、认证、配置、空闲状态；仅允许已释放且无错误的历史记录正常消失。
只对已核对身份的 8000 Router 发送停止信号，等待原 PID 与端口释放，不依赖 pidfd_open。
后台独立目录保存命令、PID、stdout/stderr、退出码、差异及前后证据，报告含
Markdown/CSV/JSON/XLSX；失败保留并非零退出。

本地仅静态 Review、Python/Bash 语法与助手契约检查，未编译、未运行原生/GPU 测试。
本项不扩展并行矩阵、不实施统一 pull 改造、不覆盖回传、压力或性能；当前状态统一见主表。

</details>

<a id="pd-v53"></a>

<details>
<summary>PD-V53｜第 7 步准备：Attention DP2/EP2 Eager+Prefix 非 PD 基线</summary>

**验收证据（用户服务器回传，2026-11-28）**：15/15 基线录制用例 PASS，生成与
总退出码均为 0；双 rank 的 Eager Decode 各增加 70，Graph 捕获/回放增量均为 0，
前缀命中增加 [9,7]、复用 Token 增加 [2190,1674]。归档完整、P/PD Router 保持
不变及运行核查全部通过。记录为本项验收成功；本地未代跑，不扩展为 PD exact 验收。

- 编排目录：`test/distributed/results/20261128T081458Z_pd_ep2_eager_prefix_reference_14a00f8f`。
- 基线录制目录：`test/distributed/results/20261128T081706Z_pd_generation_9a2de23d`。
- 后续对照使用该录制目录的 `reference.json`；对应 `runtime_check.json`、
  `summary.md`、`reference.path` 由用户回传确认。

**约定范围（2026-11-28）**：承接 PD-V52 已通过部署，保留物理 GPU 0、1 上的 P
以及 8000 push Router。停止物理 GPU 2、3 上的 D，在同一对 GPU 启动完整服务：
Attention DP2/EP2、Attention TP1、内部 load、Graph 关闭、Prefix 开启，回传及批次
不变性开关关闭；重新建立 8001 对照 Router，避免残留旧实例登记。
沿用 PD-V50 保存的 Prompt Token ID，录制新的完整请求/响应离线基线，供后续
Eager/Prefix pull、push 使用，不拿 Graph 基线直接代替 Eager 配置。

**通过标准**：原有 15 个正式入口录制用例全部 PASS、退出码 0，保存 21 个请求
与响应，归档配置、完整标记及报告摘要一致；另列 1 个
`attention_ep2_eager_prefix_reference_runtime` 核查双 rank 的 Eager Decode 增量及
前缀命中/复用 Token 增量均为正，Graph 关闭且捕获/回放为 0；配置、启动身份、EP 组
稳定，请求释放完毕，P/PD Router 保持不变。基线录制通过不代表 PD exact 对照通过，
也不关闭已有前缀一致性问题。

**实现和执行边界**：C++ 负责调度/EP 协调与前缀缓存；CUDA 执行模型 Eager 路径；
Python 仅进行后台编排、正式入口调用与证据核查。复用归档查询/校验函数，不执行旧
测试主流程，不替换旧脚本文本；按 UUID 核对物理 GPU，按 PID/启动时间/命令核对
待停止服务，等待 worker 与端口释放；认证从已确认服务恢复且不打印。仅允许已释放
且无错误的历史记录正常消失，其余变化仍失败并记录字段。每次使用独立结果目录，
保存命令、PID、stdout/stderr、最终退出码及 Markdown/CSV/JSON/XLSX 报告。
本地只做静态 Review、Python/Bash 语法与助手契约检查，未编译、未运行原生/GPU 测试。
当前状态统一见主表。

</details>

<a id="pd-v54"></a>

<details>
<summary>PD-V54｜第 7 步并行组合：Attention DP2/EP2 pull、双端 Eager+Prefix</summary>

**验收证据（用户服务器回传，2026-11-28）**：15/15 exact PASS，生成与总退出码
均为 0，`attention_ep2_eager_prefix_pull_runtime` PASS。P/D 两端副本请求数均为
[11,10]；P 前缀命中增量 [9,7]、原生复用 Token 增量 [2710,2182]，请求级
`local_reused` 分别为 [2045,1534]，两类复用统计不相加。D 的 Eager Decode
增量 [81,80]；两端 Graph 捕获/回放增量均为 0。D 本轮拉取 504 批、1271660544
字节；配对、释放、配置及 P 不重启核查通过。按约定范围验收成功，本地未代跑。

- 编排目录：`test/distributed/results/20261128T082651Z_pd_ep2_eager_prefix_pull_294f18f1`。
- 生成对照目录：`test/distributed/results/20261128T083001Z_pd_generation_900a6b45`。
- 证据来源：用户上传的两份汇总、退出码及 `runtime_check.json`；本项不关闭
  既有 Attention 前缀一致性问题，也不代表 D→P 回传复用通过。

**约定范围（2026-11-28）**：承接 PD-V53 已通过基线，保留物理 GPU 0、1 上
的 P；停止 8300 完整服务和 8000 push Router，在物理 GPU 2、3 启动 D，8000
改为 pull。两端均为 Attention DP2/EP2、Attention TP1、内部 load、Graph 关闭、
Prefix 开启，回传及批次不变性开关关闭；使用 PD-V53 保存的请求、采样参数与
离线响应，不重录基线、不修改 pull 功能实现。

**通过标准**：原有 15 个正式入口用例全部 exact PASS、生成退出码 0；另列 1 个
`attention_ep2_eager_prefix_pull_runtime` 核查两端双副本均实际承接请求，21 次
请求的 P/D 配对、物理 GPU UUID、完成状态、占用释放和无错误；P 每副本有实际
前缀复用，D 每副本有 Eager Decode 增量，两端 Graph 捕获/回放为 0；D 本轮
拉取批次/字节增量为正，配置、EP 组和启动身份稳定，P 进程不重启。D 不要求
独立命中本地前缀；D 的完成依据为 `completed`，不把 P 的 `prefill_done` 强套给 D。

**实现和执行边界**：C++ 负责调度、EP 协调、前缀复用和资源管理，CUDA 负责
模型 Eager 计算及 IPC 传输；Python 仅用于后台编排、正式入口调用和证据核查。
复用已归档的查询/进程管理函数，不运行旧主流程、不替换旧脚本文本；从已确认
服务恢复认证且不打印，先核验身份、GPU 与基线，再停止服务并等待端口/worker
释放。允许已释放且无错误的历史请求记录正常消失，不容许其他状态变化。
本地仅静态 Review、Python/Bash 语法及助手依赖检查，未编译、未运行原生/GPU。
每次后台运行生成独立目录、完整命令、PID、日志、退出码和 Markdown/CSV/JSON/XLSX
报告。通过本项不代表 push、回传、其他并行组合或既有前缀一致性问题通过。
当前状态统一见主表。

</details>

<a id="pd-v55"></a>

<details>
<summary>PD-V55｜第 7 步并行组合：Attention DP2/EP2 push、双端 Eager+Prefix</summary>

**约定范围（2026-11-28）**：承接 PD-V54 已通过部署，两端 Attention DP2/EP2、
Attention TP1、内部 load、Graph 关闭、Prefix 开启，回传及批次不变性开关关闭。
P 使用物理 GPU 0、1，D 使用物理 GPU 2、3，模型服务保持运行；仅重启 8000
Router，从 pull 切换为 push。继续使用 PD-V53 的 Eager/Prefix 非 PD 离线基线。

**通过标准**：原有 15 个正式入口生成用例全部 exact PASS、生成退出码 0；另列
1 个 `attention_ep2_eager_prefix_push_runtime` 核查两端双副本均承接本轮请求，
21 次请求配对一致、设备 UUID 正确、阶段完成且释放无错误；P 每副本有实际前缀
复用，D 每副本 Eager Decode 增量为正，两端 Graph 关闭且捕获/回放为 0；P 本轮
推送批次与字节增量均为正，P/D 配置、进程启动身份及 EP 组不变。D 的完成依据
为 `completed`，不要求其本地前缀命中或 `prefill_done`。生成和运行核查分别报告，
任一功能核查失败返回非零，保留原始证据。

**实现和执行边界**：C++ 负责调度、EP 协调、前缀复用和资源管理，CUDA 执行
Eager 模型计算及 IPC 推送，Python 仅用于后台编排、正式入口调用与证据核查。
复用已归档助手，不运行旧主流程、不改写旧结果；认证从确认过的服务恢复且不打印，
按 UUID/进程身份核验，只停止已确认的 Router 并等待端口释放；允许已释放无错误
的历史请求记录正常消失，其他状态变化仍失败。新建独立后台目录，保存命令、PID、
日志、退出码及 Markdown/CSV/JSON/XLSX 报告。命令已静态 Review、Python/Bash
语法与助手契约检查，本地未编译、未运行 GPU。当前状态统一见主表；本项通过仅完成
Attention DP2/EP2 同布局基础矩阵，不扩展为第 7 步所有并行组合通过。

**服务器证据（用户回传，2026-11-28）**：

- 编排目录：`test/distributed/results/20261128T083807Z_pd_ep2_eager_prefix_push_29865bda`。
- 生成目录：`test/distributed/results/20261128T083812Z_pd_generation_13df17b2`。
- 15/15 正式入口生成用例全部 exact PASS，生成与总退出码均为 0；
  `attention_ep2_eager_prefix_push_runtime` 核查 PASS。
- P/D 本轮请求数均为 `[10,11]`；P 每副本前缀命中增量为 `[8,8]`，原生
  复用 Token 增量为 `[2704,2199]`，请求级 `local_reused` 分别为 `[2045,1534]`，
  两类计数分别记录。
- D 每副本 Eager Decode 增量为 `[80,81]`；两端捕获总数、捕获/回放增量
  均为 0，P 的 Eager Decode 增量为 0。D 本地前缀命中为 0，不影响本项结论。
- P 端实际推送增量为 504 批、1271660544 字节；配对、完成释放及模型服务
  不变核查通过，`services_unchanged=true`。

以上为用户服务器结果，代理未在本地执行编译或 GPU 测试。本轮多轮用例提供
完整历史，不代表 D→P 回传复用；既有 Attention 前缀缓存一致性问题仍独立保留。

</details>

<a id="pd-v56"></a>

<details>
<summary>PD-V56｜第 7 步并行组合：普通 TP1→TP2 pull、双端 Eager / Prefix 关闭</summary>

**续验服务器证据（用户回传，2026-11-28）**：

- 总流程：`test/distributed/results/20261128T093742Z_pd_tp1_tp2_pull_resume_cd844223`。
- 生成报告：`test/distributed/results/20261128T093743Z_pd_generation_377fded2`。
- 保留 P=GPU 0（TP1）、D=GPU 2、3（TP2）及 8000 pull Router，重新采集的
  真实配置与原普通 TP2 离线基线严格一致，未更改基线或绕过页大小检查。
- 15/15 正式入口用例全部 exact PASS，含 1/128/511/512/513 Token、流式与
  非流式、首 Token、固定种子、并发 2/4 和三轮完整历史；生成退出码 0。
- `tp1_tp2_pull_runtime` PASS，总退出码 0、`passed=true`，标准错误为空；
  双端各 21 次请求，源 TP1 到目标 TP2 的分片配对、完成释放及服务身份保持
  不变核查通过。P rank 0 的 NCCL 调用 +504、Eager Decode +0；D rank 0/1
  的 NCCL 调用各 +3864、Eager Decode 各 +161。
- D 端本轮真实拉取增量：1008 个传输批次、1290338304 字节。通过范围仅为
  本项 TP1→TP2 pull、Eager/Prefix 关闭，不延伸为 push、反向 TP 或其他组合。
- 依据为用户服务器回传，代理未本地运行 GPU 或编译。现有服务未重启，仍沿用
  已加载的原生版本；独立 evidence 测试的新扩展回归另见 PD-E01，不混同为本次
  模型服务已切换新扩展。首次失败证据保留如下，当前状态统一见主表。

**首次服务器运行（用户回传，2026-11-28）**：

- 目录：`test/distributed/results/20261128T085912Z_pd_tp1_tp2_pull_d70982a5`。
- 原普通 TP2 基线的归档检查通过；旧 Router、P、D 已停止，新 P TP1（GPU 0）、
  D TP2（GPU 2、3）及 pull Router 已启动，并通过就绪查询。
- `tp1_tp2_pull_runtime` 在比较新 D 配置与离线基线时失败：
  `RuntimeError: D 配置与普通 TP2 基线不符`，总退出码 1。
  失败位于生成 launcher 调用之前，15 个 exact 用例及本轮 KV 传输核查尚未执行；
  不据此判断分片或模型计算错误。
- 用户随后回传诊断目录
  `test/distributed/results/20261128T091037Z_pd_tp1_tp2_config_diag_76bb04b4`：
  基线摘要未变化，生成未提交；仅 D 两个 rank 的 `page_len` 不同，基线均为 128，
  保存的首次快照均为 0，其余配置相同。
- 源码核查定位到证据采集顺序：先 `cache` 读到尚未创建执行器的默认状态，再
  `usage` 按需初始化普通 TP 页池；同一响应混合了初始化前后的状态。修正与控制
  回归独立记录在 PD-E01，不据此将本项标记通过。
- 当时的续验安排为保留当前服务，重新采集真实配置并与未修改的基线严格比较；不能把
  `page_len=0` 手工替换为 128 或跳过比较。实际配置匹配后，在新目录续验原有
  15 个 exact 用例及实际执行核查，保留原始 FAIL 记录。

**约定范围（2026-11-28）**：承接 PD-V55，切换至普通 TP 模式；P 使用物理
GPU 0（TP1），D 使用物理 GPU 2、3（TP2），GPU 1 空闲。两端 DP1、Attention
DP1、EP1，FP16、分页 KV、page size 128、cache tokens 2048；Graph、Prefix、
回传及 custom all-reduce 关闭，D 组内使用 NCCL。8000 Router 切为 pull。

**基线与切换**：优先复用 PD-V16 已验收的普通 TP2 非 PD 离线基线：
`test/distributed/results/20261127T111045Z_pd_generation_ce70244e/reference.json`。
在停止服务前核对归档完整性、汇总摘要、15 个 PASS、21 份请求、模型版本与普通
TP2/Eager/Prefix 关闭的配置，并从归档提取 Prompt Token ID。缺失或不匹配时
直接退出，保留当前服务；不混用 Attention EP2 基线。按当前服务身份和物理 GPU
UUID 核验后停止 Router、P、D，等待端口及 worker 退出，再启动新部署。服务可见
全部四张 GPU 以支持 IPC，计算仅分配上述三张 GPU；不把逻辑设备编号当作物理编号。

**通过标准**：原有 15 个正式入口生成用例全部 exact PASS、生成退出码 0；另列
1 个 `tp1_tp2_pull_runtime` 核查双端 21 次请求配对一致，源 TP1 完整 head 范围
拆至 D TP2 的两个目标 rank，UUID 和范围正确；P 完成 Prefill，D 完成生成且
两端无错误、占用释放；D 两个 rank 均有 Eager Decode 与 NCCL 调用增量，D
真实拉取批次和字节增量为正。运行期间配置与启动身份保持不变。对照配置要求
D 与完整 TP2 基线相同，P 的 TP1 与 D 的 TP2 差异属于本项预期；不要求 TP1
必须发生跨卡 NCCL 通信，不要求 D 的 `prefill_done` 为真。

**实现和执行边界**：C++ 负责正式调度、分片映射、交接和资源管理；CUDA 负责
模型 Eager 计算与 IPC 拷贝；Python 仅编排后台任务、调用正式入口和核查证据。
使用独立运行目录，保存命令、PID、日志、退出码以及 Markdown/CSV/JSON/XLSX
报告；失败保留证据，不覆盖旧结果。命令仅进行静态 Review 与 Python/Bash
语法检查，本地未编译、未运行 GPU。本项不覆盖反向 TP2→TP1、push、混合
Attention 部署、性能或待讨论的 pull 统一入口改造；当前状态统一见主表。

</details>

<a id="pd-v57"></a>

<details>
<summary>PD-V57｜第 7 步并行组合：普通 TP1→TP2 push、双端 Eager / Prefix 关闭</summary>

**约定范围（2026-11-28）**：承接已通过的 PD-V56。P 使用物理 GPU 0（TP1），
D 使用物理 GPU 2、3（TP2），FP16、分页 KV、page size 128，双端 Eager、Prefix
及回传关闭。保留模型服务，只把同一 8000 Router 从 pull 切为 push，不新增 Router。
复用 `20261127T111045Z_pd_generation_ce70244e/reference.json` 普通 TP2 离线基线。

**执行与通过标准**：后台执行原 15 个正式入口生成用例，要求全部 exact PASS、
生成退出码 0；另列 `tp1_tp2_push_runtime` 核查本轮双端各 21 次请求及一致的配对，
源 TP1 完整 head 范围到目标 TP2 两个 rank 的 UUID/分片覆盖，双端完成、无错误且
释放。P 完成 Prefill，D 两个 rank 均有 Eager Decode/NCCL 增量；P 端本轮推送
批次及字节增量为正，模型服务、原生 worker、配置与启动身份保持不变。
不要求 D 的 `prefill_done` 为真，不要求 P TP1 发生跨卡 NCCL。

核查区分旧请求与本轮请求，允许已释放且无错误的旧记录自然过期，不比较整个
动态快照。切换前验证原基线摘要、模型服务身份、配置、物理 UUID 与空闲状态；
自动从现有进程取得认证，检查 PID/启动时刻后只停止 Router，并等待进程和端口
均释放后再启动。结果写入独立目录，保留 PID、完整命令、日志、退出码、前后证据
及 Markdown/CSV/JSON/XLSX 报告；任何功能失败返回非零，旧结果不覆盖。

**实现边界**：正式推理/调度/分片/生命周期使用 C++，模型与传输使用 CUDA，
Python 仅用于后台编排、正式入口调用和证据核查。现有 P/D 沿用已加载版本；
重启的 Router 使用构建目录中的现有扩展。仅做命令 Review、Python/Bash 语法
检查和文档差异检查，未本地编译、未执行服务器或 GPU 测试。当前状态见主表；
本项不包含反向 TP、混合部署、其他 Graph/Prefix 配置或性能验收。

**2026-11-28 用户回传验收证据**（非代理自行运行）：

- 总流程：`test/distributed/results/20261128T094600Z_pd_tp1_tp2_push_0653f51d`。
- 生成报告：`test/distributed/results/20261128T094605Z_pd_generation_8df450ef`，
  15/15 exact PASS，生成与总流程退出码均为 0。
- P/D 各 21 次请求；P rank 0 的 NCCL +504、Eager Decode +0；D 两个 rank 的
  NCCL 各 +3864、Eager Decode 各 +161。
- P 端实际推送 1008 批、1290338304 字节；源/目标配对与 head 范围、完成释放、
  模型服务保持不变核查通过，`services_unchanged=true`、`passed=true`。
- 本次结论限 TP1→TP2 push、Eager/Prefix 关闭配置；不扩大为反向 TP 验收。

</details>

<a id="pd-v58"></a>

<details>
<summary>PD-V58｜第 7 步并行组合：普通 TP2→TP1 pull、双端 Eager / Prefix 关闭</summary>

**约定范围（2026-11-28）**：承接 PD-V57。P 使用物理 GPU 0、2（TP2），
D 使用 GPU 3（TP1），完整 TP1 对照服务使用 GPU 1；四卡独立分配。普通 TP、
DP1、FP16、分页 KV/page 128、tokens 2048，Graph、Prefix、回传及自定义
AllReduce 关闭。8000 为 pull Router，8001 只路由到 8300 完整服务。
使用在线完整 TP1 对照，不将旧 TP2 离线基线改写或用于 TP1 D。

**执行与通过标准**：原 15 个正式入口用例全部 exact PASS、退出码 0；
独立 `tp2_tp1_pull_runtime` 核查本轮 P/D/完整服务各 21 次请求，P/D 配对一致，
源两个 rank 的 UUID/head 分片完整覆盖到 D 单 rank；P 双 rank 有 NCCL 增量且
无 Decode，D 与完整服务有 Eager Decode 增量；P Prefill 完成，D/完整服务完成
输出，三者无错误且释放，D 本轮拉取批次/字节增量为正。完整服务与 D 的实际
模型、TP/副本数、Graph/Prefix、KV/page、自定义 AllReduce 配置严格相同。
不得把在线对照省略或把仅有成功启动当作生成通过。

**编排边界**：核对上轮已通过、现有配置/启动身份/物理 UUID/空闲状态后，
停止旧 P/D 和 8000 Router；8001 若已有同模型完整服务 Router，核对身份后
更新该 Router。等待原服务和 worker 退出、端口释放，再启动新 P/D、完整服务
与两个 Router。不停止其他未知进程，不使用 pidfd_open、不强杀。
认证从现有进程取得；允许已释放且无错误的旧请求自然过期，不比较动态快照整体。
运行期间保存部署、配对、完整命令、PID、日志、退出码及 MD/CSV/JSON/XLSX 报告，
每次新目录；生成与运行核查分别报告。完成后保留三个模型服务以便继续 push。

**实现边界与验证**：正式推理、调度、协议、KV 映射/生命周期采用 C++，模型计算
和 IPC 搬运采用 CUDA；Python 仅用于后台编排、公开入口调用与证据核查。
本地仅 Review 和 Python/Bash 语法、差异检查，未编译、未运行服务器/GPU 验收。
当前状态见主表。本项不覆盖反向 push、其他 Graph/Prefix、混合部署或性能验收。

**2026-11-28 用户回传的启动失败证据**（非代理自行运行）：

- 目录：`test/distributed/results/20261128T100137Z_pd_tp2_tp1_pull_664646da`；
  总退出码 1，`tp2_tp1_pull_runtime` 因新服务退出判 FAIL。
- 旧 8000/8001 Router 与旧 P/D 已停止；新 P、D、full 均在原生会话
  `wait_ready` 阶段收到 `session disconnected`，未进入 15 个生成用例。
- 原生日志分别位于该目录下 `p/20261128T100143Z_pd_10b20cd0/0`、
  `d/20261128T100143Z_pd_d632ac06/0`、`full/20261128T100143Z_pd_5db24c84/0`。
  本轮粘贴内容只有 Python 外层异常，尚无这些原生 stdout/stderr 的内容。
- 用户同时回传四卡显存均为 0。该状态与模型服务退出一致，但无法据此确定
  退出根因；Router 的可选 ML 框架提示不是本轮模型进程退出的证据。
- 下一步先采集原生启动命令、原生日志、动态依赖与内存状态，保留失败现场，
  不重复运行依赖旧服务仍在的切换脚本。根因确认后再决定修复/恢复方式。
  本轮仅查看代码、更新记录和准备只读诊断命令，未编译、未执行 GPU 验证。

**2026-11-28 原生日志定位及恢复命令修正**：

- 用户回传 `diagnose_20261128T101009Z_0b3f65c0.log`：三组加载权重均报
  `Qwen3 weights CUDA: out of memory`；动态依赖均可解析，容器
  `oom`/`oom_kill` 计数均为 0。
- 代理此前给出的启动参数把裸 `--tp 3`、`--tp 1` 错当 GPU 编号。正式进程
  后端将裸数字解释为卡数：P 原生命令为 `--devices 0,2`，D 为
  `--devices 0,1,2`，full 为 `--devices 0`；三组重叠使用 GPU 0，P/D
  还重叠使用 GPU 2。该错误属于本轮部署命令，不修改已验收的 PD-V56/V57。
- 恢复命令维持预定物理分配 P=[0,2]、D=[3]、full=[1]。P 可见顺序
  [0,1,2,3]、`--tp 0,2`；D 可见顺序 [3,0,1,2]、`--tp 1`；full
  可见顺序 [1,0,2,3]、`--tp 1`。可见列表使用物理 UUID，三者均保留全部
  四卡供 IPC 查询，并在新子进程中应用顺序，不在已初始化 CUDA 的进程中改映射。
- 权重加载前，用服务相同参数/环境调用正式 `build_parallel_plan`，逐服务核对
  TP 数、副本数、设备 UUID、物理 GPU 以及三组无重叠；全部通过后才启动模型。
  模型就绪后再次用对应环境核对实际 worker 映射，再执行原 15 个 exact 用例
  及原资源/传输核查。原失败目录保留，新建独立 retry 目录。
- 此次复用已启动的 8000 pull Router 与 8001 对照 Router；自动读取已有认证，
  先核对模型端口空闲及显存余量。不重新编译，不修改核心代码或第三方文件。
  本地仅 Review、Python/Bash 语法与差异检查；没有执行服务器或 GPU 验收。


**2026-11-28 用户回传的续验成功证据**（非代理自行运行）：

- 修正后运行：`test/distributed/results/20261128T101650Z_pd_tp2_tp1_pull_retry_4bde1d73`。
- 生成报告：`test/distributed/results/20261128T101949Z_pd_generation_5d6ac2e0`；
  15/15 actual output token IDs exact PASS，生成与总退出码均为 0。
- 三端各 21 次请求。P 两个 rank 的 NCCL 各 +504、Eager Decode 各 +0；
  D rank 0 的 NCCL +3864、Eager Decode +161；完整 TP1 对照 rank 0 的
  NCCL +3864、Eager Decode +140。TP1 的 NCCL 计数不作为跨卡通信证据。
- D 端实际拉取 1008 批、1290338304 字节；双源 rank/head 到单目标的合并、
  配对与释放通过，`reference_matches_d=true`、`routers_unchanged=true`、
  `passed=true`；服务及生成 stderr 为空。
- 原启动失败目录保持原样。验收范围限本项 TP2→TP1 pull、Eager/Prefix 关闭；
  不覆盖反向 push、其他 Graph/Prefix、混合部署或性能。下一项单列 PD-V59。

</details>

<a id="pd-v59"></a>

<details>
<summary>PD-V59｜第 7 步并行组合：普通 TP2→TP1 push、双端 Eager / Prefix 关闭</summary>

**约定范围（2026-11-28）**：承接 PD-V58 已通过部署，P 物理 GPU [0,2] 为
普通 TP2，D=[3]、完整对照=[1] 均为普通 TP1，DP1、FP16、分页 KV/page 128、
tokens 2048，Graph/Prefix/回传/自定义 AllReduce 关闭。复用三个模型服务和
8001 对照 Router，仅将 8000 从 pull 切为 push，继续使用在线同配置 TP1 对照。

**通过标准**：15 个正式入口用例全部 exact PASS；独立运行核查三端各 21 次
新请求，P/D 配对一致，双源 rank 的 UUID/head 完整覆盖单目标，P 双 rank 有
NCCL 增量且无 Decode，D/完整服务有 Eager Decode 增量。P Prefill 与 P/D
交接完成、三端释放且无错误，P 端本轮推送批次/字节均增加；模型服务身份、
配置、worker 及 8001 Router 不变，完整服务与 D 的配置一致。完整服务不发生
KV 交接，不要求其交接 `completed` 字段为真，实际输出由生成报告验证。

**编排与证据**：核对 PD-V58 成功快照、现有进程命令/启动身份/空闲状态，
按各服务自身 CUDA 可见顺序校验物理 UUID，不改动模型设备映射；允许已释放
无错误的历史请求自然过期。仅停止已核对的 8000 Router，等待进程退出与端口
释放，再启动 push Router；不使用 pidfd_open 或强杀。新建 UTC/随机 ID 目录，
后台运行，记录完整命令、PID、stdout/stderr、最终退出码，分别保存生成与
运行核查的 Markdown、CSV、JSON、XLSX 及部署前后快照；任一失败返回非零。

**实现边界与验证**：调度、协议、KV 映射/生命周期为 C++，模型计算与搬运为
CUDA，Python 仅用于服务入口、后台编排和证据核查。命令仅做本地静态 Review、
Python/Bash 语法检查，未编译、未运行服务器或 GPU 验收；当前状态见主表。

**2026-11-28 用户回传的验收证据**（非代理自行运行）：

- 总流程：`test/distributed/results/20261128T102905Z_pd_tp2_tp1_push_a4ff71ae`。
- 生成报告：`test/distributed/results/20261128T102911Z_pd_generation_ee019fb8`；
  15/15 actual output token IDs exact PASS，生成与总退出码均为 0，
  `tp2_tp1_push_runtime PASS`。
- 三端各 21 次请求。P 两个 rank 的 NCCL 各 +504、Eager Decode 各 +0；
  D rank 0 的 NCCL +3864、Eager Decode +161；完整 TP1 对照 rank 0 的
  NCCL +3864、Eager Decode +140。TP1 NCCL 计数不作为跨卡通信证据。
- P 端实际推送 1008 批、1290338304 字节；双源分片合并、配对、释放通过，
  `reference_matches_d=true`、`services_unchanged=true`、`passed=true`。
- 总流程 stderr 为空；Router 仅提示未安装可选 ML 框架，本轮 Tokenizer 与
  原生推理已正常完成，未因此判 FAIL。
- 本项限 TP2→TP1 push、Eager/Prefix 关闭；结合 PD-V56/V57/V58，普通
  TP1→TP2 与 TP2→TP1 的 Eager/Prefix 关闭 pull/push 四种组合已通过，
  不扩大为其他执行配置、混合部署、性能或第 7 步整体验收。

</details>

<a id="pd-v60"></a>

<details>
<summary>PD-V60｜第 7 步混合部署：Attention DP2/EP2 → 普通 TP1 pull、Eager / Prefix 关闭</summary>

**约定范围（2026-11-28）**：承接 PD-V59。仅将物理 GPU [0,2] 上的 P 从
普通 TP2 切为 Attention DP2/EP2、Attention TP1、load，采用连续 KV；D 继续
使用 GPU 3、普通 TP1、分页 KV/page 128、tokens 2048，完整同配置 TP1 对照
继续使用 GPU 1。全部 FP16、Eager，Prefix/回传关闭；8000 切为 pull，保留
D、full 与 8001 对照 Router，使用已有固定 25 Token 输入展开原 15 个用例。
无需重录基线或重新编译；本轮不扩大其他混合方向与 Graph/Prefix 测试矩阵。

P 的两张卡组成同一个 Attention DP2/EP2 组，每请求选择一个 Attention TP1
副本；其 KV 包含完整 head 范围，不能把 EP 组两个 rank 当成 TP2 分片。
新 P 保留四卡可见，UUID 顺序为 [0,2,1,3]，正式规划器选择前两卡。
先校验 CLI、实际规划及 UUID，无误后才停止旧 P 与 Router；等待旧进程、
两个 worker 和端口释放后启动新实例，不使用 pidfd_open 或强杀。

**通过标准**：15 个正式入口用例与在线普通 TP1 对照实际输出 Token ID exact
一致、生成退出码 0；独立运行核查三端各 21 次新请求，P 两个 Attention 副本
均有请求，P Prefill 完成且无 Decode，D/完整服务有 Eager Decode 增量。
P/D 同请求配对一致，源选中副本/目标单副本的物理 UUID、完整 head 范围、
Attention TP1 与目标 TP1、连续→分页布局正确。D 交接完成，三端无错误且
已释放，D 本轮拉取批次/字节增量为正；D/full 配置、boot、worker 及 8001
进程不变，测试期间新 P 也不重启。仅有生成 PASS 不能代替运行核查通过。

**证据与实现边界**：C++ 负责调度、协议、KV 映射与资源生命周期，CUDA
负责模型计算与 IPC，Python 只编排服务、调用正式生成入口及核查证据。
后台运行，独立 UTC/8 位随机 ID 目录；记录完整命令、PID、最终退出码、
stdout/stderr、设备规划、部署前后证据，生成与运行核查分别输出
Markdown/CSV/JSON/XLSX。身份、配置检查允许已释放且无错误的旧请求自然
过期，不以全快照相等阻塞切换。任一用例/核查失败保留证据并返回非零。

**服务器验证（用户回传，2026-11-28）**：

- 总目录：`test/distributed/results/20261128T103944Z_pd_ep2_tp1_pull_37d408ab`。
- 生成目录：`test/distributed/results/20261128T104251Z_pd_generation_1eafc387`；
  15/15 实际输出 Token ID exact PASS，生成及总退出码均为 0。
- P 两个 Attention 副本分别承接 11、10 次请求，Eager Decode 增量均为 0。
  D 与 full 各 21 次请求，Eager Decode 增量分别为 161、140。
- D 本轮拉取 504 批、1290338304 字节；运行核查 `ep2_tp1_pull_runtime` PASS。
  配对、连续→分页 KV、完成释放、在线对照配置一致、保留服务不变均核查通过。
- 可选框架提示未影响本次 Tokenizer 与原生推理验收；没有其他标准错误。

本项按约定范围验收，状态见主表；结果来源为用户服务器回传，本地未代跑、
未编译。本项不代表混合反向、push、其他执行配置、第 7 步整体或性能验收通过。
同配置 push 单列 PD-V61，不改变 PD-V60 的已通过结论。

</details>

<a id="pd-v61"></a>

<details>
<summary>PD-V61｜第 7 步混合部署：Attention DP2/EP2 → 普通 TP1 push、Eager / Prefix 关闭</summary>

**约定范围（2026-11-28）**：承接 PD-V60，只将 8000 Router 从 pull 切为 push。
P 物理 GPU [0,2] 继续为 Attention DP2/EP2、Attention TP1、load、连续 KV；
D 物理 GPU 3 继续为普通 TP1、分页 KV/page 128、tokens 2048，full GPU 1
为在线同配置普通 TP1 对照。保留 P/D/full/8001 的进程与原生 worker；全部
FP16、Eager，Prefix/回传关闭，固定 Prompt Token ID 与 PD-V60 一致。
无需更新功能代码、重新编译或重载模型。本次不扩大其他混合方向/执行配置。

**通过标准**：正式生成入口的原 15 个 case 实际输出 Token ID exact 全部 PASS、
生成退出码 0；独立运行核查 P/D/full 各 21 次新请求，P 两个 Attention 副本
均有请求、Prefill 完成且没有 Decode，D/full 有 Eager Decode 增量。
P/D 同请求配对一致，单副本完整 head 范围、源/目标 UUID、Attention TP1 →
普通 TP1 与连续→分页 KV 布局正确。P/D 交接完成，三端无错误且已释放；
D push 不要求 `prefill_done`，full 不要求 KV 交接 `completed`。
以 **P 端本轮** 推送批次与字节增量为正作为实际传输证据；D/full 配置一致，
三端模型服务配置、启动身份、worker 和 8001 进程保持不变。

C++ 负责调度、协议、布局与资源管理，CUDA 负责计算与 IPC；Python 只做
测试编排、正式入口调用及证据核查。沿用已验收的查询/停止/启动助手；校验
归档命令、进程身份、四卡 UUID、空闲与配对后才停止旧 Router，等待端口释放
后启动新 Router。不使用 pidfd_open、强杀或全快照相等条件。后台独立目录
记录命令、PID、退出码、stdout/stderr、配置与请求前后证据，并由既有报告器
生成 Markdown/CSV/JSON/XLSX；15 个生成用例与运行核查分别记录。

**服务器验证（用户回传，2026-11-28）**：

- 总目录：`test/distributed/results/20261128T105105Z_pd_ep2_tp1_push_be393099`。
- 生成目录：`test/distributed/results/20261128T105111Z_pd_generation_757c2054`；
  15/15 实际输出 Token ID exact PASS，生成及总退出码均为 0。
- P 两个 Attention 副本分别承接 10、11 次请求，Eager Decode 增量均为 0。
  D 与 full 各 21 次请求，Eager Decode 增量分别为 161、140。
- P 本轮实际推送 504 批、1290338304 字节；`ep2_tp1_push_runtime` PASS，
  `reference_matches_d`、`services_unchanged`、`passed` 均为 true，
  `kv_layout=continuous_to_paged`。配对、布局与完成释放核查通过。
- Router 仅有可选框架提示；生成与总流程标准错误为空。

本项按约定范围验收，当前状态见主表。结论来自用户服务器回传，本地未编译、
未代跑 GPU。至此本方向 Eager/Prefix 关闭的 pull/push 均已通过；反向与其他
执行配置独立待验，不扩大为第 7 步整体或性能验收成功。

</details>

<a id="pd-v62"></a>

<details>
<summary>PD-V62｜第 7 步反向混合部署：普通 TP1 → Attention DP2/EP2 pull</summary>

**后续范围（2026-11-28）**：P 普通 TP1、分页 KV；D Attention DP2/EP2、
Attention TP1、load、连续 KV；FP16、Eager，Prefix/回传关闭。在当前四卡
全互联 P2P 环境执行；优先复用同配置已验收的 Attention 非 PD 基线，使用前
校验归档、模型/执行配置及固定输入一致性，不以普通 TP1 基线替代 Attention 基线。

通过标准（2026-11-28 用户更新）：15 个原有正式生成 case 与对应基线按
exact → top5 → top5_near_tie 逐级接受；未通过单项 WARNING，三级均未通过或缺证据则 FAIL。
不运行 numeric；后续以下旧记录中的“exact 差异必定 FAIL”为当时标准，现已替代。
独立核查 D 两个 Attention 副本均处理请求、双端配对与物理 UUID/head 范围正确、
分页→连续布局正确、P Prefill/D Decode 实际执行、完成释放及 D 本轮拉取增量。
生成与运行核查分别报告，均成功且退出码为 0 后验收。C++/CUDA 继续走正式路径，
Python 仅做测试编排与证据核查。具体后台命令已准备，状态见主表。

**本次部署安排**：承接用户 PD-V61 成功目录
`test/distributed/results/20261128T105105Z_pd_ep2_tp1_push_be393099`。
将旧 D 的普通 TP1 配置改为新 P（GPU 3、8100），旧 P 的 Attention DP2/EP2
配置改为新 D（GPU 0、2、8200），8000 从 push 切为 pull。先核对已有服务
身份、参数、空闲、UUID，再通过正式 CLI 参数校验和设备规划；校验通过后
才停止 Router 和旧 P/D，并等待 worker 与端口释放。新 P 可见顺序为
[3,0,1,2]，新 D 为 [0,2,1,3]，各进程仍可见四卡供 IPC 使用；不使用裸
`--tp 3` 选择物理卡，不重编译、不修改功能代码或历史结果。

对照复用 `test/distributed/results/20261128T033907Z_pd_generation_536f636f/reference.json`，
使用该基线保存的固定 6 Token 输入展开原 15 个用例（长 Prompt 仍覆盖
1/128/511/512/513）。运行前核对归档完整、报告摘要与模型/Attention 配置，
启动后严格核对 D 与基线配置。GPU 1 的旧普通 TP1 完整服务及 8001 保持运行，
本轮不向其生成请求；其输出不能替代 Attention 基线。P/D 各 21 次新请求，
P Prefill 已完成且不 Decode，D 两个 Attention 副本都有实际 Decode；完成释放
条件按角色判断，pull 不强制源端 `completed`。P/D 配对一致，源单副本及目标
所选副本的完整 head 范围和物理 UUID 正确，D 拉取增量为正。

命令使用 Python 编排；日志、设备规划、完整命令、PID、退出码、部署与请求
前后证据写入新的 UTC/随机 ID 结果目录，生成和运行核查分别产出
Markdown/CSV/JSON/XLSX。保持原脚本及历史 FAIL/PASS 证据；任一核查失败返回非零。
本地仅静态 Review、Python AST（含嵌入规划代码）、Bash 语法及差异检查，
未编译、未代跑服务器或 GPU；首次服务器结果与后续定位见下文。

与 PD-V63 合计 30 个生成用例、2 项独立运行核查，作为此前建议的本轮四卡
基础并行方向收尾范围；不追加其他 Graph/Prefix 交叉矩阵到这 30 个用例。
扩展配置、规模及策略另列待验，完成本轮不等于第 7 步全量范围通过。


**首次服务器结果（用户回传，2026-11-28）**：

- 总目录：`test/distributed/results/20261128T110052Z_pd_tp1_ep2_pull_5ac24694`；
  生成目录：`test/distributed/results/20261128T110401Z_pd_generation_d98fff95`。
- 生成 13/15 case PASS，生成及总退出码均为 1。`sampling_fixed_seed` 首差索引 3
  （第 4 个输出 Token）；`concurrent4` 汇总首个异常的首差索引 6（第 7 个输出 Token）。
  并发组其余子请求是否也有差异，须读取各自 evidence，不能从汇总推定只有一个子请求失败。
- `tp1_ep2_pull_runtime` 因“15 个 exact 用例未全部通过”中止，运行核查只保存
  `generation_exit_code=1`；随后双目标副本、配对、释放、D 拉取增量的验收尚未完成。
  原脚本已在此门槛前保存 `services.after_generation.json`，可用于只读诊断。
- 用户回传 P/D 及规划 stderr 为空，Router 只有可选框架提示。现有证据只证明输出
  不一致，尚不能归因为 KV 搬运、普通/Attention 计算差异、采样或并发调度。
- 下一步先读取固定种子采样和 concurrent4 四个请求的 `.evidence.json`，保留双方
  Token 序列、参数、首差位置，并将流式响应请求 ID 与保存的配对/副本记录关联；
  非流式响应没有请求 ID 时不按请求顺序猜测。命令归档于
  [PD-V62 已有证据提取](pd_test_commands/PD-V62_collect_exact.sh)。
  本次不重新提交生成、不切换/重启服务，不降低 exact 标准，不将原 FAIL 改为 WARNING。

当前状态见主表；以上为用户服务器报告，本地只进行代码阅读、静态检查与记录更新。


**已有证据复核（用户回传，2026-11-28）**：

- 诊断目录：`test/distributed/results/20261128T111230Z_pd_v62_exact_diag_e29698a5`。
- 固定种子采样：6 Token Prompt，temperature=0.7、top_k=5、top_p=1、seed=20261126；
  前三个输出一致，第 4 个 reference=106758、actual=104756。非流式响应无请求 ID，
  未关联到目标副本，不按请求顺序猜测。
- 并发 4 的 request0/1/2 全部 exact；只有 request3 第 7 个输出
  reference=2073、actual=46553。四个请求为 512 Token Prompt、temperature=0 的贪心生成，
  不能将该差异解释为随机采样。request0/3 均在 D 副本 1，request1/2 在副本 0；
  同副本成功和失败同时存在，尚不能认定单副本故障。四次交接 ID 双端对应、
  D completed/released、P released 且错误为空；这些记录不能代替 KV 内容精确核查。
- 失败报告 Git `67bcb885`、基线报告 Git `6ac3c910`，测试进程加载的扩展 SHA256 不同。
  本地 fetch 后对上述完整提交做差异核对：功能源码仅有证据接口 usage/cache 查询顺序修正，
  未改模型计算/采样源码；其余为测试/文档变化。版本标签或扩展摘要差异本身不是已定位根因，
  也不能据测试进程元信息确认所有在线模型执行器产物。
- 下一步拟复验 3 种定位场景各两轮，共 6 次场景执行/12 次请求：原采样、
  原 request3 单独执行、原并发 4。保持当前 P/D/8000、输入参数与旧基线，
  不新增并行矩阵、不切换 Graph/Prefix/批次不变模式。保存每次 Token、首次分歧、
  与旧 actual 是否相同、请求对应副本及完成释放；任一 exact 差异仍 FAIL、非零退出。
- 脚本已保存至 [最小复验](pd_test_commands/PD-V62_replay_minimal.py)，本地仅 AST/静态 Review；
  尚未服务器运行。后续需复制到新独立结果目录并后台执行，记录命令/PID/日志/退出码，
  使用既有报告器生成 Markdown/CSV/JSON/XLSX。定位复验通过也不替代原 15 项与完整运行核查。


**验收口径讨论（2026-11-28）**：用户询问差异是否很大，并提出若语义相同，
是否有必要要求 exact。已核对现有 Token 数组：两条输出均为 8 Token，采样在
第 4～8 位不同（5/8），并发 request3 在第 7～8 位不同（2/8）；位置差异数量
不能直接量化语义差异，首差后的错位或生成分叉也不能按独立错误累计解释。
当时本地没有原模型 Tokenizer，拟只读提取服务器 evidence 中保存的响应文本；
该提取现已收到用户回传，见下方记录。暂不自动执行已准备的 6 次定位复验。
本次讨论尚未改动全项目比较/退出码规则或原验收标准；原 exact FAIL 及未完成的
运行核查状态保留。如果后续采用语义验收，应明确范围和判据，另记语义结论，
不将旧 exact 失败改写成完全一致；串请求、KV 内容/协议错误、泄漏等仍需独立核查。

**原失败运行接续确认（2026-11-28，最小复验前）**：用户先选择“已启动任务，我提供目录或输出”，随后
回传原总目录 `20261128T110052Z_pd_tp1_ep2_pull_5ac24694`、原生成目录
`20261128T110401Z_pd_generation_d98fff95` 的日志、报告与退出码。两者均为 1，
确认该任务已结束；报告仍为同一次 13/15 PASS，不是新增复验。运行核查仅有
`generation_exit_code=1`，不能把门槛中止解释为已发现独立传输/释放故障。
本次未回传新的最小复验结果，当前模型服务及其他任务状态仍需现场核查。
下一步已准备 [状态与响应文本只读提取](pd_test_commands/PD-V62_read_status_text.sh)：
使用 Python 标准库读取进程、近期运行目录、原任务 PID 与两条失败响应文本，
写入独立诊断目录；不发推理请求，不导入推理模块，不改旧证据。
代理仅做脚本 Review、Bash/AST 静态及差异检查，未连接服务器、执行该脚本、
启动测试、切换服务或编译。原 exact FAIL 与待验范围保留。

**响应文本与进程快照（用户回传，2026-11-28）**：只读诊断目录为
`test/distributed/results/20261128T114741Z_pd_v62_status_text_68a8a9d9`，
主机名 `557aa3be03a7`，采集输出 `errors=[]`。这是历史证据提取，不是新生成测试。

- 采样 reference 原文：` 位于中国北部，是中华人民共和国`；actual 原文：
  ` 位于中国东北部，是中华人民`。第 4 个 Token 起出现方位词变化，不是纯标点
  差异，不能直接判为语义等价。两边各 8 Token，末尾字符长度不同不另判漏字。
- 并发 request3 reference 原文（换行以 `\n` 表示）：`。请\n北京，简称“京`；
  actual 原文：`。请\n北京，简称京，`。可见片段的主要意思相近，差异主要为
  引号/逗号；仍保留贪心生成的 exact FAIL，不能据此排除数值或调度差异。
- 进程快照包含 P=20006、D=20007、Router=20008；对应监护 PID 为
  20003/20004/20005。后者显示原运行脚本路径是服务监护方式，不能因此判测试
  仍在执行。原总测试/监护 19964/19962、生成测试/监护 20306/20305 未列出；
  结合已记录的两个退出码 1，确认原测试已结束。近期目录没有新最小复验记录。
- 原生 TP/MoE 执行器和 worker 也在列表中，但本次没有 HTTP 健康、负载、
  当前启动身份或端口核查。旧目录的 16267/16752 等进程尚未逐个关联角色，
  不据旧脚本路径认定它们是重复测试或孤儿进程，不批量终止。
- 结论仅限这两个 8 Token 片段，不能据此量化完整模型质量下降，也未定位
  KV 内容、计算或采样根因。继续讨论验收口径；若按现行规则定位，复用已准备
  的三种场景各两轮最小复验，并在发请求前核对当前服务身份、健康和空闲。
  该复验没有新的执行证据；原 15 项与独立运行核查仍按原范围待验。

**最小复验命令准备历史（2026-11-28，后续执行结果见下文）**：用户询问下一步后，按现行验收口径建议执行
原采样、原 request3 单独执行、原并发 4，各两轮，共 6 次场景执行/12 次请求。
[后台启动包装](pd_test_commands/PD-V62_launch_minimal.sh) 已准备：独立启动锁
串行化提交，已有同阶段目录时只提示查看，不新增运行；公共 PD 测试锁已被占用
时拒绝提交。运行仍由原复验脚本持有公共锁，每个场景前核对原服务身份、配置、
worker、健康与空闲；失败不自动重启。包装复制脚本和原生成报告到新独立目录，
使用 nohup 保存 supervisor/test PID、完整命令、stdout/stderr、最终退出码及
既有四种格式报告。Shell 仅负责后台启动，Python 只做测试编排/证据核查，
C++/CUDA 正式推理路径保持原部署。仅做本地 Review、Bash/AST 与差异检查，
未编译、未代跑推理；命令准备时尚无服务器启动记录，后续用户结果见下文。
定位复验也不替代完整验收。

**最小复验结果（用户回传，2026-11-28）**：目录
`test/distributed/results/20261128T115530Z_pd_v62_replay_191dee94`，最终退出码 1，
stderr 为空。6 次场景全部 FAIL，共 12 次请求中 6 次 exact FAIL、6 次 PASS，
12 次的 `matches_original_actual` 均为 true。

- `v62_sampling_trial1/2`：首差索引均为 3，目标副本依次为 1、0，复现原采样输出。
- `v62_request3_alone_trial1/2`：首差索引均为 6，目标副本依次为 1、0，复现原
  request3 输出。失败在单独执行时也出现，无需四请求并发。
- `v62_concurrent4_trial1/2`：两轮均为 request0/1/2 exact PASS、request3 exact FAIL
  （首差索引 6），副本分配均为 [1,1,0,0]。四条输出均与对应原 PD actual 一致，
  request1/3 的副本分配与首次运行不同，也未改变对应输出。
- 各条打印记录 `error=null`。按本次复验脚本的执行顺序，输出这些汇总前已完成
  P/D 新请求集合对应、无错误与释放检查，随后才因 exact 差异抛错。这是定位
  复验中的局部检查；不代表 KV 内容精确一致，也不替代原独立运行核查。
- 本次证据不支持“仅并发触发”或“仅某个 D 副本异常”；贪心 request3 的稳定
  差异也不能用随机采样解释。仍未确认计算路径差异、KV 搬运或离线基线影响，
  不将稳定复现解释为已证明只是浮点误差。

**普通 TP 完整服务诊断准备历史（已执行，结果见下文）**：优先复用 GPU1 上的普通 TP 完整服务及 8001
正式入口，对原采样、原 request3 的完整请求参数各执行两轮，共 4 次请求。
先核对服务身份、模型/配置、健康与空闲；分别保存对旧 Attention reference 和
原 PD actual 的 exact 结果及首次分歧。普通 TP 与 Attention 是不同执行配置，
该项仅为跨路径诊断，不用普通 TP 输出替换 PD-V62 的 Attention 验收基线，
也不据匹配某一侧就认定根因。保留 P/D/8000，不切换、重启模型或重跑本轮最小
复验。用户请求执行命令后，已准备自包含的
[普通 TP 完整服务诊断脚本](pd_test_commands/PD-V62_tp1_full_control.sh)：Shell 负责
防重复启动、nohup 和独立日志目录，Python 仅负责正式 HTTP 入口调用与证据核查，
模型计算沿用原 C++/CUDA 服务。共 4 次 HTTP 请求，报告分别列 4 项执行/释放核查
及 8 项 exact 对照；两套旧输出不同，至少一侧 exact 会 FAIL，不能把比较失败
混同于执行异常。执行故障停止后续生成，但仍尽可能汇总已有输出和比较；exact
失败继续后续场景，保留证据并返回非零。启动前/每次请求前检查原配置、boot、
worker 与空闲，核对 8001 进程及 full 8300 路由；请求后核对唯一新请求、释放、
Eager Decode 增量及 P/D 没有新请求。报告使用原报告器输出 Markdown/CSV/JSON/XLSX。
命令准备时已做本地脚本 Review、Bash/嵌入 Python AST 与差异检查，未编译或代跑。
用户随后要求直接给出完整命令、不再新增/维护 `.sh` 命令归档；实际执行版本以
对话中完整命令及本轮结果目录中的 `run.py`、`supervise.py`、`command.json` 为准。

**普通 TP 完整服务诊断结果（用户回传，2026-11-28）**：目录
`test/distributed/results/20261128T121245Z_pd_v62_full_control_5a3915bf`，退出码 1，
stderr 为空。4 次请求的执行/释放检查全部 PASS；每次 8 个输出 Token、Eager
Decode 增加 7，均 released。8 项独立 exact 比较为 2 PASS、6 FAIL，原始差异保留。

- 6 Token Prompt 的固定种子采样：普通 TP 两轮均输出
  `[68990,101909,103926,103658,100022,33108,100733,99348]`，从首个 Token（索引 0）
  起同时不同于旧 Attention reference 和原混合 PD actual。两轮普通 TP 结果相同。
- 512 Token Prompt 的贪心 request3：普通 TP 两轮均输出
  `[1773,14880,198,68990,3837,102500,46553,3837]`，与原混合 PD actual 完全相同，
  与 Attention reference 的首次分歧仍为索引 6。该比较不受随机数序列干扰。
- 本次普通 TP 完整生成没有 P→D KV 传输；贪心输出与混合 PD 相同，增强了
  普通 TP/Attention 执行路径差异的线索，但输出一致不能证明 KV 逐元素正确，
  也不能确认具体算子或排除原交接路径的问题。4/4 执行 PASS 不替代 PD-V62 验收。

**采样对照的实现限制（2026-11-28 源码核查）**：

- 普通 TP 完整生成经 [tp_generate.cpp:103](../tools/src/tp_generate.cpp#L103)
  调用公共生成流程；[qwen3_generation.cpp:96](../src/distributed/qwen3_generation.cpp#L96)
  使用 `std::mt19937_64`，第 110 行将高 53 位转换为均匀数。
- Attention 完整服务和 Attention PD Decode 均经原生 PD 操作采样；完整服务的
  `full_prefill`/`step` 入口见 [pd_moe.cpp:167](../src/distributed/pd_moe.cpp#L167)，
  Decode 的 `step` 入口见 [pd_execution.cpp:426](../src/distributed/pd_execution.cpp#L426)。
  [pd_moe.h:134](../tools/src/pd_moe.h#L134) 使用 `std::mt19937`，第 139 行按
  32 位输出除以 2^32。相同 seed 不代表与普通 TP 使用相同随机序列。
- 同时核查历史基线提交 `6ac3c910` 和失败版本 `67bcb885`，相关实现差异已存在。
  此为源码证据，不替代全部在线执行器二进制版本核对。此前准备跨后端采样
  对照时未提前指出该限制；不能把本轮从首 Token 分歧全部归因于 KV/前向计算。
- 原 PD-V62 的 D 与正式 Attention 基线同属 Attention 采样路径，上述跨后端
  RNG 不同不能解释它们在第 4 个输出的原始差异，原 FAIL 不变。本轮只记录
  比较限制，不修改 RNG、不重录或覆盖已验收基线。跨执行器统一随机数语义
  的需求和兼容策略另行讨论。

**Logits 诊断准备历史（已执行，结果见下文）**：优先聚焦贪心 request3 第 7 个输出，在首次分歧前相同 Token
历史下核对候选/Logits 和 KV 内容，区分计算值差异与交接差异；仅靠生成 Token
还不能确认根因。现有公开 HTTP 入口不导出 Logits，需先确定正式路径的诊断
接入方式及必要的服务器验证范围，不绕过后端、资源管理或通过改 seed 配平输出。
**命令准备记录（2026-11-28；以下为执行前范围）**：复用已有原生
`Qwen3ProcessSession` / `QwenMoeProcessSession` 的 trace 功能，无需修改模型代码
或编译；不新增 `.sh` 归档，完整命令直接在对话提供。首先核对原任务已结束、
在线服务命令/boot/worker/空闲、GPU 映射及磁盘/在线原生产物摘要，再临时停止
GPU1 的 full 8300 和 GPU0/2 的 D 8200；保留 P 与两台 Router。使用原 request3
完整输入和贪心参数，普通 TP1 自由生成一次、Attention 两个 rank 各一次，共
3 次生成、10 项检查；保存完整 Logits，分别核对旧输出复现，并按 exact → top5
→ top5_near_tie → numeric 比较。Logits 只比较共同历史至首次分歧，数值超差
仅 WARNING，任何 exact/候选或执行 FAIL 仍返回非零。

测试使用独立目录、后台监护、公共测试锁及同阶段目录检查；保存 PID、命令、
日志、退出码和 Markdown/CSV/JSON/XLSX。结束或异常时尝试恢复 D/full 原配置，
恢复失败明确记 FAIL、不重复启动；新输出目录及 boot 单独保存为
`deployment.restored.json`，后续不能再直接使用旧 boot 快照复验。此为共享
C++/CUDA 计算路径的原生会话诊断，不是 HTTP/PD 交接路径 Logits 或 KV 内容
验证，也不替代 Attention 正式基线和原 PD-V62 验收。KV 内容诊断仍待接入。
仅做本地命令 Review、Python AST/Bash 语法检查；未编译、未代跑推理、未停止
服务器服务或提交新任务，不重复已完成的四请求对照。

**启动准备历史（2026-11-28 用户回传）**：长命令粘贴中断，随后使用不含
通配符的目录遍历确认当时未发现 V62 Logits 阶段目录、尚无启动记录。改为
短块准备命令曾完成检查，随后用户明确要求仍提供一条完整可执行命令，故不再
交付拆块流程；完整命令在内容 SHA-256/AST 校验和防重复检查通过后后台提交，
校验前不停止服务。命令 Review 同时修正比较函数与现有
报告器的重复状态参数冲突，补充 trace worker 未退出时禁止恢复加载重复模型。
本地以纯 Python 小样例验证比较 PASS、exact FAIL 保留证据并抛错两条分支，
12 块 Bash 语法、组装后 AST 与摘要核查通过；未编译或运行 GPU 测试。

**原生 Logits 诊断结果（用户服务器回传，2026-11-28）**：目录
`test/distributed/results/20261128T124641Z_pd_v62_logits_16089634`，退出码 1。
3 次独立贪心生成全部完成，每次 8 个输出及 8 步完整 Logits；10 项检查共
8 PASS、2 FAIL。两项 FAIL 均是普通 TP1 与 Attention rank 0/1 的 exact 差异，
不是执行失败；候选 top5/top5_near_tie 均 PASS，numeric 均 WARNING。

- 普通 TP1 输出 `[1773,14880,198,68990,3837,102500,46553,3837]`，精确复现原
  混合 PD actual；两个 Attention rank 均输出
  `[1773,14880,198,68990,3837,102500,2073,46553]`，精确复现旧 Attention 基线。
- 首差仍为第 7 个输出（索引 6），此处输入 Prompt 及前 6 个输出 Token 相同。
  普通 TP1 的 Token 46553/2073 Logit 分别为 24.589/24.444，选择 46553，领先
  0.145；Attention 的同两项为 24.635/24.929，选择 2073，领先 0.294。
  双方 Top5 Token 集合一致，前两名顺序翻转；两个已选 Token 都在对方 Top2。
  `near_tie_accepted=false`，候选通过不依赖宽松门槛，也不意味着 exact 通过。
- 数值诊断只比较共同历史下的前 7 步，atol=0.050、rtol=0.010；最大绝对误差
  0.944、平均绝对误差 0.046、超阈值 203011 个元素。首步最大误差已为 0.254，
  第 7 步最大/平均误差为 0.944/0.136、超阈值 107571；不能把第 7 个输出的
  Token 首差解释成数值差异才从该步开始。原始精度保留在服务器 JSON。
- 两个 Attention rank 的输出、所回传 Top5 和逐步数值统计相同；本次回传并未
  展示完整词表数组之间的逐元素比较，不据这些摘要断言全部 Logits 完全一致。
- 本次原生完整生成无 P→D KV 交接仍重现贪心差异，证明 PD 传输不是复现此
  差异的必要条件。temperature=0 的排序翻转也不由跨执行器 RNG 差异引起。
  已确认计算路径的 Logits 差异，但尚未定位具体层/算子或区分算术实现、KV
  计算布局等因素；本轮不证明原 PD KV 搬运逐元素正确，不解释原采样失败全部原因。
- `restore_services` PASS，`restore.result.json` 为 `errors=[]`，重启对象 D/full。
  原 full PID 16756、D PID 20007 已停止，新服务保持原配置；P 和两台 Router
  保持原启动身份。新部署快照在本目录 `deployment.restored.json`；后续服务核查
  必须使用此快照及 `restore_d/restore_full.command.json`、对应 PID，不能继续
  使用旧 D/full boot/worker 或重跑旧重放/切换命令。
- stderr 只有缺少 PyTorch/TensorFlow/Flax 的 Tokenizer 框架提示；结合 3/3 原生
  生成和恢复均 PASS，该提示不是本轮两项 exact FAIL 的原因。

**原计划定位范围（本次规则更新后不再作为接受前置，未执行）**：从同一 512 Token Prompt 的首次 Prefill 开始，核对两条路径
的最早张量差异，再决定是否需要细分专家 Gate/Up、Down 或其他算子，不能仅凭
最终 Logits 差异就预先判定某个算子错误或扩大替换范围。须先确认普通 TP 与
Attention 的逐层采集入口是否对齐，保持真实 KV/后端/同步语义；新逐层任务
尚未准备或提交。本轮已结束，不重跑 3 次 trace，原 PD-V62 仍未验收。


**本次规则应用（2026-11-28）**：两条原生贪心候选证据已按 Top5 接受，详见 PD-E02。
原采样用例仍只有输出 Token ID，不能仅凭 seed 或其他贪心用例的候选判通过；
当时待补齐采样候选证据及独立运行核查；后者现已由用户回传通过，见 PD-E03，不重启或重跑已完成诊断。
本次没有启动服务器任务，也未改写旧 exit_code 或报告。

**历史命令准备（2026-11-28；现已执行并回传通过，见 PD-E03）**：先独立复核原 V62 保存的
`deployment.before.json` 与 `services.after_generation.json`，输出新目录
`*_pd_v62_runtime_archive_*`。六项范围为归档完整性、历史服务身份/执行配置、
21 次请求完成释放、UUID/副本/KV 布局声明配对、P Prefill/D Decode 与 D 拉取增量、
未调用 full 服务状态不变；不验证 KV 内容逐元素相同，也不检查当前服务状态。
命令内含后台启动、防重复、PID/命令/退出码和四格式报告；直接粘贴，不新增 `.sh`。
原生成 FAIL 不阻止独立运行核查，但本报告绝不表示生成通过，候选采集链仍待接入。
本地完成静态 Review、完整命令 AST 检查及 5 组构造证据 CPU 检查，退出码 0；
覆盖原生成 FAIL 时独立核查通过，以及未释放、错误 UUID、无拉取增量、快照缺失的
非零退出分支。证据：`test/distributed/results/20261128T133417Z_v62_archive_review_cpu_c2666ce7`。
本地未编译、未启动 GPU 或服务器请求。

</details>


<a id="pd-e02"></a>

<details>
<summary>PD-E02｜V62 两条原生贪心候选证据按新规则重判</summary>

**范围与来源（2026-11-28）**：依据用户回传的原生诊断
`20261128T124641Z_pd_v62_logits_16089634` 文本，独立生成新规则报告：
`test/distributed/results/20261128T132049Z_pd_v62_policy_review_4da5cc4a`。
2/2 PASS、退出码 0；普通 TP1 分别与 Attention rank 0/1 的第 7 个输出不同，
已选 Token 互在对方 Top5，因此 exact WARNING、Top5 PASS、near-tie SKIP。
没有运行 numeric、模型推理或服务器命令。原报告、原退出码均保留。

Python 离线重判检查回传 Token 长度、首次分歧、两侧候选唯一性/顺序和双向包含，
保存来源文本及 SHA-256。Prompt 一致性与执行完整性沿用原报告声明；本地没有完整
词表数组，未重算完整 Logits。保存命令、PID、stdout/stderr、退出码及四格式报告。
仅接受这两项原生贪心候选对照，不替代原 PD 请求、采样、KV 正确性或独立运行验收。

</details>


<a id="pd-e03"></a>

<details>
<summary>PD-E03｜V62 原始运行快照的独立运行核查</summary>

**用户服务器回传（2026-11-28）**：目录
`test/distributed/results/20261128T133857Z_pd_v62_runtime_archive_935a45b1`；
退出码 0，6/6 PASS，stderr 为空，`runtime_check.json.passed=true`。
本次复核的是原任务保存的快照，没有发送生成请求、重启服务、检查当前服务或运行 numeric；
不是代理本地运行结果。

已验证约定的六项：归档完整性；历史服务身份及 Eager/Prefix 关闭配置；P/D 请求完成释放；
请求配对、物理 UUID、head 覆盖与分页→连续 KV 布局声明；实际执行与 D 拉取增量；未调用 full 不变。

- P/D 各 21 条唯一请求，按角色完成并释放；D 两个副本分配 [11,10]。
- P 的 NCCL 调用增加 504，Eager Decode 增加 0；D 两个副本 Eager Decode 增加 [81,80]。
- D 拉取增加 504 批、1271660544 字节；full 请求及执行状态不变。
- `generation_acceptance=NOT_EVALUATED`，原生成 `FAIL`、退出码 1 原样保留。
  本项不包含生成准确性、当前在线服务状态或 KV 内容逐元素一致性，不能据此将 PD-V62 整组通过。

本核查已结束，不重复提交。后续只调整既有输出比对规则（PD-06），超范围候选接口已撤回。
不能用另一执行路径的原生贪心候选替代原 PD 请求候选；缺失证据仍如实保留，不能据运行核查推定生成通过。

</details>

<a id="pd-e04"></a>

<details>
<summary>PD-E04｜历史候选接口回归（相关功能已撤回）</summary>

**范围纠正（2026-11-28）**：用户要求仅放宽输出比对，代理上一轮扩展到正式候选接口和
后台构建属于超范围实现，现已撤回。下列67项仅是撤回前版本的历史Python结果，
不是当前功能验收；不执行之前提供的构建命令，不要求因此重编译或重启服务。

**本地执行范围（2026-11-28）**：7 份后台报告，67/67 检查 PASS，退出码均0。
候选字段/请求摘要/位置/交接身份、采样非最大项、三级短路及全部不通过、首差比较、
损坏证据保留、HTTP与SSE传递、观察回调、异常会话清理、旧接口回归，以及构建命令准备和
失败报告。模型/协调器/编译器采用固定模拟数据或模拟进程；未编译或启动GPU。

证据均位于 `test/distributed/results/`：

- `20261128T135935Z_test_generation_candidates_7f547de4`：16项。
- `20261128T135935Z_test_pd_candidate_http_958bfec4`：6项。
- `20261128T135935Z_test_qwen3_candidate_session_4e9a180c`：6项。
- `20261128T135935Z_test_generation_alignment_15dcdeed`：14项。
- `20261128T135935Z_test_pd_generation_acceptance_ba7b2687`：4项。
- `20261128T135935Z_test_qwen3_session_d95ed647`：17项。
- `20261128T140328Z_test_pd_candidate_build_3b5fc260`：4项。

每份保存命令、PID、stdout/stderr、退出码及Markdown/CSV/JSON/XLSX。
通过仅限上述Python范围；C++黄金用例和Router控制检查已准备但未运行，不能替代服务器
编译、正式模型候选或PD-V62生成验收。源代码Review已检查默认关闭路径、候选绑定和错误清理。

</details>

<a id="pd-e05"></a>

<details>
<summary>PD-E05｜第 7 步续测前任务、恢复身份与已有证据核查</summary>

**用户服务器回传（2026-11-28）**：
`test/distributed/results/20261128T143100Z_pd_v62_resume_check_d73e7db3`，退出码0，
stdout的六项检查均PASS，stderr为空。未发送生成请求、编译或重启服务，不是代理本地运行。

- `existing_tasks`：未发现未结束的PD测试，公共测试锁可取得。
- `router_identity_and_idle`：8000/8001 Router与保存的进程启动身份相符，服务健康且无在途请求。
- `restored_p`、`restored_d`、`restored_full`：配置、boot、worker与最新恢复快照一致且空闲。
- `saved_evidence_inventory`：原采样和`concurrent4_request3`证据可读，actual/reference双方的
  候选字段均为空。两侧各8个Token，首差分别仍在第4、第7个输出。request3使用SSE，
  `response_fields=[]`不是输出缺失；它的Token与流式证据不能凭空补出候选分数。

该PASS仅表示上述核查在该时点通过，`generation_acceptance=NOT_EVALUATED`。
PD-E03历史运行核查和PD-E02原生贪心诊断结论保持；PD-V62两项正式生成仍待验。
用户随后明确选择“保留 V62 待验，继续 V63”。不重复提交旧复验或重新做候选接口改造；
V63 的 push 测试独立继续，V62 两项保持未决，不能因推进下一项而标为通过。

</details>

<a id="pd-v63"></a>

<details>
<summary>PD-V63｜第 7 步反向混合部署：普通 TP1 → Attention DP2/EP2 push</summary>

**后续范围（2026-11-28）**：接续 PD-V62，复用相同 P/D、输入、非 PD 对照
与执行配置，将传输模式切为 push。15 个生成 case 按当前三级规则逐请求接受；
独立核查双目标 Attention 副本、配对、分页→连续 KV、实际执行、完成释放、
模型服务不变及 **P 端本轮推送**增量。D 不以 `prefill_done` 作为完成条件。
生成与运行核查均成功、退出码均为 0 后验收，状态见主表。
该项和 PD-V62 为本轮四卡基础方向剩余两组，不替代扩展矩阵与后续步骤验收。

**执行准备（2026-11-28）**：用户已授权保留 V62 待验并继续本项。直接提供完整后台
命令，不新增或修改 `.sh`、模型候选接口或构建流程。复用 P=GPU3/8100、
D=GPU0/2/8200、Attention 离线基线及原输入；临时新增 8002 push Router，
原 8000/8001 Router 与 full=GPU1/8300 保留。启动检查公共锁、已有任务、
进程身份、最新恢复快照与端口；临时进程结束后清理，保留完整命令、PID、日志、退出码。

15 项生成包含 21 次请求；生成不全通过时仍执行独立运行核查，分别保存报告。
运行范围为身份与配置、21 次完成释放、UUID/分页到连续 KV 配对、Prefill/Decode
执行增量、P 推送及 D 无拉取增量、未调用 full 不变，共 6 项。候选证据缺失仍不能
接受生成差异；不运行 numeric，不修改 V62 历史结果。报告含 Markdown/CSV/JSON/XLSX。

本地只做命令 Review、内外层 Python AST、Bash 语法检查及后台 CPU 模拟检查：
`test/distributed/results/20261128T144646Z_pd_v63_command_static_71f3d829`，10/10 PASS，退出码 0。
覆盖生成 FAIL 后继续运行核查且总状态保留 FAIL、错误 UUID、缺请求、未释放、
错误拉取增量、worker 变化、快照失败报告、超时退出码及清理异常。
未编译、未运行模型/GPU，服务器 V63 尚未提交。

用户回传：首次命令在 `git merge --ff-only origin/sk` 因分支分叉而停止，后续测试未启动。
按用户要求移除 Git 同步步骤；新版完整命令仅使用服务器现有代码，不处理分支分叉。
仍核对现有三级规则，缺少必要代码时记录前置失败，不自动更新；测试逻辑与上述已检查版本一致。

**用户回传前置失败（2026-11-28）**：
`test/distributed/results/20261128T145415Z_pd_v63_push_9a4792bc`，退出码 1。
`preflight` 因现有 `generation_alignment` 无 `compare_token_ids` 而 ImportError；
`temporary_process_cleanup` PASS，stderr 为空。临时 Router、生成与运行核查均未执行，
不能将本次前置依赖错误解释为 PD push 功能失败。

重试命令复用该目录保存的运行代码；只读提取此前已 fetch 的 `91e940f4` 中两个测试
辅助文件至新结果目录，调整导入及生成入口路径，保存源提交、原/新命令与辅助文件摘要。
不执行 fetch/merge、不修改仓库源码或历史目录、不重启模型。重复任务检查仅放行上述
已结束且未启动 Router/生成子进程的失败目录，其余 V63 目录继续阻止重复提交。
三级规则、15 项生成与独立 6 项运行核查范围不变；缺候选仍不能接受，不运行 numeric。

本地 Review、Python AST、Bash 语法及后台 CPU 兼容检查已完成：
`test/distributed/results/20261128T145817Z_pd_v63_retry_cpu_19e27367`，13/13 PASS，退出码 0。
新增检查覆盖旧辅助文件存在时优先加载结果目录版本、复制后的生成入口导入、exact 接受、
差异 WARNING 与缺候选 FAIL；其余清理、运行核查与失败退出检查保留。未编译、未运行 GPU；
修正命令尚待用户服务器执行。

**用户服务器回传重试结果（2026-11-28）**：
`test/distributed/results/20261128T150027Z_pd_v63_push_retry_b1091c81`。
本轮已结束，总退出码 1；`preflight`、`push_router_ready`、`runtime_verification`
及 `temporary_process_cleanup` 均 PASS，`generation_acceptance` FAIL。
首次等待出现 Connection refused 后已正常就绪；本轮 stdout/stderr 与退出码表明临时进程
清理已完成，不能继续当作未结束任务或重新提交同一命令。

- 生成子目录 `generation`：15 项中 13 项 actual Token ID exact PASS；采样首差第 4 个
  Token、并发 4 汇总首差第 7 个 Token，均因候选证据缺失而 FAIL，生成退出码 1。
  exact 差异按新规则保留 WARNING；候选未执行不能记为 PASS，不运行 numeric。
- 这两处用例类型与首差位置和 V62 报告一致；目前回传未含 V63 各请求完整 Token 数组，
  不能认定整个序列完全复现 V62，也不能仅凭并发汇总定位到具体 request3。
- 独立运行 6/6 PASS、退出码 0，证据与范围见 PD-E06；该通过不覆盖生成准确性。
- Router 记录未检测到 PyTorch/TensorFlow/Flax 的提示；本轮随后已就绪并完成实际请求，
  生成报告的失败原因为缺候选证据，不能将此提示当作本轮失败原因。

后续先离线对照本轮与 V62 已保存的完整请求、实际 Token、基线 Token 与首差，确认
push/pull 是否出现相同输出差异。该对照尚未执行；不重跑 15 项、不新增候选接口、
不更新仓库或编译。两方向尚未接受的正式生成用例继续保留待验，原 FAIL/退出码不覆盖。

</details>

<a id="pd-e06"></a>

<details>
<summary>PD-E06｜V63 push 独立运行核查</summary>

**用户服务器回传（2026-11-28）**：
`test/distributed/results/20261128T150027Z_pd_v63_push_retry_b1091c81` 中
`runtime/exit_code=0`、`runtime_check.json.passed=true`，6 项均 PASS。
本项只验该部署与本轮请求的运行证据，生成准确性及整组结论仍见 PD-V63。

- 身份与配置：P 普通 TP1、D Attention DP2/EP2，Eager/Prefix 关闭；模型服务配置及
  boot/worker 身份核查通过。
- 完成与释放：P/D 各新增 21 条唯一请求，完成、释放及错误检查通过。
- 配对与布局：P/D 请求配对、物理 GPU UUID、head 覆盖及分页→连续 KV 布局核查通过；
  两个 D 副本分别承接 11/10 条请求。
- 实际执行：P NCCL 调用增量 504、Eager Decode 增量 0；D 两副本 Eager Decode
  增量 81/80。
- push 传输：P completed_batches 增量 504、copied_bytes 增量 1271660544；
  D 对应两项增量均为 0。
- 未调用的 full 服务：请求与执行状态未变化。

临时进程清理另在总流程报告中为 PASS。以上均来自用户服务器回传，不是代理本地 GPU
运行；不证明 KV 内容逐元素相同，不代表性能验收，也不覆盖两项未通过的生成比较。

</details>

<a id="pd-e01"></a>

<details>
<summary>PD-E01｜普通 TP 冷启动证据页大小</summary>

2026-11-28 因 PD-V56 的首次配置检查失败定位：普通 TP 尚未创建执行器时，
`cache` 查询返回默认页长度 0；同一次证据请求随后执行的 `usage` 已初始化
页池，但此前取得的 `states` 未刷新。C++ 证据接口改为先 `usage`、后 `cache`，
保持既有初始化路径和严格配置比较，不修改模型、分页布局或第三方代码。

Python 控制回归新增 `ordinary_tp2_cold_page_len`：注入双 rank 尚未初始化的
状态，以及真实页长度 256，要求首次证据直接返回 256，并与后续快照一致，
防止硬编码 128。`evidence` 共 10 个独立用例，使用正式 C++ 接口；状态由测试
注入，不执行模型计算。通过标准是 10/10 PASS、退出码 0；该回归与 PD-V56 的
真实生成验收分别记录。原 PD-V43 九个历史用例的验收结论保留。

**服务器验证（用户回传，2026-11-28）**：

- 目录：`test/distributed/results/20261128T092538Z_pd_evidence_a8c26f51`。
- 10/10 用例全部 PASS，退出码 0，标准错误为空；冷启动双 rank 返回页长度 256，
  `cold_matches_initialized=true`。普通 TP、Attention 副本与 EP 组规模、非法 rank/device
  拒绝及基线配置检查均通过。本项仅为原生证据接口的控制回归。
- 代理本地仅静态 Review、Python 语法与差异检查，未编译或运行上述回归/GPU；
  通过结论来自用户服务器结果。现有 P/D 未重启，仍使用已加载版本；不得将独立
  测试进程的新扩展验收表述为现有服务已经切换版本。

随后用户回传 PD-V56 续验通过：现有服务不重启，重新读取已初始化的实际状态，
与原基线严格匹配后完成模型生成和传输核查。该结果不代表重启后的新扩展冷启动
GPU 验证；历史配置和失败报告保持原样。当前状态统一见主表。

</details>

<a id="pd-01"></a>

<details>
<summary>PD-01｜C++/CUDA 核心迁移｜部分验收</summary>

**验证证据（用户确认，2026-11-27）**：本次 C++/CUDA 版本编译与加载、protocol、Router、GPU IPC 四项通过，见 [PD-V01](#pd-v01) 至 [PD-V04](#pd-v04)；普通 TP1→TP1 的 pull、push 生成对照分别见 [PD-V06](#pd-v06)、[PD-V07](#pd-v07)。这些证据不覆盖其他生成组合、完整生命周期和压力；当前状态及下一步统一见上方主表。

原始需求与历史记录：

- [ ] **PD 核心逻辑迁移到 C++/CUDA。** 按 2026-11-26 确认的范围，将服务内调度、
  Attention DP/EP 联合轮次、Router 八种策略与服务管理、PD 协议与流程、KV 映射、
  交接状态及资源管理、历史 KV、生成与输出控制迁入 C++。CUDA IPC、异步拷贝和
  完成事件由 C++ 直接调用 CUDA Runtime；复用现有模型和算子。
  Python 保留 CLI、HTTP/Tokenizer、数据对象、原生接口及结果迭代器适配，测试与报告保留 Python。
  新增 `fastllm_pd_core` 构建/打包入口，旧 Python 核心实现不作为回退。
  实现：迁移代码已接入；静态 review 与接口检查已执行，本地未编译。
  2026-11-27 服务器构建在 `pd_tasks.cpp` 的 `py::float_(0)` 处失败：整数参数同时匹配
  float/double 构造函数。已将传输计时默认值和副本 KV 使用率初始值两处统一改为
  `py::float_(0.0)`；已复查其余同类调用，待服务器重新编译验证。
  验证：尚未执行迁移后的协议、Router、GPU IPC、模型生成及生命周期回归，不标记验收成功。
  下一步：服务器构建原生扩展和执行器，按原有测试矩阵重新验收。
  模块、语言边界及命令见[原生迁移记录](../docs/pd_disaggregation/NATIVE_MIGRATION.md)。

</details>

<a id="pd-02"></a>

<details>
<summary>PD-02｜单机 PD 八阶段整体交付｜部分验收</summary>

**验证证据（用户确认，2026-11-27）**：迁移后的 C++/CUDA 版本通过四项基础验证、非 PD 单请求基线，以及 [PD-V06](#pd-v06)、[PD-V07](#pd-v07) 的 pull/push TP1→TP1 生成对照。2026-11-26 的迁移前结果继续单独保留；这些通过范围不覆盖其余部署/配置、压力及性能，当前状态及下一步统一见上方主表。

原始需求与历史记录：

- [ ] **按八阶段计划实施单机 PD 分离。** 2026-11-26 用户授权开始全量代码实现。
  实施计划见 [IMPLEMENTATION_PLAN.md](../docs/pd_disaggregation/IMPLEMENTATION_PLAN.md)。
  当前为八阶段首版代码接入（未验收）：JSON 身份与布局握手、KV 映射、CUDA IPC、异步管理、分页 KV、
  P/D 推送与拉取、逐层通知、D→P 保留/拉取、D 本地重算及独立采样状态、八种 Router 策略、
  健康/注册/注销/重试/统一输出、完整服务 Router 入口；Qwen2 MoE 普通 TP、Attention DP/EP
  联合轮次与连续 KV GPU 交接缓冲、内部 `load`、P 本地缓存优先与远端缺失部分拉取已添加源代码。
  尚未完成：服务器编译、四种混合部署验收、完整并发/抢占压力与原生 rank 故障矩阵、
  原有完整推理回归、性能结果和真实重叠证据；已有 Attention DP/EP 问题保持原状态。
  已添加 41 个 CPU 协议用例、20 个 HTTP Router 故障用例、24 个实际 GPU IPC 用例、
  每部署组合 15 个正式生成场景、7 个真实服务生命周期场景及 6 个性能用例（每项 5 轮）、后台启动器和四格式报告，
  运行范围、部署矩阵与验证步骤见 [RUNNING.md](../docs/pd_disaggregation/RUNNING.md)。
  验证：本地仅执行静态检查，未编译或运行 GPU 测试。2026-11-26 用户回传服务器报告：
  CPU 协议 41/41、HTTP Router 20/20、GPU IPC 24/24 均 PASS，退出码均为 0；
  IPC 使用 V100 的 GPU 0、1，逻辑 TP4 复用物理卡，不代表四卡模型部署验收。
  原生服务器构建失败，修复跟踪见下列事项；模型端到端、压力和性能验证仍未完成，不标记整体验收成功。
  下方条目的既有日期记录保留作为历史设计状态；2026-11-26 的实现进度以本条及运行说明为准。

</details>

<a id="pd-03"></a>

<details>
<summary>PD-03｜MoE KV 使用量 JSON 构建修复｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已实现；验证：已通过（构建检查）；验收：部分验收。
**下一步**：核对 KV 使用量响应及真实模型对照。

**本次验证更新（用户确认）**：本次编译与加载通过已覆盖原生执行器构建，见 [PD-V01](#pd-v01)；当前不再等待构建复验，KV 使用量响应内容与真实模型对照仍单独核验。

原始需求与历史记录：

- [ ] **PD MoE 原生构建：修复 KV 使用量响应的 JSON 初始化语法。**
  记录日期：2026-11-26。服务器证据：`20261126T151441Z_pd_build_4ba8653c`，构建退出码 2；
  `pd_moe.h` 的 `usage` 分支嵌套初始化少一个右花括号，导致 `fastllm_moe_generate` 编译失败。
  实现：已把 worker 对象与外层响应拆开初始化，保持原字段、局部 rank 0 和使用率计算不变。
  验证：已 Review 返回字段及接收方，文本括号配对与差异空白检查通过；未在本地编译。
  下一步：服务器重新构建三个原生程序，确认构建通过，再继续真实模型 PD/非 PD 对照；尚未验收成功。

</details>

<a id="pd-04"></a>

<details>
<summary>PD-04｜GGUF 完整版本升级与 AVX 兼容｜未验收</summary>

**验收范围**：完整上游版本及校验清单一致；服务器构建、AVX 路径、GGUF 元数据、量化、
模型映射及正式模型回归。当前状态统一见总览表。

**2026-11-27 方案更正**：将 FastLLM 上游 `e33b3cb7` 中两个文件复制进来属于修复回移，
不能据此宣称整个 GGUF 组件已升级；该次局部替换已撤销。
随后经用户确认，按 FastLLM 上游完整 `third_party/gguf/` 子树重新导入，固定提交
`e33b3cb795119e9d0b00d65b9c9991c4ca054483`。全部 7 个文件与上游逐字节一致，
其中 4 个文件相对升级前变化，3 个本来就一致；公共头文件未变。
在 `tools/third_party/` 记录来源、提交、完整清单、Git tree/blob 与 SHA-256，提供离线完整性校验；
组件内不新增本地补丁，FT 自有 `cpudevice.cpp` 的三处 C++ 指令集条件修正保留。
已 Review 完整升级中的元数据、反量化和映射变化及 FT 调用兼容性；静态完整性检查通过，
未本地编译或执行模型/数值回归。此前服务器 PASS 不覆盖本次新版本。
详情见[完整组件升级说明](../docs/pd_disaggregation/NATIVE_MIGRATION.md#2026-11-27gguf-完整组件升级与-cpu-指令集适配)
和[版本记录](../tools/third_party/README.md)。

**本次验证更新（用户确认）**：本次服务器编译与加载已通过，见 [PD-V01](#pd-v01)。`79a0f60f` 补丁仍已随 `986b9685` 回退；尚未回传本次 CPU 架构和构建配置，不能据此认定已恢复补丁或覆盖全部 AVX 兼容条件。后续适配仍须位于 third_party 之外。

原始需求与历史记录：

- [ ] **PD 原生构建前置：修复 GGUF 的 AVX 非 AVX2 编译路径。**
  记录日期：2026-11-26。服务器证据：`20261126T153130Z_pd_build_61708baf`，
  `fastllm_tp_worker` 所依赖的 GGUF 编译报错：缺少 `hsum_i32_4`、`mul_add_epi8_sse`，
  且 AVX 分支无法访问仅在 AVX2 下定义的 `hsum_float_8`。
  实现：补齐 SSE 辅助函数并调整条件编译范围；对共享的位/半字节展开和整数点积辅助函数，
  增加按两个 128 位向量计算的 AVX 兼容分支，避免继续调用 AVX2 专用整数指令；不强制提高 CPU 指令集要求。
  验证：已 Review 通道顺序、整数乘加及归约语义；文本条件分支检查通过，原有八个 AVX2 辅助函数的函数体保持不变，
  AVX 分支的指令名称检查与差异空白检查通过。未在本地编译，未执行量化数值回归，不标记验收成功。
  下一步：服务器重新构建三个原生程序，并验证 AVX 路径的量化输出；构建通过后继续真实模型 PD/非 PD 对照。

</details>

<a id="pd-05"></a>

<details>
<summary>PD-05｜GGUF IQK R4 指令集兼容｜未验收</summary>

**验收范围**：服务器验证 CPU 能力选择、普通点积路径及正式模型，不强制启用 AVX2/FMA。
当前状态统一见总览表。

**2026-11-27 方案更正**：与 PD-04 相同，按上游提交替换单个 IQK 文件不视为完整依赖升级，此次局部替换已撤销。
后续已随 PD-04 完整升级到同一个上游版本，IQK 文件保持该版本原样。
上游在 CPU 编译能力不足时关闭重排内核，FT 沿用普通路径；无 AVX2 时 IQ2_XS、IQ2_S、IQ3_XXS
的普通点积仍未提供，不能把构建兼容理解为所有 IQ 格式均可计算。
已 Review 入口和重排条件，未本地编译，未执行量化或模型输出回归；验收仍待服务器完成。

**本次验证更新（用户确认）**：本次服务器编译与加载已通过，见 [PD-V01](#pd-v01)。`fa8cc03c` 补丁仍已随 `986b9685` 回退；本次通过不等于已恢复补丁或验证所有 CPU 指令集分支，具体适配覆盖待核对。后续适配仍须位于 third_party 之外。

原始需求与历史记录：

- [ ] **PD 原生构建前置：按 CPU 能力启用 GGUF IQK R4 加速及重排。**
  记录日期：2026-11-26。用户回传 `ggml-iqk.cpp` 的 AVX2 指令 `target specific option mismatch`；
  服务器 CPU 为 Xeon E5-2680 v2，Flags 包含 AVX、F16C，不含 AVX2、FMA；V100 的 `sm_70` 配置保持不变。
  实现：R4 内核及重排统一受 AVX2/FMA/F16C 编译能力保护，保留 MSVC `/arch:AVX2` 的能力约定；
  能力不足时不重排权重，普通 GGUF 类型沿用已有点积路径，Q8_0 保留原有点积计算入口；不强制添加高阶 CPU 指令参数。
  验证：已 Review 重排与计算入口的对应关系；7 种指令集配置的文本分支检查通过，已启用的 R4 内核函数体及 ARM 分支保持不变；
  GGUF 各 `.cpp` 在 AVX+F16C 配置下的 AVX2/FMA 专用指令名称检查、差异空白检查通过。
  未在本地编译，未执行模型或量化输出验证，不标记验收成功。
  下一步：服务器前台重新构建三个原生程序，验证普通 GGUF 点积回退及正式模型 PD/非 PD 推理。

</details>

<a id="pd-29"></a>

<details>
<summary>PD-29｜FlashInfer/CCCL 在 CUDA 12.6 的依赖构建</summary>

**验收对象**：CUDA 12.6、V100 上配置成功，依赖版本与头文件来源明确，
`fastllm_pd_core`、`fastllm_tp_generate`、`fastllm_moe_generate`、`fastllm_tp_worker` 四个目标编译通过。
正式模型、采样和注意力输出继续由既有模型验收事项覆盖，不以编译通过代替推理验收。

2026-11-27 服务器证据：FlashInfer `sampling.cuh` 报 `cuda::maximum`、`cuda::minimum` 不存在。
CUDA 12.6 默认配套 CCCL 2.5，当前 FlashInfer 的采样和快速除法路径要求更新接口。
FT 在 `cmake/fastllm_cccl.cmake`（CMake/Git）接入 CCCL v3.3.2 完整固定提交
`876867684f7fac130e0f5911236e0a92a970d4fd`，同时配置 CUB、Thrust、libcudacxx（CUDA C++），
保持第三方源码与 FT 推理调用原样。现有 Toolkit 已满足接口时复用，否则自动获取到构建目录；
支持离线指定同版本完整 checkout，拒绝版本不符、源码改动与降级。

本地仅完成固定版本、接口头文件与构建接入的静态 Review；未运行 CMake、编译或 GPU 测试。
CCCL 3.x 的 SM70 不在上游常规 CI 中，实际构建与推理结果须由服务器确认。
此前四项基础验收记录保持原有范围，不表示本次依赖升级已通过。
说明见 [CCCL 构建依赖](../tools/third_party/README.md#flashinfer-的-cccl-构建依赖2026-11-27)。

</details>

<a id="pd-30"></a>

<details>
<summary>PD-30｜FT Marlin MoE 的 SM70 编译保护</summary>

**验收对象**：CUDA 12.6、V100 上不再因 Marlin `dequant` 未声明而失败，
并完成 `fastllm_pd_core`、`fastllm_tp_generate`、`fastllm_moe_generate`、`fastllm_tp_worker` 构建。
该项只验构建兼容，不表示 V100 支持 Marlin MoE 或正式模型已通过验收。

2026-11-27 用户提供服务器证据：FT 的 `fastllm-moe-vllm-marlin.cu` 调用 `dequant` 时报未声明。
根因是解包接口仅在 SM75 及以上架构中声明，FT 累加辅助函数缺少对应编译条件。
修复位于 FT Marlin MoE 适配层（CUDA C++）：低架构编译不引用不可用接口，误入时触发设备异常；
主机侧 SM80 及以上的准入条件保持不变，受支持架构的原有计算体保持不变。
Marlin 头文件与 `third_party/` 未改；只做静态 Review、架构条件文本检查和差异检查，
未运行本地编译或 GPU 验收。此前 protocol、Router、IPC 的验收范围保持原样。

</details>

<a id="pd-31"></a>

<details>
<summary>PD-31｜连续 KV 的 CUDA 设备 UUID 查询兼容</summary>

**验收对象**：CUDA 12.6 下不再出现 `cudaDeviceGetUuid` 未声明错误，
并完成 `fastllm_pd_core`、`fastllm_tp_generate`、`fastllm_moe_generate`、`fastllm_tp_worker` 构建。
连续 KV 的实际设备对应关系和内容传输继续由 PD-09、PD-20、PD-22 的模型交接验收覆盖。

2026-11-27 用户提供服务器证据：`qwen3_layer.cu` 包含的 `pd_contiguous.cuh` 使用了未声明的 UUID 查询接口。
FT 连续 KV 适配层（CUDA C++）改用现有分页 KV 与 IPC 后端使用的 `cudaGetDeviceProperties`，
将设备属性中的 UUID 原始字节写入交接描述；16 字节设备标识格式保持不变。
设备查询先于登记和显存分配，查询失败不留下交接记录；无需新增 Driver API 或链接依赖。
已核对 CUDA 12.6 官方接口、对应设备标识格式及调用顺序，并完成静态 Review 与差异检查。
第三方源码未改；未在本地编译或运行 GPU 测试，不能据此宣称构建或连续 KV 验收成功。

</details>

<a id="pd-32"></a>

<details>
<summary>PD-32｜原生模型加载的固定权重配额修正</summary>

**验收对象**：正式普通 TP、Attention DP/EP 生成入口不再因默认固定的 8 GiB / 12 GiB
权重配额拒绝本卡空闲显存可容纳的模型；保留显式配额、单张量限制和真实显存不足拒绝。
这只覆盖模型加载，非 PD 生成基线和 PD 输出对照须继续分别验证。

2026-11-27 用户提供单卡 V100 32 GiB 的真实服务证据：Qwen1.5-MoE-A2.7B-Chat 在
`model.layers.6.mlp.experts.26.down_proj.weight` 触发 `Qwen3 device weight limit`。
证据目录：`test/distributed/results/20261127T030154Z_pd_deploy_d2ec060e/`，
原生日志位于 `full/20261127T030336Z_pd_f69c6a5b/0/`；退出码 1，未进入就绪状态。
调用链使用普通 TP 的 8 GiB 默认配额，先于 CUDA 空闲显存检查拒绝；该错误不能当作 GPU OOM。

实现边界：C++ ProcessGroup 默认权重配额改为 UINT64_MAX（不另设固定配额），
C++ MoE 生成器移除硬编码的 12 GiB 传参；C++ 权重加载器保留溢出、显式配额及源张量检查，
并通过 CUDA Runtime 校验本卡空闲显存。错误增加字节统计，不改 GPU 计算或 FP16 转换语义，
不改 Python 核心流程、第三方源码或既有显式限额测试。

本地仅做调用链、边界与错误路径的静态 Review 和差异检查，未编译、未执行 GPU 测试。
服务器须重编原生目标，先复验原失败的 TP1 完整模型加载，再检查 TP/EP 正常加载与既有
`exact_limits`、`above_limits`、`reject_source_cap`、`reject_device_cap` 等拒绝边界。
权重通过后还需实际生成，不能用健康检查替代非 PD 基线验收。

2026-11-27 用户回传修复合入、服务器重编后的健康响应：`instance=full0`、`role=full`、
`healthy=true`，启动身份为 `96e58929e1464a1bb7a3de1366ccc474`，
模型指纹为 `5be1d21e7fb5013084e38154dc0d6a0ec7a9146cc1dc78ef0c2658e73ee22027`。
按本次 GPU 0 / 普通 TP1 配置，原失败模型已经完成权重加载并开放健康接口；
这是用户服务器证据，本地未代跑。该结果仅确认当前完整服务加载，不代表 EP 加载、
显式配额拒绝、真实生成或 PD 对照通过；本次新运行目录与 Git 提交待补充。

</details>

<a id="pd-33"></a>

<details>
<summary>PD-33｜Pull 长短 Prompt 接收流程统一</summary>

**记录来源（2026-11-28）**：用户要求将已讨论的新 pull 实现策略记入功能清单，后续讨论。
方案见 [Pull 接收流程统一](../docs/pd_disaggregation/README.md#pull-unified-receive)。

- P 提供源 meta，Router 一次向 D 转交原始请求与该 meta；D 校验、准备目标空间并申请
  源 KV 读取占用，再按 KV 就绪情况发起拉取。
- 短 Prompt 在 Prefill 完成后批量拉取；长 Prompt 提前交接源 meta，随后按层就绪拉取，
  保留计算与传输重叠能力。meta 可用不能作为 KV 已就绪的依据。
- 一次转交仅指初始化交接，后续就绪和终态通知仍需保留；沿用既有完成判断、容量等待
  与在途保护规则，D 在数据及生成所需状态就绪后生成首个及后续输出 Token。

本次仅登记方案，未修改功能代码或扩展测试矩阵；既有 pull 验收继续保留原范围和结果。

</details>

<a id="pd-34"></a>

<details>
<summary>PD-34｜Router 同一服务 URL 更换实例身份时清理旧登记</summary>

**问题证据（2026-11-28，用户服务器回传）**：见 PD-V47 的
`20261128T051236Z_diagnose_6220c397/reference.health.json`；8001 上的旧 `full_ep2`
和新 `full_ep2_graph` 共用 8300 URL。新服务健康、旧记录不健康且保留旧 boot，
导致基线部署身份核查反复失败。该证据不表示模型计算失败。

**定位与职责**：C++ Router 探测新实例后按实例名注册并更新 URL→peer，注册表仅替换
同名记录；URL 不变而实例名变化时未移除旧名。Python 基线检查只是发现身份不一致，
不能通过跳过身份校验掩盖登记问题。

**新增复现（2026-11-29，用户服务器最终报告）**：S09-C06_d/C06_p通过真实同URL
实例替换分别复现旧登记`d0`/`p0`残留（缺少集合均为空），见第9步C组证据。
使用V66原生产物；整组已执行6/6，四项注册/注销通过，两项实例替换失败，
总/worker退出码均1，正常清理无强杀/残留。失败发生于旧登记集合校验，后续
绑定/缓存版本清理及替换后请求核查不能记为通过；不把未执行断言也当作已证实失败。
历史失败保留，不能由新注册/显式注销通过推断已修复。

**验收范围**：同一 URL 更名后，旧身份及关联路由绑定/缓存记录被正确清理，当前身份
按健康规则取得候选资格；旧身份不能继续分流，其他 URL 的登记不受影响。应通过正式
Router 注册/探测路径验证，不以临时重启后的正常状态代替修复验收。

**历史现场恢复（2026-11-28）**：当时只记录缺陷并提供 8001 Router 的恢复命令，未修改功能代码。
随后用户回传重启后仅剩当前健康实例，原 PD-V47 编排继续并验收成功；
原失败证据保留，现场恢复不等于本缺陷根治。

**修复实施（2026-11-29，用户授权）**：C++ Router 在相同 URL 的身份切换时，
按 Router→Registry 锁序清理旧登记、绑定、Worker 历史/缓存及 Router 缓存版本和回传历史；
同名换 boot 复用 Registry 原有替换逻辑。新实例负载/缓存快照有效后才累计健康成功，
丢弃并发探测的旧响应，旧实例迟到完成事件不再重新写入回传历史；旧租约按原身份释放。
新增 Python HTTP 桩控制回归15项（P/D各7项及1项旧D迟到完成事件），调用正式 C++ Router/Registry；
本地完成代码 Review；语法、用例清单、C06限定续验转换、补丁/范围核查4/4通过，
证据为`test/distributed/results/20261129T150750Z_pd34_static_2d604734`（退出码0，四格式报告）。
未编译、未运行15项原生控制回归或模型服务，静态核查不作为服务器验收。
**执行准备记录（2026-11-29，用户明确要求；结果见下文）**：用户确认修复已合并master，要求完整命令
同时包含新增15项控制回归和C组失败case。此前暂缓的15项现纳入本轮执行：服务器新建
独立目录编译PD核心，控制回归通过后再复验C06_d/C06_p，两类分别出报告，任一失败总退出码非零。
15项属于开发辅助回归，不新增到原28项验收矩阵；26项已通过范围不扩大重跑，
准备时两个C06失败项仍未验收，后续结果见下文，原FAIL报告不覆盖。命令在聊天中提供，不写入sh；
代理只做本地静态检查，尚未连接服务器或代为启动这17项。
完整命令的语法、用例清单、C06限定转换及原断言保持、补丁范围4项静态核查通过；
证据`test/distributed/results/20261129T153026Z_pd34_all_command_static_96c466a8`，退出码0；
未编译、未运行15项原生控制回归或两项真实服务复验。

<a id="pd-34-control"></a>

**服务器复验中间证据（2026-11-29，用户回传）**：目录
`test/distributed/results/20261129T154539Z_pd34_c06_retest_3fd9de53`。
新增15项控制回归均PASS，具体为P/D各7项及旧D迟到完成事件1项；该独立范围在主表
验收成功，不替代模型或KV验收。C组续验报告完成1/2项，仅列S09-C06_d PASS，
6请求/48 Token，按本项身份清理与请求范围标记成功；原C组D侧FAIL保留为历史。
当时未收到C06_p结果、整批最终清理或总退出码；用户读取exit_code时文件尚不存在。
汇总器将未完成报告标为FAIL，不能据这个中间标题认定C06_p已失败，也不能仅凭
缺少退出码断言进程仍存活；当时仅提供原目录进度、PID归属和最终结果的只读核查，不重复启动。
本段来源为用户服务器输出，非代理自行执行；编译/加载与控制子进程的独立退出码
未随本次文本回传，不补造。当前状态统一见主表。

**服务器最终验收证据（2026-11-29，用户回传；非代理执行）**：上述同一复验目录
总`exit_code=0`、`c06.exit_code=0`；`overall.json`为PASS，记录15项控制回归与2项C06，
C06报告`execution_complete=true`、完成2/2。S09-C06_d和S09-C06_p均PASS，
各6请求/48 Token，合计12请求/96 Token。结合此前逐项报告，15项控制回归全部通过；
它们独立于第9步约定的28项，不扩充该矩阵计数。此前26项成功结论保留，最终范围见主表。

服务器Git为`3cf08e88d989098f43d4f49fc4c63f8971050b93`；本轮新编译的
`build/_pd_core.so` SHA256为
`66dacfaf230bd24be3dad5d14c6a503e4e750b86ec664d48b08fb315e9db1f52`，
核心构建证据为同目录`pd34.build.json`。`artifact.build_manifest.json`另记录复用的
V66模型产物，运行参考Git为`cc678e5cc159b877377f4707a055601f61395133`。
CUDA12.6、sm70、V100 GPU0/1/2；TP1、pull、Eager、Prefix/回传关闭；D端场景为
P=GPU0、D=GPU1/2两个独立服务，P端场景为P=GPU0/1两个独立服务、D=GPU2。

最终`cleanup.json`记录26个PID，`forced=[]`、`remaining=[]`、`error=""`；
监护/测试/C06进程均已不存在或不可读，stderr为空，未生成全局执行或清理异常文件。
本轮验证真实管理接口、旧登记/绑定/历史/缓存版本索引清理、替换后请求及正常清理，
不代表非空KV目录、生成准确性或性能验收。原C组FAIL及本轮中间报告记录保留；
无需重跑本轮。代理本次只核对用户回传并更新记录，未在本地编译或执行原生/GPU测试。

</details>

<a id="pd-35"></a>

<details>
<summary>PD-35｜Pull 完整性校验与映射计算前移至读取占用之前</summary>

**记录来源（2026-11-28）**：用户要求将 Pull 图中 B 阶段前移到第 6 步之前的调整记入
PD 分离实现清单。调整方案见 [Pull 校验前移](../docs/pd_disaggregation/README.md#pull-validate-before-lease)，
当前状态统一在上方 [PD 分离总览](#pd-分离) 展示。本项与 PD-33 的接收接口统一分开验收。

**调整范围**：由 C++ 交接流程先完成源/目标元信息的完整性校验和映射计算，再申请 P 源 KV
读取占用；申请成功后才注册传输任务、发布就绪状态并提交拷贝。Python 仅承担接口适配和测试。
纯校验失败不得向 P 申请读取占用。占用后的提交失败、取消和在途保护仍保留原有收尾责任。

**验收范围与通过标准**：

- 非法源/目标 meta（身份或模型不一致、目标范围缺失/重复、源覆盖缺失）在申请占用前拒绝；
  记录实际控制调用顺序，确认未发送申请读取占用的请求、未注册任务、未提交 GPU 拷贝。
- 合法 meta 先完成校验和映射，再申请占用；只有申请成功且对应 KV 就绪才能提交拷贝。
  长 Prompt 仍按层就绪传输，不能把 meta 已有当成 KV 已算完。
- 占用申请拒绝或超时不提交拷贝；若 P 可能已经受理但响应丢失，仍须处理不确定结果并解除
  可能取得的占用。占用后发生提交失败或取消时，保留解除占用、消息补发及在途结束后回收。
- 重复请求保持幂等，不重复占用或提交，不恢复已取消请求；复验受影响的成功拉取与异常
  生命周期路径。如修改 Push 共用提交路径，补对应回归。不得仅凭原协议用例 PASS 判定此项成功。

本次仅记录需求与验收边界，未调整功能代码或流程图、未编译或运行测试；既有验收结果保持原范围。

</details>

<a id="pd-36"></a>

<details>
<summary>PD-36｜P→D 前缀命中免重复传输（push/pull）</summary>

**记录来源（2026-11-30）**：用户要求将“P 向 D 传输时，重叠的有效 KV 前缀不再传，
只传 D 缺少的部分”加入功能实现清单。功能范围见
[P→D 前缀命中免重复传输](../docs/pd_disaggregation/README.md#p-to-d-prefix-reuse)，
当前状态仅在 [PD 分离主表](#pd-分离) 维护。

**实现边界**：D 检查并保护选定副本的本地有效前缀，将命中范围绑定到本次交接；
push 由 P 跳过相应发送范围，pull 由 D 跳过相应读取范围。C++ 负责缓存匹配、
范围协商、映射与生命周期，CUDA C++ 执行必要的本地恢复及 GPU 拷贝，Python 仅做
配置、接口适配与测试。现有 D→P 回传的本地优先复用不能替代本项。
D 从本地 CPU 回载前缀的情况见 [KV-06A](#kv-06a)，与 P → D 交接并行时的页保护见 [KV-06B](#kv-06b)。

**验收范围与通过标准**：

- push/pull 分别覆盖缓存关闭、未命中、部分命中、全部命中、前缀分歧及页边界；
  核对真实目标副本、各 rank 的有效范围，拒绝身份不一致或无效的命中声明。
- 记录本次命中范围、传输映射及实际 GPU 拷贝字节；确认命中区域未被重复跨实例写入，
  缺失区域内容正确，全部所需 KV 可本地复用时无对应数据拷贝；不能仅看命中计数判通过。
- 经正式生成入口对照完整传输基线，按现行 exact → top5 → top5_near_tie 规则判定；
  短 Prompt 与长 Prompt 按层就绪均保持完整性及首 Token 生成条件。
- 验证命中缓存的占用保护、取消/失败/重复消息及资源释放，不提前淘汰或复用仍被访问的 KV。
  协议、GPU 传输、模型生成及生命周期的实际验证结果分别记录，不以局部 PASS 扩大验收。

本次仅登记需求与验收范围，未修改功能代码、未编译或运行测试；已有验收结果保持原范围。

</details>

<a id="pd-37"></a>

<details>
<summary>PD-37｜Mooncake KV 传输后端接入</summary>

**记录来源（2026-11-30）**：用户要求将 FT 与 Mooncake 的结合加入 PD 分离功能实现清单。
功能边界见 [Mooncake 后端扩展](../docs/pd_disaggregation/README.md#mooncake-backend)，
当前状态仅在 [PD 分离主表](#pd-分离) 维护。

**实现范围**：将 Mooncake Transfer Engine 作为统一 KV 交接 API 的可选后端，保留现有
CUDA IPC 路径。FT C++ 负责配置选择、内存登记、后端元信息适配、分片任务提交、完成汇总
及资源生命周期；Mooncake 负责实际数据搬运，CUDA C++ 负责必要的计算就绪同步与布局适配，
Python 仅用于启动配置、接口适配与测试。通过公开 API 接入，不修改 `third_party/`。

**验收范围与通过标准**：

- 明确记录所用 Mooncake 版本、传输协议和部署拓扑，分别核验 P→D push/pull、D→P pull；
  不支持的模式、设备或协议显式拒绝，不静默回退后宣称 Mooncake 路径通过。跨机范围单独验收，
  不改变现有单机阶段的验收结论。
- 保留请求/交接 ID、实例启动身份、模型与逻辑范围校验；按后端交换登记信息，不能把
  CUDA IPC 句柄直接作为跨机地址使用。支持不同 TP 分片及布局时须核验实际源/目标内容。
- 经正式交接入口证明真实数据经 Mooncake 搬运，记录提交量、完成量与字节数；提交成功
  不等于 KV 就绪。构建加载、协议、真实传输与模型生成分别登记验收结果；生成按现行
  exact → top5 → top5_near_tie 规则判定，既有 IPC 用例通过不能代替本后端验收。

本次仅登记功能需求；未接入依赖、未修改功能代码、未编译或运行测试。

</details>

<a id="pd-38"></a>

<details>
<summary>PD-38｜Mooncake 传输级重试与失败收尾</summary>

**记录来源（2026-11-30）**：随 PD-37 后端接入记录，单独验收底层传输可靠性。
当前状态仅在 [PD 分离主表](#pd-分离) 维护；Router 请求级重试仍归 PD-13。

**实现边界**：复用 Mooncake RDMA 后端对失败数据片段的有界重试；FT C++ 负责读取最终
完成/失败状态，并保护源/目标 KV。底层重试不以 HTTP 429/5xx 或客户端是否已有输出为条件，
不重新执行 Prefill；最终失败上报后，是否重新发起推理请求由 Router 的独立规则决定。
该能力不承诺实例重启后的 KV 断点续传。

**验收范围与通过标准**：

- 注入可恢复的真实传输故障，记录底层重试次数与最终结果，确认数据完整、没有重复完成通知，
  且不是通过 Router 新建请求尝试来代替传输重试；控制层模拟不能代替 RDMA 故障验收。
- 验证次数耗尽、传输超时及不可恢复错误：有界结束并上报失败，部分 KV 不得标为就绪或用于 Decode。
- 重试期间取消时停止后续提交；只有确认在途访问结束才能解除占用、注销内存或复用缓冲区。
  超时返回不等于实际传输结束，无法确认完成的资源须隔离，不能提前释放。
- 正常完成、失败、取消及迟到通知均只收尾一次；不与 Router 重试形成无界叠加，记录两层
  各自的尝试次数、时限和失败原因。各传输方向及实际部署范围分别记录，不扩大验收结论。

本次仅登记需求与验收边界；未实现传输重试适配、未编译或运行故障测试。

</details>

<a id="pd-39"></a>

<details>
<summary>PD-39｜PD 单副本多请求连续批处理</summary>

**记录来源（2026-12-01）**：用户要求将讨论的同副本多请求连续批处理纳入功能实现清单。
行为与语言职责见 [PD 单副本连续批处理](../docs/pd_disaggregation/README.md#pd-continuous-batching)，
当前状态仅在 [PD 分离主表](#pd-分离) 维护；多请求负载评分独立列为 PD-40。

**范围与现有边界**：P、D 均接入副本内逐轮批调度。当前原生执行适配只保存一个活动请求，
占用时其他请求等待，见 [pd_execution.cpp:190](../src/distributed/pd_execution.cpp#L190)。
本项补齐实际多请求批计算，不以多 DP 并行、HTTP 并发或只修改互斥条件代替。
普通 DP×TP 与 Attention DP/EP 分别适配、验收，后者保持组内共同轮次和通信顺序。
C++ 负责调度、逐请求 KV/采样/输出状态；CUDA C++ 负责正式批计算和同步；Python 仅作入口、
配置与测试适配。复用既有 Graph 和 KV 生命周期，新增批次形状的支持须独立验证。

**功能验收范围与通过标准**：

- 从正式 P/D 入口取得同一副本、同一模型计算轮次包含多个请求 ID 的证据；P 验证多请求
  Prefill 批次，D 验证多个 KV 已就绪请求合批 Decode，不能仅以同时提交请求判定通过。
- 批次逐轮更新：已有请求未全部结束时，容量允许的新请求可以加入；完成请求单独退出。
  准入受请求数、Token 预算与 KV 容量限制，容量不足时等待，释放后继续推进。
- push/pull 均保持每请求交接身份与 KV 就绪边界；取消、超时和抢占不破坏其他请求的 KV、
  采样状态或输出，不重复释放，不提前回收在途计算或传输仍访问的资源。
- 固定输入和逐请求生成配置，对照相应基线按 exact → top5 → top5_near_tie 接受；
  保留各请求原始输出与 WARNING。各后端、TP/DP 组合、Eager/Graph 和 Prefix 配置分别记录，
  未覆盖范围继续待验；既有 Attention 前缀/批次不变性问题不因此视为已修复。
- 既有验收记录保留原范围；性能另行测量验收，功能通过不等于吞吐或延迟收益已证实。

本次仅登记需求与验收范围，未修改执行器、未编译或运行模型测试。

</details>

<a id="pd-40"></a>

<details>
<summary>PD-40｜连续批处理下的 load 多请求统计与评分</summary>

**记录来源（2026-12-01）**：随 PD-39 记录；当前运行占用在
[pd_execution.cpp:176](../src/distributed/pd_execution.cpp#L176)仅按 0/1 计算。
当前状态仅在 [PD 分离主表](#pd-分离) 维护，本项与 [RT-01](#rt-01)实例内路由统一衔接。

**实现与验收范围**：C++ 维护各副本实际等待请求数、运行请求数和 KV 占用信息；
基础分按“等待数 + 运行数”计算，保留现有 KV 附加分结构，不能以是否忙碌代替运行请求数。
等待容量、等待传输、已就绪待调度和运行中等状态须明确统计归属；同一请求在等待/运行统计中
不重复计数，退出调度集合后及时更新，驻留的历史或待交接 KV 继续独立计入容量占用。

- 控制层分别核验运行数 0/1/多请求、等待数、KV 附加分、候选过滤与同分选择；
  单个副本运行 3 个请求时须记录为 3，不能仍计为 1。
- 随 PD-39 的正式服务验证加入、完成、取消和抢占恢复时的统计，以及负载变化后的
  实际副本选择；控制用例与真实合批集成证据分别登记，前者通过不代表后者通过。
- 不改变 Router 跨服务策略，不据此声明与 vLLM/SGLang 的评分公式完全相同。
  Python 只负责配置适配、测试编排和观测，不承担运行状态或评分的核心逻辑。

本次仅登记待办，未修改评分代码或执行测试；不能将既有 load 路由 PASS 作为多请求评分验收。

</details>

<a id="pd-41"></a>

<details>
<summary>PD-41｜普通 TP 副本 KV 容量、准入与释放统一管理</summary>

**记录来源（2026-12-01）**：用户讨论 DP4TP2 中两个 TP worker 对同一请求容量判断不同，
要求先记录统一管理的修改建议。设计及语言职责见
[普通 TP 副本 KV 统一管理](../docs/pd_disaggregation/README.md#tp-kv-coordination)，
当前状态仅在 [PD 分离主表](#pd-分离) 维护；本次只登记需求，不启动实现。

**范围与实施边界**：P、D 普通 DP×TP 每个副本独立管理容量，协调副本内所有 TP rank。
当前逐 worker 检查见 [pd_execution.cpp:217](../src/distributed/pd_execution.cpp#L217)，
仅改为取最小值不构成此项完成；复用已有整组命令与初始化/配置检查，补齐统一预算和收尾。
固定配置确认一致且建池成功；自动容量探测扩展按最小可承受容量建池，显式配置不能被静默缩减。
C++ 管理请求预算、准入预留、分配提交/回滚及幂等释放；CUDA C++ 保证实际 KV 操作和完成同步；
Python 仅负责配置、入口适配及测试。与 PD-39 的多请求调度衔接，不能用本项代替连续批处理验收。

**验收范围与通过标准**：

- 初始化与准入：TP 页大小/逻辑容量不一致不得正常接单；两个 rank 任一空间不足时，
  请求整体等待，恢复后再准入。检查与预算预留不可被并发请求穿透，增长预留及共享页不重复记账。
- 整组分配：所有 rank 准备成功后才允许本次计算或传输；注入单 rank 分配失败，核对其他
  rank 本次已分配资源和预留全部安全撤销，原有请求及缓存引用不受破坏。
- 释放与在途保护：一个 rank 释放延迟时不能提前归还整组预算；取消、超时、重复释放及
  迟到通知只收尾一次。在途计算/传输仍访问的 KV 保持占用，结束后才允许复用。
- 状态分歧与隔离：在同一操作确认点核对逻辑范围和占用，无法解释的分歧须报告并停止该副本
  新准入；不要求物理页编号或可淘汰前缀缓存一致，不把正常容量不足判作故障。其他 DP 副本独立运行。
- 保留等待取消、截止时间与超过总容量的拒绝行为；记录请求身份、操作及各 rank 的实际状态，
  核验释放后可继续接单。控制回归、真实 GPU 的 KV/资源验证和模型输出验证独立登记；
  push/pull、Prefix/Graph 与各并行配置按实际覆盖验收，生成沿用项目三级准确性规则。

既有通过项保留原验收范围；Attention DP/EP、自动探测扩展和性能收益按各自范围另验。
本次未修改功能代码、未编译或运行测试，不能以现有容量等待用例 PASS 代替本项验收。

</details>

<a id="pd-42"></a>

<details>
<summary>PD-42｜Router 请求模型名 HTTP 入口校验</summary>

**来源与范围（2026-12-01）**：用户要求实现“模型名不匹配就报错”。范围限定为现有
Router 的两个公开生成接口，在分词和路由前检查显式 `model`，流式/非流式行为一致；
不涉及多模型加载或路由。当前状态只在 [PD 分离主表](#pd-分离) 维护。

Python 实现既有 HTTP 适配层的字段校验和结构化错误响应，见
[router.py:68](../tools/weaveinfer/pd/router.py#L68)。名称必须等于当前模型标识，
否则返回 HTTP 404；空字符串或非字符串返回 400；省略或 `null` 使用当前模型。
拒绝路径不得进入分词或生成，流式请求不得提前返回 200/SSE。
部署标识与语言边界见 [功能说明](../docs/pd_disaggregation/README.md#router-request-model)。

**本次证据**：代理通过 `python3 test/distributed/pd/launch.py router_model` 在后台执行
独立 40 项 HTTP 适配回归，40/40 PASS、退出码 0。目录：
`test/distributed/results/20261201T095754Z_pd_router_model_10441c6c`。
归档包括 supervisor/test PID、完整命令、stdout/stderr、逐项响应、JSON/Markdown/CSV/XLSX
汇总及执行源码 SHA-256。两个公开接口各覆盖流式/非流式下的匹配、缺省、null、未知名称、
空字符串和四种错误类型，另覆盖直接 Token ID 输入的匹配、缺省、null 与未知名称。

测试使用真实 HTTP 与正式请求准备/响应代码；分词器、生成器和原生重试预算使用替身，
未加载 C++ 原生扩展、未运行 GPU 推理。本次未编译；原有 C++ 路由/GPU 验收保持各自范围。

</details>

<a id="pd-43"></a>

<details>
<summary>PD-43｜P 源 KV 释放：登记核对前移</summary>

**记录来源（2026-12-04）**：用户确认释放顺序应为“先核对 KV 登记 → 检查是否允许释放
→ 真正执行释放”，要求先记入功能实现清单。本次只记录需求，未修改功能代码、未编译或运行测试。
当前状态仅在 [PD 分离主表](#pd-分离) 维护；流程与语言职责见
[源 KV 释放顺序调整](../docs/pd_disaggregation/README.md#source-kv-release-order)。

**范围与实施边界**：以 D 结束读取后 P 释放源 KV 为入口，拆出无副作用的 KV 导出登记校验，
前移至释放条件检查之前；保留请求记录身份校验。不能把包含实际释放动作的整个接口前移，
也不能因身份正确就越过计算、读取和在途传输保护。校验与实际释放之间须保持登记一致，
保留必要的锁或执行前复核；无导出、已释放和重复通知仍须幂等处理。

**验收范围与通过标准**：

- 登记身份不匹配时先拒绝，不下发释放命令、不删除 KV 登记、不错误归还页占用。
- 登记匹配但仍有读取、计算或传输在途时，不执行释放；条件满足后才解除本次 KV 占用。
- 正常完成、取消、重复及迟到通知不引起提前释放、重复释放或影响其他请求；释放后新请求可继续运行。

既有生命周期验收保持原结论，本项顺序调整须另行验证。

</details>

设计说明、功能清单和四张框架图统一放在
[PD 分离设计与实现清单](../docs/pd_disaggregation/README.md)，本节继续维护待办内容与状态。

讨论边界（2026-11-25 已确认）：KV 重分片算法、meta/API 字段、内部结果流协议、
逐层传输与 CUDA Graph 的配合不再作为架构讨论待定项，具体细节留到编码阶段落实。
相关条目中的“后续补充”指实现阶段细化；保留既定功能要求及实际实现、验收状态。

<a id="repo-04"></a>

<details>
<summary>REPO-04｜本地仓库目录更名（2026-12-16）</summary>

主工作区原地更名为 `/home/project/WeaveInfer`，目录 inode 未变。旧路径
`/home/project/vllm_fastllm` 为指向该目录的相对软链接，供既有终端和工具过渡使用。
独立备份仍在 `/home/project/vllm_fastllm_backup`。本次仅迁移本机。

</details>

<a id="repo-05a"></a>

<details>
<summary>REPO-05A｜Git 工作树关联</summary>

主工作树为 sk（`e2a0a716`），两个关联工作树分别为 master（`168960af`）和分离 HEAD
（`4e3a0857`）。迁移前后核对了引用、远端地址、工作树注册信息和反向指针。

</details>

<a id="repo-05b"></a>

<details>
<summary>REPO-05B｜测试目录迁移</summary>

将本地历史结果中的 57 个绝对软链接改为相对链接，逐项比对目标路径和 inode。
按相对路径比对 5,707 个普通文件的 inode、长度和数据区摘要。保留原始日志、
报告及已执行的 PD 命令，不改写历史服务器位置。

</details>

<a id="repo-05c"></a>

<details>
<summary>REPO-05C｜编辑器索引</summary>

本机编译数据库仅转换根路径，核对全部 278 条源文件与工作目录。
VS Code 已按工作区定位索引。未运行构建或重新生成编译命令。

</details>

<a id="repo-05d"></a>

<details>
<summary>REPO-05D｜启动脚本和文档示例</summary>

V100 验收入口从脚本所在仓库定位默认构建目录，仍允许显式指定构建目录。
操作示例允许指定服务器仓库位置。仅检查路径和脚本语法，未执行 PD 启动命令、
服务器部署、模型推理或 GPU 测试。

</details>

<a id="repo-07a"></a>

<details>
<summary>REPO-07A｜原生构建目标名称</summary>

2026-12-16，迁移第 7 步。根项目改为 WeaveInfer。对照改名前的 39 个不同目标，28 个改名，
其余保留，新增 Python 安装目录准备目标。CMake 管理共享库、进程 TP、MoE、PD 与测试程序，
保留 C++ 与 CUDA 源文件列表、编译宏及 Python 扩展导出名。核对两套 Android JNI 工程和
独立 AllReduce 适配器。可选 Studio C++ CLI 默认关闭，当前仓库缺少其两个源文件，开启时明确报错。

</details>

<a id="repo-07b"></a>

<details>
<summary>REPO-07B｜原生库与 Python 安装清单</summary>

以下记录对应第 7 步，当前包名和命令见 [REPO-08B](#repo-08b) 与[接口迁移说明](../docs/migration.md)。

线程库按平台生成 `libweaveinfer_tools.so`、`libweaveinfer_tools.dylib` 或 `weaveinfer_tools.dll`。
CMake 将库放到构建目录的 `tools/ftllm` 下。Python 负责查找本地库、进程程序和版本信息，
Setuptools 打包 `weaveinfer`、`weaveinfer-nightly` 和 `weaveinfer-rocm`。可选 Pybind11
发行名为 `weaveinfer-pybind`。保留 `ftllm` 导入名和命令、`pyfastllm` 与 `_pd_core` 模块，
分别使用独立虚拟环境。仅兼容历史诊断记录中的旧 worker 哈希键，不放宽哈希比较。

</details>

<a id="repo-07c"></a>

<details>
<summary>REPO-07C｜编译安装脚本与启动示例</summary>

Bash 编译安装脚本从所在目录定位源码，默认输出目录为 `build-weaveinfer`。CUDA 稳定版、
预览版及 ROCm wheel 使用独立目录，各自的 CPU 库也单独构建。同步更新分布式运行和测试脚本、
Android JNI 加载端、Windows 工程、Docker 和 CI 产物引用。保留旧构建目录与历史测试证据。
使用 Python AST、`bash -n`、YAML/XML 解析和 Git 差异检查，不执行构建脚本。

</details>

<a id="repo-07d"></a>

<details>
<summary>REPO-07D｜线程后端原生库编译</summary>

在服务器的新构建目录配置目标平台，构建 `weaveinfer_tools`，核对实际库路径及依赖解析。
构建结果与安装后加载分别验收。

2026-12-16 在 C.66170193 复用 [REPO-09E](#repo-09e) 的 CUDA 12.6、NCCL 和
已校验的 CCCL，指定 SM70，单独构建线程后端。检查 `tools/weaveinfer/libweaveinfer_tools.so`
及构建信息、动态依赖，直接加载本轮共享库并查询 CPU、CUDA 设备注册。保留进程后端原目录。
本轮不含 wheel 安装、CLI 及模型推理。

2026-12-16 用户回传构建日志第 68–83 项，目标为 `weaveinfer_tools`。本轮和进程后端
使用不同的目标文件目录，部分 C++ 和 CUDA 源码分别编译。保留两轮产物，不重复启动。

同日用户回传 `d3aa910d` 的 `test/distributed/results/20261216T105208Z_v100_thread_b192ed62`
最终汇总。构建、动态库检查和设备注册均为 PASS，CPU 和 CUDA 均返回 True，
总结果 `THREAD BUILD + LOAD PASS`，退出码 0。这里只验证构建目录中的库。

</details>

<a id="repo-07e"></a>

<details>
<summary>REPO-07E｜进程后端原生产物构建</summary>

在 Linux 服务器启用进程后端并构建 `weaveinfer_process_tp_package`，
核对 TP、MoE 协调器、worker 和 PD 扩展的位置与执行权限。模型生成验证另计。

2026-12-16 用户回传 C.66170193 上 master `d3aa910d` 的 SM70 构建结果。
`test/distributed/results/20261216T074804Z_v100_tp_bdad941f/build` 完成 170/170，
TP、MoE 生成器、worker 和通信检查程序通过可执行文件检查，PD 扩展非空，输出
`BUILD PASS`。此次构建仅覆盖进程包及其依赖。

</details>

<a id="repo-07f"></a>

<details>
<summary>REPO-07F｜多架构及其他发行包构建</summary>

原计划检查不同架构下稳定版、预览版、ROCm 和可选绑定的 wheel 名称、元数据与文件清单。
2026-12-16 用户决定不再测试这些发行变体。[V100 本机验证包](#repo-07f1)的结果单独保留。

</details>

<a id="repo-07f1"></a>

<details>
<summary>REPO-07F1｜V100 本机验证包</summary>

在 C.66170193 新建目录，复制 [线程库](#repo-07d) 和 [进程程序及 PD 扩展](#repo-07e)，
按稳定版清单离线生成供本机 CPython 3.12 验证的 wheel。核对名称、版本和包内文件。
保留原构建目录。通用发行包脚本、多架构和其他发行变体验证仍归 REPO-07F。

2026-12-16 用户回传 C.66170193 上 `d3aa910d` 的
`test/distributed/results/20261216T110632Z_v100_wheel_9ebd224d` 汇总。
`wheel`、`install`、`native`、`cli`、`uninstall` 共 5/5 PASS，退出码 0。
本机包为 `pkg/dist/weaveinfer-0.1.7.1-cp312-none-linux_x86_64.whl`。
本轮检查了线程库、四个进程程序、PD 扩展和构建信息，未安装完整依赖或运行模型。

</details>

<a id="repo-07g"></a>

<details>
<summary>REPO-07G｜安装后的原生库加载</summary>

在干净的虚拟环境中安装对应构建产物，确认版本、命令入口与实际加载的共享库来自同一份构建。
单独验证库缺失时能明确报告失败。此项不包含模型生成和性能测试。

复用 [V100 本机验证包](#repo-07f1)，在新环境中通过 `weaveinfer.llm` 检查包内加载路径
和设备注册。只临时移走新环境中的线程库副本，在独立进程中检查缺库报错，恢复后再次导入。

2026-12-16 用户回传 C.66170193 上 `d3aa910d` 的
`test/distributed/results/20261216T111355Z_v100_loader_8a9b71e3` 汇总。
`prepare`、`load`、`missing_library`、`restore` 均为 PASS，整轮退出码 0。
按该轮命令，正常加载和恢复后均检查版本、共享库实际路径及 CPU、CUDA 设备注册，
缺库时检查异常类型、库路径和非零退出码。保留本轮虚拟环境供后续使用。

</details>

<a id="repo-07g1"></a>

<details>
<summary>REPO-07G1｜V100 安装包内的原生产物</summary>

在独立虚拟环境中隔离源码搜索路径后导入安装包，按包内绝对路径加载线程库，核对 CPU、CUDA 注册，
通过 PD 入口检查扩展路径和 ABI，核对四个进程程序的执行权限。此项不覆盖完整 Python 依赖、
线程后端模型入口的加载和缺库报错。命令行安装、版本及卸载见 [REPO-08E](#repo-08e)。

2026-12-16 用户回传 [同轮](#repo-07f1) `native PASS`。
线程库和 PD 扩展分别来自该轮 `venv/lib/python3.12/site-packages/weaveinfer/` 下的
`libweaveinfer_tools.so` 和 `pd/_pd_core.so`。该检查还覆盖 CPU、CUDA 注册、PD ABI 1
和四个进程程序的可执行权限，未启动 worker。

</details>

<a id="repo-08a"></a>

<details>
<summary>REPO-08A｜C++ / CUDA C++ 命名空间</summary>

项目代码统一使用 `weaveinfer::`。第三方 GGUF 的声明由头文件适配，定义仅对 5 个编译单元设置宏。核对 13 个包含点和桌面、Android 两套 JNI 入口，未修改第三方代码。此项只检查源码及构建配置。

</details>

<a id="repo-08b"></a>

<details>
<summary>REPO-08B｜Python 包与打包清单</summary>

源包和安装包统一为 `weaveinfer`。可选 Pybind11 扩展使用 `pyweaveinfer`，封装包使用 `weaveinfer_pybind`。验收脚本临时导入指定目录中的包，遇到异常时恢复原有模块。覆盖 399 个 Python 文件的语法检查。

</details>

<a id="repo-08c"></a>

<details>
<summary>REPO-08C｜CLI 命令与参数解析</summary>

命令和模块入口改为 `weaveinfer` 和 `python -m weaveinfer.cli`。检查 55 个 Shell 文件的语法、中英文首页共 10 条推理或导出命令的参数，使用模拟设备验证 TP 和 Attention DP/EP 配置。未执行模型推理。

</details>

<a id="repo-08d"></a>

<details>
<summary>REPO-08D｜环境变量迁移与配置读取</summary>

Python、C++ 和 CUDA C++ 使用 `WEAVEINFER_` 前缀。分开保留引擎与 NUMA 设备的数量配置，检查 CLI 读取内部认证令牌时环境报告不输出令牌。旧模型文件格式和第三方环境变量保持原样。

</details>

<a id="repo-08e"></a>

<details>
<summary>REPO-08E｜安装后的 CLI 入口</summary>

在独立虚拟环境中安装新 wheel，确认命令路径、包目录、版本一致，卸载后无旧入口残留。

2026-12-16 用户回传 [V100 本机验证包](#repo-07f1)的安装、命令检查及卸载均为 PASS。
导入包来自本轮虚拟环境，版本与命令行显示的 `0.1.7.1` 一致。帮助包含 chat、serve、router，
卸载后命令文件和包导入入口均未检出。本轮采用离线安装并跳过依赖解析。

</details>

<a id="repo-08f"></a>

<details>
<summary>REPO-08F｜GGUF 模型加载</summary>

原计划使用已有 GGUF 权重检查加载和固定输入推理。2026-12-16 用户决定不再测试此项。
已有静态检查不覆盖链接和实际推理。

</details>

<a id="repo-08g"></a>

<details>
<summary>REPO-08G｜可选 Pybind11 扩展导入</summary>

原计划构建可选绑定，安装后分别导入扩展与封装包，检查转换命令的入口。
2026-12-16 用户决定不再测试此项。已测的 PD 扩展与该可选绑定分别记录。

</details>

<a id="repo-08h"></a>

<details>
<summary>REPO-08H｜已安装 CLI 的 Qwen3 单卡生成</summary>

使用 [REPO-07G](#repo-07g) 的虚拟环境和本机 Qwen3-1.7B 权重，复用原参考环境的分词依赖。
以固定中文输入通过已安装的命令执行进程 TP1。检查程序来自安装包、实际设备、生成的
16 个 token 与命令行文本对应、KV 释放和正常退出。保存实际请求和输出供 TP4 对照。

2026-12-16 用户回传 C.66170193 上 `d3aa910d` 的
`test/distributed/results/20261216T111937Z_wheel_tp_2bef44f2` 结果。
安装包版本为 0.1.7.1，`wheel_qwen3_tp1_out16` 在 GPU 0 上生成 16 个 token，
命令行显示“长城是中国古代最伟大的军事工程之一，其历史可以追溯到公元前7”。
包内原生程序路径、KV 释放和进程退出检查均通过。输出达到指定长度，未检查完整回答质量。

</details>

<a id="repo-08i"></a>

<details>
<summary>REPO-08I｜已安装 CLI 的 Qwen3 四卡 TP 生成</summary>

同一安装包、模型和生成配置下，通过默认查找路径启动包内协调器与四个 worker。
核对四张卡、KV 释放和正常退出。将请求、输出 token 和解码文本与 [TP1](#repo-08h) 对照。
该命令只记录生成 ID，若出现分歧，保留首次差异和候选证据不足的原因，不推定 Top-5 通过。

2026-12-16 用户回传 [TP1 同轮](#repo-08h) 的 `wheel_qwen3_tp4_out16` 结果。
实际使用 GPU 0、1、2、3，原生程序路径、KV 释放和进程退出均通过。16 个 token ID
和解码文本与单卡一致，exact 为 PASS，Top-5、Top-5 near tie 均为 SKIP。
整轮 WHEEL TP1 + TP4 PASS，退出码 0。该轮未测量耗时或吞吐量。

</details>

<a id="repo-09a"></a>

<details>
<summary>REPO-09A｜四卡 V100 硬件与互联快照</summary>

2026-12-16 用户回传 C.66162909 的 nvidia-smi 输出。4 张 Tesla V100-SXM2-32GB 均在 NUMA 0，
每对 GPU 显示 NV2，卡间 12 个有向组合的 P2P 读写均为 OK。采集时没有 GPU 进程。
主机内存可用 361 GiB，/dev/shm 可用 188 GiB。该快照仅说明拓扑和访问能力，未测实际数据传输。

</details>

<a id="repo-09b"></a>

<details>
<summary>REPO-09B｜V100 编译依赖</summary>

2026-12-16 用户回传 Ubuntu 24.04、驱动 580.178.04、默认 nvcc 13.0.88、
Python 3.12.16、CMake 3.28.3、GCC 13.3 和系统 NCCL 动态库。核对本机 CUDA 12 的
SM70 目标、开发头文件、运行库、cuBLAS、NCCL 配套版本、G++ 和 Python 开发头文件。
其他服务器的工具链记录不作为本机凭据。

2026-12-16 用户补充回传 C.66162909 的 master 提交 `d3aa910d`。/usr/local 下的
CUDA 入口均指向 13.0，nvcc 的目标列表中没有 sm_70。已安装 cuBLAS 13.1.1.3、
NCCL 2.28.3 的 CUDA 13 运行库与开发包，软件包处于 hold 状态。G++ 13.3 和 Ninja 可用，
未找到 aria2c。第二次回传确认 Make 和 /venv/main/bin/python3 对应的 Python.h 可用。
该解释器未发现 pybind11、numpy、transformers、tokenizers、safetensors、torch、jinja2
和 openpyxl。主分支工作区干净。以上为准备独立环境前的系统及 Python 环境快照。

2026-12-16 用户回传同机 `d3aa910d` 的环境准备日志，
`test/distributed/results/20261216T072311Z_v100_env_ad5108f4`，PID 15231，
`V100 ENV PASS`，退出码 0。独立目录为 `/home/project/weaveinfer-env/cu126`。
nvcc 12.6.85 的目标列表包含 sm_70，CUDA runtime、cuBLAS、cuBLASLt 和 NCCL
头文件及库检查通过，Python.h 可用。实际加载该目录中的 NCCL 2.28.3（cu12）和
pybind11 2.13.6。磁盘剩余 77 GiB。本次只核对工具链和依赖，未覆盖 WeaveInfer
原生产物构建或多卡通信。后续独立核对 REPO-07E 和 REPO-09C。

</details>

<a id="repo-09c"></a>

<details>
<summary>REPO-09C｜双卡和四卡 NCCL 求和</summary>

用同一提交独立构建的检查程序和正式进程 worker，分别在 2 张和 4 张卡上执行 FP32 求和。
双卡每个 rank 的结果应为 3，四卡每个 rank 应为 10。核对进程数、NCCL 路径、实际值、
零错误元素、正常退出及汇总报告。此处不覆盖模型生成、PD 传输和性能。

2026-12-16 用户回传 C.66170193 的 `20261216T074804Z_v100_tp_bdad941f` 终端结果。
同一份构建依次输出 `tp2 PASS [3.0, 3.0]`、`tp4 PASS [10.0, 10.0, 10.0, 10.0]`，
总退出码 0。执行命令校验进程数、NCCL 后端、每卡结果及错误数，并按报告状态退出。
本地未重新运行服务器用例。

</details>

<a id="repo-09d"></a>

<details>
<summary>REPO-09D｜换机后的硬件和任务快照</summary>

2026-12-16 用户更换设备，要求重新开始。先核查新机标识、可见卡数、GPU 型号、驱动、
互联与 P2P 读写能力、GPU 和构建任务、主机内存、共享内存及磁盘空间。
不沿用 C.66162909 的设备编号、拓扑或空闲结论，不停止或重复启动已有任务。

2026-12-16 用户回传 C.66170193（主机名 e955194caf57）07:30:19 的查询结果。
4 张 Tesla V100-SXM2-32GB，计算能力 7.0，驱动 580.159.03，各卡功耗上限 250 W。
均在 NUMA 0，6 对 NV2，两个 P2P 矩阵的 12 个有向组合全部为 OK。
采集时显存占用均为 0 MiB，未见 GPU 进程或所查构建任务。主机内存可用 367 GiB，
共享内存可用 188 GiB，根目录可用 80 GiB。查询未测量实际通信性能。

</details>

<a id="repo-09e"></a>

<details>
<summary>REPO-09E｜换机后的代码和编译环境</summary>

记录实际仓库路径、分支、提交和工作区状态。核查新机编译器支持的目标架构、
CUDA 和 NCCL 开发库、构建工具及 Python 头文件与依赖。按实际设备补齐缺项，
若存在原机遗留环境先检查兼容性。实际编译与多卡通信分别在 REPO-07E、REPO-09C 验收。

2026-12-16 用户回传新机为 x86_64 Ubuntu 24.04.5，当前目录 /workspace。
所查路径未显示原有仓库、独立环境或模型。NVCC 13.0.88 的目标列表不含 sm_70，
NCCL 为 2.28.3+cuda13.0。GCC/G++ 13.3、CMake 3.28.3、Make、Ninja、Git 和 curl 可用，
未找到 aria2c。/venv/main 下的 Python 3.12.16 有 Python.h，未发现 pybind11。
本次只回传了环境盘点，原机的编译依赖验收记录不适用于新机。

2026-12-16 用户随后回传 C.66170193 环境准备末段，`V100 ENV PASS`，退出码 0。
准备命令在进入仓库后校验 master 与 `d3aa910d`。回传片段未展示 Git 状态，
构建前再次核对提交与已跟踪文件。独立目录 `/home/project/weaveinfer-env/cu126`
的 nvcc 12.6.85 列出 sm_70，CUDA runtime、cuBLAS、cuBLASLt 和 NCCL 头文件与库
检查通过。实际加载独立 NCCL 2.28.3 和 pybind11 2.13.6，磁盘剩余 77 GiB。
该次只确认新机环境准备。后续编译和 NCCL 通信结果分别见 REPO-07E 和 REPO-09C。

</details>

<a id="repo-09f"></a>

<details>
<summary>REPO-09F｜构建目录中的扩展和动态依赖</summary>

2026-12-16 用户回传 C.66170193 的 `20261216T074804Z_v100_tp_bdad941f` 加载结果。
PD 扩展来自本轮 `build/process-tp-python/weaveinfer/pd/_pd_core.so`，worker 的
CUDA runtime、cuBLAS、cuBLASLt 和 NCCL 解析至独立 cu126 环境，驱动来自系统。
命令输出 `LOAD PASS`。未覆盖发行包安装和 PD 服务传输。

</details>

<a id="repo-09g"></a>

<details>
<summary>REPO-09G｜Qwen3-1.7B 单卡生成</summary>

在 C.66170193 复用本轮进程包，以官方未量化权重和固定中文输入进行单卡贪心生成。
核对后端和实际 worker、输出长度、每步贪心选择、可解码文本、请求结束与卸载后的 KV 释放。
保存结果作为 TP2、TP4 的单卡基线。该项只覆盖单卡功能，不衡量答案质量或性能。

2026-12-16 用户回传 C.66170193 的 `20261216T080833Z_qwen3_tp_903af61c`。
tokenizers 0.21.4 的 wheel 校验通过，同一 Python 进程解压后导入时报
`ModuleNotFoundError: No module named 'tokenizers'`，退出码 1。此时尚未构造请求，
TP1、TP2、TP4 都未执行。保留首次日志，重试在新的结果目录预先解压已缓存的 wheel，
再启动解释器，复用 `/home/models/Qwen3-1.7B` 和原 SM70 构建。

2026-12-16 用户回传 C.66170193 复测目录
`test/distributed/results/20261216T081402Z_qwen3_retry_1cd8eb41`。分词器 0.21.4
导入成功，沿用 `20261216T074804Z_v100_tp_bdad941f` 构建的进程包。关于长城的中文输入
共 23 个 token，贪心生成固定 16 个 token，`qwen3_tp1_out16 PASS`。返回文本为
“长城是中国古代的一项伟大工程，始建于春秋战国时期，历经多个朝代”。
三项总结果 PASS，退出码 0。通过范围仅为用户回传的这轮生成验证。

</details>

<a id="repo-09h"></a>

<details>
<summary>REPO-09H｜Qwen3-1.7B 双卡生成</summary>

使用 REPO-09G 的权重、输入和生成参数，验证 TP2 的两个 worker 与输出，和单卡结果按
exact、top5、top5_near_tie 逐级比较。保存实际接受等级、告警、首次分歧和候选证据。

2026-12-16 用户回传 `20261216T081402Z_qwen3_retry_1cd8eb41` 中
`qwen3_tp2_out16 PASS exact []`。16 个输出 ID 及解码文本与 TP1 全部一致。
无告警，top5 和 top5_near_tie 均为 SKIP。

</details>

<a id="repo-09i"></a>

<details>
<summary>REPO-09I｜Qwen3-1.7B 四卡生成</summary>

使用 REPO-09G 的权重、输入和生成参数，验证 TP4 的四个 worker 与输出，独立对照单卡结果，
沿用相同的三级比较和证据记录规则。该项与双卡生成分别判定。

2026-12-16 用户回传 `20261216T081402Z_qwen3_retry_1cd8eb41` 中
`qwen3_tp4_out16 PASS exact []`。16 个输出 ID 及解码文本与 TP1 全部一致。
无告警，top5 和 top5_near_tie 均为 SKIP。

</details>

<a id="repo-09j"></a>

<details>
<summary>REPO-09J｜Qwen3-1.7B 普通数据并行</summary>

复用 C.66170193 进程包及 Qwen3-1.7B。4 个单卡副本按轮询策略处理 4 条并发中文请求，
以 DP1×TP1 的逐请求结果为参考。检查每卡独占、实际副本覆盖、请求编号和退出情况。
按 exact、top5、top5_near_tie 顺序逐请求判定，保留分歧证据。仅覆盖 Eager 生成与轮询分配。

2026-12-16 用户回传 C.66170193 的
`test/distributed/results/20261216T082408Z_qwen3_dp_81ca4500`，总结果 PASS，退出码 0。
`dp4_tp1_out16` 的逻辑卡分组为 [[0], [1], [2], [3]]，按请求编号 0 至 3 依次对应
副本 3、2、1、0。4 条请求均为 PASS exact，无比对告警，后两级均为 SKIP。

</details>

<a id="repo-09k"></a>

<details>
<summary>REPO-09K｜Qwen3-1.7B 数据并行和张量并行组合</summary>

复用同一进程包和模型，两个 TP2 副本分别使用逻辑卡 0、1 和 2、3。轮询处理 2 条并发中文
请求，逐请求对照 DP1×TP2。核对 worker 分组、请求编号、两副本覆盖和退出情况，
按同样三级规则记录结果。此处不覆盖 Attention DP/EP 和性能。

2026-12-16 用户回传 C.66170193 的
`test/distributed/results/20261216T082408Z_qwen3_dp_81ca4500`，总结果 PASS，退出码 0。
`dp2_tp2_out16` 的逻辑卡分组为 [[0, 1], [2, 3]]，请求 0、1 分别由副本 1、0 处理。
2 条请求均为 PASS exact，无比对告警，后两级均为 SKIP。

</details>

<a id="repo-09l"></a>

<details>
<summary>REPO-09L｜四卡 Attention DP + 专家并行的 Eager 生成</summary>

复用 C.66170193 的 SM70 进程包，使用固定种子生成的两层 FP16 小模型，5 个路由专家，
每个 token 选 2 个。关闭前缀缓存，通过正式会话并发提交 4 条请求，每条贪心生成 8 个 token。
独立 CPU 参考以自身生成历史逐步计算。合成词表的 ID 0 至 12 一一对应字符 A 至 M。
核对四个 rank、Eager 执行路径与会话退出。逐请求按 exact、top5、top5_near_tie
依次验收，保存实际等级、告警和未执行项。该项不覆盖真实权重或性能。

2026-12-16 用户回传 C.66170193 的
`test/distributed/results/20261216T084116Z_moe_ep4_f633f992`。Eager 下请求 0 至 3 分别落在
rank 0 至 3，4 条输出共 32 个 token 与独立 CPU 参考逐个一致。4 项均为 exact PASS，
后两级均为 SKIP。各卡捕获和回放均为 0，`ep4_eager_execution` 通过。

</details>

<a id="repo-09m"></a>

<details>
<summary>REPO-09M｜四卡 Attention DP + 专家并行的 CUDA Graph 解码</summary>

使用 REPO-09L 的同一份合成权重、输入与独立参考，另开四卡会话并启用 CUDA Graph。
逐请求沿用三级验收，核对四个 rank 各捕获一次且实际回放，并检查会话退出。
仅覆盖关闭前缀缓存时的解码图回放，不作为完整批次不变性结论。

2026-12-16 用户回传 C.66170193 的
`test/distributed/results/20261216T084116Z_moe_ep4_f633f992`。请求 0 至 3 分别落在 rank 0 至 3，
每卡捕获 1 次、回放 7 次。4 条输出共 32 个 token 与 CPU 参考逐个一致，均为 exact PASS，
后两级均为 SKIP。`ep4_graph_execution` 通过。与 REPO-09L 合计 8 项请求对照和 2 项执行检查，
总结果 10/10 PASS，退出码 0。

</details>

<a id="repo-09n"></a>

<details>
<summary>REPO-09N｜真实 Qwen1.5 MoE 模型文件校验</summary>

在 C.66170193 使用 `/home/models/Qwen1.5-MoE-A2.7B-Chat`，固定官方 revision
`ec052fda178e241c7c443468d2fa1db6618996be`。校验选取的配置、分词器、索引和权重文件的
长度以及上游 Git blob ID 或 LFS SHA-256，核对索引引用与 8 个分片一致。已校验文件可复用。

2026-12-16 用户回传 `20261216T085813Z_real_ep4_517b3610` 的末段汇总及退出码 0。
按本轮命令，模型版本、文件摘要或分片索引校验失败就会提前退出。依据本轮成功进入生成并完成
记录该项，回传片段未逐个展示文件摘要。

</details>

<a id="repo-09o"></a>

<details>
<summary>REPO-09O｜真实 Qwen1.5 MoE 的独立生成参考</summary>

单独准备 PyTorch 2.7.1、Transformers 4.57.6、Accelerate 1.12.0 的参考环境。用仓库中文
请求集的前 4 条，依次贪心生成 8、6、10、8 个 token，禁用 EOS 截断。检查 FP16 参考模型
在四卡上的权重和执行位置、逐请求输出及完整 logits。参考进程退出后再启动引擎会话。

2026-12-16 用户回传与 REPO-09N 同一轮的生成汇总。参考进程成功退出、四卡放置检查通过并
提供 4 条参考结果，才会完成后续对照。回传片段未逐层展示设备映射。

</details>

<a id="repo-09p"></a>

<details>
<summary>REPO-09P｜真实权重下的四卡 Attention DP + 专家并行生成对照</summary>

复用 SM70 进程产物，按 REPO-09O 的输入与参考结果核对 Eager 和 CUDA Graph，各自开关
前缀缓存。4 种配置各运行首次和重复请求，共 32 项，另有 4 项执行检查和 2 项前缀路由检查。
每条生成按 exact、top5、top5_near_tie 顺序接受，保留 WARNING、SKIP 与接受等级。核对
38 项明细、根汇总和退出码，仅覆盖这批请求的生成对照，不涵盖性能或完整批次不变性。

2026-12-16 用户回传 C.66170193 上 `d3aa910d` 的结果，目录为
`test/distributed/results/20261216T085813Z_real_ep4_517b3610/20261216T090447Z_moe_full_262a8ff5/generation`。
4 种配置 × 2 轮 × 4 条请求，加上两次前缀命中后的独立生成，共 34 项按 exact 接受，
无需进入后两级。另 4 项执行检查通过，含开启图时各卡捕获和回放检查、开启前缀缓存时的复用检查。
生成阶段及根汇总均为 PASS，38/38，退出码 0。证据来自用户服务器回传，本地未重跑。

</details>

<a id="repo-09q"></a>

<details>
<summary>REPO-09Q｜更名后 PD 协议及逻辑映射</summary>

在 C.66170193 复用更名后的 SM70 进程包，核对正式 C++ 模块路径及 41 个协议、映射、
调度和生命周期用例。要求报告 41/41 PASS、退出码 0。模拟完成通知只覆盖控制逻辑。

2026-12-16 用户回传 `d3aa910d` 本轮启动记录，服务器目录为
`test/distributed/results/20261216T092458Z_pd_base_c8c1064d`，启动脚本 PID 为 47098。
用户随后回传同一轮的阶段日志与汇总，protocol 41/41 PASS，退出码 0。REPO-09Q 至 REPO-09T
合计 120/120 PASS，总退出码 0，启动进程已结束。结果来自用户服务器，未在本地重跑。

</details>

<a id="repo-09r"></a>

<details>
<summary>REPO-09R｜更名后 PD Router 重试边界</summary>

通过 HTTP 后端注入状态码、断连、部分响应及取消，分别检查完整服务和 PD 路由的重试边界。
要求正式 C++ Router 的 20/20 项 PASS、退出码 0。

2026-12-16 用户回传 [REPO-09Q 同轮](#repo-09q) router 20/20 PASS，阶段退出码 0。

</details>

<a id="repo-09s"></a>

<details>
<summary>REPO-09S｜更名后 PD 副本配对控制</summary>

注入 GPU 拓扑和控制 RPC，核对副本选择、方向性、预留冲突、取消及身份拒绝。
要求 35/35 项 PASS、退出码 0。真实 GPU 传输单列在 REPO-09T。

2026-12-16 用户回传 [REPO-09Q 同轮](#repo-09q) pairing 35/35 PASS，阶段退出码 0。

</details>

<a id="repo-09t"></a>

<details>
<summary>REPO-09T｜更名后 PD 跨进程 KV 传输</summary>

在四卡 V100 复用 CUDA 12.6 核心和运行库。针对 pull 和 push 各检查 6 种逻辑 TP 组合，
以及 4 种非法请求和 2 个取消时点。核对实际 GPU 的 KV 内容、保护区、拒绝后的无写入及资源释放。
要求 24/24 项 PASS、退出码 0。分片可复用物理卡，独立 P/D 模型服务的生成对照在本轮之外。

2026-12-16 用户回传 [REPO-09Q 同轮](#repo-09q) ipc 24/24 PASS，阶段退出码 0。

</details>

<a id="repo-09u"></a>

<details>
<summary>REPO-09U｜Qwen3-1.7B 普通 TP2 完整服务基线</summary>

在 C.66170193 复用 SM70 进程包和本地 Qwen3-1.7B，以 GPU 2、3 运行完整服务和独立 Router。
关闭 CUDA Graph、前缀缓存及自定义 AllReduce。覆盖输入长度 1、128、511、512、513 的普通和
流式生成、仅首 token、固定种子采样、并发 2/4 及三轮完整历史。要求 15/15、21 条基线请求与
输出完整、两个 rank 的 NCCL 计数有增量且服务正常卸载。录制完成后释放 GPU，再启动分离服务。

2026-12-16 用户回传 C.66170193 的 `test/distributed/results/20261216T094221Z_qwen3_pd_fcda319d`，
整轮 45/45 PASS，退出码 0。按本轮命令，完整服务的 15 项和 21 条基线记录检查通过后才继续
pull、push 对照。回传末段未逐项展示基线或 NCCL 计数。结果来自用户服务器，本地未重跑。

</details>

<a id="repo-09v"></a>

<details>
<summary>REPO-09V｜Qwen3-1.7B 四卡 PD 生成对照（pull）</summary>

按 [本机拓扑](#repo-09d) 分配 P 端 GPU 0、1 和 D 端 GPU 2、3，均为普通 TP2。
沿用 REPO-09U 的模型、执行配置和请求，逐条核对 21 次生成，要求 15/15 项 PASS。
核对两端 NCCL 计数、D 端实际拉取 KV 的批次和字节增量、请求配对、释放和正常卸载。
公开 HTTP 入口在 token 不一致时缺少候选证据，依现有验收器保留差异并报错。未启用 D→P 回传。

2026-12-16 用户回传 [REPO-09U 同轮](#repo-09u) 的 push 结果与总汇总。脚本按 full、pull、
push 顺序执行，任一检查失败即中止。由整轮 45/45 PASS、退出码 0 确认 pull 15/15 项及 21/21
条逐 token 对照通过。回传末段未列出 pull 的实际传输字节数。

</details>

<a id="repo-09w"></a>

<details>
<summary>REPO-09W｜Qwen3-1.7B 四卡 PD 生成对照（push）</summary>

沿用 REPO-09V 的设备布局和 REPO-09U 的基线，独立启动 push 模式。要求 15/15 项 PASS、
21 次生成逐条核对，检查两端 NCCL 计数、P 端实际推送 KV 的批次和字节增量、请求配对、
释放及正常卸载。本轮只验收生成与交接，不衡量性能或批次不变性。

2026-12-16 用户回传 [REPO-09U 同轮](#repo-09u) 服务退出检查后的 `push PASS 15/15 exact 21/21`，
整轮 45/45 PASS，退出码 0。回传末段未列出 push 的实际传输字节数。

</details>

<a id="repo-09x"></a>

<details>
<summary>REPO-09X｜Qwen3-1.7B TP2 完整服务基线（Graph + Prefix）</summary>

复用 REPO-09U 的模型和固定输入 ID，在 GPU 2、3 开启解码 CUDA Graph 与前缀缓存，
重新录制 15 个用例、21 条请求的完整服务输出。核对两个 rank 的 NCCL、捕获、回放、前缀命中
和复用 token 增量，保留前后快照及基线摘要。要求服务正常卸载，旧 Eager 报告保持不变。

2026-12-16 用户回传服务器 C.66170193（`d3aa910d`）的末段日志。目录为
`test/distributed/results/20261216T095157Z_pd_graph_prefix_cc3ea48b`。
命令按 full、pull、push 串行执行，前一阶段的生成、执行路径及卸载检查通过后才继续。
整轮 45/45 PASS、退出码 0，涵盖完整服务的 15 项、21 条基线记录。回传末段未列出基线计数。

</details>

<a id="repo-09y"></a>

<details>
<summary>REPO-09Y｜四卡 PD 生成对照（Graph + Prefix，pull）</summary>

P 端 GPU 0、1 使用 Eager，D 端 GPU 2、3 开启解码图，双端开启前缀缓存。对照 REPO-09X
的 15 项、21 条请求，核对两端实际 NCCL、D 端图捕获与回放、KV 拉取增量、请求配对、释放和卸载。
P 端用各 rank 的命中与复用增量或本轮请求的本地复用记录确认命中。同一逻辑 token 不跨 rank
重复累计。D 端接收 P 端的 KV，不要求本地前缀命中。未开启 D→P 回传。

2026-12-16 依据用户回传的 [REPO-09X 同轮](#repo-09x) 总汇总和顺序检查，确认 pull 阶段
15/15 项通过，21/21 条请求逐 token 匹配基线。回传末段未列出 pull 传输量或各卡计数。

</details>

<a id="repo-09z"></a>

<details>
<summary>REPO-09Z｜四卡 PD 生成对照（Graph + Prefix，push）</summary>

按 REPO-09Y 的设备和执行配置独立启动 push 服务。对照 REPO-09X 的 15 项、21 条请求，
核对 P 端实际前缀复用和 KV 推送增量、D 端图捕获与回放、双端 NCCL、请求配对、释放和卸载。
两种传输方向分别保存记录，仅验收本轮配置下的功能，不作性能或完整批次不变性结论。

2026-12-16 用户回传 [REPO-09X 同轮](#repo-09x) 服务退出检查后的 `push PASS 15/15 exact 21/21`。
P 端每个 rank 的 NCCL 调用 1,176 次，图捕获及回放均为 0，前缀命中 4 次、复用 768 个 token。
请求级本地复用合计 2,944 个 token，与 rank 计数分开记录。P 端推送 811,761,664 字节，共 1,176 批。
D 端每个 rank 的 NCCL 调用 10,192 次，图捕获 21 次、回放 161 次，本地前缀命中及复用均为 0。
本次 push 由 P 端发起，D 端主动复制的字节数和批次数均为 0。

</details>

<a id="repo-10a"></a>

<details>
<summary>REPO-10A｜四卡 V100 关闭前缀缓存的 MoE 批次不变性抽查（Eager）</summary>

复用 [REPO-09N](#repo-09n) 的 Qwen1.5-MoE-A2.7B-Chat 和 SM70 进程包。启用固定配置的
专家 GEMM，关闭前缀缓存。输入为 1、2、3、4 循环拼成的 1,024 个 token，固定贪心生成
128 个 token。按并发 1、4、8 同时提交，各 5 轮，共 65 条，含首轮单请求基线。
记录实际专家后端、各轮联合执行、请求释放和正常卸载。保留完整 token 及第 2、79、99 步的
候选依据。按 [QA-01](#qa-01) 对每条请求逐级判定，缺少首差位置的必要证据时报告失败。
单独统计逐 token 完全一致的请求数，候选级接受保留差异，不据此认定批次不变。

2026-12-16 用户回传 C.66170193 上 `d3aa910d` 的结果，目录为
`test/distributed/results/20261216T100730Z_moe_invariant_off_fd043d4c`，退出码 0。
专家后端 `cutlass_sm70_moe_experts_v1` 实际启用。Eager 三组分别记录 5、20、40 条 exact，
四卡捕获和回放均为 0。首组第 1 条为基线，去除自身比较后其余 64 条均与基线逐 token 一致。

</details>

<a id="repo-10b"></a>

<details>
<summary>REPO-10B｜四卡 V100 关闭前缀缓存的 MoE 批次不变性抽查（CUDA Graph）</summary>

独立启用解码图，沿用 [REPO-10A](#repo-10a) 的输入、采样、单请求基线和逐条判定规则。
并发 1、4、8 各 5 轮，共 65 条。核对四个 rank 的专家 GEMM、图捕获及实际回放、请求释放
和正常卸载。两组抽查仅覆盖当前输入和提交方式，不覆盖 [EP-01](#ep-01) 的缓存差异，
也不替代 [EP-02](#ep-02) 的完整矩阵。

2026-12-16 用户回传 [REPO-10A 同轮](#repo-10a) Graph 三组分别为 5、20、40 条 exact。
并发 1、4、8 的独立会话中，每卡各捕获一次，回放次数依次为 635、635、1,270。
两种模式共生成 130 条，排除基线自身后 129/129 条完整输出一致，生成对照 PASS、退出码 0。

</details>

<a id="repo-10c"></a>

<details>
<summary>REPO-10C｜四卡 V100 热缓存单请求生成对照</summary>

复用 [REPO-10A](#repo-10a) 的单请求基线、模型和固定输入。Eager、CUDA Graph 各开独立
会话，每个 rank 预热一次，随后各运行 5 次单请求。核对每条复用 1,023 个 token、计算 1 个
token，检查专家后端、图执行及资源释放。逐条比较 128 个输出，按 [QA-01](#qa-01) 记录等级。
只在第 2、79、99 步保留候选，其他位置首差缺证据时保留失败。单独报告完全一致数和首差，
候选接受不能证明 [EP-01](#ep-01) 的历史分歧已解决。

2026-12-16 用户回传 C.66170193 上 `d3aa910d` 的汇总，目录为
`test/distributed/results/20261216T102843Z_moe_prefix_check_1598d7cf`。
四组生成对照 PASS，退出码 0。用户回传的 `stdout.log` 第 12、22–23、42–43、55–60 行
显示 Eager 和 Graph 各 5 条均复用 1,023 个 token，第 99 步基线为 20，实际为 3。
本项共 10 条 Top-5，预热不计入。与 [REPO-10D](#repo-10d) 合计 40/90 exact、50/90 Top-5。

</details>

<a id="repo-10d"></a>

<details>
<summary>REPO-10D｜四卡 V100 每轮清空缓存后并发 8 的生成对照</summary>

使用 [REPO-10C](#repo-10c) 的输入、基线与判定规则。Eager、CUDA Graph 各运行 5 轮，
每轮清空四个 rank 的前缀缓存再同时提交 8 条。按各请求实际复用量区分未命中与复用 1,023 个
token 的请求，核对每个 rank 两种路径均有执行。每种模式保留 40 条结果，分组报告完全一致数、
首差位置与双方 token ID。只验证所选配置，不改历史 [EP-02](#ep-02) 全链路结论。

2026-12-16 用户回传 [REPO-10C 同轮](#repo-10c) 生成对照 PASS，退出码 0。
用户回传的 `stdout.log` 第 31–33、51–53、55–60 行显示 Eager 和 Graph 各有 20 条
未命中请求与基线完全一致，另各有 20 条复用 1,023 个 token 的请求通过 Top-5。
40 条命中请求首差均为第 99 步，基线 20、实际 3。未定位具体原因。

</details>

<a id="repo-10e"></a>

<details>
<summary>REPO-10E｜四卡 V100 无前缀缓存的 Qwen1.5 MoE 端到端性能对照</summary>

复用 [REPO-10A](#repo-10a) 的模型、输入、固定专家 GEMM 和 Attention DP4 + EP4 配置，
对比 Eager 与解码 CUDA Graph。每种模式分别跑并发 1、4、8，均预热 1 轮，独立计时 5 轮。
同并发下核对输出历史、零前缀复用和实际执行路径。要求 6 项报告完整、退出码 0，
保留原始样本、整批耗时中位数及 P95、CV、输出吞吐量、首 token 和相邻 token 延迟。
仅按同并发的 Eager 与 Graph 整批耗时中位数计算比值，不设加速门槛。
该对照仅用于当前版本的端到端测量，不能推导单算子或更名前后的性能变化。

2026-12-16 用户回传 C.66170193 上 `d3aa910d` 的 MoE PERF PASS 6/6，退出码 0。
服务器结果目录为 `test/distributed/results/20261216T112759Z_moe_perf_off_3db7f6e4`。
以下保留终端汇总，耗时单位为 ms，TTFT 与 ITL 均取中位数。原始逐轮样本留在服务器报告中。

```text
模式 并发 整批中位ms P95ms CV% TTFTms ITLms 输出token/s 加速比
Eager 1 8226.165 8254.693 0.522 484.807 60.547 15.560 1.000
Eager 4 8836.880 8844.405 0.131 825.308 62.544 57.939 1.000
Eager 8 20438.903 20701.146 4.208 5007.586 73.236 50.101 1.000
Graph 1 8156.878 8168.993 0.090 426.010 60.515 15.692 1.008
Graph 4 8761.870 10232.800 6.458 829.590 62.112 58.435 1.009
Graph 8 20332.974 20435.873 0.243 5691.148 73.189 50.362 1.005
```

本次测得 Graph 的整批耗时中位数比同并发 Eager 低 0.518%–0.849%。
并发 4 时 Graph 的吞吐量最高，整批 P95 耗时较 Eager 增加 15.698%。
每组仅测 5 轮，P95 取这 5 轮的最大值，不能据此判定稳定的尾延迟趋势。

</details>

<a id="doc-03"></a>

<details>
<summary>DOC-03｜WeaveInfer 中英文首页与架构说明</summary>

2026-12-16，迁移第 6 步。[中文首页](../README.md)与[英文首页](../README_EN.md)
介绍项目定位、进程和线程后端的适用范围、双卡 Qwen3 启动、HTTP 请求及量化路径。
四卡示例区分完整副本、张量切分和专家分片，并说明预填充与解码之间的 KV 交接。
保留 FastLLM 来源、原参考资料和 Apache 2.0 许可链接。

核对每版 52 个本地链接、6 段 Bash 语法、5 条 CLI 调用和聊天请求体，
检查其他文档的 7 处首页锚点引用。用模拟设备清单核对双卡预览和 4 种四卡分组。
范围仅限文档，未编译、启动服务或执行 GPU 推理。

</details>

<a id="doc-02"></a>

<details>
<summary>DOC-02｜TP 框架图与配套 README</summary>

2026-11-30 用户要求绘制 TP 框架图，放入 `docs` 并附 README。
交付入口为 [TP 框架说明](../docs/tp/README.md)，配图为
[可编辑 SVG](../docs/tp/images/tp_framework.svg)。

范围：以普通进程 TP 的稠密 Qwen3、DP=1 / TP=4 为示例，展示请求入口、C++ 协调器、
每卡 worker、权重与 KV 切分、层内两次 AllReduce、词表分片返回与采样；旁注区分线程
后端，并说明 KV 头复制、双卡自定义规约及图示适用边界。README 列出模块职责、
实现语言、调用边界和当前代码行号。

验证记录：图文与当前源码静态核对完成，47 个本地链接及源码行号目标有效，SVG XML、
标题与替代描述、无外部图片资源检查通过；完成文本宽度估算和差异空白检查。
未执行浏览器渲染检查、本地编译或 GPU 测试；本项仅验收文档，不改变 TP 功能、
准确性或性能验收状态。当前状态统一见主表 DOC-02。

</details>

<a id="doc-01"></a>

<details>
<summary>DOC-01｜PD 设计、功能清单与框架图整理｜验收成功</summary>

**当前状态（2026-11-27）**：实现：已实现；验证：已通过（文档检查）；验收：验收成功。
**下一步**：保留说明；功能验收单独跟踪。

本项验收仅限设计文档和图片整理，不代表 PD 功能验收。

原始需求与历史记录：

- [x] **PD 文档整理：统一设计、功能清单与框架图入口。**
  记录日期：2026-11-26。状态：验收成功（仅文档整理）。主文档迁移至
  [PD 分离设计与实现清单](../docs/pd_disaggregation/README.md)，四张最终版图片在其
  `images/` 子目录按章节引用；图 4 采用简化重绘版，旧版图片与生成记录归档保存。
  验证：22 个原有功能章节的要求保留，文件、图片与章节锚点链接检查通过；
  未编译、未运行推理测试，不改变各项 PD 功能的待实现与验收状态。

</details>

<a id="pd-06"></a>

<details>
<summary>PD-06｜PD 准确性判定规则</summary>

**本次范围（2026-11-28）**：仅调整既有输出比较及报告规则：
exact → top5 → top5_near_tie 逐级比较，任一通过即接受，未通过单项 WARNING，
后续等级 SKIP；三项均未通过才准确性整体 FAIL，不追加 numeric。
执行故障、证据缺失或未完成的比较不能伪造通过。

**范围纠正**：保留 `93d05383` 中的三级接受规则；撤销代理在 `c176e78d` 和 `17ec4c2e`
超范围增加的正式候选接口、普通 TP/Attention/Session/Router 改动、配套检查及后台构建工具。
代码恢复至这些扩展之前，不新增采集能力，不安排编译或服务重启；此前给出的构建命令作废。
用户已回传通过的 PD-E03 运行核查保持验收成功；PD-E04 仅保留撤回前版本的历史记录。

**既有验证证据**：QA-02 中 PD 专项 4/4 Python 回归通过；共享比较器使用已有完整输出与
候选进行三级判定，Token-only 入口 exact 不同时保留 WARNING，并明确说明候选证据缺失。
两条原生贪心证据按 Top5 接受仍列 PD-E02；不扩大为原采样或完整 PD-V62 通过。

**撤回验证（2026-11-28）**：功能源码与扩展前 `f5e036e1` 完全一致，净差异仅为本待办记录。
两份后台Python回归14/14、4/4通过，退出码均0；未编译、未运行GPU。四格式证据：
`test/distributed/results/20261128T141404Z_pd_rules_restore_test_generation_alignment_fa3019d4`、
`test/distributed/results/20261128T141404Z_pd_rules_restore_test_pd_generation_acceptance_b4fc6405`。


</details>

<a id="pd-07"></a>

<details>
<summary>PD-07｜普通 DP×TP / Attention DP/EP 四种组合</summary>

**验证证据（用户回传，2026-11-27）**：[PD-V06](#pd-v06)、[PD-V07](#pd-v07) 覆盖普通 TP1→TP1、pull/push、Graph/Prefix 关闭的真实模型生成。其他 Graph/Prefix 配置、并行规模及 Attention DP/EP 组合不在该范围内；当前状态及下一步见上方主表。

原始需求与历史记录：

- [ ] **PD 分离：支持普通 DP×TP 与 Attention DP/EP 的四种 P/D 组合。**
  实现：仅记录功能范围，尚未实现。验证：无该功能的验收结果。
  下一步：补充 P/D 角色划分、连接方式和四种组合的实施方案。

</details>

<a id="pd-08"></a>

<details>
<summary>PD-08｜Qwen2 MoE 普通进程 DP×TP｜部分验收</summary>

**验证证据（用户回传，2026-11-27）**：模型执行器构建、普通 TP1 完整服务基线及 [PD-V06](#pd-v06)、[PD-V07](#pd-v07) 的真实 Qwen2 MoE pull/push 生成对照通过；其他 DP/TP 规模与混合部署仍独立验证，当前状态及下一步见上方主表。

原始需求与历史记录：

- [ ] **PD 分离前置能力：支持 Qwen2 MoE 普通进程 DP×TP。**
  补齐未量化 Qwen2 MoE 的普通进程 TP 正式执行路径，并接入普通 DP 多副本流程；
  同一模型、同一份权重可分别通过普通 DP×TP 和 Attention DP/EP 执行，两种模式均可承担 P 或 D。
  复用已有加载、算子、KV 管理和调度能力，不能仅放开模型类型检查；模型执行与 PD 交接分别验收。
  记录日期：2026-11-24。实现：要求已确认，尚未实现。验证：无该普通 DP×TP 路径及混合 PD 的验收结果。
  下一步：补充模型接入与并行执行方案。功能定义见
  [Qwen2 MoE 普通进程 DP×TP 支持](../docs/pd_disaggregation/README.md#qwen2-moe-普通进程-dptp-支持)。

</details>

<a id="pd-09"></a>

<details>
<summary>PD-09｜KV 重分片、映射与布局对齐｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（protocol / IPC 用例）；验收：部分验收。
**下一步**：补真实模型、布局复用与副本隔离验收。

**本次验证更新（用户确认）**：[PD-V02](#pd-v02) 的逻辑映射和 [PD-V04](#pd-v04) 的真实 GPU 内容检查均已通过；真实模型布局复用与完整部署验收继续保留。

原始需求与历史记录：

- [ ] **PD 分离：支持 KV 重分片、分片映射与布局对齐。** P/D 两端 KV 分布不同时，支持不同 TP 规模间的
  切分、合并和必要的复制；仅改变普通 DP 副本数量时，不要求按头重新切分。
  Router 选择 P、D 服务，路由或服务内部 DP 调度确定目标副本；独立 KV 交接模块负责
  源/目标 rank、KV 头或相应缓存分片、层与 Token 范围、读写位置及偏移的映射和实际传输。
  拓扑与布局不变时可复用握手生成的映射，每个请求仍须绑定自己的 KV 块号、有效范围和读写位置。
  例如 P 为 DP1×TP2、D 为普通 DP4×TP1：先从 D 的四个副本中选一个，再把 P 的两个 TP 分片
  汇集到该副本，执行 TP2→TP1 对齐，不将同一请求拆给四个独立 D 副本。
  允许各 P rank 直接传到目标对应区域，不强制先在 P 合并；推送与拉取复用同一映射能力。
  记录日期：2026-11-24。实现：职责分工及对齐要求已确认，尚未实现。
  验证：无 KV 重分片、目标副本隔离、内容与位置一致性的正确性和性能验收结果。
  下一步：补充源/目标布局适配、映射接口及传输方案。功能定义与示例见
  [分片映射与职责分工](../docs/pd_disaggregation/README.md#分片映射与职责分工)。

</details>

<a id="pd-10"></a>

<details>
<summary>PD-10｜Router 服务路由、P/D 配对｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（Router 20/20）；验收：部分验收。
**下一步**：正式模型服务 P/D 配对联调。

**本次验证更新（用户确认）**：[PD-V03](#pd-v03) 已验证正式 Router 配合 HTTP 故障注入的重试边界；真实 P/D 模型服务配对尚需集成验收。

<a id="pd-step9-case-plan"></a>

**第9步主要用例筛选（2026-11-29，用户已确认范围）**：用户要求从每类中筛选主要场景，
并明确回复“ok就按照这个策略来”。本轮范围固定为 **28 个独立 case**，原先未执行的
101 项规划中其余 73 项暂缓，不自动接着展开。范围确认不等于测试通过。
沿用原编号以便追踪被保留的场景；不重新编号为另一套已通过用例。

2026-11-29 用户回传 A 组首次执行报告，证据见下文；当前状态以主表各项为准。
已交付的 inline 后台命令先用 1P+2D 验证 D 端七种策略，正常卸载后切换 2P+1D
验证 P 端 kv_aware。启动前核对 V109 归档、已有任务、端口、GPU 占用及产物身份，
保留公共锁与阶段防重。此次在 A02 就绪阶段停止，未执行后续部署切换。

<a id="s09-a01-d"></a>
<a id="s09-a02-d"></a>
<a id="s09-a03-d"></a>
<a id="s09-a05-d"></a>
<a id="s09-a13-d"></a>
<a id="s09-a14-d"></a>
<a id="s09-a15-d"></a>
<a id="s09-a11-p"></a>

**A 组续验确认（2026-11-29，用户服务器结果）**：用户明确回传
“第9步 A组剩余七策略续验: PASS”。按已交付命令的约定范围，确认 A02_d、A03_d、
A05_d、A13_d、A14_d、A15_d、A11_p 七项通过；原 A01_d 的通过保持有效。
范围为上述各策略的实际选路、完成请求、P/D交接身份、资源释放及本轮正常清理，
部署为普通 TP1、pull、Eager，kv_aware仅P端开启Prefix。未验生成准确性或性能。
本次仅收到续验PASS标题，详细运行目录、退出码文本和逐项计数未回传，不能编造；
这是用户确认，非代理自行运行。首次A02启动超时及原退出码保留，续验通过不等于
已证明首次超时发生于模型指纹计算。当前状态统一见主表；当时准备接续B组4项，
后续B组用户确认见下文。

**A 组首次服务器证据（2026-11-29，用户回传；非代理本地执行）**：
目录 `test/distributed/results/20261129T124243Z_pd_s09a_policies_2f224565`；
报告完成 2/8 项，A01_d PASS（4 请求、32 Token），A02_d FAIL（`Router未就绪`）。
A02 的就绪门槛是登记齐三个健康服务，等待上限 120 秒，位于本项生成请求之前；
该报告不能定位具体探测异常或启动阻塞。后六项未执行，不将整批 FAIL 覆盖 A01 成功。
用户随后回传诊断：总退出码及 worker 退出码均为 1，测试/监护进程均已退出；
三个模型服务退出码均为 143，两个 Router 均为 -15，`cleanup.json` 的 forced、
remaining 均为空且 error 为空。A02 未生成 observer 快照，stderr 只有与 A01 相同的
可选框架提示。故障范围缩小到 Router 初始化/观测线程建立之前附近，现有日志不能
定位具体阻塞语句；不将缺少快照直接认定为随机策略、GPU 通信或模型加载错误。
A01 最后周期快照仍有租约，不等同于请求结束后的快照；本项保存的完成/释放断言
和 PASS 保留。`execution_complete=false` 表示本批没有全部完成，原进程已结束。

**续验命令与本地检查记录**：原命令每个 Router 启动均重新读取完整权重计算指纹；这是真实
重复开销，但尚无线程栈证明它就是本次超时原因。已交付剩余 7 项（6D＋P kv_aware）
inline 后台命令：复用当前模型服务按正式入口计算且三端一致的模型指纹，启动前再次
核对各端 role/model/boot/健康，保留实际选路与请求/释放断言；增加启动阶段、HTTP
健康响应/异常、失败时服务状态与线程栈。沿用防重、产物摘要、端口/GPU 空闲检查、
正常清理和四格式报告，新建续验目录，不覆盖原 FAIL 或重跑 A01。
本地仅完成语法与纯 Python 替身检查，日志位于
`test/distributed/results/20261129T130138Z_pd_s09a_resume_static_35ae5c9e`，退出码 0；
本地未修改功能代码、未编译/加载原生或运行 GPU。随后用户确认服务器续验PASS，见上文。

使用当前 GPU0/1/2，普通 TP1、pull 基础配置，顺序采用 1P+2D、2P+1D 两种部署。
每个 P/D 都是独立服务。2026-11-29 源码核对发现 D 的普通 KV 接收/Decode 路径
不发布用于 kv_aware 正向选择的真实前缀缓存；用户明确选择“kv_aware 改验 P，其余
7 项验 D”。因此只将 S09-A11_d 改为 S09-A11_p，并在该项开启 P Prefix 以取得
实际缓存页/发布记录，其余七项双端 Prefix 关闭。总数仍为 28，不把 P 端结果扩大为
D 端 kv_aware 验收；D 端正向缓存选路仍未覆盖，后续另行明确实现与验收范围。

| 分组 | 本轮保留的独立 case | 数量 | 通过范围 |
| --- | --- | --- | --- |
| A 策略分发 | A01、A02、A03、A05、A13、A14、A15 为 `_d`，A11 为 `_p` | 8 | 八种策略各一条核心实际分发路径；kv_aware 仅验 P |
| B 不健康目标排除 | B01、B07，各展开 `_p` / `_d` | 4 | round_robin 和 sticky_least_loaded 排除不健康目标 |
| C 注册与身份变更 | C01、C03、C06，各展开 `_p` / `_d` | 6 | 新注册可选、注销停止分流、同 URL 更换实例后旧身份清理 |
| D 健康摘除与恢复 | D04、D05，各展开 `_p` / `_d` | 4 | 连续失败达到阈值后摘除；连续成功达到阈值后恢复 |
| E 会话绑定 | E02、E04，各展开 `_p` / `_d` | 4 | TTL 到期后重新选择；故障改绑后原服务恢复不强制迁回 |
| F 配置生效 | F01、F05 | 2 | 默认策略；P/D 显式使用不同策略 |
| 合计 | 完整名称统一加 `S09-` 前缀 | 28 | 本轮精简范围；执行证据见下文各项记录，当前状态见主表 |

- A 组八项分别验证：轮询顺序；随机分发目标合法；二选一按有效负载选择；
  cache_aware 优先高前缀匹配；kv_aware 根据真实缓存记录选择；一致性哈希稳定
  映射；rendezvous 哈希稳定映射；sticky 新会话按活跃会话数选择。
  随机策略不以少量请求的均匀比例作为通过门槛；不把请求次数统计当作性能结果。
  命令通过正式 C++ Registry 进行选路，只读保存选择前状态；不注入假负载/缓存。
  二选一用实际后台生成形成负载差；kv_aware 核对 P 原生缓存页、健康发布目录和
  真实选路；哈希用覆盖两服务的固定会话键核对目标与重复稳定性。所有请求保存实际
  输出 Token，核对 P/D 请求/交接身份、完成及释放。本地仅完成语法与纯 Python
  替身检查，未编译、未加载原生产物或运行模型/GPU；该检查不计作八项实服务验收。
- B 组保留普通轮询和带绑定的 sticky 两条代表路径，既检查健康候选过滤，也检查
  旧绑定不能绕过健康过滤；剩余六种策略的不健康场景分别暂缓，不据此宣称已覆盖。
- C03 同时核查注销对象的绑定/缓存清理，这是该注销操作的预期结果；C06 保留已知
  PD-34 问题的真实实例替换场景，不以重启 Router 代替旧登记清理。重复注册、显式
  重新注册、同实例仅 boot 变化分别暂缓。
- D04/D05 默认失败阈值为 3、恢复阈值为 2，检查达到阈值前后的候选资格和实际
  新请求去向，故障侧 P/D 分别执行并核对另一侧健康状态隔离。健康变化由真实周期
  探测触发，不能用直接修改注册表代替；恢复用例也须观察不健康期间继续探测。
- E02 检查闲置到期清除并重新选择；E04 先形成有效绑定、故障后改绑，再恢复原服务，
  核查不强制迁回。准备步骤不另计重复请求；结果只覆盖这两个绑定场景。
- F01 核查未指定策略时 P/D 都采用 cache_aware；F05 使用公共策略 random、
  显式 P=round_robin、D=cache_aware，在 2P+1D 布局核查配置覆盖与 P 实际轮询。
  D 多候选的 cache_aware 行为由 A05 独立验证；不宣称 P 端八策略全部通过。

<a id="s09-b01-d"></a>
<a id="s09-b07-d"></a>
<a id="s09-b01-p"></a>
<a id="s09-b07-p"></a>

**B组验收记录（2026-11-29，用户服务器结果）**：用户明确回传
“第9步 B组不健康服务排除: PASS”。按已交付命令的约定范围，确认B01_d、B07_d、
B01_p、B07_p四项通过：轮询及sticky两种策略在P/D侧排除不健康目标，含旧会话
不再选择故障目标、实际请求完成、P/D交接身份、资源释放及本轮正常清理。
本次仅收到PASS标题，详细运行目录、退出码文本和逐项计数未回传，不补造；
这是用户确认，非代理自行运行。当前状态见主表，不重复启动已通过的B组。

**B组执行准备记录（2026-11-29，用户明确要求执行不健康服务排除4项）**：此前提供完整
inline 后台命令，由用户在服务器执行。读取A组七项续验PASS归档，核对完整七项、
退出码、正常清理及执行代码摘要；复用已验收的启动、产物/GPU/端口检查和正常卸载
逻辑。新增代码限Python测试编排与只读观测，不改生产路由或第三方代码。
顺序采用GPU0 P＋GPU1/2两个D，以及GPU0/1两个P＋GPU2 D；普通TP1、pull、Eager，
Prefix和回传均关闭。每个部署上分别启动轮询、sticky两个独立Router，保留真实
请求完成和旧会话绑定证据后，只停止本轮创建的同一个目标服务，再由正式周期健康
探测标为不健康；不调用注销、不直接设置健康状态、不重启Router来替代过滤验证。
每项6次257 Token输入、8 Token输出，共24请求/192 Token；分别核对选路前健康
状态、故障服务登记仍在、旧会话不选故障目标、实际P/D请求/交接身份、完成与释放。
共享故障准备不合并四项验收结果；逐项报告并在失败时保留已执行部分和非零退出码。
本轮不覆盖阈值边界、恢复、准确性或性能；这些范围不因B组通过而自动完成。
阶段防重与公共锁、独立目录、PID/命令/日志/退出码、MD/CSV/JSON/XLSX报告均保留。
本地完成语法、4条正常流程及12种错误证据拒绝、6项启动器检查，日志在
`test/distributed/results/20261129T132459Z_pd_s09b_static_1457b160`，退出码0；
均为纯Python替身，未编译、加载原生或运行GPU，不计为上述4项服务器验收。

<a id="s09-c01-d"></a>
<a id="s09-c03-d"></a>
<a id="s09-c06-d"></a>
<a id="s09-c01-p"></a>
<a id="s09-c03-p"></a>
<a id="s09-c06-p"></a>

**C组执行准备（2026-11-29，用户明确选择注册与注销6项）**：准备时B组结果尚未回传，
后续用户已确认B组PASS，见上文；C组独立复用A组已通过归档，公共锁及现场进程、
GPU/端口检查防止与B或其他PD任务重叠。完整inline后台命令已准备，未代跑服务器。
顺序使用GPU0 P＋GPU1/2 D、GPU0/1 P＋GPU2 D，普通TP1、pull、Eager、Prefix/回传
关闭。C01先仅登记一个目标，再调用正式注册接口并验证新增目标实际接单；C03先
建立真实sticky绑定和请求历史，再调用注销接口，旧服务仍在线，验证停止分流及
登记、绑定、历史、缓存版本索引清理；不把空目录检查称为非空真实KV缓存清理。
C06保持同一个Router进程及boot，停止本轮旧目标服务，在原URL/GPU以新instance/boot
启动替换服务，由正常周期探测发现；检查旧身份及关联记录消失、新实例实际接单。
不通过显式注销旧对象或重启Router绕开PD-34；既有版本可能复现此缺陷，必须保留FAIL。
各项单独报告；在该项Router正常清理后可继续独立用例，任一FAIL令总退出码非零；
清理异常则停止后续部署。完整通过时共34次257→8 Token请求，失败时保留已执行部分。
保持原归档、独立运行目录、PID/命令/日志/退出码与MD/CSV/JSON/XLSX报告。
本地仅完成语法、6条正常流程及10种管理/身份错误拒绝、6项启动器检查，日志在
`test/distributed/results/20261129T134551Z_pd_s09c_static_fcbe38b0`，退出码0；
均为纯Python替身，未修改功能代码、未编译/加载原生或运行GPU，不计作服务器验收。

**C组中间报告（2026-11-29，用户服务器回传）**：目录
`test/distributed/results/20261129T135014Z_pd_s09c_registration_2bc84e46`。
报告已执行3/6：C01_d PASS（5请求/40 Token）、C03_d PASS（6请求/48 Token），
两项按原范围验收成功；C06_d FAIL，原因为`登记集合不符，残留=['d0']，缺少=[]`，
与PD-34已记录问题一致。原生产物仍为V66，摘要为
`05fceeae2d9b037661445d6e97b8256478744654395d3ffe915c71aaa937fe6c`。
当时用户读取时exit_code尚不存在、execution_complete=false，不能认定整组已结束，
也不能把总标题FAIL解释为前两项失败；当时P端三项、最终清理和退出码待回传。
后续最终结果见下文。以上均来自用户报告，非代理执行。

**C组最终结果核查准备（2026-11-29）**：A/B/D/E/F已确认通过，用户同意先核查
C组原目录的最终报告。已提供只读命令，读取总/worker退出码、6项报告、失败栈、
cleanup和日志，并核对原PID是否仍属于该目录；新建核查记录目录保存输出。
核查前缺的是最终回传，不能据此认定测试未结束；该命令不重跑、启动或终止服务。
随后用户回传最终结果如下。

**C组原批次最终记录（2026-11-29，用户服务器回传；修复前历史）**：原任务
`test/distributed/results/20261129T135014Z_pd_s09c_registration_2bc84e46`已结束，
总退出码与worker退出码均1，`execution_complete=true`，六项全部执行。
C01_d/C01_p分别PASS、5请求/40 Token，C03_d/C03_p分别PASS、6请求/48 Token；
四项在主表验收成功。C06_d/C06_p分别FAIL，旧登记`d0`/`p0`残留、缺少集合为空。
两项在替换后等待10秒的登记集合核查失败，后续替换后生成及其余清理断言未通过验收，
不为这两项补造请求总数。原FAIL与退出码保留，问题归属PD-34。
`cleanup.json`的forced/remaining为空、error为空；所有保存PID的进程均已不存在，
没有全局执行或清理异常栈，根stderr为空。因此这是两项功能失败，非后台任务未结束。
只读证据目录`test/distributed/results/20261129T145318Z_pd_s09c_final_status_3b59da6a/read_status.txt`。
当时只核查并记录用户报告，未修改功能代码、未本地编译或重跑；随后修复同URL
身份替换并用新产物复验C06两端，最终证据见[PD-34](#pd-34)。原失败归档保持不变，
已通过项保持原范围成功，当前状态统一见主表。

<a id="s09-d04-d"></a>
<a id="s09-d05-d"></a>
<a id="s09-d04-p"></a>
<a id="s09-d05-p"></a>

**D组验收记录（2026-11-29，用户服务器结果）**：用户明确回传
“第9步 D组健康摘除与恢复: PASS”。按已交付命令的约定范围，确认D04_d、D05_d、
D04_p、D05_p四项通过：正式周期探测连续失败3次摘除、连续成功2次恢复，包含
阈值前后状态、恢复后实际接单、P/D交接身份、资源释放及本轮正常清理。
本次仅收到PASS标题，详细运行目录、退出码文本和逐项计数未回传，不补造；
这是用户确认，非代理自行运行。当前状态见主表，不重复启动已通过的D组。
该结果不覆盖C组同URL实例替换、生成准确性或性能。

**D组执行准备记录（2026-11-29，用户明确选择健康摘除与恢复4项）**：此前提供完整inline
后台命令，由用户在服务器执行；复用B组PASS归档、产物/源码摘要、GPU/端口/PID检查和正常卸载逻辑；
公共锁及已有任务检查防止与C组重叠，不要求C06实例替换缺陷先通过。
P/D分别在1P+2D、2P+1D部署验证，普通TP1、pull、Eager，Prefix/回传关闭。
只对本轮创建且已排空的目标HTTP父进程用pidfd发送SIGSTOP/SIGCONT，保留模型、
实例和boot；正式周期健康探测保持运行。探测间隔15秒、超时3秒，阈值仍采用默认
连续失败3次/成功2次。只读记录正式health_result调用前后状态，不注入健康计数。
D04检查失败1/2次仍健康、第3次摘除，随后真实请求去另一健康目标；D05观察摘除后
第4次失败以确认继续探测，恢复进程后首个成功仍不接单，第2个成功恢复且实际接单。
逐项核对登记身份、其他服务健康隔离、Router身份、实际P/D请求/交接、完成及释放；
异常路径先恢复被暂停进程，再正常清理。每端D04四请求、D05五请求，总18次257→8
Token请求；共享故障准备不合并四项报告，不覆盖生成准确性、性能或实例替换。
独立目录及PID/命令/日志/退出码、MD/CSV/JSON/XLSX报告保留，失败返回非零。
本地完成语法及34项纯Python替身检查，证据
`test/distributed/results/20261129T140701Z_pd_s09d_static_a805789d`，退出码0；
未编译/加载原生或执行GPU，未代跑服务器；该检查不计作上述四项服务器验收。

<a id="s09-e02-d"></a>
<a id="s09-e04-d"></a>
<a id="s09-e02-p"></a>
<a id="s09-e04-p"></a>

**E组验收记录（2026-11-29，用户服务器结果）**：用户明确回传
“第9步 E组会话绑定: PASS”。按已交付命令的约定范围，确认E02_d、E04_d、
E02_p、E04_p四项通过：真实TTL到期后的重新选择，以及故障改绑后原实例恢复
不强制迁回，包含实际请求、绑定/身份、P/D交接、资源释放及本轮正常清理。
本次仅收到PASS标题，详细运行目录、退出码文本和逐项计数未回传，不补造；
这是用户确认，非代理自行运行。当前状态见主表，不重复启动已通过的E组。
该结果不代表C组实例替换、F组配置、生成准确性或性能验收完成。

**E组执行准备记录（2026-11-29，接续已通过的D组）**：此前提供完整inline后台命令，由用户在服务器执行；复用
D组PASS归档、原生产物及来源摘要、正式请求/释放核查和正常卸载流程；公共锁与
已有任务、GPU/端口检查防止重叠启动。本地未代跑服务器，不重跑已验收A/B/D组。
P/D分别采用2P+1D、1P+2D，GPU0/1/2、普通TP1、pull、Eager，Prefix/回传关闭。
E02在独立sticky Router配置30秒TTL，先两次同会话请求验证绑定，等待真实时间
过期，再两次请求验证重新选择另一健康服务、建立新绑定及保持；保存选路前后
完整绑定、单调时钟和实际期限，核查期限符合配置。E04使用另一个Router，TTL7200秒，
只暂停/恢复本轮空闲HTTP父进程；周期探测摘除后旧会话实际改绑，原实例恢复后
旧会话仍留在改绑目标，新会话可去恢复服务，并再次确认旧会话不迁回。
不直接修改绑定/健康状态，不替换时钟，不通过重启Router实现过期或故障改绑。
每端E02四请求、E04七请求，合计22次257→8 Token请求；核对真实P/D请求与交接ID、
完成/释放、服务与Router身份，异常路径先恢复被暂停服务再清理。各项分别报告，
任一FAIL返回非零；独立目录保存PID、命令、日志、退出码与MD/CSV/JSON/XLSX。
本地语法及23项纯Python替身检查通过，证据目录
`test/distributed/results/20261129T142912Z_pd_s09e_static_e8dc56eb`，退出码0；
未修改生产逻辑、未编译/加载原生或执行GPU，此结果不计为服务器四项验收。
本批不含生成准确性、性能、C组实例替换或F组配置覆盖。

<a id="s09-f01"></a>
<a id="s09-f05"></a>

**F组验收记录（2026-11-29，用户服务器结果）**：用户明确回传
“第9步 F组配置生效: PASS”。按已交付命令的约定范围，确认F01、F05两项通过：
正式CLI默认P/D cache_aware，以及公共random被P round_robin/D cache_aware分别覆盖，
包含实际生效配置、P端分发、真实P/D请求与交接身份、完成/释放及本轮正常清理。
本次仅收到PASS标题，详细运行目录、退出码文本和逐项计数未回传，不补造；
这是用户确认，非代理自行运行。当前状态见主表，不重复启动已通过的F组。
D端为单候选，本项不扩大为D多候选策略行为或其他配置矩阵验收；C组未决事项保留。

**F组执行准备记录（2026-11-29，用户要求给出下一组）**：此前提供完整inline后台命令，由用户在服务器执行；独立复用
D组PASS归档；准备时E组结果尚未回传，后续用户已确认E组PASS，见上文。公共锁及已有任务、
GPU/端口检查防止与E或其他PD任务重叠，阶段目录防止重复提交。
两项均为GPU0/1两个独立P、GPU2一个D，TP1、pull、Eager、Prefix/回传关闭。
通过正式CLI解析器及run_router调用链创建实际Registry/Router，观测子类仅记录
选路/健康证据，serve包装仅保存实际配置与只读快照，再调用正式HTTP服务入口；
不手写策略传递替代被测CLI逻辑。复用已核验的服务模型指纹作为正式部署参数。
F01省略三个策略参数，核对默认P/D cache_aware，4次相同输入验证P端唯一高前缀
历史匹配目标持续接单；F05指定公共random、P round_robin、D cache_aware，
核对解析及生效策略，4次请求验证P0/P1轮询。D只有一个候选，检查配置及实际请求，
不扩大为D多候选cache_aware新验收；其行为已有A05独立证据。
每项分别保存命令行、解析结果、实际配置、选路和P/D请求/交接身份、完成及释放；
正常停止Router与本轮模型服务，完整通过共8次257→8 Token请求。后台独立目录
记录PID、命令、日志、退出码，生成MD/CSV/JSON/XLSX，任一FAIL返回非零。
本地正式Python配置入口配合替身及启动门槛25项通过，证据
`test/distributed/results/20261129T144140Z_pd_s09f_static_5a49d1fa`，退出码0；
未修改功能代码、未编译/加载原生或执行GPU，不计作服务器两项验收。
首次本地替身将JSON数组保留为tuple导致核查失败，修正替身的JSON序列化后通过；
原静态失败目录`test/distributed/results/20261129T144116Z_pd_s09f_static_d041dc93`保留。
本轮不包含准确性、性能、E组结果判定或C组实例替换修复。

原规划中暂缓的其余 73 项随 A11 换端相应调整：A 组 24 项（其他端的策略覆盖及策略边界）、B 组
12 项（其他策略的不健康过滤）、C 组 6 项（其他注册/启动身份场景）、D 组 16 项
（错误分类、计数重置、忙碌/无候选等独立场景）、E 组 4 项（绑定保持与改绑独立
用例）、F 组 11 项（单侧覆盖、阈值及健康参数配置）。健康探测路径配置缺口也留在
暂缓范围；不能将精简验收等同全部服务管理能力通过。

本轮可按六组独立测试，每组按展开数不超过 50 个 case；重复请求和准备步骤不另计。
实际执行前仍须检查已有任务，后台记录独立运行目录、PID、完整命令、日志与退出码，
依正式 Router 选路、服务身份、请求完成/释放及结构化报告判断。保留失败证据。
不交叉展开 push、TP2、DP/EP、Graph/Prefix，不包含 full 模式以及第10～13步测试。

原始需求与历史记录：

- [ ] **PD 分离：建立 Router/Proxy 服务级路由，支持 P/D 配对与交接协调。**
  统一入口管理多个独立推理服务；非 PD 场景选择一个完整推理服务，PD 场景分别选择 P、D
  并协调 Prefill→Decode 交接。Router 的八种服务级策略按下项要求推进，默认 `cache_aware`
  及相关配置项对齐 vLLM Router，与 FT 实例内部的轮询、前缀匹配、`load` 策略体系分开。
  P、D 内部继续按[实例内部请求路由统一](#实例内部请求路由统一)要求推进，复用请求排队、
  Batch 组织、计算调度和组内同步流程；入口路由不替代内部调度。
  路由与结果输出共用统一入口，KV 数据由独立交接模块在 P/D 之间直接传输。
  记录日期：2026-11-24。实现：要求已确认，尚未实现。验证：无该功能的验收结果。
  下一步：补充入口接口、P/D 配对和交接协调方案。功能定义见
  [Router/Proxy 与现有调度复用](../docs/pd_disaggregation/README.md#routerproxy-与现有调度复用)。

</details>

<a id="pd-11"></a>

<details>
<summary>PD-11｜服务注册与健康检查｜部分验收</summary>

**验证证据（用户确认，2026-11-27）**：[PD-V02](#pd-v02) 已通过连续失败/恢复阈值与旧启动实例隔离用例；不据此扩展为全部周期探测和配置矩阵通过。当前状态及下一步统一见上方主表。

2026-11-27 用户回传正式 Router `http://127.0.0.1:8001/health`：已识别
`full0`（`http://127.0.0.1:8300`、`role=full`），`healthy=true`、`inflight=0`。
服务启动身份 `96e58929e1464a1bb7a3de1366ccc474`、模型指纹
`5be1d21e7fb5013084e38154dc0d6a0ec7a9146cc1dc78ef0c2658e73ee22027` 与前次完整服务就绪证据一致。
该证据只确认 Router 已监听、已识别完整服务且当前健康；不替代生成、P/D 配对、
故障恢复或全部周期探测验收。本地未代跑，新 Router 运行目录及 Git 提交待补充。

原始需求与历史记录：

- [ ] **PD 分离：Router 服务健康检查对齐 vLLM Router。** 对已注册 P、D 服务分别维护健康状态，
  默认每 60 秒向 `/health` 发送 HTTP GET，单次探测超时 5 秒；HTTP 2xx 为成功，
  非 2xx、连接错误或超时为失败。连续失败 3 次标记不健康，停止分配新请求；仍保留注册记录
  并继续周期探测，连续成功 2 次恢复健康候选资格。成功清零连续失败计数，失败清零连续成功计数。
  对齐配置项 `--health-check-endpoint`、`--health-check-interval-secs`、
  `--health-check-timeout-secs`、`--health-failure-threshold`、`--health-success-threshold`，
  默认值分别为 `/health`、60、5、3、2，均可显式覆盖。
  所有服务级策略及会话绑定都排除不健康目标；忙碌与健康分开判断，健康检查暂时停止分流
  与显式注销分开。已在途请求及传输遵循既定收尾规则，不因健康标记变化直接回收资源。
  健康恢复不强制迁回已改绑会话，会话闲置超时另按策略管理。
  记录日期：2026-11-25。实现：规则已确认，尚未实现。
  验证：无默认配置、配置覆盖、探测结果分类、连续计数重置、P/D 状态隔离、
  不健康期间持续探测、停止分流及恢复的验收结果。
  下一步：接入服务健康端点、周期探测和路由候选池更新。功能定义及参考见
  [Router 服务健康检查](../docs/pd_disaggregation/README.md#router-服务健康检查)。

</details>

<a id="pd-12"></a>

<details>
<summary>PD-12｜八种服务级 Router 策略｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（八策略基本用例）；验收：部分验收。
**下一步**：核对完整策略语义及 P/D 独立配置。

protocol 的八项只检查基本选取和释放；不代表所有策略行为、公平性或负载性能已验证。

**本次验证更新（用户确认）**：[PD-V02](#pd-v02) 中八种策略的基本选取与重复释放用例已通过；完整策略语义及配置矩阵继续单列验收。

原始需求与历史记录：

- [ ] **PD 分离：支持八种服务级 Router 策略，允许 P/D 分别配置。**
  支持 `round_robin`、`random`、`power_of_two`、`cache_aware`、`kv_aware`、
  `consistent_hash`、`sticky_least_loaded`、`rendezvous_hash`；P、D 可使用相同或不同策略。
  `cache_aware` 根据历史分发记录估计前缀匹配，`kv_aware` 根据服务的 KV 缓存事件维护记录；
  两者结合负载选择目标。`sticky_least_loaded` 按活跃会话数分配新会话并保持绑定，
  不将活跃会话数混同于未完成请求数；哈希策略的哈希值不是负载分数。
  **默认策略与相关命令行配置对齐 vLLM Router。** `--policy` 默认 `cache_aware`；
  `--prefill-policy`、`--decode-policy` 未指定时分别继承 `--policy`，显式指定时仅覆盖对应一端。
  `--cache-threshold` 默认 `0.3`，`--balance-abs-threshold` 默认 `64`，
  `--balance-rel-threshold` 默认 `1.5`，均支持显式配置。
  `cache_aware` 在 P、D 各自健康候选池中按 Router 维护的未完成请求数取最大、最小负载；
  差值严格大于 64 且最大值严格大于最小值的 1.5 倍时，才判定明显失衡。
  **`cache_aware` 明确按三种情况处理：** ①未明显失衡且最高前缀匹配比例超过阈值，选择前缀匹配最多的服务；
  ②未明显失衡且最高前缀匹配比例未超过阈值，属于匹配不足，选择最低负载服务；
  ③负载明显失衡，不论前缀匹配比例多高，优先选择最低负载服务。
  先判断明显失衡，再判断前缀匹配；默认最高匹配比例恰好为 30% 时属于匹配不足，
  用户修改阈值后按配置值判断。规则表见
  [cache_aware 三种情况的选择规则](../docs/pd_disaggregation/README.md#cache_aware-三种情况的选择规则)。
  服务级默认策略与实例内部默认 `load` 分开。
  更新日期：2026-11-24。实现：八种策略、默认配置及三种情况的处理要求已确认，尚未实现。
  验证：无策略、默认值、P/D 显式覆盖、三种情况及阈值边界的验收结果。
  下一步：补充配置接入、负载统计、其他策略评分及会话生命周期方案。功能定义见
  [Router 策略支持](../docs/pd_disaggregation/README.md#router-策略支持)。

</details>

<a id="pd-13"></a>

<details>
<summary>PD-13｜有条件的请求级重试｜部分验收</summary>

**验证更新（2026-12-01，用户服务器回传）**：S12-06在TP1/Eager/push下通过真实故障
有界重试与旧尝试通知隔离；S12-02/04通过流式输出后不重试拼接。成功输出均exact，
证据见[第12步完成报告](#pd-step12-core-plan)。其他超时与完整截止时间边界仍待验证，
当前状态和剩余范围统一见主表。

**历史验证（2026-11-27用户确认）**：[PD-V03](#pd-v03) 的 20 项重试边界已通过，包括允许/禁止重试、部分输出、取消和已响应边界；不代表全部真实服务故障矩阵完成。

原始需求与历史记录：

- [ ] **PD 分离：对齐 SGLang Router，支持有条件的请求级重试。**
  最大尝试次数可配置且包含首次执行，默认 1（关闭自动重试）；允许连接/传输错误、超时、
  熔断拒绝、HTTP 5xx 和 429 触发重试，其余 4xx、成功响应及已取消/断连请求不重试。
  仅在入口尚未向客户端发出响应时重试；流式 2xx 响应头发出后关闭自动重试，即使未发 Token。
  次数、总时限及候选实例条件须同时满足；所有尝试与带抖动的指数退避共享总截止时间，
  单次超时和退避参数可配置，退避默认基值 50 毫秒、上限 2000 毫秒。
  排除失败的一端后重新选择 P/D；调用方指定请求 ID 时排除原配对两端，新配对使用新交接编号，
  旧交接消息不得更新新尝试。不承诺 KV 分块或实例重启后的断点续传；旧在途传输结束后才回收。
  记录日期：2026-11-24。实现：要求已确认，尚未实现。验证：无请求重试及停止边界的验收结果。
  下一步：补充配置、错误上报、实例排除与交接状态接口。功能定义和参考见
  [Router/Proxy 有条件请求重试](../docs/pd_disaggregation/README.md#routerproxy-有条件请求重试)。

</details>

<a id="pd-14"></a>

<details>
<summary>PD-14｜P/D 容量背压与排队｜未验收</summary>

**当前状态（2026-11-27）**：实现：部分实现；验证：待验证；验收：未验收。
**下一步**：补并发、容量不足与解除等待场景。

已有排队与容量处理路径；完整压力、取消、恢复和两类执行后端覆盖尚未确认。

原始需求与历史记录：

- [ ] **PD 分离：支持 P/D 路由与背压。** 综合 P 端计算压力、前缀命中、D 端 KV
  承接能力和传输积压选择实例；P 端采用本地 KV 容量背压：待交接及在途仍被访问的 KV
  按生命周期计入 P 的占用，新请求当前计算所需 KV 块申请失败时，在 P 内部调度等待队列排队。
  空间可用后，由 P 调度器按既有策略重新尝试分配，成功后再开算；推送、拉取与逐层传输共用此规则。
  等待仍受取消、超时约束；在途传输实际结束后才能解除相应占用，不能覆盖仍被使用的 KV。
  单个请求的通知与接收空间分配时机按下文 vLLM NIXL 拉取、推送要求对齐，
  不统一要求 D 预留成功后 P 才开算。D 内部调度与 KV 池管理器负责实际分配，
  Router 的容量信息不能替代分配结果；两种模式都只能向已准备好的接收空间传输。
  D 的新请求准入保留下项已确认的增长预算；缓存淘汰与运行时恢复按 vLLM V1 对齐。
  已路由到 D 的新请求容量不足时，
  **统一在 D 内部的调度等待队列排队，等待分配 KV 接收空间，推送与拉取共用此规则。**
  Router 的入口限流与排队另行管理，按总积压另设暂停、恢复阈值后续讨论，不作为 P 容量背压的前置条件。
  更新日期：2026-11-25。实现：P 端容量背压与 P/D 分别排队原则已确认，尚未实现。
  验证：无待交接 KV 占用、P 容量不足时等待、空间可用后推进及在途占用保护的验收结果；
  普通 DP 的现有负载路由不能代替此项。下一步：接入 P 占用统计与调度队列，补充路由负载指标、
  排队限额与超时配置。功能定义见
  [P 端 KV 容量背压与排队](../docs/pd_disaggregation/README.md#p-端-kv-容量背压与排队)。

</details>

<a id="pd-15"></a>

<details>
<summary>PD-15｜D 端增长预算、抢占与恢复｜部分验收</summary>

**当前状态（2026-11-27）**：实现：部分实现；验证：已通过（增长预算单元用例）；验收：部分验收。
**下一步**：验证默认 512、配置覆盖与本地重算。

已有准入与 D 本地恢复路径；预算、抢占、采样状态及输出连续性仍需真实模型压力验证。

**本次验证更新（用户确认）**：[PD-V02](#pd-v02) 的容量增长预算与占用保护用例已通过；默认 512、配置覆盖、并发压力及 D 本地恢复仍需专项验收。

原始需求与历史记录：

- [ ] **PD 分离：D 端保留 512 Token 准入预算，运行时恢复对齐 vLLM V1。**
  接收新 KV 前先扣除已接纳请求的增长预算，再判断新请求完整接收空间及其自身增长额度
  是否能容纳。支持 `--num-reserved-decode-tokens`，默认每个活跃请求 512 Token，可配置。
  统计覆盖运行中、已接收待执行及已占用接收空间的在途请求，避免重复计数；增长预算
  属于准入额度，不要求提前物理分配全部增长页面，Prompt KV 的接收页面仍须实际分配。
  预算不足时新请求统一在 D 的调度等待队列等待，不登记不可用位置、不提交传输；
  可分配容量变化后，由 D 调度器重新检查增长预算及接收需求，分配成功后再推进传输。
  已算完的 P 按生命周期保留源 KV，并通过本地 KV 容量检查与调度排队限制后续开算。
  推送与拉取共用此规则，交接时序仍按 vLLM NIXL 对齐。
  512 Token 是此前借鉴 SGLang 确认的增长预算，不是输出上限，也不标为 vLLM V1 默认值。
  缓存淘汰、运行时抢占及恢复按下文[通用 KV 容量管理](#通用-kv-容量管理)要求对齐 vLLM V1：
  先按 LRU 淘汰无有效占用的缓存，仍不足时抢占部分运行请求，保留请求状态并重新排队；
  D 恢复时在本地重算缺失 KV，再继续生成，不要求备份到 CPU。已在途读写结束后才解除相关占用。
  更新日期：2026-11-25。实现：准入预算保留，回收与恢复规则已调整，尚未实现。
  验证：无默认值与配置覆盖、并发准入、增长保护、容量不足时统一排队、容量恢复后推进
  及抢占重算恢复的验收结果。
  下一步：补充预算与页面换算、队列衔接、本地重算与状态保持方案；功能定义和参考见
  [D 端容量准入与 Decode 增长预算](../docs/pd_disaggregation/README.md#d-端容量准入与-decode-增长预算)。

</details>

<a id="pd-step11-core-plan"></a>
<a id="s11-01"></a>
<a id="s11-02"></a>
<a id="s11-03"></a>
<a id="s11-04"></a>
<a id="s11-05"></a>
<a id="s11-06"></a>
<a id="s11-07"></a>
<a id="s11-08"></a>

<details>
<summary>第11步核心用例建议（2026-11-30）</summary>

用户先要求筛选，随后要求全部8项可执行命令；主表S11-01～S11-08范围已明确。
以下按时间记录原始失败、命令准备、中间快照及最终回传；历史“待验/未执行”仅适用于当时阶段，当前状态见主表。
第11步完整inline后台命令已由用户启动，首次中间结果见下段；第10步原任务及S10-07/08复验均已结束，不能重复启动。
2026-11-30用户已回传两项复验PASS；原观测失败及修正时序见第10步记录。
**服务器诊断与命令修正（2026-11-30，非代理服务器运行）**：
原目录`test/distributed/results/20261130T024729Z_pd_s11_core_5fe7f1a0`，
只读诊断目录`test/distributed/results/20261130T025809Z_pd_s11_read_diag_c5dc830d`。
当时总退出码尚无，S11-01子退出码及worker退出码均1，失败位于hold_d中的warm_history请求；
P记录admitted=false、manifest=false，D无请求，两端waits为空，尚未进入容量测试。
S11-01清理forced/remaining均空、error为空；S11-02测试及模型服务仍运行，03～08未创建。
旧观测文件因该项已结束而过期，不能据此认定为第10步同一故障；Router可选框架提示也不构成503根因证据。

静态核查确认代理提供的观测Backend只转发submit/query/retire/close，遗漏正式配对Snapshot
必需的topology调用；该缺陷会使配对失败，与未准入/未到D的现场一致。原错误正文未保留内部异常细节，
修正后的实际503消失及容量行为仍待服务器复验。修正只补齐原生拓扑接口转发，不绕过拓扑检查。
S11-08另采用已用于第10步的等待顺序：前序层由正式CUDA完成事件排空后才等待末层，
新增排空凭据；原5秒快照/2秒未完成查询、页池压力、租约、输出及清理断言保留。

已提供完整inline续验命令（执行结果见下段）：核验旧归档摘要，复制到独立目录；
若旧批次仍运行，仅通过pidfd暂停原监护调度，当前用例继续自然收尾，清理完整后结束旧监护；
身份不符或超时则恢复原监护并退出，不直接终止模型进程。公共PD锁释放且无其他任务后，
保留完整PASS并引用原证据，仅执行失败/未完成项；新失败停止后续调度，不覆盖原报告。
本地Review与7项Python语法/替身检查PASS，目录
`test/distributed/results/20261130T030917Z_pd_s11_resume_static_729b3116`；
未编译、未加载原生、未执行GPU，不计入8项服务器验收。
**修正后续验结果（2026-11-30用户回传，非代理运行）**：
`test/distributed/results/20261130T031354Z_pd_s11_resume_fixed_48cc6760`总退出码1，
完成1/8、execution_complete=false；S11-01为“输出比较未通过；缺少候选证据不能放行”。
控制器按失败即停规则停止后续，本次未执行S11-02～08；原批次最终状态及是否保留PASS需查selection/停止记录。
按命令执行顺序，已越过原503、容量等待/恢复与原服务停机路径，进入冷计算对照后的输出汇总；
仍须核查保存的容量轨迹、逐请求comparison及cleanup，当前不能将S11-01整体或容量验收标成功。
本命令仅保存Token ID；exact不同时单项WARNING，Top5/near-tie因缺候选记NOT_RUN，
整体因验收证据不完整FAIL，并非三个等级均已执行失败。没有恢复numeric或改变三级接受规则。
下一步仅只读提取两组comparison、首差窗口、请求配置、已保存容量等待/恢复证据及清理状态；
不重跑、不启动其他用例，尚未定位生成差异根因。
**输出与容量证据核对（2026-11-30用户回传，非代理运行）**：
诊断目录`test/distributed/results/20261130T033631Z_pd_s11_alignment_diag_52199e15`。
旧编排已在S11-05自然结束并清理后停止，selection.reuse为空；本轮只执行S11-01即停止，
控制器/worker PID均已不存在。旧批次03～05的具体失败原因未在本诊断列出，不能补写成同一故障。

S11-01的D历史实际占12/16页，目标257输入+默认512增长预算需7页、当时仅余4页；
等待期间D未发布manifest，P保留257 Token导出。7次容量采样显示可用页从4恢复16，
等待0.309秒后正常结束；目标完整生成640 Token，无服务错误，P/D活动/等待均归零。
最终D有896 Token、无读者的新历史，占7页是配置允许的保留；P/D/full正常卸载均PASS、
KV在卸载后归零，cleanup无强杀/残留/错误。这些证据验证了该次容量等待/恢复与生命周期，
不证明KV逐元素一致，也不替代整体输出验收。

两组对照：warm_history为1473输入/64输出，exact PASS；target为257输入/640输出，
双方长度640且完成，前370个输出相同，第371个PD=151643、full=14880，640个位置中268处不同。
参数temperature=0、top_k=0、top_p=1、eos_token_ids=[]、seed=20261130；
exact WARNING，Top5/near-tie NOT_RUN，响应只含Token ID等字段，无候选或分数。
不能据此将差异归因于容量损坏、随机采样或浮点近同分，也不能缩短输出绕过第371项。

下一步范围收窄为这一条目标请求的生成证据：在实际PD压力/恢复路径及同输入对照中补采真实候选，
保留257/640、原压力条件、配置及三级接受规则。当前正式HTTP拒绝logprobs，普通TP的PD step
只返回选中Token；现有完整生成trace的8M logits上限也不足覆盖该640步请求，
不能仅加HTTP参数或开启现有trace就承诺补齐。此前只读核查只记录上述缺口，未启动复验。
**候选补齐准备（2026-11-30用户要求继续）**：普通TP C++协调器增加默认关闭的内部
`trace_top5`，在PD step与完整生成采样后记录实际同一步Top5原始分数、词表大小及
全词表FP64归一化项，不改变采样/RNG、KV或GPU算子。Python新增有界候选校验入口，
复用原三级规则；完整记录各步并只在首个分歧的共同历史比较候选，不执行numeric。
测试适配层核对HTTP实际输出、请求/交接身份、每步输入、原请求参数及词表，拒绝错配或缺失。

已准备独立后台inline命令，只复验S11-01（必要预热及同输入对照包含在本项内），
保留257输入/640输出、默认512预算、16页KV池、等待/恢复/释放/正常卸载断言。
在新结果目录复制两份源码并应用内嵌补丁，复用V66的原链接输入与GPU worker，
仅编译新的CPU协调器；不修改服务器Git、仓库源码、旧产物或历史FAIL。
构建与单项验收分别生成MD/CSV/JSON/XLSX报告；公共锁、任务身份、GPU占用和
源码/产物摘要前检仍保留，已有本阶段目录不得重复启动。新目录为`*_pd_s11_top5_????????`。

本地代码Review与三批独立后台验证通过：旧三级规则34项、新候选校验14项、命令/包装器9项。
目录分别为`test/distributed/results/20261130T061301Z_pd_test_generation_alignment_eb35a084`、
`test/distributed/results/20261130T061301Z_pd_test_generation_top5_1e25b547`、
`test/distributed/results/20261130T061301Z_pd_pd_s11_top5_static_53597f80`。
只执行纯Python、AST、补丁与替身检查，未编译、未加载原生或运行GPU；服务器编译及
候选复验尚未执行，原FAIL与已验证的容量证据均保留，不重复跑整批。
采集实现已推送`sk`：`7521e591`；验收记录为`2522069b`。用户随后要求完整可执行命令，
命令补齐旧/新服务器源码兼容：仅接受原摘要或上述已审阅摘要；从固定历史Git对象准备
原文并在新结果目录应用补丁。运行时差异检查只额外接受摘要匹配的新比较器/测试文件，
不跳过其他检查，不自动pull、合并、改服务器源码或重跑已完成阶段。
本地11项命令/包装器/版本检查通过，目录
`test/distributed/results/20261130T062131Z_pd_s11_top5_command_static_1c00612f`；
内含最新完整`server_command.txt`，未编译、未运行原生/GPU，服务器复验状态未变。
**命令交付纠正**：上述本地校验后，聊天中编码块生成错误；用户执行在Base64解码处报
`Incorrect padding`，按命令顺序尚未创建运行目录、编译或启动PD。撤回编码版聊天命令，
不能通过补`=`绕过；历史S11-01状态不变。替换为完整明文命令，固定读取已推送提交的源码，
对象缺失时优先aria2下载并验证摘要；旧/新工作区摘要检查、公共锁、原压力/输出/清理断言保留。
明文命令本地15项纯Python/AST/替身检查PASS，目录
`test/distributed/results/20261130T063339Z_pd_s11_top5_plain_static_a27acde0`；
未编译、未加载原生/GPU，服务器尚未回传候选复验结果。
**当前执行入口（用户已同步服务器master）**：直接使用当前master工作区的协调器源码与
比较器，逐文件核对已审阅摘要；撤换上述固定Git对象/下载源码方式。后台在新结果目录
编译CPU协调器，成功后仅复验S11-01；原257/640、容量条件、资源断言与防重复检查保留。
12项纯Python/AST/替身检查PASS，归档
`test/distributed/results/20261130T064712Z_pd_s11_top5_master_static_d7641bbb`；
未在本地编译或运行原生/GPU，服务器编译与候选复验仍待回传，不增加服务器测试case。
用户已启动`test/distributed/results/20261130T065047Z_pd_s11_top5_5f943198`；06:58:27
中间回传无总退出码及汇总，stderr为空；GPU0约30GiB/利用率0%，GPU2约30GiB/91%。
GPU活动不能证明具体阶段或持续推进，不据此判通过或死锁；下一步只读查看编译退出码、
已记录候选步数、服务观测及进程状态，不重启或重复提交。尚无最终结果。
07:01:46～07:01:57用户回传两次只读采样：编译/链接退出码均0，监护14663、测试14684仍在；
D候选两请求分别64/640步，HTTP均done=true、error为空，D记录complete/released=true。
D观测龄163.7→173.7秒，full0尚无候选，总退出码与失败traceback尚无。
PD生成已经完成；尚不能证明正常停机或对照服务就绪。下一步核查actual.stopped、full0启动/
ready/请求标记及对应日志，区分停机、端口等待、对照加载或生成；不重跑、不终止。
**候选复验最终回传（2026-11-30，用户服务器执行，非代理运行）**：
`test/distributed/results/20261130T065047Z_pd_s11_top5_5f943198`总退出码0，
报告`第11步S11-01候选采集复验: PASS`，execution_complete=true、1/1 PASS、stderr为空。
保留原257输入/640输出与真实容量压力，预热和目标均按三级规则逐请求接受；
accepted_by为`exact,top5`，1408输出Token为PD与完整服务对照合计，不是单条请求输出长度。
汇总仅列接受等级集合，不能据此改写每条请求的具体等级、首差位置或宣称本次全部exact；
Top5接受保留先前exact WARNING，后续等级SKIP，不执行numeric；旧FAIL报告原样保留。
本轮服务器Git为`c699d28ee8b518cb27bed1399fa449ab2bf7ff6e`，新协调器位于该目录
`native/fastllm_tp_generate`，SHA256为`02c4b882472b984149ffd851a4c198f3b6fdc488b77a97a06b87de503b9eb459`；
源码SHA256为`f888288818de535be69c2beda778c85e1d8cace600433bbb07bc1ebeb7c12b6c`，
复用V66 GPU worker；编译/链接退出码0已在此前中间回传确认。
S11-01按约定范围验收成功；第11步8项核心用例还余S11-02～08七项，本轮未执行。
建议接续S11-02：P待交接KV积压形成背压并在空间释放后恢复。启动前核查已有任务与空闲，
可校验摘要后复用本轮产物；不重跑S11-01，也不把这次通过扩为完整第11步或性能结果。
**剩余七项统一续验命令（2026-11-30用户要求）**：S11-02～08合成一条明文inline后台
命令，按编号串行、每项独立部署/清理，失败或清理异常立即停止后续；不新增服务器case。
新目录`*_pd_s11_remaining_????????`，校验并复用上述S11-01新协调器与原GPU worker，
S11-03只读引用S11-01默认预算证据；S11-08沿用修正后的末层真实CUDA等待，仅服务器
编译该项辅助库。公共锁、已有任务、GPU空闲、归档及产物摘要检查保留。
贪心请求沿用已验候选比较器；S11-07保留temperature=0.8、top_k=20、seed=20261130，
独立测试适配校验实际采样输出及原始Top5，复用同一三级接受函数，不强套贪心最大值检查。
若分歧Token缺少near-tie所需的自身分数，记录证据不足FAIL/NOT_RUN，不编造分数或放行。
新增阶段日志与每30秒只读进度输出；每项生成报告，总报告在结束/失败时汇总，均保留四种格式。
本地22项展开后的纯Python/AST/替身检查PASS，归档
`test/distributed/results/20261130T071615Z_pd_s11_remaining_static_e4c4a9ca`，
完整命令见其中`server_command.txt`；本地未编译、未加载原生/GPU，准备时七项尚未启动。
**七项续验中间进度（2026-11-30用户回传，07:42:43 UTC）**：任务目录
`test/distributed/results/20261130T072040Z_pd_s11_remaining_ef34bf58`。
控制器显示completed=1/7，07:31:43开始S11-03；按已审阅的失败即停/清理检查顺序，
S11-02已通过控制器检查，但本次未直接回传其子报告，接受等级与细节待核对。
S11-03从启动到第一次生成约7～7.5分钟，其中P启动约3分钟、D约3～4分钟；
07:41:13前预热64与目标640输出均完成，07:42:43完整对照服务尚在加载。
该项已运行660.3秒，暂无总退出码/汇总，stderr为空；当前证据显示服务启动耗时，
不能认定卡死或整批通过。每项独立串行启动P/D、清理后再启动完整对照，重复加载
开销较大；保留当前任务继续，不重启、不缩减原压力/输出断言，S11-04～08尚未启动。
**七项续验最终回传（2026-11-30用户服务器执行，非代理运行）**：同目录总退出码1，
报告执行4/7、execution_complete=false；S11-02 PASS/exact（130输出Token）、
S11-03 PASS/exact,top5（1408输出Token）、S11-04 PASS/exact（144输出Token），
输出数量均含完整服务对照；前三项按约定范围验收成功，保留候选接受的exact WARNING。
S11-05报`RuntimeError: 没有容量截止时间错误证据`，控制器按失败即停规则退出，
S11-06～08未执行；结合此前S11-01，第11步已通过4/8，失败1项、未执行3项。
失败位于P目标请求已结束并检查released后，断言错误文本包含deadline/timeout处；
尚未执行占用请求正常排空、恢复请求与完整输出对照，不能把本项直接改为PASS。
源码存在Router超时清理触发取消与P容量等待自身到期两条退出路径，当前报告未包含
实际P错误/等待结束记录，暂不能判定功能问题或测试断言过窄。下一步只读提取
S11-05请求响应、容量等待/最终观测与cleanup；保留已通过01～04，不重复启动原批次。
**S11-05定位与四项续验准备（2026-11-30用户诊断回传）**：诊断目录
`test/distributed/results/20261130T081824Z_pd_s11_05_timeout_diag_49c44d3c`。
目标385输入需要4页，P空闲2/16页；容量等待从3099686.087549206至3099698.011193982，
共11.923644776秒。HTTP返回503、正文`timed out`、无输出Token；P记录
`InterruptedError: cancelled waiting for KV capacity`，released=true、manifest/prefill_done=false，
最终active=null、waiters=0；cleanup无强杀、残留或错误。此处是Router请求到期后取消
P等待的路径，原测试只查P错误的deadline/timeout字样而误拒绝。BrokenPipe发生于
上游超时关闭连接后P回写错误，不是该case断言的触发点；D占用请求最终观测早于
完整清理，不将该快照中的released=false解释成已证实泄漏或已证实请求释放。
原FAIL保留，仍缺正常排空占用、恢复请求及输出对照，不直接重判S11-05通过。
已准备`*_pd_s11_timeout_resume_????????`明文后台命令，仅05～08串行、失败即停；
复制并核对原归档到新结果目录，复用已验协调器/worker/core，无需Git更新或重编主程序，
08仍按原计划在服务器编译CUDA等待辅助库。仅修正05错误归因及补充请求/容量截止时间观测，
06～08压力、恢复、采样及生成三级比较逻辑保持原样；01～04仅引用已通过报告。
05要求真实2/16空闲页不足4页、占用请求仍有效、目标不产生输出/Prefill且释放，
以及12秒请求截止时间附近退出；允许原生KV截止错误或Router超时后容量等待取消。
普通取消、其他RPC错误、过早取消及缺少时间证据仍FAIL；时间容差为提前0.5秒、
容量退出延后5秒、HTTP响应延后10秒（包含取消清理），另核查队列/活动归零及后续恢复。
本地18项纯Python证据替身/AST检查PASS，归档
`test/distributed/results/20261130T082438Z_pd_s11_timeout_static_94b515e3`，完整命令为
其中`server_command.txt`。未本地编译、未加载原生/GPU，未启动服务器续验；不计入服务器用例数。
**续验启动校验修正（2026-11-30用户回传）**：上述明文命令在第46行
`待修正命令不是已核查版本`退出。前序原归档自身摘要校验已通过，失败的是代理写入的
三份本地生成脚本固定文本摘要；发生在创建新运行目录与Popen之前，本次未启动续验。
本地Python为3.10.12，服务器为3.12；生成脚本不宜直接以本地unparse后的字节摘要
锁定跨环境版本。具体差异文件尚未回传，不能据此断言只有格式差异或服务器代码被修改。
旧启动命令撤回。替换命令继续核对原归档自有摘要，并额外核对三份脚本的完整规范化AST摘要；
仅忽略空type_params兼容字段以及源文本格式/注释差异，所有实际语法节点、常量和逻辑保留。
修改测试也改为按AST节点匹配且要求唯一，避免依赖Python版本的括号/引号格式。
实质结构不符仍在启动前停止并打印具体文件及实际摘要，不自动接受未知版本；测试范围与
超时证明不变，仅05～08。新命令静态/证据替身检查22/22 PASS，归档于
`test/distributed/results/20261130T083316Z_pd_s11_timeout_ast_static_e8b81fc7/server_command.txt`。
本地只运行Python3.10下的AST/替身检查（含模拟空type_params字段），未运行Python3.12、
未编译、未执行原生/GPU；服务器新命令尚未启动，原FAIL与已通过01～04均保留。
**第二次启动校验退出（2026-11-30用户回传）**：AST版本命令第64行仍退出，
提示run.py语法结构不符，实际摘要
`8dffafee55c3161326396eeb3d7965620d65c3362087c2ae7a4cb0be192d32c1`，
本地期望为`2e68680e6899b31760c8940b57955224a9265a07fcfded68b8355a7bd78aaa7b`。
原归档自身校验已通过，但与本地副本的实际差异尚不明确；不能继续推断只是格式，
也不能根据该摘要直接放行。撤回第二版启动命令，两次均未创建新运行目录或启动GPU任务。
下一步只读提取原run.py、observe.py、controller.py及source.json完整带行号内容与摘要，
一次核对全部待修改脚本后再适配；01～04验收成功保持，05恢复及输出对照、06～08待验。
**实际服务器原文核对完成（2026-11-30用户回传）**：附件
`2dd6b904-3ab0-4a73-918f-4e7660de002c`包含完整source.json/run.py/observe.py/controller.py，
逐行恢复并匹配用户回传的文件SHA256；另确认已有`*_pd_s11_timeout_resume_*`目录为无。
原文副本与逐文件diff保存在
`test/distributed/results/20261130T084700Z_pd_s11_received_sources_8f8aaaab`，仅本地读取审阅，未执行。
实际run.py摘要为`e5ded9987bb9260d77d84151a90cd18748ac65c21cd6ca71fea82d050a886224`；
observe.py为`4d3de01538783e8ecccba6d977820333be99a008ad4dc7015ad6ae2aa5807dc7`；
controller.py与原本地副本逐字一致。run.py唯一AST差异是第392行：服务器直接调用
`evidence('final_actual')`，本地为`final = evidence('final_actual')`；final无后续读取，
调用及保存证据不变。其余run.py差异和全部observe.py差异均为格式，observe.py完整AST一致。
此前两次启动失败源于代理误用不同本地生成副本锁定服务器归档，不据此认定服务器功能异常。
已按逐字核验后的三份实收原文设置摘要，保留归档自校验并使用AST唯一节点修改；
不再用本地副本摘要推定服务器版本。范围仍为05～08，超时证明及原恢复/比较要求不变。
21项本地纯Python/AST/启动器替身检查PASS，包括实际原文转换、完整启动准备、
公共锁继承、PID/命令/日志、归档自校验、防重与拒绝被修改原文；Popen为替身，未启动GPU。
最新完整明文命令：
`test/distributed/results/20261130T085017Z_pd_s11_received_resume_static_c3d175f3/server_command.txt`。
本地未编译、未运行原生/GPU或Python3.12，命令准备时服务器最新续验尚未启动，原FAIL与01～04通过保留。
**四项续验结果回传（2026-11-30用户服务器执行）**：
`test/distributed/results/20261130T085528Z_pd_s11_timeout_resume_3ab32da3`总退出码1，
完成1/4、execution_complete=false；S11-05报`TypeError: 'NoneType' object is not subscriptable`，
06～08未执行。总stderr仅给出controller.py第119行因子项FAIL停止调度的异常栈，
未包含子任务实际空值访问位置；不能据此认定超时证明已通过、恢复已执行或GPU/KV存在故障。
下一步只读采集S11-05/failure.traceback.txt、阶段日志、保存证据与cleanup；不重跑，
不修改原报告。01～04继续验收成功，本轮没有新增通过项；清理结果待该批次证据核对。
**记录回收异常定位及修正准备（2026-11-30用户诊断回传）**：同任务诊断
`null_diag_20261130T100801Z_4f7d73a0.log`确认：run.py第396行在恢复请求完成后再次
访问超时请求记录，record返回None而触发TypeError。正式服务按released、expires_at及
传输结束条件删除过期记录（当前src/distributed/pd_service.cpp第109～116行）；
末次观测只剩占用/恢复记录，旧超时等待历史仍在，符合该清理语义。
该轮超时HTTP持续12.009秒，真实容量等待11.907秒、需4页而空闲2/16页；
capacity_timeout.proof及对应evidence已写入，之后占用请求完成1 Token、恢复完成8 Token，
但尚未执行最终资源检查和冷计算输出比较，仍不判本项通过。cleanup无强杀、残留或错误，
监护及测试PID均已退出，无需停止或重复提交旧任务。
新命令仅续验05～08，新建`*_pd_s11_record_resume_????????`目录，按回传三份文件摘要
核对原归档；保留原FAIL和01～04。05允许请求记录在释放后正常回收，但必须复核保存的
超时证明、恢复请求释放、P/D空闲及16页归还；原生目标日志仅允许容量usage和结束end，
拒绝迟到计算/分配、身份改变或候选输出，不能仅因记录不存在就放行。冷计算及三级比较保留，
06～08原路径不变，无需重编主程序，08按原计划编译辅助等待库。
本地21项纯Python/AST/后台启动器替身检查通过，包含原空值复现、保留/回收两种记录、
错误证据拒绝、完整05编排到输出对照及防重复启动；未执行原生/GPU或本地编译。
归档及完整明文命令：
`test/distributed/results/20261130T101425Z_pd_s11_record_static_3edcdce9/server_command.txt`。
新服务器任务尚未启动，21项仅为本地修正检查，不计入第11步验收数量。
**原生日志分类失败（2026-11-30用户回传）**：
`test/distributed/results/20261130T101752Z_pd_s11_record_resume_f44be9e1`总退出码1，
执行1/4，S11-05报`原生日志出现超时请求的计算/分配或异常`；06～08未执行。
已发现代理新增的白名单遗漏：正式evidence查询会执行usage及cache，后者在协调器返回
GraphState；观测包装器将调用时active请求身份附到查询日志，旧规则只允许usage/end，
故正常cache查询也会触发该报错。此前本地替身未覆盖此正式取证调用，检查不完整。
已在独立修正副本补入只读cache，并在失败前保存具体异常事件；身份错误、查询错误、
计算/分配及迟到候选仍拒绝。24项本地Python/AST检查PASS，包含原误报复现、正常cache
查询接受和cache错误拒绝，归档`test/distributed/results/20261130T102802Z_pd_s11_cache_audit_static_1d1a747c`。
本轮尚未回传具体命中事件，不能据汇总确认只有cache而没有其他异常；下一步只读提取
该请求在P/D原生日志中的操作计数、旧规则拒绝事件、补入cache后剩余异常及cleanup。
不直接重跑、不重判原FAIL；新分类尚未服务器验收，01～04通过保持，本地未编译或执行GPU。
**cache误报确认与续验交付（2026-11-30用户回传）**：同目录只读诊断
`native_audit_20261130T103357Z_abdfdff1.log`显示P目标原生命令usage=228、cache=1、end=1，
唯一旧规则拒绝事件为第19行cache，完整身份一致、fields为空、error为空；加入cache后
P/D均无剩余异常，D没有该目标的原生命令记录。cleanup无强杀、残留或错误，确认本次
报错由测试白名单漏项导致；仍未完成输出对照，保持S11-05原FAIL，不将日志核对当作验收。
已准备`*_pd_s11_cache_resume_????????`后台命令，核对本次三份脚本回传摘要及原归档，
仅替换日志分类与失败事件留证，保留超时/压力/资源/输出链；05～08串行，失败即停，
01～04仅引用已通过报告。复用产物，无需更新Git或重编主程序，08辅助库按原计划编译。
分类检查24项通过后，新增3项纯Python命令接入/归档/防重复检查PASS，归档与完整明文命令：
`test/distributed/results/20261130T103631Z_pd_s11_cache_resume_static_445e555f/server_command.txt`。
后台启动使用替身，未在本地编译或执行原生/GPU，新服务器任务尚未启动。
**S11-05验收成功与S11-06失败回传（2026-11-30用户服务器执行）**：
`test/distributed/results/20261130T103902Z_pd_s11_cache_resume_c60d7af4`已结束，总退出码1，
执行2/4；S11-05 PASS、accepted_by=exact、18输出Token（含占用/恢复及冷计算对照），
按约定范围在主表标记验收成功，保留之前FAIL；结合01～04，第11步已通过5/8。
S11-06在`未证明优先淘汰较冷前缀并保留较新前缀`断言处FAIL，07～08未执行。
该断言合并要求淘汰计数增加、cache0匹配缩短至768以下及cache1仍匹配至少768，
总报告未包含哪一条件不满足。当前分页选页从triePages尾部优先选可回收叶子，未按
最近使用时间排序（src/fastllm.cpp第6010行起）；测试要求LRU可能与实现不符，
仍须核对本次cache_before/after证据及cleanup，不能据代码推断实际淘汰对象或直接放行。
下一步只读提取06三次请求/输出、缓存计数/前缀长度/页池及异常栈，不重跑01～05，
不直接启动07～08或修改生产代码。06冷计算对照尚未执行，原FAIL保留。
**S11-06定位完成（2026-11-30用户只读诊断回传）**：同运行目录保存
`eviction_diag_20261130T121839Z_2e8d49fd.log`。淘汰前cache0/cache1均可匹配768 Token，
淘汰后cache0仍768、cache1缩至384、新cache2为768；evictions由0增至144，
该计数跨所有层K/V池汇总，不能与单池16页直接比较。确认发生缓存淘汰，但对象顺序
不满足LRU；不是缺少淘汰证据。三请求各完成8 Token且无错误，活动引用为0，
cleanup无强杀/残留/错误，原任务PID已退出。冷计算对照被前置断言阻断，尚未执行。
源码选页从可回收列表尾部优先选择叶子，与本次新前缀先被缩短的观测一致；
LRU在既有通用KV管理需求及实现计划中已约定，不能删去顺序检查来放行。
下一步应修复正式公共分页缓存的LRU选择并保持引用/在途保护，在服务器更新、编译后
仅新目录复验06，再续验07～08；01～05保持通过。当前只完成定位与记录，未修改
生产代码、编译或启动任务。实际归档SHA256：run.py为
`6bf52cc7969dedb6c2e80220712110b38c71bd2df45faadab65968f0a75a1040`，observe.py为
`b14e32841f5d5469ef2324a241779efc48a6d6647e2df19ca6e1f3292f507e4a`，controller.py为
`bbb9f7d97b980cf759e4f2e1cef8ae19fd0c08845514bab357b520991ca03335`。
**LRU修复与复验准备（2026-11-30用户授权执行下一步）**：已修改公共C++页管理器，
新增独立使用序号，登记、取得引用和最后释放更新LRU，不改变内容版本；只读查询、目录
和分配预览不改变顺序。先用空闲页，再选最久未使用的无引用叶子；没有安全候选时明确
失败，删除原递归淘汰后代的分配回退，保留既有GPU同步/引用解除流程。
已有原生检查新增3项：旧前缀尾页优先回收、真实复用更新顺序且观测无副作用、共享引用
及受保护后代不可回收；与既有5项合计8项CPU页池检查，未执行原生或CUDA用例。
命令在新目录编译worker与页池检查器，先完成上述回归，再只运行06～08；原压力、LRU、
输出比较及在途条件保留，失败即停，实际worker进程路径与新产物摘要须一致。
3项本地Python AST/文件替身检查PASS，完整命令归档于
`test/distributed/results/20261130T123905Z_pd_s11_lru_push_static_f0a2b8bf/server_command.txt`。
已完成代码Review与差异检查；未本地编译或执行原生/GPU，也未启动服务器任务。
用户本轮要求推送sk；服务器按既有流程在远端合入master后更新本地master。命令在编译前
核对续验脚本结构，并分别保存编译与用例进度；构建源码摘要检查拒绝旧版本。
提交推送不代表服务器验收通过，S11-06仍待编译复验，07～08待续验。
**LRU构建后依赖核查失败（2026-11-30用户服务器回传）**：
`test/distributed/results/20261130T125010Z_pd_s11_lru_resume_5a2ee2a5`总退出码1，
Git为`57b7340d39cd604539622ddc7817fc2a5173062f`。driver第142行在编译成功返回、源码
摘要核对之后报`新产物动态库不符`。8项页池回归和S11-06～08均未开始，01～05继续通过。
该断言统一检查两个产物的not found、libcudart.so.12存在及CUDA13库不存在，失败消息未
区分产物和条件；仅凭汇总不能判断真实缺库、混用版本或对链接方式的检查误报。
下一步仅读取已保存的两个ldd stdout/stderr/退出码、链接命令、构建日志和CMake配置；
保留当前编译产物，确认原因后再决定修正检查或重新链接，不直接跳过依赖核查。
本轮仅审阅本地构建配置和更新记录，未本地编译或执行原生/GPU、未启动服务器任务。
**静态Runtime误报确认与产物复用命令（2026-11-30用户诊断回传）**：125010Z目录中的
`link_diag_20261130T130739Z_0dc2fcd3.log`显示configure/build_worker均exit0；worker的
libcudart/cuBLAS/cuBLASLt均来自CUDA12.6，检查器无libcudart动态依赖、链接命令含
`-lcudart_static`及CUDA12.6库路径，两个ldd均exit0、无not found及CUDA13库。
确认原编排对检查器强制动态Runtime属于误报；不会重编worker或改动生产代码来适配检查。
新后台命令保存原构建及二进制摘要，在独立目录复用build，分别验证worker动态Runtime
及检查器静态链接/已定义Runtime符号，再运行8项页池回归与S11-06～08，失败即停。
已通过01～05及原FAIL保留，原压力/LRU/三级输出比较不变，08辅助库仍按原用例编译。
9项本地Python/AST/文件替身检查PASS，覆盖静态/动态接受、缺库/错误版本/路径及证据
缺失拒绝、保留用例与移除重复编译；不计入S11验收，未本地编译或执行原生/GPU。
命令归档`test/distributed/results/20261130T131034Z_pd_s11_link_static_2e3f1803/server_command.txt`；
无需Git更新，新服务器任务尚未启动，S11仍5/8通过。
**符号门槛失败与移除（2026-11-30用户服务器回传）**：
`test/distributed/results/20261130T131838Z_pd_s11_lru_link_resume_774f22ed`exit_code=1，
复用125010Z构建，Git仍为`57b7340d39cd604539622ddc7817fc2a5173062f`。
driver第130行要求nm全局已定义符号中存在cudaMalloc而失败；仅说明该特定查询未匹配，
不能推出静态Runtime缺失、LRU修复失败或通过。页池及S11-06～08均未执行。
该门槛由代理新增，依据不足；此前替身按全局符号假设构造，未证明其必要性。
新命令移除nm查询及该断言，也删除symbol通过证据，静态检查仅标记链接证据范围；
保留ldd缺库、CUDA版本/路径、静态库链接及归档、源码和产物摘要检查，实际原生页池
回归仍必须8/8通过才能进入06～08，原压力/LRU/输出断言不变，01～05不重跑。
新目录`*_pd_s11_lru_ready_resume_????????`继续复用构建；6项本地Python/AST/文件
替身检查PASS，复现旧符号门槛并核对移除后原主流程不变；未编译或运行原生/GPU。
完整命令`test/distributed/results/20261130T132104Z_pd_s11_ready_static_1afb6fa7/server_command.txt`。
未启动服务器新任务，无需Git更新或重编worker，S11仍5/8通过；原FAIL全部保留。
**页池输出解析失败（2026-11-30用户服务器回传）**：
`test/distributed/results/20261130T132543Z_pd_s11_lru_ready_resume_7cfb0733`exit_code=1，
Git为`57b7340d39cd604539622ddc7817fc2a5173062f`。已越过依赖检查并执行页池程序，
driver第162行以`json.loads(native_text.strip().splitlines()[-1])`解析stdout末行报
JSONDecodeError。该假设由代理沿用，已有run_ft_paged_cache.py也同样处理，须依据实际
输出修正；目前缺少paged_check退出码及原始stdout/stderr，不能断定有尾部日志或原生失败。
S11-06～08未启动，原01～05继续通过。下一步仅读取上述三份已有文件，优先保留并复用
已执行证据，不直接重跑、不新增符号等未经实际证据支持的前置门槛；本地未编译或运行GPU。
**页池8/8通过与解析原因确认（2026-11-30用户服务器回传）**：同132543Z目录
paged_check.exit_code=0，stdout为CPU Instruction Info行及完整多行JSON，顶层PASS，
8项均PASS、各误差字段为0。末行仅为`}`，原编排将其单独交给json.loads导致父报告FAIL。
公共CPU页池回归在KV-01A独立标记验收成功，原父FAIL保留；第11步模型仍5/8通过。
本地页池运行入口改用既有parse_report，完整解析日志前缀后的JSON，不跳过破损外层。
7项Python/AST/输出替身检查PASS，覆盖多行解析、非零退出码/截断/数量不足/用例失败
拒绝，以及模型流程不变和已通过证据复用；未本地编译或运行原生/GPU。
新命令在`*_pd_s11_lru_cases_resume_????????`目录复制原页池输出和退出码，记录来源/
摘要并补齐结构化报告，不再执行页池程序，仅续验S11-06～08，原模型断言不变。
完整命令`test/distributed/results/20261130T133352Z_pd_s11_report_static_3d71cbc7/server_command.txt`；
服务器执行该命令无需Git更新或重编worker，08辅助库仍按原用例编译，命令交付时新任务尚未启动。
用户随后要求推送解析修复及记录到sk；尚未收到新模型续验结果。已交付命令校验旧源码
摘要，若服务器先更新本次Python修复，需核对差异并适配新续验清单，不修改历史清单。
**模型续验启动回传（2026-11-30）**：用户已启动
`test/distributed/results/20261130T133845Z_pd_s11_lru_cases_resume_61ed437a`，回传外层
stdout的controller运行中心跳，根exit_code/summary尚未生成。外层提示每30秒打印，
只表示当时仍在等待控制器；实际用例进度、耗时和Token计数位于controller.stdout.log及
progress.json，根汇总在控制器结束时生成。当前尚无上述进度内容，不能判断停在何处或
新增PASS；继续查看已有任务，不重跑、不改动服务。第11步仍按已确认范围5/8通过。
**模型续验最终结果（2026-11-30用户服务器回传）**：同133845Z目录已结束，根exit_code=1，
报告执行2/3；S11-06 PASS/exact，48输出Token含对照，按原压力/LRU/释放及输出范围在
主表标记验收成功，保留先前淘汰顺序FAIL；第11步01～06共6/8通过，不重跑通过项。
S11-07因`输出三级比较未接受；见逐请求comparison证据`FAIL，S11-08按失败即停未执行。
父driver的controller失败仅传播该失败；不是再次编译/链接/JSON解析失败。已走到输出
汇总检查，但未收到逐请求comparison原文，不能确定失败请求、首分歧、候选分数缺失
或实际候选不匹配，更不能归因为采样状态丢失或重算数值差异。
下一步只读提取07的comparison、首分歧两侧原生候选、failure.traceback及cleanup；
保持接受规则、压力条件和原始报告，不启动新任务或改动生产代码。本地未编译或运行GPU。
**S11-07逐请求证据回传（2026-11-30）**：同目录诊断
`s11_07_comparison_diag_20261130T140950Z_83ed9ff8.log`显示warm_history共64输出exact PASS；
target输入257/输出640，两侧采样配置一致（temperature=0.8/top_k=20/top_p=1/seed=20261130）。
首分歧为第182个输出，PD选择99965，full选择108471；两侧Top5名单与顺序均为
101187、100443、119419、110353、101311，两个实际Token均不在任一Top5内。
exact/top5为WARNING，near-tie因两侧own_logprob缺失为NOT_RUN；整体FAIL保留，
不能描述成三个等级均已计算且超出标准，也不能将Top5名单一致等同于实际Token互包含。
两侧均完成640输出，cleanup无强杀/残留/错误；本轮取证证明候选覆盖缺口，未证明输出
分歧由采样状态丢失、重算或纯浮点误差导致。源码核对普通TP两侧均mt19937_64，
不是旧Attention与普通TP随机引擎不同的情形。
当时计划补实际采样Token的原始分数及归一化证据，仅复验07；尚未修改代码或启动任务。
**vLLM采样候选对齐（2026-11-30用户授权）**：用户要求完全对齐vLLM后重跑本项。
C++协调器在正式采样后保存Top5与实际采样Token的原始分数及全词表归一化证据；Python
校验并去重为返回集合。严格双向互包含，near-tie用对方完整返回集合最低logprob减0.1，
不将集合重新裁剪成五项。0.1沿用项目约定，并非vLLM默认值；首次分歧后的历史不继续
比较，exact→top5→near-tie逐级接受与WARNING/SKIP保留，不执行numeric。
对照vLLM官方`tests/models/utils.py`文件blob `fd9889d1d88ffef5442e96e662f56f5d1ef78869`；
45项纯Python检查通过（含4项直接调用官方函数核对严格/near-tie接受与拒绝），另10项
命令AST/文件替身检查通过。原压力、采样、抢占重算与资源释放断言不变；未本地编译或
运行原生/GPU，不能据此将07标记验收成功。明文后台命令归档：
`test/distributed/results/20261130T145138Z_pd_s11_vllm_static_c404f15a/server_command.txt`。
命令自带修正，在新目录编译CPU候选协调器，复用已验LRU worker；核查原任务结束、
源码/产物摘要及锁，防重复阶段`*_pd_s11_vllm_sample_????????`。服务器工作区不需先
更新；原归档原样保留。仅调度07，不自动启动08，不重跑01～06；新任务尚未启动。
用户随后要求推送正式修正到sk；合入master并更新服务器后，需要适配新源码及产物清单
再复验，不能原样执行上述依赖旧源码摘要的临时副本命令或删除摘要校验。
**S11-07修正后服务器回传（2026-11-30）**：
`test/distributed/results/20261130T151305Z_pd_s11_vllm_sample_56078c59`根exit_code=1，
1/1用例FAIL：`输出三级比较未接受；见逐请求comparison证据`。新协调器源码摘要为
`f568fdf58ee9765a42a7c8e96eaf06ec39c4e94c02f278ad4c1bb3a6883de4e3`，二进制摘要为
`455473e7a57ac232ee6937394dd3709ce68bef17169d5866bb265372db1798ae`；沿用已验LRU worker。
Git57b7340d对应未修改的服务器工作区，本轮使用运行目录中的修正副本编译，并非因
未更新仓库而必然使用旧程序。controller/driver异常为单项FAIL的传播，非新增编译故障。
尚未收到本轮分级比较和cleanup；不将旧第182个分歧、缺分数/near-tie NOT_RUN直接当作
本轮原因，也不凭汇总认定分数超出0.1。下一步只读提取逐请求comparison、首分歧
Top5及实际Token分数、退出与释放证据；不重跑、不改规则或阈值。第11步仍6/8通过。
**用户调整执行范围（2026-12-01）**：明确要求“07不再测试，测试08”。停止本轮07
诊断/复验，保留该项FAIL与未验收；仅运行S11-08，不重跑01～06，也不将07计为通过。
08复用151305Z已编译协调器及LRU worker，在新运行目录编译CUDA等待辅助库，保持
GPU0 P/GPU2 D、TP1/Eager/pull；真实末层传输仍在途时制造P容量竞争，验证KV与
读者不提前释放、完成后安全解除占用、等待请求恢复，并与完整服务逐请求三级比较。
9项本地Python/AST/文件替身检查PASS，覆盖08唯一调度、原/已审更新源码兼容、原
断言与归档不变、未知改动/清理失败/重复/锁冲突拒绝及最终退出码；未编译或运行GPU。
命令仅读取原构建清单，另存执行源码检查与允许变化，未知源码变化仍拒绝；不要求07
准确性通过，但要求其任务结束且服务正常清理。防重复阶段`*_pd_s11_08_inflight_????????`，
完整明文命令：`test/distributed/results/20261201T004549Z_pd_s11_08_command_static_73ce60c2/server_command.txt`。
命令交付时尚未启动服务器08任务；随后收到以下结果。

**S11-08结果回传（2026-12-01用户服务器执行，非代理运行）**：
`test/distributed/results/20261201T005941Z_pd_s11_08_inflight_1e39fb24`汇总1/1 PASS，
execution_complete=true，S11-08按exact接受，130输出Token含实际生成及完整服务对照。
沿用GPU0 P/GPU2 D、TP1/Eager/pull：末层真实CUDA拷贝在途时制造P容量竞争，
在途KV/读者保护、传输完成释放、等待请求恢复及输出验证按约定范围通过。
主表S11-08标记验收成功；结合01～06为7/8通过，07保留原FAIL并按用户要求停止复验，
不得把跳过07或08局部通过扩大为第11步全部验收成功、其他配置或性能验收。
报告登记Git57b7340d，复用151305Z候选协调器，二进制摘要
`455473e7a57ac232ee6937394dd3709ce68bef17169d5866bb265372db1798ae`；LRU worker摘要
`a775950942df7bb74a9ba6fb2c3b3d8813e733b942c6c60efd38443247bec770`。
本次回传未包含根exit_code，记录以用户提供的完成报告为据，不补写退出码。
本轮仅更新验收记录，未编译、重跑08或启动下一阶段。

上述S11-08回传时第12步命令尚未交付；后续服务器执行证据见[第12步记录](#pd-step12-core-plan)。

建议先采用1P+1D、普通TP1、Eager、P→D pull；仅缓存淘汰项开启P Prefix，
其余按实际触发条件控制缓存，不展开Graph、TP/DP/EP和push交叉矩阵。

重点证明真实资源条件与正式状态迁移：副本已有请求导致的串行等待不能代替KV容量不足；
用较小的正式KV池及可释放竞争占用制造压力，不耗尽整张GPU显存。
单请求所需完整历史应能被池容纳；永久超过总容量的请求不能冒充可恢复压力场景。
S11-01保持默认增长预算512，剩余输出足够长以实际覆盖完整512预算；S11-03显式设128，
复用同等容量/输入条件及S11-01证据作对照，分别报告两个case，不把配置开关当通过证据。
S11-04仅测D容量队列取消，S11-05仅测P容量队列超时；P取消、D超时仍另行待验。
S11-06以P侧无引用Prefix缓存为代表，核对安全回收及LRU选择；D侧对应缓存矩阵暂缓。
S11-07必须有真实抢占、本地重算与继续生成证据；一次固定seed采样请求与无抢占对照
统一输入和参数，核对Token序号、输出长度及停止状态，不能以抢占计数增长单独判成功。
S11-08必须证明未完成的真实GPU访问与压力窗口重叠，逻辑pin、普通sleep不能替代在途证据。
命令采用16页×128 Token的正式KV池：D占用由1473输入+64输出的真实历史形成12页，
通过正式历史读者租约保留已到期的占用，观察等待/准入后释放；本项租约不冒充GPU在途证据。
S11-01/03统一257输入、640输出，分别验证默认512所需7页与显式128所需4页；
S11-07使用同样压力与显式128，固定seed采样，要求实际出现513 Token历史的容量等待，
释放竞争占用后在D本地重算512 Token并继续原请求。P侧用1792 Token待交接占用14页，
后续385 Token请求须因需要4页而等待；S11-02/08随后实际拉取并完成占用请求的生成以解除压力。
S11-06使用三份首Token不同的769 Token输入验证缓存淘汰，较冷前缀缩短且较新前缀保留；
S11-08仅对D HTTP父进程编译/启用一次CUDA队列等待辅助库，实际拷贝与完成查询保持原样，
超时自动放行必须FAIL；本轮不更改生产源码、Git或已运行服务。
当前已有容量等待及生成中的本地重算代码，但尚无上述真实压力验收；正式路径无法触发时
记录实现或观测缺口，不跳过关键断言、不替换成控制桩后声称通过。

所有成功生成请求按exact→top5→top5_near_tie逐级接受，不做numeric；证据缺失不能判通过。
各项记录实际页占用、等待/恢复轨迹、请求输出及清理；取消/超时项须验证预期终止和后续请求恢复。
有限请求批次结束后队列和活动占用归零；可回收缓存依策略保留，不能要求所有缓存页面均为零。
Router入口总积压上限/暂停阈值仍属另行设计范围，本轮不据8项推断任意负载下队列有界，
也不替代持续压测、性能或第12步真实故障注入。命令核对C06已验收产物和V66模型执行器，
持有公共PD锁、防重目录及已有任务检查，8项串行、每项独立部署与清理；清理异常停止后续。
报告保留MD/CSV/JSON/XLSX、PID、命令、stdout/stderr及退出码；原始生成与对照输入逐请求保存。
本地仅完成Review、Python语法/替身及文本检查，未编译辅助库、未加载原生、未执行GPU。
静态检查目录为`test/distributed/results/20261130T013144Z_pd_s11_command_static_c065baab`，
12/12 PASS、退出码0，不计入服务器8项验收。当前状态统一见主表。

</details>

<a id="pd-step12-core-plan"></a>
<a id="s12-01"></a>
<a id="s12-02"></a>
<a id="s12-03"></a>
<a id="s12-04"></a>
<a id="s12-05"></a>
<a id="s12-06"></a>
<a id="s12-07"></a>
<a id="s12-08"></a>

<details>
<summary>第12步核心用例范围与服务器验收证据</summary>

用户要求解释并筛选主要case，随后已要求可执行命令；主表S12-01～08共8项。
**服务器完成报告（2026-12-01，用户执行并回传，非代理运行）**：
`test/distributed/results/20261201T025201Z_pd_s12_router_resume_6105bb0a`报告8/8 PASS，
execution_complete=true；S12-01～08的成功生成与对照输出均按exact接受。
各项generated_tokens依次为16、16、48、48、48、256、16、16（含对照，不作为吞吐统计）。
运行配置为TP1/Eager，06和08为push，其余pull；01～06故障侧双副本，07/08隔离受影响
PD对后重建。覆盖真实worker/服务故障、同址重启、旧boot及旧尝试消息、在途传输中断，
范围及各项当前状态统一见主表；本次约定8项验收成功，不重复启动。
报告登记Git `57b7340d39cd604539622ddc7817fc2a5173062f`，CUDA12.6、SM70、V100，
本轮使用GPU0/1/2；设备列表包含GPU3不代表使用GPU3。warmup=0、iterations=1、repeats=1。
本次回传未包含根exit_code及独立cleanup文件，不补写其值；验收依据为用户提供的完整PASS报告。
此前三次启动FAIL与原目录/退出码保留。其余多rank/Graph/EP、完整双PD组持续服务、
其他传输端点/方向和长期故障压力仍属后续范围；本报告不代表性能或GPU重叠验收。
第11步07继续按用户要求停止复验；第13步尚未启动。本轮仅更新记录，未编译、重跑或推送。

以下保留启动失败与命令准备历史，不作为当前未验收状态：
**首次服务器回传（2026-12-01，用户执行）**：
`test/distributed/results/20261201T015318Z_pd_s12_core_a6d04c23`汇总FAIL，已报告1/8，
S12-01为`RuntimeError: 服务提前退出：p0; 清理失败`；失败在首个P服务启动就绪检查，
未进入worker故障注入，02～08未调度。父supervisor异常是停止调度的传播，不能作为原始根因。
随后用户提供`startup_diag_20261201T015723Z_1941f6aa.log`：P stderr明确为
`require 0 < tp-request-timeout <= tp-timeout and positive tp-queue-size`。命令显式设置
tp-timeout=60却遗漏request超时，后者默认120；是命令参数错误，参数校验即退出，未加载模型。
cleanup的error来自把退出码1按正常SIGTERM退出检查；forced/remaining/injections均为空，
三个记录PID均不存在，GPU进程查询为空；不能算真实故障隔离失败或资源泄漏。
仅在新目录脚本补`--tp-request-timeout 60`，其余故障/输出/释放及截止时间断言保持，
从01串行续跑8项，失败停止；不改正式校验、不更新Git、不编译、不覆盖原目录。
启动前通过正式CLI解析与validate_options验证P/D/full参数；旧失败范围、已结束/无残留、
脚本及产物摘要、共享锁与新阶段防重复检查保留。防重复阶段`*_pd_s12_timeout_fix_????????`。
12项本地纯Python检查PASS（含正式参数校验复现及修正验证），未运行原生/GPU；明文命令
归档`test/distributed/results/20261201T020117Z_pd_s12_timeout_command_static_2668a705/server_command.txt`。
**第二次服务器回传（2026-12-01，用户执行）**：
`test/distributed/results/20261201T020439Z_pd_s12_timeout_fix_9f4ffdee`汇总仍FAIL、1/8，
S12-01同样报`服务提前退出：p0; 清理失败`，02～08未执行。随后用户回传
`startup_detail_20261201T021736Z_1d5ebd62.log`：正式P/D/full参数核查通过，两项timeout均60，
首次参数冲突已解决；此次在Qwen3ProcessSession.wait_ready等待原生ready时超过60秒，
抛出`TimeoutError: session response deadline exceeded`。原生stdout/stderr为空，
只能确认启动等待超时，不能断言具体加载原因或GPU故障。cleanup.error来自服务退出1触发
正常SIGTERM退出检查，forced/remaining/injections为空；下次提交仍重新核对当前占用。
新目录测试包装只延长启动ready等待到600秒，继续调用正式完整ready校验；成功/异常均恢复
session运行timeout60，request60与Router120保持。原8项故障/输出/释放断言不变，
每30秒展示startup_wait状态与等待秒数。沿用原生产物，无Git更新/编译，历史FAIL不覆盖。
01～08串行续验、首项FAIL停止；防重复阶段`*_pd_s12_startup_resume_????????`。
11项本地Python检查PASS：正式会话ready成功/超时/非法协议、worker、KV及就绪后运行时限，
另核查原断言/报告范围保持、进度、防重复/占用锁与归档变更拒绝；未运行原生/GPU。
命令归档`test/distributed/results/20261201T022233Z_pd_s12_startup_command_static_7ceabd21/server_command.txt`，
该续验命令已由用户执行，结果见下方022913Z记录；本地检查通过不代表第12步验收成功。

**第三次服务器回传（2026-12-01，用户执行）**：
`test/distributed/results/20261201T022913Z_pd_s12_startup_resume_49cdae94`根exit_code=1，
S12-01 FAIL、报告1/8，原因为`RuntimeError: Router未就绪`。按归档执行顺序，
已越过p0/p1/d0服务加载/就绪检查，尚未进入故障注入；02～08仍未执行。
当前未回传本次cleanup和Router健康响应，提交续验前必须核查，不直接沿用前次无残留结论。
源码核查发现确定的测试命令错误：保存服务列表的JSON将(role,url)元组变成列表，读取后
直接传入Router，而正式C++探测按元组检查服务仍在登记列表中；成员不匹配时丢弃健康响应，
无法完成登记。PD-34对应构建源码亦如此；正式CLI使用元组列表，不存在此次测试入参问题。
修正只在新目录传入tuple(pair)，保留正式登记/健康检查、就绪等待120及原故障/输出/释放
断言；另外保存真实健康响应或连接异常，避免只有笼统未就绪摘要。复用已验产物，无Git更新/编译。
原FAIL保留，01～08串行、首项FAIL停止；防重复阶段`*_pd_s12_router_resume_????????`。
13项本地Python检查PASS：原JSON成员匹配失败复现、P/D双副本与完整对照的实际Router
构造适配边界、缺服务/不健康/连接异常仍拒绝，以及原断言/范围保持和防重/清理/归档守卫。
原生dispatch/IO/进程使用替身，未运行C++或GPU；该命令准备时服务器续验尚未启动。
明文命令归档`test/distributed/results/20261201T024529Z_pd_s12_router_command_static_e344a175/server_command.txt`。
随后用户执行并回传025201Z完整PASS报告，见本节开头。

2026-12-01命令准备记录（已由用户执行上述首次任务）：命令先查已有目录、锁、PID身份、
GPU占用及端口；复用S11-08已编译协调器、LRU worker、等待辅助库及PD-34核心，核对摘要，
不更新Git或编译。明文命令与29项本地Python/AST/进程替身检查报告保存于
`test/distributed/results/20261201T014221Z_pd_s12_command_static_75000c36`；未编译或运行GPU。
每30秒展示具体阶段及已输出Token数，首项FAIL即停止后续调度，报告保存MD/CSV/JSON/XLSX。
重点为故障请求有界结束、未受影响的独立副本继续生成、不完整KV不被当成有效输入，
以及故障组清理/重建后新请求恢复。预期注入的故障本身不是case失败；未满足故障处理断言才FAIL。
第8步取消/断连和第9步健康过滤、身份控制桩不能替代本轮真实worker/服务故障下的模型验收。

S12-01/02终止本轮隔离部署的真实原生worker，分别在Prefill及流式Decode期间触发；
首批采用普通TP1，不能宣称覆盖TP2/EP组内某一rank退出后的集合通信收尾。
S12-03/04针对服务进程带请求崩溃再启动，不以空闲注册/注销冒充；P/D各独立计1项。
S12-05隔离旧boot，S12-06隔离旧尝试transfer身份，两类不能相互替代。
迟到消息来自真实请求保存的控制消息，送入正式入口并核对新任务与输出；不重复PD-34的15项控制桩。
S12-06显式开启有限重试并在响应开始前触发，核对新配对、交接身份和总截止时间；
正式完成通知入口属于push，故06使用push；等待旧尝试注册后注入worker故障，保留真实
终态通知，再送入活动的新尝试所在D。成功输出/释放按transfer区分，不能误读旧尝试错误。
响应头已经发出后的故障不允许自动重试拼接，使用S12-02覆盖该边界。

S12-07/08必须先观测到真实GPU传输未完成，再注入一种明确的端点进程故障；
具体PID/进程归属及触发点须在准备命令时核查，不将单纯HTTP断连认定为CUDA传输已中断，
也不以直接伪造完成事件或Python异常替代真实传输异常。
部分拷贝发生后允许已有部分字节写入旧目标；要求该KV不标为完整、不进入Decode、不覆盖新请求，
不能把“失败后零写入”当作所有在途故障的通用条件。仅确认GPU访问结束后释放/复用；
无法确认时隔离受影响组，保留占用并通过受控清理/重建恢复，不强行清零引用。
首次通过仅覆盖实际选定的一种故障触发；其他源/目标端中断、CUDA错误类型和D→P故障另留后续。

优先采用已验证GPU0/1/2、普通TP1、Eager；故障端配置双服务（2P+1D或1P+2D），
S12-06/08固定push，其余P→D pull，Prefix与回传默认关闭。01～04在故障副本仍停机时
验证健康副本的真实请求及输出；不把这种共享对端的验证扩大为独立双PD组并行容错。
07/08隔离整对受影响服务，先确认HTTP/CUDA拷贝所有者退出，再结束模型worker并重建；
本轮不验该两项的独立健康PD组持续服务，该范围继续留待后续。
三卡部署不等于两个完全独立的PD组。完整双PD组隔离、多rank组内故障、Graph/EP矩阵、
机器掉电/驱动重置及长期反复故障压力留待后续，不自动扩成全矩阵。
准备命令时若故障会同时使共享端不可用或现有拓扑不能建立健康对照，应明确单项可验范围与缺口，
不得将随后重启才成功的请求当成另一组故障期间持续服务的证据。
成功生成及恢复请求沿用exact→top5→top5_near_tie；期望失败请求验证错误与输出终止边界。
每项单独保存故障前/中/后证据、身份、实际输出、占用保护及清理结果；只操作本轮拥有的进程。
上述准备阶段仅提供命令与本地检查，代理未启动、终止服务器服务或修改生产代码；后续用户执行结果见本节开头。第11步07仍停止复验，08通过结果保留。

</details>

<a id="s13-performance"></a>

<details>
<summary>第13步｜六项端到端性能命令与独立GPU时间线范围</summary>

**首次服务器回传与命令修正（2026-12-01，用户执行）**：060440Z目录
`test/distributed/results/20261201T060440Z_pd_s13_performance_aaababdf`报告1/6、首项FAIL，
原因为合并的输出完整性断言“输出异常、缺失或长度错误”；父回溯传播失败，其余5项未执行。
用户尚未回传原始响应，不能把该摘要解释成Top5失败，也不能断言具体HTTP错误或性能结果。
cleanup_error为空，未提供根退出码及独立cleanup，不推断无残留。
核查确定代理提供的命令误将每个服务CUDA可见设备限定为自身一张卡；正式IPC及配对要求
传输端可见源/目标并建立有向可达边。原第12步使用三卡轮转可见、计算卡排首位，模型仍是TP1。
先前本地替身检查未覆盖此部署与IPC约束组合；原16项检查PASS不代表该GPU配置正确。
修正命令先打印已有响应；仅匹配首次PD请求0 Token/未完成、内部HTTP400或明确不可达错误、
未生成reference取证/计时样本、实际单卡配置以及原任务退出/清理完成才启动；否则只提供诊断并停止。
新目录恢复GPU0/1/2轮转可见，仍P=GPU0、D=GPU2、full=GPU1、TP1；改善错误详情与报告标题，
其他完整语法树一致，包括6项、5轮、候选比较、计时、后端和释放断言，不改变正式源码或重编。
明文命令：`test/distributed/results/20261201T061857Z_pd_s13_visibility_static_6715576d/server_command.txt`。
同目录10项Python/AST/进程替身检查PASS（含源码排版兼容、计算卡不变、修改范围及拒绝守卫）；
无本地编译/原生/GPU运行，不是服务器验收。阶段目录`*_pd_s13_visibility_resume_????????`，
原FAIL保持，尚无通过项可复用，修正后从首项串行执行原6项；尚未收到续验结果。

以下为原命令准备范围与历史记录，当前状态见主表：

2026-12-01用户要求可执行命令。六项对应`prompt128/512/1024_output64_concurrency1/4`；
重复轮次不增加case数。P=GPU0、D=GPU2，完整服务=GPU1；TP1、pull、Eager、Prefix及回传关闭，
容量均2048 Token/page128，固定输入ID、贪心、seed20261130、EOS列表为空、64输出。
PD占2 GPU、完整服务占1 GPU，`full批耗时中位数 / PD批耗时中位数`仅是两种部署的延迟比；
不代表同GPU数量加速比或单位GPU收益。每端1批预热，5轮交替执行先后顺序，保留逐请求SSE与整批时间样本。
正确性取证批次使用相同并发，每对请求独立执行exact→top5→top5_near_tie；不执行numeric。
完成取证并确认释放后恢复原生会话的正式Python方法，停用候选包装与请求文件日志再计时；
计时输出逐请求匹配本端同输入、同配置下已获接受的完整Token序列，记录其来源，未匹配且无候选证据则失败。
不将取证耗时计入性能，不把其他请求的候选分数当作当前请求的新取证结果。
启动、候选取证、模型/资源核查、线程池初始化与文件输出位于计时外；HTTP/SSE收发、正式调度及等待属于共同计时范围。
输出Markdown/CSV/JSON/XLSX，JSON保留原精度；计时请求每个非空SSE块须含1 Token，避免将块间隔误称Token间隔。
PASS只表示六项测量及输出/路径/清理门槛通过，不承诺倍率大于1，也不代表GPU重叠通过。

复用S12已验候选协调器、LRU worker与PD-34核心，不修改生产源码、更新Git或编译。
明文服务器命令归档：`test/distributed/results/20261201T055820Z_pd_s13_command_static_52320862/server_command.txt`。
同目录16项本地Python检查PASS，覆盖正式CLI参数、SSE/逐请求拒绝、统计、候选开关与启动守卫；
使用进程/HTTP替身，未编译、加载模型或运行GPU，不是服务器性能结果。
服务器阶段目录`*_pd_s13_performance_????????`，父进程持有阶段及PD共享锁；已有目录不重复启动，
先核对S12结束与清理、PID、产物/源码、GPU空闲和端口。任一用例失败停止，保留历史和已完成报告。
GPU逐层时间线独立于本批六项，目前未提供采集命令、未启动，不能据此将第13步整体标为成功。

</details>

<a id="pd-16"></a>

<details>
<summary>PD-16｜多轮历史、本地 KV 优先复用｜部分验收</summary>

**验证更新（用户回传，2026-11-30）**：S10-01～S10-06核心范围PASS、输出exact；
包含三轮完整历史、真实D→P复用、本地优先、换P、修改历史和到期重算。证据见下方第10步记录。
此前2026-11-27尚待真实验证；当前验收和剩余范围统一见主表，其他配置与隔离不由本轮推断通过。

原始需求与历史记录：

- [ ] **PD 分离：历史随请求发送，KV 尽量复用。** 客户端或业务后端保存会话历史，每轮请求
  携带本轮需要的历史消息和新问题；P 根据完整的本轮输入处理，不依赖曾处理过前一轮。
  Router 保持默认 `cache_aware`，按前缀匹配和负载选择服务，允许各轮落到不同 P。
  同一会话使用稳定的会话 ID，各轮请求 ID 不同，交接及重试仍使用对应的唯一交接编号。
  P 优先复用本地有效 KV；开启回传后，Router 按会话关联上一轮 D 的来源信息，交给本轮 P 拉取，
  回传来源记录与路由绑定分别维护。缓存缺失或过期时，由 P 按本轮历史重算未能复用的部分，
  再处理新增输入，通过重算继续对话。
  会话绑定作为可选策略能力保留，不要求所有策略固定同一 P，也不统一套用两小时绑定超时；
  路由绑定、业务侧历史及 D 默认 480 秒的 KV 保留期限分别管理。
  记录日期：2026-11-25。实现：规则已确认，尚未实现。
  验证：无跨 P 多轮上下文、本地复用、回传开关、缓存缺失/过期重算及会话隔离的验收结果。
  下一步：细化会话字段与来源记录管理，接入历史输入、复用及重算路径，验证各轮请求的独立关联。
  功能定义见 [多轮历史与会话路由](../docs/pd_disaggregation/README.md#多轮历史与会话路由)。

</details>

<a id="pd-17"></a>

<details>
<summary>PD-17｜D→P 回传与 480 秒保留｜部分验收</summary>

**验证更新（用户回传，2026-11-30）**：真实多轮D→P、本地/远端复用、换P与默认480秒
到期重算已由S10-02～S10-06通过；S10-07/08调整测试等待时序后复验PASS、输出exact，
在途到期及取消释放按约定范围验收成功。首次观测失败历史保留，其他配置与压力故障范围不由本轮推断通过。
当前状态统一见主表。

**本次验证更新（用户确认）**：[PD-V02](#pd-v02) 的 480 秒保留、在途读者保护和关闭排空用例已通过；假时钟检查不能替代真实多轮 D→P 回传验收。

<a id="pd-step10-core-plan"></a>
<a id="s10-01"></a>
<a id="s10-02"></a>
<a id="s10-03"></a>
<a id="s10-04"></a>
<a id="s10-05"></a>
<a id="s10-06"></a>
<a id="s10-07"></a>
<a id="s10-08"></a>

**服务器中间结果（用户首次回传，2026-11-30，非代理运行）**：
运行目录`test/distributed/results/20261130T010410Z_pd_s10_core_220473e1`。
用户提供的总报告包含7/8条，`execution_complete=false`：S10-01～S10-06均PASS、接受等级exact；
请求数分别为6、6、4、4、4、4，生成Token数384、384、256、256、256、256，包含实际及冷对照。
六项合计28次请求、1792个输出Token；相应主表已标验收成功，后续只处理未通过/未确认项。
S10-07的原FAIL为`RuntimeError: 观测快照过期`，当时没有该项traceback、清理记录或总退出码。
S10-08尚未出现在首次贴出的报告中，当时不能认定未启动；后续诊断见下一段。
报告Git为`3cf08e88d989098f43d4f49fc4c63f8971050b93`，CUDA12.6、sm70、seed20261129。
当时提供只读采集命令，读取总/S10-07/S10-08退出码、traceback、cleanup、观测文件时序、CUDA等待标记及进程状态。
观测过期尚不能定位为生产KV回收错误，也不能当成无害告警放行；不放宽观测时效、不改写原报告。
测试观测层持锁读取状态，测试CUDA等待也可能影响后续提交；这只是静态排查方向，待服务器证据确认。
本轮未重新启动、停止或连接服务器任务，未编译或执行GPU。

**结束及失败定位（用户回传只读诊断，2026-11-30，非代理运行）**：
诊断目录`test/distributed/results/20261130T021544Z_pd_s10_read_diag_bcacb077`。
原总退出码1；S10-07和S10-08的子进程/worker退出码均1，均在等待真实在途观测时
因P观测快照超过5秒失败，未到到期或计划取消断言。前6项PASS保留。
两项cleanup均无forced/remaining/error，相关PID均已退出，诊断时目标端口及GPU任务为空。
S10-07等待标记02:10:05.605进入、02:10:10.436放行；S10-08为02:14:32.147进入、
02:14:36.999放行，均无闸门timeout；P最终观测在放行后恢复。stderr的取消/BrokenPipe
发生于失败收尾，不能据此宣称计划取消用例通过或生产KV生命周期故障已定位。

源码核查发现首批拷贝等待期间，正式传输线程仍需在管理锁内提交/回收后续CUDA资源；
这是可能阻塞观测的测试时序，尚无阻塞栈证明具体CUDA调用。只调整两项复验辅助逻辑：
在D→P的就绪通知边界延后最后一层，前序层通过原生事件完成并排空后，再发布末层并
插入原CUDA等待。所有拷贝、完成查询、取消、租约和回收仍由原正式路径处理；不改
生产代码，不改5秒快照/2秒query时效，也不把假完成、逻辑租约或普通sleep当成GPU在途。
新目录只执行S10-07/08，保存末层等待前排空证据及等待期间线程栈，原FAIL不覆盖。
已准备inline后台命令；本地仅静态/纯Python替身核查，未编译、未连接服务器或执行GPU。
本地检查目录`test/distributed/results/20261130T022439Z_pd_s10_tail_static_3f26bb12`，
退出码0；覆盖发布命令语法、原断言保留、末层就绪顺序、前序排空期间观测锁可用、
非目标路径直通、前序异常及多目标末层拒绝。仅为测试辅助命令核查，不计入服务器case验收。
当时两项尚待服务器复验，实际结果见下一段。

**复验完成（用户回传，2026-11-30，非代理运行）**：
目录`test/distributed/results/20261130T022856Z_pd_s10_tail_retest_6b56d371`，
总退出码0、报告PASS、`execution_complete=true`、2/2已完成、stderr为空。
S10-07为PASS、exact，4次请求/256输出Token；S10-08为PASS、exact，5次请求/256输出Token，
后者含1次预期在途取消请求，完成生成的请求按相同输入冷对照接受。
部署及断言沿用约定：普通TP1、Eager、P→D pull和D→P pull；仅改变测试就绪通知时序，
前序层按正式事件完成并排空后等待末层CUDA拷贝，原时效、到期/取消、资源及输出断言保留。
Git为`3cf08e88d989098f43d4f49fc4c63f8971050b93`，CUDA12.6、sm70、V100、seed20261129。
结合原目录S10-01～06的通过证据，第10步约定8项核心case全部验收成功；按所选通过记录
合计37次请求、2304输出Token（含实际/冷对照及1次预期取消），不把首次失败尝试并入该统计。
原FAIL及诊断保留；这次结果证明修正后的测试时序已通过，不能反推此前具体阻塞CUDA API已定位。
当时尚无第11步服务器报告；后续用户回传S11-01的503中间结果，见第11步记录。推进前须核查已有任务及S11-08同类等待辅助逻辑。
本轮仅根据用户报告更新记录，未编译、未连接或重跑服务器任务。当前状态统一见主表。

**第10步核心用例执行范围（2026-11-29，用户先要求筛选，随后要求全部8项命令）**：
主表S10-01～S10-08共8项；命令已由用户执行，2026-11-30回传原任务及两项复验结果见上文。
聚焦回传开关、真实多轮复用、本地优先、切换P、修改历史、默认TTL、在途到期及取消。
普通TP1、Eager，P→D先固定pull，D→P始终pull；通常1P+1D，切换P用2P+1D，
使用已验证GPU0/1/2拓扑。仅本地复用项开启P Prefix，其余按用例关闭以排除本地命中替代回传。

每个完成生成的请求均以相同Prompt Token IDs、输出长度、采样和EOS参数与冷计算对照
比较，沿用exact→top5→top5_near_tie逐级接受；前级未通过记录WARNING，后级未执行记SKIP，
不做numeric。后轮以本次实际历史形成输入，再把同一份输入交给对照，避免不同历史造成伪差异。
候选证据缺失不能将不一致输出记为通过。对照请求与各轮是对应case内部步骤，不冒充新增独立场景。
实际复用必须同时有来源身份、有效Token范围、请求级本地/远端复用量及完成的GPU拷贝证据，
并核查活动占用解除和正常清理；不能仅凭返回文本、会话ID或缓存计数判成功。

S10-06按命令真实等待默认480秒，用户已回传PASS；不以假时钟或缩短TTL替代默认时长验收。
S10-07/S10-08使用测试进程专属C++辅助库，在原cudaMemcpy2DAsync队列前放入
cudaLaunchHostFunc等待，扩大真实CUDA访问已提交但尚未完成的观察窗口；不改拷贝实参、
原生完成事件或正式调度/回收判断。回调只等本次放行文件，不调用CUDA，60秒超时自动放行
并令本项证据失败；不把逻辑租约或普通sleep当作在途证据，也不声称观测了拷贝引擎正在搬运的瞬间。
S10-07通过正式配置使用20秒TTL构造到期，不替代S10-06默认480秒的实际等待。
触发前后须同时见真实CUDA query未完成、D读取租约、P请求保护及两端原生导出分配仍存在；
释放后核对拷贝完成或取消排空，取消请求不得输出Token且后续请求可恢复。
辅助库仅在服务器本次结果目录编译并仅对指定P服务父进程的一次拷贝生效，不改项目源码。
Graph、异构TP/DP/EP、P→D push交叉矩阵及更多隔离/错误边界暂不纳入此核心建议；
容量压力归第11步，服务重启/传输故障归第12步，速度收益归第13步，不自动追加执行。
完整命令复用C06修复复验目录`20261129T154539Z_pd34_c06_retest_3fd9de53`的新PD核心与
V66模型二进制，核对原成功归档、源码/产物摘要、GPU/端口/进程；持有公共锁并检查阶段目录防重。
8项串行、每项独立部署和清理；功能失败保留报告后可继续下一独立项，清理异常停止后续启动。
每轮固定64个输出Token，通常1P+1D，切换P用2P+1D；实际请求完成并正常卸载后，在GPU0
加载完整TP1服务，以同输入冷计算作对照。报告分别统计实际请求、对照请求及预期取消请求。
Python观测层只记录真实状态、原样转发调用；所有核心推理、传输、租约及回收仍由正式C++路径执行。
每项及总报告保留MD/CSV/JSON/XLSX、PID、命令、stdout/stderr和退出码；所有临时文件位于本次结果目录。
当前HTTP没有候选证据；exact不同时保留WARNING和候选未执行/证据缺失失败，不声称三级都已完成。
本地完成代码Review及Python静态/替身检查；未编译辅助库、未加载原生或运行GPU，不作为上述8项通过证据。
当前状态统一见主表。

原始需求与历史记录：

- [ ] **PD 分离：KV 回传对齐 vLLM NIXL，D 解码完成后默认保留 480 秒。**
  采用下一轮 P 从上一轮 D 直接拉取历史 KV 的机制；Router/Proxy 按会话记录并转交来源信息。
  `bidirectional_kv_xfer` 默认 `false`，支持显式开启；本项 D→P 仅要求拉取，P→D 推送与拉取
  仍分别保留。关闭回传仍可进行多轮对话，由 P 计算本地未缓存的历史部分。
  P 先分配接收空间，不足时在 P 的调度等待队列等待；复用交接模块完成来源与有效前缀校验、
  按 P 布局重分片及完成判断，不将尚未计算 KV 的输出 Token 当作可复用数据。
  `decoder_kv_blocks_ttl` 默认 480 秒，可配置，从 D 完成本轮解码后开始计时，不因心跳续期，
  不限制当前解码时长。读取完成或到期后可解除保留；到期不再启动旧 KV 的读取，
  已在途传输必须实际结束后才能解除占用，再按其他引用与缓存策略回收。
  历史缓存缺失或过期时，P 根据本轮请求重算未能复用的历史部分；已提交传输仍遵循异常收尾
  与请求级重试规则，未完成接收的数据不能作为缓存命中。
  更新日期：2026-11-25。实现：回传路径、默认开关、保留期限及缓存缺失/过期重算规则已确认，尚未实现。
  验证：无多轮复用、空间不足等待、分片对齐、解码结束计时、配置覆盖、到期回收及重算的验收结果。
  下一步：补充配置、会话元数据及异常处理接入，验证长时间解码不受该 TTL 影响、
  期限内拉取、到期重算和在途传输的安全回收。功能定义见
  [KV 回传与多轮复用](../docs/pd_disaggregation/README.md#kv-回传与多轮复用)。

</details>

<a id="pd-18"></a>

<details>
<summary>PD-18｜P 只交 KV，D 生成首 Token</summary>

**验证证据（用户回传，2026-11-27）**：[PD-V06](#pd-v06)、[PD-V07](#pd-v07) 的仅首 Token、固定输出长度和固定种子采样等 case 与完整服务 exact 一致。范围为 pull/push TP1→TP1、Graph/Prefix 关闭、忽略 EOS；不覆盖 EOS 停止或异常恢复，当前状态及下一步见上方主表。

原始需求与历史记录：

- [ ] **PD 分离：P 只交接 KV，D 从首 Token 开始生成。** P 负责 Prompt Prefill 与 KV
  交接，不采样输出 Token；Router 向 D 提供原始 Prompt Token ID、生成规则和交接关联信息。
  D 从已生成 Token 数为 0 初始化采样与停止状态，所需 KV 全部可用后，重算 Prompt 末 Token
  获得 logits，生成首个及后续输出 Token。KV meta 保留真实有效范围，末 Token 重算不重复
  追加 Prompt；交接不携带 P 的首 Token、生成计数或随机数运行状态。
  D 被抢占后保留已有请求状态，在 D 本地重算缺失 KV 再继续生成；
  多轮回传只复用 KV，新轮生成状态重新初始化。
  更新日期：2026-11-25。实现：职责与首 Token 边界已调整，替代此前 P 产生首 Token 的方案，
  协议和正式执行路径尚未实现。验证：无 P 不采样、D 首 Token、位置与生成计数、停止条件、
  异常恢复及输出无重复/遗漏的验收结果。
  下一步：落实 KV-only Prefill 入口、D 生成初始化及末 Token 重算，补充协议与异常处理。
  功能定义见 [P→D 请求状态交接](../docs/pd_disaggregation/README.md#pd-请求状态交接)。

</details>

<a id="pd-19"></a>

<details>
<summary>PD-19｜JSON 元数据、身份及布局握手｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（身份/元数据用例）；验收：部分验收。
**下一步**：核对正式三条交接路径与布局复用。

**本次验证更新（用户确认）**：[PD-V02](#pd-v02) 的 JSON 往返、身份和非法范围校验，以及 [PD-V04](#pd-v04) 的 GPU 拒绝后无写入用例已通过。

原始需求与历史记录：

- [ ] **PD 分离：采用统一 JSON meta 与握手布局复用的数据结构。**
  模型、TP 拓扑、KV 精度、分页或连续布局及层/头分布在握手时协商，以 `layout_id` 引用；
  每次交接只携带本次请求及 KV 位置等变化信息，meta 不包含 KV 数据本体。
  字段包括 `version`（首版为 `1`）、`kind`、`request_id`、`transfer_id`、`owner`、
  `layout_id`、`token_start`、`token_count`、`segments`、`retention`。
  重试使用新交接编号，实例标识区分不同启动；KV 位置采用已登记内存区域与块号或偏移，
  由后端解释。来源 meta 经 Router 转交拉取端；推送接收位置由 D 直接登记给 P。
  来源保留信息支持 D 解码完成后默认 480 秒的回传管理，沿用在途传输结束后回收的原则。
  标准 P→D 不传首 Token、生成计数或采样运行状态，不要求额外续跑 JSON；D 根据原始请求
  初始化生成。D→P 回传同样只复用 KV，不迁移旧轮生成状态；生成规则无需在 KV meta 中重复填写。
  记录日期：2026-11-25。实现：数据结构模式已确认，尚未实现。
  验证：无序列化、身份与布局校验、位置范围校验及三种交接路径的验收结果。
  下一步：细化字段类型、必填/可选规则、枚举及子结构，并接入交接 API。功能定义见
  [KV 交接 meta 数据结构](../docs/pd_disaggregation/README.md#kv-交接-meta-数据结构)。

</details>

<a id="pd-20"></a>

<details>
<summary>PD-20｜独立 KV 交接模块与统一 API｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（protocol / IPC 用例）；验收：部分验收。
**下一步**：补两类执行后端的正式模型交接。

**本次验证更新（用户确认）**：[PD-V02](#pd-v02)、[PD-V04](#pd-v04) 已通过交接管理、逻辑映射和真实 GPU 后端的现有用例；正式模型的两类执行后端接入仍需验证。

原始需求与历史记录：

- [ ] **PD 分离：建立独立 KV 交接模块与统一 API。** 对外统一接口，内部按职责拆分文件，
  P、D 计算流程通过接口完成导出、接收与导入、完成与取消，复用现有并行计算流程。
  导出提供 KV 引用、布局与就绪依赖并保护传输数据；导入负责校验、目标空间准备、接收、
  按需重分片及 KV 可用通知；D 生成初始化由其请求调度与计算流程负责。
  完成与取消遵循交接状态机处理就绪通知、失败和占用解除。
  模块内适配 TP、Attention DP/EP 的布局差异，底层传输可替换；允许直接引用 KV 池数据，
  不强制额外复制，后续 D→P 回传复用同一机制。
  记录日期：2026-11-23。更新日期：2026-11-25。实现：原则已确认，尚未实现；已补充导出、
  准备接收、完成查询、取消四个接口的输入、返回及调用阶段草案，待审阅。
  草案区分拉取提交读取与推送登记接收位置，约定容量不足排队、两端就绪后提交推送、
  接收可用与源端解除传输占用分别判断，以及取消后等待在途传输结束再收尾。
  导出草案调整为 `export_kv(context, kv_view)`，标准交接不带续跑状态参数。
  验证：无该模块的验收结果。
  下一步：审阅接口草案，细化类型、正式调用位置、通知队列接入、逐层接入、文件拆分、
  布局适配与单机传输后端接入细节。草案见
  [交接接口与接入点草案](../docs/pd_disaggregation/README.md#交接接口与接入点草案)。

</details>

<a id="pd-21"></a>

<details>
<summary>PD-21｜异步传输任务与通知｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（protocol / IPC 用例）；验收：部分验收。
**下一步**：补真实服务多 rank 汇总与异常收尾。

任务决策在 C++；当前仍通过 pybind11 复用 Python 线程、锁和队列原语，不是独立于 Python 的 C++ 服务。

**本次验证更新（用户确认）**：[PD-V02](#pd-v02)、[PD-V04](#pd-v04) 已通过现有完成、取消及在途保护用例；完整服务的多 rank 汇总和故障矩阵尚未验收。

原始需求与历史记录：

- [ ] **PD 分离：由独立 CPU 后台线程管理异步传输任务。**
  P、D 的 KV 交接模块通过后台线程跟踪本地传输状态、汇总相关 rank 的完成结果，
  推进失败处理与取消收尾；进度检查和收尾不依赖调度线程处理其他请求的进度。
  通过通知队列传递对应请求与交接的“就绪、失败、取消完成”；调度线程统一更新请求状态、
  可运行队列并安排计算，D 确认原始请求与生成状态初始化就绪后生成首 Token，
  继续遵守既有 TP/EP 组内同步顺序。
  仅在全部所需数据可用后报告接收就绪；取消继续遵循等待在途传输结束再解除占用的原则。
  记录日期：2026-11-25。实现：线程方案、通知队列及职责分工已确认，尚未实现。
  验证：无异步进度推进、多 rank 完成汇总、通知交付及取消收尾的验收结果。
  下一步：结合单机传输后端细化线程数量、检查频率、队列实现、唤醒方式和正式接入点。
  功能定义见 [异步传输任务管理](../docs/pd_disaggregation/README.md#异步传输任务管理)。

</details>

<a id="pd-22"></a>

<details>
<summary>PD-22｜CUDA IPC 与 GPU 异步拷贝｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（IPC 24/24）；验收：部分验收。
**下一步**：补真实模型交接与 D→P 集成验收。

**本次验证更新（用户确认）**：[PD-V04](#pd-v04) 的当前 C++/CUDA IPC 24 项已全部通过；本条还包含真实模型交接与 D→P 集成要求，整项暂不标为验收成功。本次运行设备和拓扑未回传，不沿用旧版 V100 两卡配置作为本次环境。

原始需求与历史记录：

- [ ] **PD 分离：单机采用 CUDA IPC＋异步 GPU 间拷贝，跨机后续讨论。**
  P、D 部署在同一台服务器，覆盖 P→D 推送、P→D 拉取及按需开启的 D→P 拉取回传；
  继续遵循既定分片映射、完成判断和在途传输结束后回收的要求。
  通过 CUDA IPC 交换可共享显存句柄并建立跨进程映射；拉取由接收端发起拷贝，推送由源端
  按目标登记发起拷贝，后台线程跟踪实际完成状态并经通知队列报告。
  PD 使用独立传输连接及控制通道，与 TP/EP 通信隔离；建立访问关系前检查显存共享及
  P2P 条件，不满足时明确返回不支持。CPU 中转兜底列为下项后续功能。
  保留统一交接 API 与可替换后端边界；跨机传输不纳入首阶段实现与验收范围。
  记录日期：2026-11-25。实现：单机范围与传输方案已确认，尚未实现。
  验证：无跨进程推送、拉取、分片对齐、完成通知及不支持条件拒绝路径的验收结果。
  下一步：细化显存登记、IPC 映射生命周期、拷贝 stream、计算就绪依赖及完成事件的接入。
  功能定义见
  [传输后端实施范围](../docs/pd_disaggregation/README.md#传输后端实施范围)。

</details>

<a id="pd-23"></a>

<details>
<summary>PD-23｜CPU 内存中转兜底｜未验收</summary>

**当前状态（2026-11-27）**：实现：未实现；验证：待验证；验收：未验收。
**下一步**：后续讨论启用策略与缓冲方案。

仍为后续功能；目前不满足 GPU 直接传输条件时明确拒绝，没有 CPU 中转兜底。

原始需求与历史记录：

- [ ] **PD 分离：CPU 内存中转兜底列为后续功能点。**
  面向 GPU 间无法直接传输的场景，保留源 GPU → CPU 中转缓冲区 → 目标 GPU 的后续路径，
  复用统一交接 API、分片映射和异步任务管理；在实际传输结束后才允许复用相关缓冲区。
  是否启用中转兜底、适用条件、缓冲区预算、分块与同步方式后续讨论，不纳入首阶段实现与验收。
  记录日期：2026-11-25。实现：后续功能点已登记，具体策略待讨论，尚未实现。
  验证：无 CPU 中转正确性、容量管理、取消收尾及性能验收结果。
  下一步：明确启用策略及中转方案，再实现和验证。功能定义见
  [CPU 内存中转兜底（后续功能）](../docs/pd_disaggregation/README.md#cpu-内存中转兜底后续功能)。

</details>

<a id="pd-24"></a>

<details>
<summary>PD-24｜短 Prompt 推送与拉取时序｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（IPC push / pull 用例）；验收：部分验收。
**下一步**：验服务级就绪顺序及容量等待。

**本次验证更新（用户确认）**：[PD-V04](#pd-v04) 已验证底层 push / pull 搬运；P 计算与 D 分配的服务级时序、容量等待仍需模型集成验收。

原始需求与历史记录：

- [ ] **PD 分离：短 Prompt 推送与拉取的基础交接时序对齐 vLLM NIXL。**
  拉取：Router 先交给 P；P 完成全部 Prefill 并返回来源信息后，Router 再将请求和来源
  信息交给 D；D 实际分配接收空间后主动读取。P 开算不等待 D 预留。
  推送：Router 将同一请求分别交给 P、D，P 计算与 D 分配可以并行；D 向 P 登记接收位置，
  P 完成 Prefill 且登记信息就绪后主动写入；支持 D 先准备好或 P 先算完两种顺序。
  D 根据 Prompt Token 数及本地模型、KV 精度、并行布局和已有缓存计算所需容量并实际分配；
  按 SGLang 方式保留 Decode 增长预算后判断容量；不足时统一在 D 的调度等待队列等待分配，
  已经算完的 P 保留源 KV，等待受取消、超时及背压规则约束。
  两种模式均由 P→D 直接传输 KV，入口只转交请求和元数据，
  复用统一 KV 交接模块、重分片与生命周期管理。
  更新日期：2026-11-25。实现：短 Prompt 时序对齐要求已确认，尚未实现。
  验证：无分发与分配顺序、推送两种就绪先后、容量不足等待及实际传输的验收结果。
  下一步：补充模式配置、交接接口及传输后端接入细节；长 Prompt 按下项已确认的逐层流程处理。
  功能定义与参考见
  [KV 推送与拉取](../docs/pd_disaggregation/README.md#kv-推送与拉取)。

</details>

<a id="pd-25"></a>

<details>
<summary>PD-25｜长 Prompt 逐层传输｜未验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：待验证；验收：未验收。
**下一步**：验阈值、Graph 同步及真实重叠。

逐层通知代码已接入；尚无计算与传输实际重叠的 GPU 时间线和收益证据。

原始需求与历史记录：

- [ ] **PD 分离：按 Prompt 长度选择 KV 传输时机。** 短 Prompt 完成全部 Prefill 后再传
  KV，允许分块传输；长 Prompt 在各层 KV 就绪后逐层传输，与后续层的 Prefill 计算重叠。
  按单次请求的 Prompt Token 总数判断，参考 Splitwise 的 H100 实验结果，初始默认阈值为
  512 Token，支持配置调整：小于阈值算完再传，大于或等于阈值逐层传。FT 单机场景的收益
  仍需实测；该值不标为 vLLM 官方默认阈值，也不与 Chunked Prefill 的批次 Token 预算混用。
  长 Prompt 的拉取与推送均由 Router 提前分发请求给 P、D，P 开始 Prefill，D 分配空间。
  拉取：P 的来源位置准备好后，经 Router 把来源 meta 交给 D；P 通知某层就绪后，
  D 在目标空间和来源 meta 可用的前提下读取该层，P 继续计算后续层。
  推送：D 分配空间后直接向 P 登记目标 meta；P 在各层 KV 就绪且对应目标已登记后写入，
  与后续层计算重叠。两种模式的 KV 数据均在 P、D 间直接传输。
  来源 meta 与数据就绪分开；Prefill 完成时确认完整 KV 范围，P 不生成或补发首 Token。
  P 开算不强制等待 D 分配；D 无空间时在调度队列等待，P 保留已就绪 KV，空间就绪后补传，
  等待受既定取消、超时及背压规则约束。所需 KV、原始请求与生成状态初始化就绪后，
  D 调度 Prompt 末 Token 重算，生成首 Token 再继续后续 Decode。
  更新日期：2026-11-25。实现：目标、Splitwise 参考来源及初始默认阈值 512 Token 已确认，
  长 Prompt 逐层拉取与推送流程已确认，尚未实现。
  验证：无阈值边界、配置覆盖、逐层就绪与传输、容量等待、Decode 准入及性能验收结果。
  下一步：细化逐层事件、增量提交及完整范围确认接口，落实同步与 CUDA Graph 配合方案，
  实测校准阈值。功能定义见
  [按 Prompt 长度选择 KV 传输时机](../docs/pd_disaggregation/README.md#按-prompt-长度选择-kv-传输时机)。

</details>

<a id="pd-26"></a>

<details>
<summary>PD-26｜推送与拉取的完成判断｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（缺层/完成用例）；验收：部分验收。
**下一步**：补多 rank 通知与首 Token 联动验收。

**本次验证更新（用户确认）**：[PD-V02](#pd-v02) 已验证缺层不能就绪，[PD-V04](#pd-v04) 已通过实际 GPU 完成检查；多 rank 汇总与 D 首 Token 联动继续验收。

原始需求与历史记录：

- [ ] **PD 分离：参考 vLLM 的推送与拉取完成判断。** 拉取由 D 确认所需读取任务全部
  实际成功完成；推送由 D 收齐预期 P 来源 rank 的实际写入完成通知，重复通知不重复计数。
  逐层、分块完成只计局部进度；须覆盖整个交接所需 KV，并汇总相关 D rank 的就绪状态，
  在必要重分片与同步完成、KV 可用且原始请求与生成状态初始化就绪后，由 D 安排首 Token
  及后续生成；失败、超时、取消按状态机处理，不等待 P 提供首 Token。
  更新日期：2026-11-25。实现：需求已确认，尚未实现。验证：无该完成判断机制的验收结果。
  下一步：补充完成通知、任务状态接口与按请求汇总方式。功能定义见
  [KV 交接完成判断](../docs/pd_disaggregation/README.md#kv-交接完成判断)。

</details>

<a id="pd-27"></a>

<details>
<summary>PD-27｜统一入口、输出顺序与断连｜部分验收</summary>

**验证证据（用户回传，2026-11-27）**：[PD-V03](#pd-v03) 覆盖 HTTP 部分响应、取消和已响应后禁止重试边界；[PD-V06](#pd-v06)、[PD-V07](#pd-v07) 覆盖 pull/push TP1→TP1 的真实模型流式/非流式及并发输出 Token exact；[PD-V08](#pd-v08)、[PD-V09](#pd-v09) 分别覆盖 push、pull 首输出后断连、请求释放且重试次数为 0。其他组合和重复消息仍独立验证，当前状态及下一步见上方主表。

原始需求与历史记录：

- [ ] **PD 分离：支持统一入口与结果输出。** 统一入口持有客户端连接，负责输出顺序、
  流式发送和断连处理；P、D 复用同一套内部事件上报机制，不直接向调用方发送。
  P 只上报 KV 准备、Prefill 完成或失败等状态；D 上报首个及后续全部输出 Token、生成结束或失败，
  由入口通过同一条连接按顺序输出。输出进度由入口维护，生成计数与采样状态由 D 维护，
  均不作为 P→D 交接字段；P 的状态通知不作为生成 Token 输出给调用方。
  更新日期：2026-11-25。实现：输出职责已调整，尚未实现。验证：无统一输出及断连处理的验收结果。
  下一步：补充内部事件协议与入口实现方案。

</details>

<a id="pd-28"></a>

<details>
<summary>PD-28｜交接状态机与 KV 占用管理｜部分验收</summary>

**验证证据（用户回传，2026-11-27）**：[PD-V02](#pd-v02)、[PD-V04](#pd-v04) 已通过现有取消、在途保护和释放检查；[PD-V08](#pd-v08)、[PD-V09](#pd-v09) 的 push、pull 实服务各 7 个拒绝、取消和断连用例通过。其他配置、真实服务超时、rank 故障及其余生命周期矩阵继续保留，当前状态及下一步见上方主表。

**换机后第 8 步执行范围（2026-11-29 用户授权）**：用户要求
“能在当前拓扑验证的就验证，不能验证的，后续验证”。GPU0/1/2 的 P2P
拓扑允许在其中部署 TP1→TP1、普通 TP1↔TP2、普通 TP1↔普通 DP2×TP1，或普通
TP1↔Attention DP2/EP2；须先验证新机模型服务与所用组内通信。现有生命周期入口为每配置
pull/push 各 7 项：错误 boot、过期控制请求、登记后/P 源就绪/D 接收准备/传输完成后取消、
首输出后断连，含重复取消与释放检查。多副本全部覆盖、Graph/Prefix 的实际路径仍需专项证据。
按 P/D 独占物理卡且全部 rank/副本参与的口径，三张互通卡不足以覆盖双端各两卡的完整部署；
GPU3 不具备与其余卡的直接 P2P，当前 PD 尚无 CPU 中转。优先推进尚未验收的
普通 TP1→TP2 与 TP2→TP1 生命周期：两个方向各 pull/push、每组 7 项，共 28 项，先用
Eager/Prefix/回传关闭。2026-11-29 用户已回传 TP1→TP2 的 V72/V73 各 7/7 PASS、
编排及运行核查 8/8 PASS；随后反向 TP2→TP1 的 V74/V75 也各 7/7 PASS、子组退出码 0、
编排与运行核查 8/8 PASS。两方向四种组合共 28 项生命周期的约定范围验收成功。随后用户回传
V76/V77 普通 TP1→DP2×TP1、load 的 pull/push 各 11/11 PASS、子组退出码 0、总编排
8/8 PASS；四个配对/断连场景均覆盖 D 副本 0/1，非目标副本不变、KV 全归还，传输方向
与清理核查通过。上述六组合共 50 项生命周期按各自范围验收成功；随后反向 V78/V79 的普通
DP2×TP1→TP1 也由用户回传各 11/11 PASS、子组退出码 0、总编排 8/8 PASS，双源
副本实际 Prefill、隔离、释放和进程清理通过。本机 V72～V79 八组合累计 72 项。
随后 V80/V81 Attention DP2/EP2→普通 TP1 已由用户回传各 11/11 PASS、子组退出码 0、
总报告 8/8 PASS；双源 Prefill、共享 EP 组身份、请求释放、传输方向和正常卸载检查通过。
本机十组合累计 94 项。现有 AllReduce 计数不覆盖直接 EP 集合通信，不把它当作通信量。
随后 V82/V83 同拓扑 D Graph 的 pull/push 各 11/11 生命周期 PASS、子组退出码 0、
两项 runtime PASS；共 22 项实际 Graph/请求释放通过，首次独立停机证据检查 FAIL。
原总报告与退出码 1 保留；最小入口修正后的 E09 已由用户回传 4/4 PASS，实际 Graph、
正常卸载与进程清理通过，V82/V83 按原用例与补验组合收尾。累计本机 V72～V83
十二组合 116 项生命周期通过，E09 四项独立另计；原 22 项未重跑。随后 V84/V85
普通 TP1→TP1 D Graph 的 pull/push 各 7/7 PASS、子组退出码 0，总编排 8/8 PASS；
实际 Graph、分页 KV/请求释放及正常卸载核查通过。随后 V86/V87 普通 TP1→TP2
D Graph 的 pull/push 各 7/7 PASS、子组退出码 0，总编排 8/8 PASS；双 rank Graph/NCCL、
分片、传输方向与正常卸载检查通过，9 个进程无强杀或残留。随后 V88/V89 反向
TP2→TP1 D Graph 的 pull/push 也各 7/7 PASS、子组退出码 0、总编排 8/8 PASS；
P 双 rank NCCL、源分片、D Graph、释放及正常卸载检查通过，9 个进程无强杀或残留。
随后 V90/V91 普通 TP1→DP2×TP1、load、D Graph 的 pull/push 各 11/11 PASS、
子组退出码 0、总编排 8/8 PASS；四个场景覆盖双目标副本，隔离、实际 Graph、释放、
传输方向及正常卸载检查通过，10 个进程无强杀或残留。随后 V92/V93 普通 DP2×TP1
→TP1、load、D Graph 的 pull/push 各 11/11 PASS、子组退出码 0、总编排 8/8 PASS；
四个场景覆盖双源副本，实际 Prefill、隔离、D Graph、释放、传输方向及正常卸载检查
通过，10 个进程无强杀或残留。随后 V94/V95 普通 TP1→Attention DP2/EP2、load、
D Graph 的 pull/push 各 11/11 PASS、子组退出码 0、总编排 8/8 PASS；双目标覆盖、
分页到连续 KV、共享 EP 组 Graph 复用及请求/传输占用释放通过；正常卸载原文确认
D 两 rank 固定 KV/Graph 清零，9 个进程无强杀或残留。本机 V72～V95 二十四组合
累计 224 项生命周期通过。用户随后明确回传 V98/V99 双端 Eager、仅 P Prefix 开启
的总报告 PASS 及 PD 验证 PASS，按每方向 9 项共 18 项与共同收尾范围验收成功；
该次无目录/逐项表/退出码/原始运行日志，不编造实测值。用户随后单独确认 V96/V97
P Prefix、D Graph 生命周期 PASS，按两方向各 9 项与共同收尾范围验收成功，
已知原目录但未回传逐项表及原始运行日志。V72～V99 累计 260 项，E09 四项独立
另计；V96～V99 共 36 项完成。用户随后单独确认 V100 TP1→TP2、P Prefix/D Graph
pull 生命周期 PASS，按既定 9 项与运行/正常卸载范围验收成功；未回传目录、逐项表、
退出码及原始运行日志。用户随后明确确认 V101 同配置 push 生命周期 PASS，按既定
9 项及运行/正常卸载范围验收成功；该次也仅有 PASS 标题，未回传原始证据。
V100/V101 两方向共 18 项完成。用户随后明确确认 V102 同拓扑 P Prefix/D Eager
pull 生命周期 PASS，按既定 9 项与运行/正常卸载范围验收成功；该次仅有 PASS 标题，
未回传原始证据。用户随后明确确认 V103 同配置 push 生命周期 PASS，按既定
9 项及运行/正常卸载范围验收成功；该次也仅有 PASS 标题，未回传原始证据。
V102/V103 两方向共 18 项完成。用户随后明确确认 V104 反向 TP2→TP1、P Prefix/D Graph
pull 生命周期 PASS，按既定 9 项与运行/正常卸载范围验收成功；该次仅有 PASS 标题，
未回传原始证据。用户随后明确确认 V105 同配置 push 生命周期 PASS，按既定
9 项及运行/正常卸载范围验收成功；该次也仅有 PASS 标题，未回传原始证据。
V104/V105 两方向共 18 项完成，本机 V72～V105 累计 314 项；完成项不重跑。
随后用户回传 V106 启动检查 FAIL（端口绑定 Address already in use）、process_cleanup PASS，
编排仅 2/5 项，9 项生命周期未执行；失败目录及证据保留，代理未提交新任务。
随后只读诊断补齐原退出码 1，确认当前四测试端口/TCP/GPU 查询为空，旧测试及监护 PID 已不存在或不可读。
历史占用原因仍未证实；随后提供独立目录原 runner 续验，后台等待端口后执行完整启动检查。
用户随后明确回传 V106 同配置 pull 续验总报告 PASS，按既定 9 项及运行/清理范围验收成功；
本次仅有 PASS 标题，续验目录、退出码及原始日志未贴出。原失败及退出码 1 保留，
本机 V72～V106 累计 323 项，完成不重跑；随后 V107 旧命令因引用原失败目录而启动前退出，
随后提供选择续验目录的更正命令，用户明确回传 V107 同配置 push 生命周期 PASS，
按既定 9 项及运行/清理范围验收成功；本次仅有 PASS 标题，未回传目录、逐项表、
退出码或原始运行日志。V106/V107 两方向共 18 项完成，本机 V72～V107 累计 332 项。
随后 V108 TP1→DP2×TP1、P Prefix/D Graph pull 首次启动检查端口冲突、退出码 1；
修正编排后用户明确确认续验总报告 PASS，按既定 15 项及运行/清理范围验收成功。
本次仅有 PASS 标题，未回传续验目录、逐项表、退出码或原始运行日志；原失败保留。
本机 V72～V108 累计 347 项，完成不重跑。用户随后明确回传 V109 同配置 push 总报告
PASS，按既定 15 项及运行/清理范围验收成功；本次仅有 PASS 标题，未回传目录、
逐项表、退出码或原始运行日志。V108/V109 两方向共 30 项完成，本机 V72～V109
累计 362 项，本批完成，不重跑已通过项；第 8 步其他范围仍待展开。
既有 V08/V09、V64/V65 验收保留，不因换机自动重跑全部已通过项。
传输进行中精确取消、真实超时和其他资源故障需补专门触发及断言；杀 rank/重启等归第 12 步，
不把现有“传输完成后取消”当作覆盖全部故障。已列明的普通 DP2×TP1 与 Attention
DP2/EP2 可行方向及本批 Graph 扩展已通过，后续逐项展开 Prefix；在途取消、超时、
并发取消等缺少脚本的场景属于待补测试，不能归为拓扑不可验而直接跳过。双端各两卡的
完整配置、涉及 GPU3 跨卡 P2P 的正常交接等硬件受限组合留待后续，不记 PASS，也不要求
本轮实现 CPU 中转。各组独立记录范围与状态，已通过项保留；不恢复第 7 步。

**第 8 步剩余量盘点（2026-11-29，V109 已确认通过后）**：本机 V72～V109
三十八组合明确确认通过的生命周期为 362 项，即 V72～V99 的 260 项、V100～V107 的
72 项及 V108/V109 的 30 项；E09 独立补验 4 项另计。V106/V108 原端口启动失败及
退出码 1、V107/V109 原来源核查退出均保留为历史。
本批已交付用例全部完成，剩余 0 项；这不代表第 8 步全量验收通过。后续仍有其他
Prefix 配置、并发/在途取消、真实超时等可测范围待展开，以及硬件受限组合留待后续。
新批次须先明确独立验收范围并确认服务器已有任务，不重跑已通过项。
这只是已确定批次的计数，未固定第 8 步所有扩展矩阵的总数，不能据此给出全量
剩余数或完成百分比。
此前列明的 Graph 扩展批次为 P Eager、D Graph 开启、双端 Prefix/回传关闭，
pull/push 分别执行：普通 TP1→TP1、TP1→TP2、TP2→TP1 各 2×7=14 项；
普通 TP1→DP2×TP1、DP2×TP1→TP1、TP1→Attention DP2/EP2 各 2×11=22 项，
双副本展开方式沿用当前四个配对/断连场景各覆盖两个副本的口径。
共 6 种部署、12 个传输模式组合、108 项生命周期；已通过的 Attention DP2/EP2→TP1
D Graph（V82/V83）不再计入，也不因换机重复旧 Eager 验收。108 是上述明确范围的
此前确定的 Graph 扩展批次数量，不是第 8 步全部剩余量。其中普通 TP1→TP1 的
14 项（PD-V84/V85）、TP1→TP2 的 14 项（PD-V86/V87）、TP2→TP1 的 14 项
（PD-V88/V89）、TP1→普通 DP2×TP1 的 22 项（PD-V90/V91）、普通 DP2×TP1→TP1
的 22 项（PD-V92/V93）、普通 TP1→Attention DP2/EP2 的 22 项（PD-V94/V95）
均已由用户回传验收成功。本批次 108/108 项全部完成，剩余 0 项；已完成项不重跑，
不能把这项批次结论扩大为第 8 步整体完成。
仅 P Prefix 开启的 TP1→TP1：D Graph 配置 V96/V97 与双端 Eager 配置 V98/V99
均已由用户分别明确确认通过，各含 pull/push 两方向各 9 项，四组合共 36 项完成。
V96/V97 已知运行目录，两组均未回传逐项表及原始运行日志；按用户确认的既定范围
登记验收成功，不编造未读实测数据，已完成项不重跑。
其他 Prefix 配置、并发取消、传输在途取消及真实超时仍需展开独立 case 清单，
不能把尚未定义的场景数编造成准确总数，也不能因现有
脚本尚缺覆盖而当作拓扑不可测。回传/多轮复用归第 10 步，rank/服务故障隔离归第 12 步，
不混入本次第 8 步计数；双端各两卡的完整部署及 GPU3 跨卡 P2P 正常路径继续留待后续。

原始需求与历史记录：

- [ ] **PD 分离：支持交接状态机与 KV 占用管理。** 覆盖准入、P 计算与 KV 传输
  （短 Prompt 算完再传；长 Prompt 按层就绪传输，与后续层计算重叠；D 接收）、D 就绪接管、
  D 重算 Prompt 末 Token 并生成首 Token、D 后续生成和完成，
  以及取消、超时、失败与重复消息处理。
  **等待在途传输结束再回收。** 推送与拉取均保护仍被传输访问的源 KV、发送缓冲区及
  D 端接收空间，实际读写结束后才解除传输占用；请求取消、超时或失败时停止提交后续任务，
  已在途任务仍须等待结束，不能仅因请求结束、取消或超时而强制回收。其他请求可使用
  独立的空闲空间继续处理。
  支持直接从 KV 池读取传送，读取期间保护源 KV；完成后解除对应占用，按引用与缓存策略
  保留或归还空闲块，不释放整个 KV 池。若使用独立发送缓冲区，源 KV 保护到复制完成，
  发送缓冲区保留到发送完成；不统一要求等 D 接管才解除源 KV 占用。
  复用现有引用与回收机制，每次占用只解除一次，避免遗漏清理或提前复用仍有异步读写的缓冲区。
  更新日期：2026-11-25。实现：状态流转与占用规则已记录，尚未实现。
  验证：无正常交接及异常清理的验收结果。
  下一步：补充具体通知、超时、重试和异常状态转换方案。

</details>

<details>
<summary>PD 初始设计状态（2026-11-21，后续进度见上表）</summary>

记录日期：2026-11-21。状态：待补充具体方案、待实现。不支持 PP。
功能范围见 [PD 分离实现清单](../docs/pd_disaggregation/README.md)。本次仅记录需求。

</details>

## 通用 KV 容量管理

<a id="kv-01"></a>

<details>
<summary>KV-01｜PD / 非 PD 共用淘汰、抢占与重算</summary>

当前状态见主表；公共CPU页池回归的独立范围和证据见KV-01A。
**历史状态（2026-11-27）**：实现：部分实现（PD 已接入）；验证：待验证；验收：未验收。
当时下一步：核对公共接口，补跨路径压力验收。

PD 中已有容量、淘汰与恢复代码；不能据此认定与非 PD 已完成共用和全部语义对齐。

原始需求与历史记录：

- [ ] **KV 淘汰、抢占与重算恢复对齐 vLLM V1，PD 与非 PD 共用。** 需要空间时，优先使用
  空闲空间，并按 LRU 淘汰无有效占用的可复用缓存；P、D 启用缓存时均适用。
  运行请求、在途计算或传输仍引用的 KV，以及回传保留约定仍保护的 KV，不能按普通冷缓存淘汰。
  淘汰后仍不足，新请求继续在所属实例排队；运行请求下一步无法分配 KV 时，由实例调度器
  选择可安全抢占的请求，释放该请求占用并重新排队，共享 KV 保留其他有效引用。
  保留原始 Prompt、已生成 Token、生成计数及采样、停止状态；恢复时复用有效前缀，
  重算缺失 KV 后继续生成，不要求整份 KV 备份到 CPU。
  PD 的 D 在本地执行恢复重算，不要求交回 P 或触发 Router 请求级重试；
  统一入口保留输出进度，重建历史 KV 不重新采样或重复发送已有输出 Token。
  复用 FT 的现有缓存、调度与计算流程，PD 补充接收、待交接、传输和回传保留状态的占用检查，
  资源复用仍须等待此前计算及在途传输结束。512 Token 准入预算按已确认要求独立保留。
  记录日期：2026-11-25。实现：行为对齐要求已确认，尚未实现。
  验证：无 LRU 淘汰、受保护缓存排除、新请求等待、运行请求抢占、本地重算后输出连续、
  共享 KV 与在途保护的跨 PD/非 PD 验收结果。
  下一步：补充引用判定、抢占选择及队列顺序、重算入口与状态保持方案。功能定义和参考见
  [通用 KV 淘汰、抢占与重算恢复](../docs/pd_disaggregation/README.md#通用-kv-淘汰抢占与重算恢复)。

</details>

<a id="kv-01a"></a>

<details>
<summary>KV-01A｜公共分页管理器CPU回归（含LRU）</summary>

验收来源：2026-11-30用户回传服务器
`test/distributed/results/20261130T132543Z_pd_s11_lru_ready_resume_7cfb0733`中的
`paged_check.exit_code=0`及完整stdout，8/8 PASS；非代理执行。编译产物来自125010Z构建，
Git为`57b7340d39cd604539622ddc7817fc2a5173062f`，CUDA12.6/sm70；本项实际后端为CPU。
用例为paged_complete_pages_and_values、paged_position_isolation、
paged_multi_manager_common_prefix、paged_clear_active_and_recycle、paged_pool_eviction、
paged_lru_oldest_suffix、paged_lru_reuse_and_observation、paged_lru_protected_descendant；
均报告最大/平均绝对误差及超阈值元素数为0。正式页管理器由C++实现，Python仅编排/报告。
原父报告因错误解析多行JSON而FAIL，原样保留；续验另建报告并引用原页池证据，不重跑。
通过范围仅为上述CPU页池行为，不代表CUDA算子、模型生成、S11-06～08或性能验收。

</details>

## KV 存储布局与管理统一

<a id="kv-02"></a>

<details>
<summary>KV-02｜Attention DP/EP 与普通进程 TP 统一使用分页 KV</summary>

**2026-12-17 方案选择**。用户选择第二种方案，Attention DP/EP 直接复用普通进程 TP 的
页管理器、K/V 页布局和分页 Attention 算子。范围限于进程后端。线程后端、特殊模型、分层缓存和 Decode 生成内容入索引另列。

**接入边界**。每个 Attention 副本独立维护页池和前缀索引。
普通 TP 各 rank 协商同一请求的命中长度，Attention DP 各副本按各自的请求判断命中。
Attention 数值计算沿用分页算子。保留跨请求 Decode Graph，空闲副本参与专家通信但不写 KV。
PD 交接需保护在途页，结束请求时只解除该请求的引用。
验收时确认 Prefill 和 Decode 实际使用分页路径，静默回退到连续 KV 判失败。

**实施口径**。每个副本按有效上下文上限建池，默认 2048 Token、每页 128 Token、每层 K/V 各 16 页。
显式容量按页向上取整。调大可保留更多前缀，单请求上限仍为 2048 或更小的模型上限。
普通 TP 保留未指定容量时的 300 页默认值。复用全部层 K/V 共同命中的完整页，
最多恢复到 Prompt 长度减一以内的页边界。共享 150 个 Token 时复用 128 个，剩余 22 个与后缀重算。
普通请求直接引用页。PD 已经导出接收地址时将命中页复制到固定目标页，防止地址失效。

**实施位置**。模块边界见 [Attention DP/EP 分页说明](../docs/attention_dp_ep/README.md#kv-与前缀缓存)。
[run_qwen_moe_paged.py:130](../test/distributed/run_qwen_moe_paged.py#L130) 的 45 项服务器用例由
三种副本数 × 两种执行模式 × 七种前缀场景、两项显式容量和一项 PD 持有测试组成。

**2026-12-17 服务器专项**。用户在 C.66392519 使用 [KV-02C](#kv-02c) 的构建产物，
回传 `KV-02 PASS 45/45` 和 `exit=0`。本次未回传结果目录名或完整报告。
[run_qwen_moe_paged.py:16](../test/distributed/run_qwen_moe_paged.py#L16) 逐步检查执行模式、实际分页后端、
贪心 Token 与本步 logits 最大值、请求结束后的引用和可用页。下列各项引用同一批用例，不重复计数。
测试使用固定种子的两层小模型，未对照真实模型或传输跨设备 KV。

**2026-11-21 原始需求**。普通 Qwen3 TP 使用分页 KV，Attention DP/EP 使用连续 KV。
当时仅记录统一存储布局与管理方式的目标，未指定目标布局。两条路径各自的历史结果不能代替迁移验收。

</details>

<a id="kv-02a"></a>

**KV-02A｜Attention DP/EP 分页 KV 生成准确性**

2026-12-17 讨论确定取消连续 KV 基准及新旧路径 A/B 对照。使用同一模型权重、Prompt Token ID、
采样和停止条件，将分页 KV 正式入口的完整生成结果与 Hugging Face Eager 对照。
逐请求按 `exact` → `top5` → `top5_near_tie` 验收，保留首次差异和接受等级。
本项仅覆盖生成准确性，[EP-01](#ep-01) 和 [EP-02](#ep-02) 的一致性结论单独维护。

[run_qwen_moe_full.py:256](../test/distributed/run_qwen_moe_full.py#L256) 使用相同 Prompt、停止条件及采样参数。
短 Prompt 的热缓存测试显式选择小页，记录实际页长。单项未过保留 WARNING，后续未执行项记 SKIP。
本轮选取 [qwen_moe_requests.jsonl:1](../test/distributed/data/qwen_moe_requests.jsonl#L1) 起的前 4 条。
Eager 和 CUDA Graph 各开关前缀缓存，每组首次和重复请求各 4 条，另有 2 次前缀路由生成及 4 项执行检查。
合计 34 项生成对照与 4 项执行检查，根汇总不重复计入通过数。

2026-12-17 用户回传 C.66392519 的 `EP4 HF PASS 38/38`、`ACCEPT {'exact': 34}` 和退出码 0。
四卡 V100、真实 Qwen1.5-MoE-A2.7B-Chat、Attention DP=4 / EP=4，34 次生成均在 exact 通过，
后两级均为 SKIP。证据目录为
`test/distributed/results/20261217T104729Z_kv02_ep4_hf_45e0d60d/20261217T104920Z_moe_full_426bbc42/generation/`。
本轮只覆盖上述短请求，未复测历史长输出分歧、普通 MoE TP 或跨设备 PD。

<a id="kv-02a1"></a>

**KV-02A1｜真实 MoE 模型文件**。本轮 C.66392519 使用与 [REPO-09N](#repo-09n) 相同的官方版本
`Qwen/Qwen1.5-MoE-A2.7B-Chat@ec052fda178e241c7c443468d2fa1db6618996be`。
核对 8 个权重分片的长度及 LFS SHA-256，配置、分词器及索引文件的长度及 Git blob ID，
并检查索引引用的分片集合。历史主机的校验结果只作为版本依据。

2026-12-17 用户回传全部 15 个文件的逐项 OK、`MOE MODEL PASS 15/15` 和退出码 0。
模型目录为 `/home/models/Qwen1.5-MoE-A2.7B-Chat`。本次回传未含 Python 依赖版本。

<a id="kv-02a2"></a>

**KV-02A2｜四卡参考生成**。沿用 [REPO-09O](#repo-09o) 的参考版本和输入。
[qwen_moe_transformers_reference.py:268](../test/distributed/qwen_moe_transformers_reference.py#L268)
核对四卡权重和执行位置，不允许 CPU 或磁盘卸载。独立贪心生成 8、6、10、8 个 Token，
禁用 EOS 提前结束，保留逐步 logits。参考进程退出后再启动四卡 Attention DP/EP。

2026-12-17 用户回传 [KV-02A](#kv-02a) 同轮汇总。四卡放置校验、完整生成及 4 条参考报告检查
均为进入对照的必要条件。根据完整对照结果登记，回传片段未单独列出每层设备映射。

<a id="kv-02b"></a>

**KV-02B｜Python 模拟证据**。2026-12-17 本地运行目录为
`test/distributed/results/20261217T090443Z_kv02_final_8230246f/`。
会话 22、批次不变性报告 9、普通 TP 分页协议 10、进程入口 21、生成比对脚本 8、性能报告脚本 10。
补充回归目录为 `test/distributed/results/20261217T091245Z_kv02_reports_893adf89/`，
包含生成三级比对调度 8 项和完整模型报告比对 7 项。
八个子目录分别保留命令、PID、标准输出、标准错误、退出码 0 和四种报告。未调用原生推理。

<a id="kv-02c"></a>

**KV-02C｜构建**。同一版本重建两个进程协调器、worker 和 PD 核心库。
旧版 EP 状态缺少页池证据时的拒绝行为属于 [KV-02B](#kv-02b) 协议验证。

2026-12-17 用户回传 C.66392519 的 `test/distributed/results/20261217T094145Z_kv02_build_4bfd3f12/` 构建末段。
四个 CUDA 编译单元均在 [fastllm-cuda.cuh:45](../include/devices/cuda/fastllm-cuda.cuh#L45)
找不到 `cuda_profiler_api.h`，Ninja 停止，退出码 1。原环境检查未覆盖该头文件。
静态复查发现 [fastllm-cuda.cu:32](../src/devices/cuda/fastllm-cuda.cu#L32) 还通过
[sampling.cuh:20](../third_party/flashinfer/sampling.cuh#L20) 引入 cuRAND 头文件，首轮日志未报告此项错误。
保留首次失败日志。

2026-12-17 同机补齐 CUDA Profiler API 与 cuRAND 头文件后复用原构建目录和 CCCL。
用户回传 `BUILD PASS /home/project/WeaveInfer/test/distributed/results/20261217T094145Z_kv02_build_4bfd3f12/build`，
退出码 0。续编命令检查了两个协调器、worker、两个检查程序和 PD 核心库的产物，
以及 worker 与 PD 核心库的动态库解析。此轮未运行 GPU 推理。

<a id="kv-02c1"></a>

**KV-02C1｜设备与拓扑**。2026-12-17 用户回传 C.66392519 的设备信息。四张 Tesla V100-SXM2-32GB
位于 NUMA 0，六对 GPU 均为 NV2，全部 12 个有向组合的 P2P 读写能力均为 OK。采集时 GPU 上无进程。
此范围不含 NCCL 通信、CUDA IPC 拷贝及模型生成。

<a id="kv-02c2"></a>

**KV-02C2｜工具链**。同机用户回传 Ubuntu 24.04.5、驱动 580.159.03、系统 NCCL 2.28.3+cuda13.0、
G++ 13.3、CMake 3.28.3、Ninja 1.11.1 和 Python 3.12.16。系统 nvcc 13.0.88 缺少 sm_70。

2026-12-17 用户回传 `test/distributed/results/20261217T093722Z_kv02_env_e948d609/` 末段日志。
独立环境 `/home/project/weaveinfer-env/cu126` 中 nvcc 12.6.85 列出 sm_70，Python 开发头文件与
pybind11 2.13.6 检查通过。实际加载该目录的 CUDA runtime 12.6.77、cuBLAS 和 cuBLASLt 12.6.4.1、
NCCL 2.28.3。输出 `V100 ENV PASS`、退出码 0，磁盘剩余 77 GiB。此项未执行项目构建或多卡通信。

<a id="kv-02d"></a>

**KV-02D｜生命周期**。默认 16 页。显式 129 Token 分配两页，4096 Token 分配 32 页，分别检查准入上限 129 和 2048。
2026-12-17 专项中 [run_qwen_moe_paged.py:78](../test/distributed/run_qwen_moe_paged.py#L78) 检查超长拒绝后同一会话
可继续生成。[qwen_moe_process_session.py:135](../tools/weaveinfer/qwen_moe_process_session.py#L135) 检查原生关闭确认、
卸载后页池和工作区计数归零及进程退出。

<a id="kv-02e"></a>

**KV-02E｜前缀**。2026-12-17 专项的 [run_qwen_moe_paged.py:40](../test/distributed/run_qwen_moe_paged.py#L40)
在三种副本数及两种执行模式下检查清理、冷请求和热请求。127、128、129、255、256、257 Token 的热请求
分别复用 0、0、128、128、128、256 Token。另有共享 150 Token 的分叉请求，仅持有前缀的副本复用 128 Token。

<a id="kv-02e1"></a>

**KV-02E1｜前缀位置隔离**。在同一副本上改变 RoPE 起点，检查同一组 Token 仅复用相同起点的页。
2026-12-17 用户回传 C.66392519 的 `ROPE PASS 16/16`。EP2 的两个副本分别在 Eager 和 Decode Graph
下验证。每页 8 个 Token，同一组 9 个 Token 按起点 0、37、0、37 依次提交，实际复用 0、0、8、8 个
Token。两条目录共存，切换位置未误命中。各请求均用对应起点的 CPU 独立重算结果核对生成 Token。

<a id="kv-02e2"></a>

**KV-02E2｜副本前缀淘汰**。在副本满池时验证 LRU 顺序、重新访问和活动引用保护。
2026-12-17 用户回传同轮 `LRU PASS 32/32`。每副本 3 页，按 A、B、A 加尾、C、D 的顺序访问，
先淘汰 B。再次访问 A 加尾时保住已复用的 A 页并淘汰 C。重新访问 B 加尾先未命中、再命中。
逐次核对目录、淘汰计数和释放。8 Token 请求只做 Prefill，9 Token 请求额外执行一步 Decode。

本轮与 [KV-02E1](#kv-02e1) 共用固定种子 20261113 的两层 FP16 小模型。用户回传
`ACCEPT {'exact': 48}`、`exit=0`，合计 48 条生成均与 CPU 参考一致，后两级 SKIP。
回传片段未附目录、PID 或提交号。活动页引用检查和 Graph 回放期间的内容检查分别记录，后者见 [KV-02F1](#kv-02f1)。

<a id="kv-02f"></a>

**KV-02F｜Graph**。2026-12-17 专项覆盖首次空闲捕获后转活跃、跨页增长及请求结束后复用。
各副本只捕获一次，后续有回放。Hold 时另一副本生成 4 个 Token，接收方回放增加，Token 数和请求 KV 字节保持不变。

<a id="kv-02f1"></a>

**KV-02F1｜空闲与 Hold 期间的页内容**。核对回放前后页表、有效 KV 内容及未写入区域，排查误写。
EP2 的两个副本分别做被检查方，每页 8 或 128 个 Token，覆盖 Idle、活动请求 Hold、
PD 已恢复本地前缀但还在等待尾页三种状态，共 12 项。对端从 7 个 Token 开始生成 5 个 Token，
核对 CPU 参考和 4 次 Decode Graph 回放。用每层 K/V 的设备、物理页偏移及整页内容做逐字节比较。
Idle 结束后重新命中两页再导出。活动请求检查部分填充的尾页。PD 接收检查已恢复的两页及预留尾页，
尾页仍在接收阶段时通过原导出引用读回，独立导出仅覆盖有效前缀。结束时检查所有页引用释放。

2026-12-17 用户回传 C.66392519、提交 `14ba9af0f1217d58812d5225d31c650e6626a1d2`、
PID 13492，目录 `test/distributed/results/20261217T130524Z_kv02_graph_guard_aa2e88c8/`。
三种状态各 4 项均通过，汇总 `GRAPH GUARD PASS 12/12 EXACT 12/12 REPLAYS 48`、`exit=0`。
对端生成的 12 条请求与 CPU 参考逐 Token 一致，后两级均为 SKIP。这里验证回放前后内容保持，
PD 接收时使用本地前缀恢复，未在回放期间并发传输尾页。

<a id="kv-02g"></a>

**KV-02G｜轮转与前缀路由**。2026-12-17 专项检查顺序轮转覆盖各副本，热请求回到原副本。
[run_qwen_moe_paged.py:64](../test/distributed/run_qwen_moe_paged.py#L64) 用分叉请求检查前缀路由选中持有整页的副本。

<a id="kv-02g1"></a>

**KV-02G1｜负载评分路由**。按最紧张的本地 K/V 池计算压力，分别检查同分轮转和负载变化时的副本选择。
第 15 轮在非 PD 的 EP2、EP4 进程会话上分别跑 Eager 和 Decode Graph，共 48 条请求。
按[入队评分 qwen_moe_process_session.py:237](../tools/weaveinfer/qwen_moe_process_session.py#L237)，
已有等待请求且页池占用超过 50% 时才有额外压力分。每副本 4 页，每页 8 个 Token。
各副本先接收 1 条活动请求，再各排队 1 条。EP2 的占用从 2/4、1/4 变为 3/4、1/4 时，
队列分配从 0、1、0 变为 0、1、1，第 5 条请求从副本 0 改投副本 1。EP4 占用 4/4、3/4、2/4、1/4 时，
第 9 条选副本 2。排空后再串行提交 5 条请求，同分时依次选 3、0、1、2、3。测试只在前两轮边界
控制入队时机，核对原生页池状态、队列分配、实际执行副本及生成输出，不用于性能结论。

2026-12-17 用户回传 C.66392519、提交 `14ba9af0f1217d58812d5225d31c650e6626a1d2`、
PID 13739，目录 `test/distributed/results/20261217T130959Z_kv02_load_route_cf2b0a53/`。
Eager 和 Decode Graph 各 24 条的路由序列一致。汇总 `ACCEPT {'exact': 48}`、
`LOAD ROUTE PASS 48/48`、`exit=0`。生成 Token 全部与 CPU 参考一致，后两级均为 SKIP。

<a id="kv-02h"></a>

**KV-02H｜在途引用**。2026-12-17 专项中 [run_qwen_moe_paged.py:98](../test/distributed/run_qwen_moe_paged.py#L98)
为两层模型预留 129 Token 的接收空间，核对八个 K/V 页区间。请求结束后导出引用仍在，可用页数为零。
连续解除两次后可用页数恢复为 2，活动引用归零。该用例未执行跨设备复制。

<a id="kv-02i"></a>

**KV-02I｜传输**。分别验证 TP→EP、EP→TP、EP→EP 的层、头、页偏移与实际数据，覆盖不同页长、非满尾页及回传。仅验证描述符不能证明数据正确。

<a id="kv-02i1"></a>

**KV-02I1｜跨进程 CUDA IPC 基础检查**。在 C.66392519 上复用进程构建的 PD 核心库。
[check_ipc.py:213](../test/distributed/pd/check_ipc.py#L213) 包含 6 种逻辑分片组合的 pull、push，
以及两个方向各 6 项拒绝与取消检查。[check_ipc.py:184](../test/distributed/pd/check_ipc.py#L184)
读回目标显存，核对数据和保护区。使用合成 K/V 与逻辑分片，模型交接另见 [KV-02I](#kv-02i)。

2026-12-17 用户回传 C.66392519 的 `test/distributed/results/20261217T113411Z_kv02_ipc_b4b6ae13/ipc/`。
1→1、1→2、2→1、2→2、2→4、4→2 的 pull、push 全部通过。请求、启动标识、摘要、重叠区域
拒绝以及传输前、首层后取消在两种模式下也均通过。合计 24/24 PASS，总退出码 0。

<a id="kv-02i2"></a>

**KV-02I2｜真实模型分页 KV 交接**。使用本机已校验的 Qwen1.5-MoE-A2.7B-Chat 权重。
普通 TP2 与 Attention DP2/EP2 间分别作源和目标，另验两个 Attention 副本间的复制。
每组覆盖 pull、push，使用 129 Token 和非满尾页，混合组使用不同页长。
按层、K/V、Token、全局 KV 头、头内元素对齐有效区域，逐字节核对接收内容和复制量。
范围为 P→D 存储交接，D→P 历史回传及端到端生成另验。

2026-12-17 用户回传 C.66392519 的 6 条 MATCH 和对应 PASS，总退出码 0。
GPU 0、1 组成普通 TP2，每页 128 Token。GPU 2、3 组成 Attention DP2/EP2，每页 64 Token。
每种模式均比较源端传输前和目标端提交前的 25362432 个有效字节，并核对传输计数。
6 项合计 152174592 字节，未出现差异。回传片段未包含本轮目录名。
EP2→EP2 使用同组的两个 Attention 副本。交换 TP、EP 的角色仍然执行 P→D。

<a id="kv-02i3"></a>

**KV-02I3｜D→P 历史回传**。复用 [KV-02I2](#kv-02i2) 的权重、设备和页长。
首轮输入 127 Token，D 生成 3 个 Token。
[pd_service_output.cpp:52](../src/distributed/pd_service_output.cpp#L52) 保留输入和前 2 个输出的 KV，
末次采样得到的 Token 尚未写入 KV。D 结束首轮请求后，下一轮 P 通过
[pd_service_transfer.cpp:8](../src/distributed/pd_service_transfer.cpp#L8) 所用的 D→P pull 协议恢复历史。
按层、K/V、Token 和 KV 头核对 129 Token 的有效字节，补算后缀后再核对历史区间和引用释放。
测试范围限原生副本、历史保留和传输接口，HTTP 路由及生成准确性另验。

2026-12-17 用户回传 C.66392519、提交 `14ba9af0`、PID 58096 的首轮结果。
保留 `test/distributed/results/20261217T115042Z_kv02_pd_history_64d6ef26/`，
三项均报 `ValueError: retained D pages`，退出码 1。代理提供的服务器命令误用了
`if hist.close() or q.exports:`。[pd_resources.cpp:265](../src/distributed/pd_resources.cpp#L265)
关闭并清理历史，记录为空时返回真。[check_protocol.py:240](../test/distributed/pd/check_protocol.py#L240)
与 [check_protocol.py:244](../test/distributed/pd/check_protocol.py#L244) 分别检查有读者和读者排空后的返回值。
原判断在成功时短路，不能从异常确定导出表及页池状态。复测分别记录关闭返回值和剩余导出数，
仅在返回真且导出表为空时继续，保留补算、历史字节和最终空闲页检查。无需修改原生实现。

2026-12-17 用户回传同机同提交复测，PID 1140，目录
`test/distributed/results/20261217T122129Z_kv02_pd_history_retry_a40ea475/`。
D EP→P TP、D TP→P EP、D EP→P EP 均为 `closed=True`、`exports=0`，每组回传 25362432 字节。
P 补算 2 个 Token 后，原 129 Token 区间逐字节不变，新增区间全为有限值且非全零。
请求清理后两端导出表均为空，各参与 worker 的可用页数等于总页数。
终端汇总 `PD HISTORY PASS 3/3`，退出码 0。三组首轮生成分别为
`[198,90,1009]`、`[72,271,1688]`、`[220,16,15]`，输入不同，不据此判定生成准确性。

<a id="kv-02i3a"></a>

**KV-02I3A｜回传字节证据**。上述首轮 D EP→P TP、D TP→P EP、D EP→P EP 三项均执行到同一关闭断言。
按该命令执行顺序，每项均已检查 3 个输出 Token、D 结束请求后保留的 129 Token 内容、
传输完成状态和字节计数、P 接收区与 D 原始 KV 的逐字节一致性。首轮没有执行 P 补算和最终页池检查，
原始 3 项 FAIL 保持不变。

<a id="kv-02i4"></a>

**KV-02I4｜分页 PD 原生生成对照**。沿用 [KV-02I2](#kv-02i2) 的三种组合、设备和页长，
使用 [KV-02A2](#kv-02a2) 的 4 条 HF 参考及原请求，双方均为 FP16、Eager、关闭前缀缓存、
贪心、禁用 EOS 提前结束。每种组合各跑 pull、push，合计 24 次生成。按请求核对交接字节数、
生成长度、结束原因、输出 Token 和最终页池。先比 exact，分歧时按 Top-5、Top-5 加 0.1 逐级接受。
TP2 解码保留原生候选。EP2 解码只返回 Token ID，分歧时保留首次差异并按缺证据失败。
本项仅覆盖原生交接至生成，不含 HTTP 路由，也不重启已暂停的 PD-V62、PD-V63。

2026-12-17 用户回传 C.66392519 的 `HF READY 4/4`、24 条逐项 PASS、
`ACCEPT {'exact': 24}`、`PD HF PASS 24/24` 和 `exit=0`。TP2→EP2、EP2→TP2 和同组 EP2
副本间的 pull、push 各完成 4 条请求。每组分别生成 8、6、10、8 个 Token，共 192 个输出 Token
与独立 HF 参考一致。所有请求均在 exact 级接受，Top-5 和近似并列检查均为 SKIP。
回传片段没有附运行目录、PID 或提交号。普通 MoE TP4 前缀分歧仍见 [KV-02J3B](#kv-02j3b)。

<a id="kv-02i5"></a>

**KV-02I5｜分页 PD 的 Decode Graph**。从 [KV-02I4](#kv-02i4) 已完成的运行中复用命令和
HF 参考，另建目录，开启两个进程组的 CUDA Graph。保持相同页长、输入、采样、传输方式和逐请求接受规则。
在 D 端生成前后读取两卡计数，保留原始快照。PD 将 Prompt 最后一个 Token 交给 D 计算，
每次生成 N 个 Token，两卡各应新增 N 次回放，Eager Decode 计数不增加。检查活跃副本使用分页后端，
EP 的另一副本以 Hold 参加联合回放。每个请求只按一份输出计算，预期 24 个请求合计 192 步。
仅比较生成准确性并核实执行路径，不用 HF Eager 计时推算 Graph 加速比。

2026-12-17 用户回传 C.66392519 的 `HF READY 4/4`、24 条逐项 PASS、`ACCEPT {'exact': 24}`、
`PD GRAPH HF PASS 24/24 STEPS 192` 和 `exit=0`。三种组合的 pull、push 均各有 4 条请求，
全部在 exact 级接受，后两级均为 SKIP。D 端两卡的回放增量与逐请求输出长度相符，
Eager Decode 计数没有增加。按请求合计 192 步，未对两卡重复计数。回传片段未附目录、PID 或提交号。

<a id="kv-02i6"></a>

**KV-02I6｜PD 前缀复用与 Graph 生成**。沿用 [KV-02I5](#kv-02i5) 的 4 条短输入与独立 HF 参考。
双端开启前缀缓存，TP2 每页 16 Token、EP2 每页 8 Token。TP2 和 EP2 的第一个 Attention 副本分别
作为 P 端先跑 4 条填充请求，这些请求可以共享已有的公共前缀。随后三种组合分别以 pull、push 重跑
4 条输入，逐请求核对 P 端查询、命中和复用计数增量。重复请求应复用所有可用整页，至少留末 Token
重算。传输完整 Prompt KV，D 端沿用 Graph 回放和输出检查。32 条都对照 HF，预期共 256 步。
本项验证 P 端复用，不据此认定 D 端本地命中、传输量下降或 HTTP 路由通过。

2026-12-17 用户回传 C.66392519 的 `ACCEPT {'exact': 32}`、
`PD PREFIX HF PASS 32/32 WARM 24/24 STEPS 256` 和 `exit=0`。8 条填充请求和 24 条重复请求
全部与 HF 逐 Token 一致，后两级均为 SKIP。重复请求全部命中预期完整页。最后一组 EP2 副本间
push 的输入长度为 25、32、27、30，P 端均复用 24 个 Token。每页 8 个 Token，长度 32 时
保留末 Token 重算，最多复用 3 页。回传片段未附运行目录、PID 或提交号。

<a id="kv-02i7"></a>

**KV-02I7｜PD 前缀复用与 Eager 生成**。从 [KV-02I6](#kv-02i6) 的成功归档复用 32 条请求、
TP2 与 EP2 页长、双端前缀缓存设置及 HF 参考。关闭两个进程组的 CUDA Graph，保留 P 端复用、
完整 KV 复制、请求释放及逐请求生成验收。逐次核对 D 端计数，TP2 两个 rank 各增加输出长度对应的
Eager 步数，EP2 仅当前解码副本增加，Hold 副本不增加。两端均不应捕获或回放 Graph。
按请求统计，预期合计 256 步，24 条重复请求均应命中预期整页。

2026-12-17 用户回传 C.66392519 的 `ACCEPT {'exact': 32}`、
`PD EAGER PREFIX HF PASS 32/32 WARM 24/24 STEPS 256` 和 `exit=0`。8 条填充请求和 24 条重复请求
全部与 HF 逐 Token 一致，后两级均为 SKIP。TP2→EP2、EP2→TP2、EP2 副本间的 pull、push
重复请求全部命中预期整页。回传片段未附运行目录、PID 或提交号。本项仅覆盖原生会话的 P 端复用
和 D 端 Eager 生成，D 端免重复传输见 [PD-36](#pd-36)。

<a id="kv-02j"></a>

**KV-02J｜普通 TP**。覆盖稠密和普通 MoE TP，检查单 rank 淘汰后的共同命中、跨页生成和释放，复用普通 TP 的分页回归。

<a id="kv-02j1"></a>

**KV-02J1｜TP2 前缀与单卡对照**。[run_qwen3_prefix_cache.py:294](../test/distributed/run_qwen3_prefix_cache.py#L294)
使用合成稠密模型，Eager、CUDA Graph 各 13 项。分别检查前缀、页池容量、淘汰、非法输入和跨页行为。
[run_qwen3_prefix_cache.py:44](../test/distributed/run_qwen3_prefix_cache.py#L44) 只清理 rank 1 的第 0 层，
检验下次请求的共同未命中及重建后的共同命中。成功生成的用例对照关闭前缀的双卡和单卡结果。

2026-12-17 用户回传 C.66392519 上 `4c876e08` 的首轮结果。目录为
`test/distributed/results/20261217T100321Z_kv02_tp12_b8f86675/`，PID 18202，退出码 1。
Eager 子目录为 `eager/20261217T100324Z_prefix_95a31b69/`，Graph 子目录为
`graph/20261217T100420Z_prefix_48a91828/`。两组均跑完 13 项，每组仅报告 `uneven_hits` 失败。

2026-12-17 用户回传同机复验目录 `test/distributed/results/20261217T101150Z_kv02_tp12_retry_19bca0b8/`。
终端汇总为 `TP2 PREFIX PASS 26/26`、`exit=0`。Eager 和 CUDA Graph 每组各 13 项。
本次回传含 Graph 子目录 `graph/20261217T101254Z_prefix_b38c1169/`，未提供 Eager 子目录名和复验提交号。

<a id="kv-02j1a"></a>

**KV-02J1A｜常规前缀**。上述首轮两组通过的用例均为 F16、BF16、F32、mha、bias、tied、kv_replication、
pool_eviction、pool_capacity、paged_boundaries、wide 和 bad_suffix。两组共 24 项，包含预期拒绝的用例。

<a id="kv-02j1b"></a>

**KV-02J1B｜选择性清理**。上述首轮两组均在 `clear-one-rank-layer` 收到
`rank 0: process TP worker: unexpected worker command payload`。进程组已回收，未执行清理后的共同命中检查。
[process_group.cpp:524](../src/distributed/process_group.cpp#L524) 由 C++ 协调器广播两个 32 位参数，分别指定 rank 和层。
修正 [tp_worker.cpp:704](../tools/src/tp_worker.cpp#L704) 的 C++ 命令检查，使该消息可进入
[tp_worker.cpp:738](../tools/src/tp_worker.cpp#L738) 的长度、rank 和层号校验。全量清理仍使用空消息体。
复验沿用相同的 Eager 和 CUDA Graph 用例及预期值，保留首轮日志。用户回传的 Graph 单项报告中，
`uneven_hits` 命中 1 次，复用 4 Token，超阈值元素为 0。Eager 依据上述 26 项汇总确认。

<a id="kv-02j2"></a>

**KV-02J2｜TP4 前缀与单卡对照**。普通稠密模型按四个 rank 分片，使用 NCCL。
分别运行 Eager 和 CUDA Graph，逐步核对分页后端、默认页池、跨页、局部清理后的共同命中及卸载。
对照关闭前缀的四卡 Eager 和单卡输出，保留原有 CPU 参考及拒绝用例。
[run_qwen3_prefix_cache.py:156](../test/distributed/run_qwen3_prefix_cache.py#L156) 新增各卡缓存页数与清理计数核对，
避免误清全组也通过。TP2 上述历史结果适用当时的检查范围。

2026-12-17 用户回传 C.66392519 四卡 V100 的
`test/distributed/results/20261217T102823Z_kv02_tp4_1c2c3954/`，合计 26/26 PASS，退出码 0。
Graph 子目录 `graph/20261217T102945Z_prefix_0824732d/` 中，`uneven_hits` 复用 4 Token，
`paged_boundaries` 累计复用 640 Token。两项分别对照 408 和 2448 个 logits 元素，超差数均为 0。
本轮使用生成的稠密小模型，普通 MoE TP 与真实权重生成另验。

<a id="kv-02j2a"></a>

**KV-02J2A｜Python 入口回归**。2026-12-17 代理在本地运行四组纯 Python 测试，目录为
`test/distributed/results/20261217T102133Z_kv02_tp4_python_6ef4add0/`。
分页协议 13 项、Prefill 13 项、Decode 17 项、前缀会话 8 项，四组退出码均为 0。
新增覆盖设备选择、单层清理、四卡页数不符、缺少 NCCL 调用证据、张量误差告警与非法输出拒绝。
未编译，未调用 GPU。

<a id="kv-02j3"></a>

**KV-02J3｜普通 MoE TP 分页前缀**。使用 [KV-02A1](#kv-02a1) 的同一份真实权重。
普通 TP2 和 TP4 分别执行关闭前缀的 Eager、开启前缀的 Eager 和开启前缀的 CUDA Graph。
每页 128 Token，显式设定每卡 2048 Token 的池容量。同一 TP 规模使用相同输入和固定 Decode Token，
逐步核对 logits、各卡页池、NCCL 和 Graph 证据、结束引用及卸载。
单独清理 rank 1 第 0 层后，共同复用量应为 0，重建后为 128 Token。
页边界覆盖 127、128、129、255、256、257 Token。有限值超差保留 WARNING，功能或证据错误判 FAIL。

2026-12-17 用户回传 C.66392519 的 `MOE TP PASS 12/12`，退出码 0。每种 TP 规模覆盖
两类输入、三种配置，包含关闭前缀的对照。后续复核确认原目录为
`test/distributed/results/20261217T112013Z_kv02_moe_tp_f99e5521/`。
8 个启用前缀的配置对照各自关闭前缀的 Eager 均有张量数值 WARNING。4 个基线与 8 个被测配置的功能结论保留。

<a id="kv-02j3a"></a>

**KV-02J3A｜普通 MoE TP 张量告警**。2026-12-17 用户回传 `tp4_paged_boundaries_graph`
对照同 TP 关闭前缀的 Eager，功能 PASS、数值 WARNING。最大绝对误差 0.505，平均绝对误差 0.009，
按 [run_qwen3_prefill.py:34](../test/distributed/run_qwen3_prefill.py#L34) 的绝对与相对容差
0.05 和 0.01，5469696 个 logits 中 176195 个超差（3.221%）。累计复用 640 Token，NCCL 调用 1152 次。
129 Token 命中的 Prefill、两次 Decode 分别超差 12、36803、48407 个元素，
256 Token 命中的两次 Decode 分别超差 58089、32884 个元素。
[run_qwen3_prefix_cache.py:32](../test/distributed/run_qwen3_prefix_cache.py#L32) 给 Decode 指定下一步输入。

2026-12-17 用户回传 `test/distributed/results/20261217T113411Z_kv02_ipc_b4b6ae13/audit/` 的 12 组离线对照。
开启前缀后，Eager 和 Graph 分别与同规模关闭前缀的 Eager 对照，两种模式各自得到下列结果。
TP2 单卡清理及跨页分别超差 31462 和 194342 个元素，最大绝对误差分别为 0.249 和 0.933，
Top-1 分别变化 0/6 和 0/36。TP4 两项分别超差 36815 和 176195 个元素，最大绝对误差
分别为 0.378 和 0.505，Top-1 分别变化 0/6 和 1/36。
另外四组只切换 Graph、保持前缀开启，终端最大绝对误差均显示为 0.000000，超差元素为 0，
Top-1 均无分歧。复核读取相同的原始输出，不重复计入功能用例数。

<a id="kv-02j3b"></a>

**KV-02J3B｜TP4 命中后的 Top-1 分歧**。用户回传的两组 TP4 跨页分歧均为
`boundary-129-hit-decode-1`。[run_qwen3_prefix_cache.py:38](../test/distributed/run_qwen3_prefix_cache.py#L38)
使用 129 个 ID 1，命中复用 128 个 Token，补算末 Token。随后两次 Decode 依次输入 ID 2 和 3，
第二次输出的 Top-1 在关闭前缀时为 698、开启时为 64。两种执行模式在同一步复现，不能归因于 Graph。
该测试未走 PD，也未沿模型自主生成的历史继续采样。保留差异，后续区分前缀恢复内容与重新计算路径的影响。

<a id="kv-02k"></a>

**KV-02K｜卸载**。核对专家预算中的 KV 字节等于实际整页预留值。手动配置显存不足时，保留专家槽已装载和页池申请失败的证据。

第 16 轮只用 GPU 0，单卡 FP16 MoE、Eager、前缀缓存关闭，共 12 项。小模型 5 项含全显存基线，
自动槽位下配置 127、128、129 个 Token，以及手动两槽配置 129 个 Token。每页 128 个 Token，
每 Token 32 字节，对应 1、1、2、2 页。逐项核对预算日志、就绪时预留字节和实际页池字节。
另用[显存组 run_weight_offload_limits.py:61](../test/distributed/run_weight_offload_limits.py#L61)
的 7 项检查全显存基线、空闲卡四槽、施压后两槽及显存回收。预期失败项按
[装载后检查 run_weight_offload_limits.py:198](../test/distributed/run_weight_offload_limits.py#L198)
核对两槽权重摘要、初始化顺序、384 MiB KV 预算和就绪前退出。11 项生成含两条基线自检，另 1 项是预期拒绝。

2026-12-17 用户回传 C.66392519 的 `OFFLOAD KV PASS 12/12`、`ACCEPT {'exact': 11}` 和
`exit=0`。两组共 9 项卸载生成与各自全显存基线逐 Token 一致，另有 2 项基线自检，后两级均 SKIP。
手动两槽负例的 rank 0 worker PID 为 14149，装载后申请页池需要 402653184 字节，
仅余 233570304 字节（222.750 MiB），按预期在就绪前拒绝。回传片段未附运行目录、主进程 PID 或提交号。

<a id="kv-02l"></a>

**KV-02L｜压力**。在小池反复触发淘汰、取消和 PD 增长不足，核对重算后输出、等待恢复、在途保护及最终可分配页数。

第 17 轮用 EP2 的两个副本交替充当 P 和 D，Eager、Decode Graph 各用一组常驻进程。
每副本 3 页，每页 8 个 Token，增长预留设为 1 个 Token。D 保留另一请求的 1 页导出引用，
再由 P 传入 9 个 Token 的真实 KV。第 8 步生成后历史长度为 16，页池满。按
[增长与抢占 pd_execution.cpp:428](../src/distributed/pd_execution.cpp#L428) 检查三条路径。
一是满池时主动取消，二是抢占后[等待容量 pd_execution.cpp:224](../src/distributed/pd_execution.cpp#L224)
期间取消，三是释放导出页后重算 16 个 Token 并续跑至生成 12 个 Token。
两个方向、pull/push、两组输入和三条路径，连同两种执行模式共 48 项。取消只对照实际生成的前 8 个
Token，恢复对照全部 12 个 Token。逐项检查两端请求、导出引用、等待队列及页池回收。

2026-12-17 用户回传 C.66392519 的 `STRESS PASS 48/48 PREEMPT 32 CANCEL 32 TOKENS 448`、
`exit=0`。16 项满池时取消，16 项抢占后等待时取消，16 项抢占后解除占用并恢复。等待时取消的
16 项同时计入抢占和取消。32 × 8 + 16 × 12 = 448 个输出 Token 与 CPU 参考逐个一致，
每项结束后两端均可重新分配 3 页。范围限固定小模型与本轮请求序列。回传未附目录、PID 或提交号。

<a id="kv-02m"></a>

**KV-02M｜性能**。按相同输入、输出、准入及页长分组，每项至少五轮，记录实际后端、原始样本、Median、P95、CV 和吞吐量。仅在双方工作量与缓存状态一致时计算加速比。

第 18 轮使用[正式性能入口 run_qwen_moe_full.py:554](../test/distributed/run_qwen_moe_full.py#L554)，
四卡 V100，Qwen1.5-MoE-A2.7B-Chat FP16，Attention DP4/EP4。固定循环输入 512 个 Token，
输出 128 个 Token，每页 128 个 Token。Eager、Decode Graph 分别覆盖前缀关闭、冷启动、热缓存，
并发 1、4、8，共 18 项。各项预热 1 批、计时 5 批。冷启动每批前清空目录，同批排队请求可能复用
先完成请求的页。热缓存每条应复用 384 个 Token。计时包含请求准入、生成和请求 KV 释放，
不含权重加载、缓存准备和报告写入。加速比只在同配置输出历史和复用量一致时取 Eager 与 Graph
的批次耗时中位数之比。此范围不覆盖长输入历史分歧或跨版本性能变化。

2026-12-17 用户回传 C.66392519、提交 `14ba9af0`、PID 17339，退出码 1。
原始目录为 `test/distributed/results/20261217T133021Z_kv02_perf_1b5f6b37/20261217T133021Z_moe_full_ec07c372/`。
本轮 16/18 PASS，2 FAIL。按前 17 轮 460 项、复测不重复计数，18 轮共 476/478 PASS。
以下指标来自终端汇总，吞吐按每批全部请求的输出 Token 计算，原始样本在服务器。

<a id="kv-02m1"></a>

**KV-02M1｜Eager 基线**。9 项均完成。关闭前缀、并发 8 时吞吐最高，为 40.095 Token/s。
从冷启动到热缓存，并发 1、4、8 的首 Token 延迟中位数分别从 152.510、253.515、7085.237 ms
变为 75.905、128.547、7019.741 ms。三组输出吞吐均未提高。基线通过不保证模式内每条输出一致。

<a id="kv-02m2"></a>

**KV-02M2｜Graph 前缀关闭和冷启动**。按并发 1、4、8，前缀关闭的 Eager/Graph 批次耗时比分别为
0.992、0.991、0.919，冷启动分别为 0.994、0.999、0.990。六组均通过同配置对照。

<a id="kv-02m3"></a>

**KV-02M3｜Graph 热缓存并发 1**。首 Token 延迟中位数 75.280 ms，输出吞吐 13.965 Token/s，
批次耗时比 0.991。本轮可比的七组均未观察到 Graph 缩短批次耗时。

<a id="kv-02m4"></a>

**KV-02M4｜Graph 热缓存并发 4**。`perf_prompt512_output128_graph1_cache_hot_concurrency4`
第 3 批第 1 条请求首次报告分歧。两端均在 rank 0，第 19 个输出 Token 为 Graph 1、Eager 3。
这条请求的 128 个位置中有 97 个不同。

<a id="kv-02m5"></a>

**KV-02M5｜Graph 热缓存并发 8**。`perf_prompt512_output128_graph1_cache_hot_concurrency8`
第 2 批第 1 条请求首次报告分歧。同为 rank 0，第 19 个输出 Token 为 Graph 1、Eager 3。
该请求也有 97/128 个位置不同。两处 97 均为首条分歧请求的计数，未汇总整组。

两项在[热缓存复用检查 run_qwen_moe_full.py:637](../test/distributed/run_qwen_moe_full.py#L637)
通过后，因[输出历史不一致 run_qwen_moe_full.py:646](../test/distributed/run_qwen_moe_full.py#L646)停止对比。
这是测速工作量可比性检查，未执行 HF 生成三级验收。

2026-12-17 用户只读复核上述四份报告。按[批次和提交顺序 run_qwen_moe_full.py:71](../test/distributed/run_qwen_moe_full.py#L71)
配对，并发 4 第 3、4、5 批各第 1 条不同，并发 8 第 2、5 批各第 1、5 条不同。
七对均为双方 rank 0，前 18 个输出 Token 相同，第 19 个 Graph 选 1、Eager 选 3。
其余 53 对的完整输出逐 Token 相同。复核沿用原 18 项，两组失败仍保留，不新增测试计数。

同一输入在[各自模式内的完整输出种类 run_qwen_moe_full.py:628](../test/distributed/run_qwen_moe_full.py#L628)
按 Eager、Graph 顺序，并发 4 为 3、3 种，并发 8 为 3、2 种。第 19 个 Token 只出现 1 或 3，
仅看该位置不能区分全部输出。并发 8 的 Graph 五批第 19 个 Token 分布完全相同，Eager 随批次变化。
现有证据不足以认定 Graph 或分页 KV 为根因。准入组合复核见 [KV-02M6](#kv-02m6)。
与 [EP-01](#ep-01) 的命中和未命中对照、[KV-02J3B](#kv-02j3b) 的普通 TP4 固定输入对照分开记录。

<a id="kv-02m6"></a>

**KV-02M6｜热缓存准入组合复核**。2026-12-17 用户只读复核同一轮的四份报告，
用 rank 0 请求的前六步[联合耗时 moe_generate.cpp:195](../tools/src/moe_generate.cpp#L195)序列
匹配同轮开始和晚一轮开始的请求，再核对[结束时快照 qwen_moe_process_session.py:276](../tools/weaveinfer/qwen_moe_process_session.py#L276)。
下文 1+3 表示推断有 1 条先开始，下一轮另外 3 条开始。V1、V2、V3 按这次复核中完整 128 个
输出 Token 的首次出现顺序编号，四份报告共用编号。以下四个计数依次对应并发 4 的 Eager、Graph
和并发 8 的 Eager、Graph。

- 1+3 共 21 条（1、4、6、10），全部为 V1，第 19 个 Token 为 1。结束时其余三个 rank 均有 639 个历史 Token。
- 2+2 共 8 条（3、1、4、0），全部为 V2，第 19 个 Token 为 3。结束时另两个 rank 各有 639 个历史 Token。
- 3+1 仅 1 条（1、0、0、0），为 V3，第 19 个 Token 为 3。结束时另一个 rank 有 639 个历史 Token。

30 条 rank 0 请求的第 2 步均为 Eager。原生协调器在[有新请求开始的轮次 moe_generate.cpp:162](../tools/src/moe_generate.cpp#L162)
关闭本轮 Graph，符合先入请求 Decode 和后入请求 Prefill 一起执行的情况。1+3 和 2+2 在两种模式下
均出现过，按组合观察时各自输出一致。3+1 缺少 Graph 对照。上述记录没有完整调度轨迹或逐步 logits，
不能仅凭耗时匹配确认准入因果，也不能将第 19 个输出差异当作最早的数值差异。

<a id="kv-02m7"></a>

**KV-02M7｜固定准入复核**。按[实际复用量复核](#kv-02m8)后，优先复现 2+2 的两种输出。固定准入实验
沿用同一模型、512 个输入、128 个输出、每页 128 个 Token 和原专家计算路径。
每种模式下分别清空目录，以 1+3、2+2 首次写入，各自随后固定 2+2 读取两次。先核对四个副本
写入时均未命中、两次读取均复用 384，再比较同一 rank 的完整输出和相同输入历史下的采样前分数。
2 种模式 × 2 种写入组合 × 3 批 × 4 个 rank，共 48 条，含基线。逐 rank 以第一批 Eager
冷启动的输出检查严格不变性。rank 0 另存第 1、2、19、86 步的分数，首处分歧之后不再按同历史解释。
保留 1+3、2+2、3+1 读取对照方向，本次聚焦 2+2，不将诊断并入第 18 轮。
原[固定准入入口 probe_qwen_moe_admission.py:181](../test/distributed/probe_qwen_moe_admission.py#L181)
关闭了前缀缓存，直接运行不覆盖本次条件。不得将固定准入诊断替代正式队列性能对照。

2026-12-17 用户回传 C.66392519 的 `FIXED22 FAIL done 48 diff 20`，退出码 1。
目录为 `test/distributed/results/20261217T143958Z_kv02_fixed22_41635d1a/`。12 批已完成，
28 条完整输出与同 rank 首批 Eager 冷启动相同，20 条不同。20 是跨写入和复用条件的差异请求数，
不能当作两种执行模式之间的差异数。未与 HF 比较。此次没有采集逐层 KV 原始内容。

- rank 0 两种首次写入均生成 V3，但首个输出位置的 logits 短摘要已不同。1+3 为 `cdfd262ea8`，
  2+2 为 `bb8a3d1666`。此时尚未命中前缀，首个可观察的数值差异出现在冷启动 Prefill 结束时。
- 首次写入 1+3，后续均以 2+2 读取 384 个 Token。两次读取均为 V2，与 V3 首次不同在第 86 个输出
  Token（48077 变为 55543），首步 logits 短摘要为 `61f9f38bdc`。
- 首次写入 2+2，后续仍以 2+2 读取 384 个 Token。两次读取均为 V1，与 V3 首次不同在第 19 个输出
  Token（3 变为 1），首步 logits 短摘要为 `c2335bf7be`。即使写入和读取的准入组合相同，也观察到分歧。

两组首步均有新请求开始，按[原生路径 moe_generate.cpp:162](../tools/src/moe_generate.cpp#L162)
执行 Eager。两组读取的输出从第 19 步分叉，其第 86 步分数不可用作同历史数值对照。
两种首次写入按 1+3、2+2 固定顺序执行，未交换顺序或直接比较缓存页，尚不能确定首个不同的算子或页。

<a id="kv-02m7a"></a>

**KV-02M7A｜同条件 Eager/Graph 对照**。上述日志沿用原热缓存并发 4 的三个完整输出序列编号。
固定首次写入组合和读取次数，rank 0 的 Eager 和 Graph 均依次为 V3、V2、V2 和 V3、V1、V1。
每对第 1、2、19、86 步的 logits 摘要均对应相同。每个摘要只显示 SHA-256 的前 10 位十六进制数。
2026-12-17 用户继续只读核对同一目录的 12 份逐批 JSON 和 48 份 rank 0 FP32 文件。按相同首次写入
和读取次数对照两种模式，四个 rank 各 6 对完整序列均相同，rank 0 分数 24/24 对逐字节相同。
以下三组也复用这批原始记录，按同一 rank 比较，每条生成 128 个 Token。分数仅比较此前生成历史完全
相同的采样位置。各组比较对象有重叠，不能累加到 48 条或第 18 轮中。

<a id="kv-02m7b"></a>

**KV-02M7B｜重复读取**。写入组合和执行模式相同，第一次与第二次 2+2 读取的完整输出
每个 rank 各 4 对均相同，rank 0 分数 16/16 对逐字节相同。

<a id="kv-02m7c"></a>

**KV-02M7C｜冷启动生成**。同一执行模式下比较 1+3 与 2+2 首次写入，每个 rank 各 2 对
完整输出相同。rank 0 的第 1、2、19、86 步分数共 8 对，每对都至少有一个字节不同。

<a id="kv-02m7d"></a>

**KV-02M7D｜不同写入条件下命中**。同一执行模式、同一次读取均按 2+2 准入，对照 1+3 和
2+2 首次写入。每个 rank 各 4 对完整输出均不同。rank 0 的第 1、2、19 步分数共 12 对，
每对都存在字节差异。第 86 步已跨过输出分歧，未纳入分数对照。该比较的 16 对与
KV-02M7 逐条对照第一批基线的 20 条差异采用不同参照。

<a id="kv-02m8"></a>

**KV-02M8｜按实际复用长度复核 rank 0**。2026-12-17 用户只读复核第 18 轮并发 4、8 的
12 份原报告，按 128 个输出 Token 的完整序列统一编号。两个模式共 90 条 rank 0 记录。
[冷启动每批前清空一次 run_qwen_moe_full.py:609](../test/distributed/run_qwen_moe_full.py#L609)，
同批排队请求仍可命中前面请求登记的页，故按实际复用量分组。

- 关闭缓存 30 条、冷启动实际未命中 20 条，共 50 条均为 V3。
- 热缓存命中 384 的 30 条为 V1 21 条、V2 8 条、V3 1 条。冷启动批内命中 384 的 10 条为 V1 8 条、V3 2 条。
- 合计命中 40 条，V1、V2、V3 各为 29、8、3 条。相对未命中观察到的 V3，V1 第 19 个输出
  Token 首次不同，V2 第 86 个首次不同。未以 V3 作为外部正确性参考。
- 只看命中且推断为 2+2 的请求，热缓存 8 条均为 V2，冷启动批内命中 6 条均为 V1。
  因此 [KV-02M6](#kv-02m6) 的对应关系仅限热缓存报告。准入组合与命中长度不能解释全部差异。

命中时先[恢复前缀并移除已复用输入 qwen3_layer.cu:1275](../src/distributed/qwen3_layer.cu#L1275)，
再按[各副本剩余长度 qwen3_layer.cu:1296](../src/distributed/qwen3_layer.cu#L1296)确定联合计算容量。
同为 384 只说明复用了相同长度。原报告未保存前缀页内容或预热轮次的完整调度，仍需区分
前缀首次写入条件、命中后的后缀计算和混合轮次的影响。未据此认定分页 KV 内容错误。

<a id="kv-02m9"></a>

**KV-02M9｜同一写入的页内容保持**。仅在独立 Eager 诊断中，按原准入组合执行前两个联合轮次，
在 rank 0 首轮 Prefill 完成后，用[原生导出 qwen3_layer.cu:1423](../src/distributed/qwen3_layer.cu#L1423)
读取各层 K、V 的前 384 个 Token。首次写入后结束该批，再固定 2+2 命中，按层、分量和逻辑页
逐字节核对前三页。仅比较复用区间，不比较重新计算的第 4 页。读完解除导出引用。

2026-12-17 用户回传 C.66392519 的 `KV BYTES FAIL done 10`，PID 39315 已退出，退出码 1。
目录为 `test/distributed/results/20261217T145404Z_kv02_page_bytes_15fad096/`。十项中九项通过。
默认路径和 SM70 专家 GEMM 分别按 A（1+3）、B（2+2）、A2（再次 1+3）清空目录后写入，
各次固定 2+2 复用。两条路径的 A、B、A2 共六组写入和命中快照均为零差异。
这是 rank 0 各层 K/V 在两个采样时点的比较，未检查其他 rank 或其余页。

<a id="kv-02m10"></a>

**KV-02M10｜首次写入的页内容对照**。同一次诊断分别检查 1+3 和 2+2 冷启动写出的前三页，
记录最早不同的层、K/V 分量及页。对照默认路径与[SM70 专家计算 qwen3_layer.cu:647](../src/distributed/qwen3_layer.cu#L647)，
检查各 rank 实际执行的专家后端。该诊断不跑完整生成，不以页内容一致替代 logits 或输出不变性。

同轮唯一失败项 `default_A_vs_B` 在命中前就有 32,303,814 个 FP16 元素的位模式不同。
按层、K/V、页、Token、Head 和维度依次检查，首处为层索引 1 的 K，页 0、Token 0、Head 0、
维度 25（索引均从 0 开始），整体最大绝对误差 0.708。层索引 0 的受检 K/V 完全相同。
[每层先执行 Attention 再执行 MoE，qwen3_layer.cu:791](../src/distributed/qwen3_layer.cu#L791)，
上一层 MoE 输出会影响下一层 K/V。首个不同的缓存元素不能单独定位到某一次矩阵乘。

<a id="kv-02m10a"></a>

**KV-02M10A｜重复写入**。同轮 `default_A_vs_A2` 和 `sm70_A_vs_A2` 均为零差异。
在中间执行一次 2+2 后，重新以 1+3 写入，两个后端各自都复现了原始字节。

<a id="kv-02m10b"></a>

**KV-02M10B｜固定专家 GEMM 跨组合写入**。同轮 `sm70_A_vs_B` 为零差异。两种写入组合下，
rank 0 前三页内容的差异在切换专家 GEMM 后消失。该检查未比较两种后端彼此的输出或判定外部准确性。

<a id="kv-02m11"></a>

**KV-02M11｜SM70 热缓存并发 4**。复用[第 18 轮测量入口 run_qwen_moe_full.py:554](../test/distributed/run_qwen_moe_full.py#L554)，
用[批次不变开关 run_qwen_moe_full.py:737](../test/distributed/run_qwen_moe_full.py#L737)选择 SM70 专家 GEMM。
每模式 5 批共 20 条计时请求，按提交序号对照 20 对完整输出。核实四个 rank 的专家后端、Graph 回放、
每条实际复用 384 个 Token 和性能报告。单独记录每组输出种类数，不据配对结果推断全链路不变性。

2026-12-17 用户回传 C.66392519、四卡 V100、提交 `14ba9af0`、PID 40427，
`SM70 HOT PASS 4/4 variants in passed cases 1`，退出码 0。两种并发的报告目录为
`test/distributed/results/20261217T145900Z_kv02_sm70_hot_61cbc3b8/20261217T145900Z_moe_full_b740af35/`。
并发 4 的 Eager、Graph 输出吞吐分别为 57.355、66.554 Token/s，同配置 Graph 加速比 1.160。
入口检查[四个 rank 实际使用的专家后端与回放 run_qwen_moe_full.py:618](../test/distributed/run_qwen_moe_full.py#L618)，
沿用[热缓存命中 run_qwen_moe_full.py:637](../test/distributed/run_qwen_moe_full.py#L637)和
[完整生成历史及复用量检查 run_qwen_moe_full.py:646](../test/distributed/run_qwen_moe_full.py#L646)。

<a id="kv-02m12"></a>

**KV-02M12｜SM70 热缓存并发 8**。与 [KV-02M11](#kv-02m11) 同配置，并发改为 8，每模式
5 批共 40 条计时请求。核对 40 对完整输出和同样的执行证据。两项均保留原始默认路径报告。

同轮并发 8 的 Eager、Graph 输出吞吐分别为 57.212、55.944 Token/s，同配置 Graph 加速比 0.978。
两个并发、两种模式共 120 条计时请求，输入均为相同的 512 个 Token，输出只有一种完整的 128 Token 序列。
此前[默认路径跨组合写入](#kv-02m10)和[SM70 跨组合写入](#kv-02m10b)的直接页检查支持
专家计算影响后续层 K/V 的解释。本轮同时切换了 Prefill 和 Decode 的专家实现，未单独隔离两者。
未验证与 HF 的一致性，未变更默认配置。默认路径 [KV-02M4](#kv-02m4)、[KV-02M5](#kv-02m5)
的失败仍保留，不将本次 4 项计入原 18 项。

## KV 分层缓存

见 [FT KV 分层缓存设计方案](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md)。[第 2 章](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#offload-flow)说明 GPU → CPU 卸载，[第 6 章](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-flow)说明 CPU → GPU 回载、逐层同步和局部重试。另见[PD 分离场景](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#pd-handoff)、[可观测性](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#metrics)和[启动命令示例](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#launch-example)。

<a id="kv-batch-plan"></a>

### KV 分层缓存批量验证顺序

**连续执行与失败处理（2026-12-22）**　用户授权每批结束后把本项目相关的修复、测试和验收记录推送到 `origin/sk`，继续下一批可独立执行的测试，无需逐批确认。保留未通过用例的原始证据，未经验证的试改不得覆盖正式实现。

同一问题默认最多用 15 分钟或 3 轮修复，先到为准。从开始排查起算，包含定位、改动、编译及复测时间。原计划内的正常测试时长不计入。针对一个原因修改后定向复测算一轮，单纯重跑不重置时间。多个用例因同一问题失败时共用限额。达到限额不再追加尝试，已启动的复测只收取结果。

仍未解决时，在主表保留实际状态，详情记录用例、提交、证据目录、耗时、尝试和待验证的原因。执行失败记 FAIL，依赖未满足的用例记 SKIP，原批次返回非零，转到不受影响的项目。遇到数据损坏、设备故障或资源泄漏，先隔离受影响的任务和设备。

2026-12-22 用户确认后续集中批量验证。验收状态只更新[主表](#通用-kv-与实例路由)。启动前核对已有任务和报告，避免重复提交。

<a id="kv-20k"></a>

**KV-20K｜整套测试结束后停机**　用户要求在整个 KV 分层缓存测试完毕后停止 Vast.ai 实例 C.67127049。单批完成、SSH 断开或失败限时到达均不触发停机。核对所有已计划项目与遗留依赖，保留失败和未执行记录，确认无在跑任务，归档证据并核实推送。最后停止该实例并核实状态，不销毁实例。

2026-12-22 16:30:32 UTC，先核对 `origin/sk` 的测试与验收提交 `92116cf5`。校验修复前后关键输出副本、13 把任务锁、所有本轮后台退出记录及四卡显存占用。Vast.ai 回读目标 ID 67127049 和运行状态后，实例内 CLI 发出停止命令并以 0 返回。SSH 同时断开，16:30:41 UTC 新连接被拒绝。控制通道在平台状态回读前关闭，本地无独立账户凭据，不能将 SSH 断开当作已确认 stopped。未发出销毁或重启命令。

**第一批使用四卡 V100 和 Qwen3-1.7B。** 以下三组共用一条后台启动命令，统一检查环境、按需构建、前台显示进度，最后汇总。先核对历史证据，只补尚未覆盖或受修复影响的路径。

1. 启动与缓存配置。KV-20A、KV-03、KV-05、KV-08，核对线程库、线程和进程的开关与策略传递、主机缓存模式及拒绝路径。
2. 目录与队列。KV-12、KV-12A、KV-12B、KV-12C、KV-12D、KV-15、KV-15A、KV-15B、KV-15C、KV-15D、KV-16、KV-16A、KV-16B，覆盖淘汰顺序、引用保护、合批边界、优先级、去重和失败恢复。区分策略计数检查与真实队列提交。
3. Dense 生成与回载。KV-07、KV-07A、KV-10、KV-11、KV-13A、KV-13B、KV-17、KV-17B、KV-18、KV-18A、KV-18B、KV-18C1、KV-19、KV-19A、KV-19B、KV-19C、KV-19E、KV-19F，核对搬运内容、跨轮复用、重调度、同步、共享依赖和取消。涉及混合模型快照的子场景随对应模型验证。

<a id="kv-batch1"></a>

**2026-12-22 第一批记录**　Vast.ai 实例 C.67127049，用户回传首轮 `e6c7eee4` 的 `test/distributed/results/20261222T124847Z_kv_batch1_19a1a5cd/` 汇总和编译错误。首轮目录队列 25/25、模型生成 8/8、线程配置 5/5，GPU 页组 12 项跳过，整批退出码 1。

补测仅运行首轮跳过的 12 项。按[第一批用例范围](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#kv-batch1)去重，两轮合计通过 50 项，失败 0 项，剩余未执行 0 项。两次提交之间未修改推理代码。两份报告各自保留退出码。50 项是功能用例数，关联的 35 个验收项按主表中的各自范围判断。

2026-12-22 通过 SSH 只读复核两轮原始报告。首轮 50 个用例名称唯一，补测的 12 个用例与首轮跳过项完全一致。两轮的 JSON、Markdown、CSV、XLSX 报告均存在且非空。页组累计逐字节校验 11,010,048 字节（10.500 MiB），差异数为 0。该数值包含多次校验，不用于计算搬运带宽。

<a id="kv-20a3"></a>

- **KV-20A3**　线程库经正式解析入口配置空模型，核对总开关、三种写入策略、主机容量和拒绝中转模式。未运行线程模型生成。

<a id="kv-20b1"></a>

- **KV-20B1**　目录和调度器使用主机内存及可控完成事件，核对选中的淘汰对象、批次顺序、逐字节内容、重试和共享依赖。真实设备事件由页组单独验证。

<a id="kv-20b2"></a>

- **KV-20B2**　首轮 GPU 页检查程序中传输描述类型与同名函数冲突，导致回调参数无法实例化。用户回传 `test/distributed/results/20261222T130507Z_kv_pages_3f44d0a9/`，提交 `15ebff0f`，PID 153686，GPU 0 为 Tesla V100-SXM2-32GB。目标编译和链接成功，12 项均 PASS，FAIL 和 SKIP 为空，总退出码 0。

  - 搬运与布局 4 项。Kernel 单页、9 页离散、Auto 8 页和 Direct 重复回载，逐分量核对主机与设备内容。
  - 边界与准入 3 项。非对齐 Prompt 仅写完整页，预留不足暂缓后重新准入，中间缺页时在缺口前截断。
  - 生命周期 5 项。事件未就绪时取消、清空后拒绝发布、一次重试成功、重试耗尽后释放目标、放弃预取后重载。未测传输带宽或计算重叠收益。

<a id="kv-20e1"></a>

- **KV-20E1**　125 个输入 Token 和 3 个已计算生成 Token 填满一页。Eager、Graph 均核对跨轮命中、淘汰后回载及双副本隔离。Eager 另含选择性直写和写回。原始报告记录 56 个请求，其中 12 个为基准，44 个对照逐请求均以 exact 通过，告警为 0，8 组进程全部回收。未覆盖纯 Decode 满页。

<a id="kv-batch2"></a>

**2026-12-22 第二批记录**　通过 SSH 在 Vast.ai 实例 C.67127049 后台执行，基线为 `15ebff0f`，CUDA 12.6、sm_70、NCCL 2.29.7 cu12。新增测试和修正的配置解析代码放入独立结果目录，未替换实例工作树或正式推理程序。模型生成使用原构建的 TP2 程序。

按[第二批用例范围](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#kv-batch2)核对原始报告。两个脚本按组名及用例名取最后一次执行，50 个边界用例、18 个模型用例，共 68 项，失败和未执行均为 0。原有配置回归 45 项单列。下列目录均位于 `test/distributed/results/`，各次执行保留命令、PID、日志、退出码和报告。

<a id="kv-20a4"></a>

- **KV-20A4**　首轮 `20261222T132431Z_kv_edges_8fa7104a`，PID 161332，43/44，退出码 1。配置 18/19，唯一失败项 `reject_mode_buffer_only` 已拒绝启动，但缺少 L3 依赖提示。修正 Python 和 C++ 提示，保持拒绝条件。隔离复验 `20261222T132724Z_kv_cli_recheck_eab6c654`，PID 162562，原 19 项加 6 项程序化及原生检查，25/25，退出码 0。原 Python 回归 `20261222T133002Z_kv_pyreg_cf9ac207`，PID 163613，45/45，退出码 0。

<a id="kv-07e"></a>

- **KV-07E**　首轮搬运 7/7。强制 Kernel 覆盖 8 个连续 32 KiB 区段及 65 个 4099 字节区段，纯主机强制 Kernel 被拒绝。Auto 卸载均走 Direct，回载在 8 个对齐 64 KiB 区段时走 Kernel，7 个区段、单段超过 64 KiB 或起始地址偏移 1 字节时走 Direct。含哨兵共核对 5,071,571 字节。

<a id="kv-20b3"></a>

- **KV-20B3**　首轮 ARC 9/9。独立观测副本只在统计中增加目标值和队列、读者计数。容量 4，历史命中时目标值经 1.500 增至 3，另验上限、下限与重置。加强逆序结算复验时以 2、0、3、1 的顺序使用，核对实际淘汰依次为 3、2、1、0。未运行 vLLM。

<a id="kv-20b4"></a>

- **KV-20B4**　首轮页管理 9/9。GPU 前缀从 256 缩短至 128 后旧计划被拒绝，重新回载 384。暂缓期间 CPU 第三页被淘汰后只保留 256。回收两页触发两批加急写回。另验取消、后缀失败、预取复用、逐层等待及最后一个共享读取者退出。强化检查 `20261222T133256Z_kv_order_6dd65bcb`，PID 164942，页组 2 项和 ARC 逆序 1 项均通过，退出码 0。下一批源事件延迟期间，先提交的当前读取独立完成。页组去重后共核对 11,599,872 字节。上述字节数包含重复核对，不用于估算带宽。

<a id="kv-20e2"></a>

- **KV-20E2**　GPU 0、1，Qwen3-1.7B。首轮 `20261222T131833Z_kv_dpages_4690b331`，PID 158836，14/14。128 Token 输入，采样 128 次时只有 255 个位置已计算，热读只复用 128。采样 129 次时有 256 个位置已计算，热读复用 256。淘汰后，`all` 复用 256、两卡共回载 28 MiB，显式与缺省 `prompt` 均复用 128、两卡共回载 14 MiB。补测 `20261222T133115Z_kv_edit_history_5017052c`，PID 164101，6/6，含 2 项重复基准。改动历史中下标为 191 的 Token 后，GPU 热读和 CPU 回载均止于 128。两轮退出码均为 0。去重后 22 条基准、44 条对照，全部对照以 exact 接受，零告警，进程均已回收。

首次汇总 `20261222T133418Z_kv_batch2_summary_31dec90c` 在读报告前因空的 Python 文件通配符退出，退出码 1。仅修正汇总命令后运行 `20261222T133427Z_kv_summary2_fb5d7f8a`，PID 165583，退出码 0。逐组核对 JSON、CSV、Markdown、XLSX 和退出码，汇总 JSON 保存各用例采用的原始报告目录。此次汇总未重新运行推理。

<a id="kv-20b5"></a>

**2026-12-22 第四批记录**　[写入专项](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#kv-writes)在 C.67127049 的 GPU 0 执行。基线 `15ebff0f` 加独立测试程序，目录 `20261222T135352Z_kv_writes_be7d9af5`，PID 173280，15/15，退出码 0。三种策略的 8 个并发请求均只提交一次 D2H。改变物理页号未触发重复传输，覆盖原地址并写入新前缀后，新旧副本分别保留正确内容。

指定 C、A、B 的回收顺序时，三种策略均按该顺序提交，首批为加急。这里只触发单页回收，不推断调度器如何判定多页缺口。锁页分配注入失败时无占用残留。在清空场景，直写等在途传输排空，写回放弃尚未触发的保护回调。清空后可以重新写入。

<a id="kv-20b6"></a>

**2026-12-22 第五批记录**　[双卡队列](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#kv-ranks)共用基线 `15ebff0f` 加独立测试程序。实例 C.67127049，目录 `20261222T140256Z_kv_ranks_b918d07d`，PID 174340，退出码 0。11 项卸载通过。两卡各排队 127 项，第 128 项仅在本卡触发 32 项提交。提升原任务后所有对象均只写一次。连续 4 或 8 次加急后先提交普通任务，另一卡仅累计 2 次，仍先提交紧急任务。两卡对调时结果一致。

<a id="kv-20b7"></a>

**2026-12-22 第六批记录**　同次任务随后执行 8 项回载。两卡各保留 128 个未确认句柄，继续提交的卡先后等待槽 0 和 1，另一卡无额外等待。源或目标跳过一个分量后，33 项仍拆为 32 和 1，后一独立调用再提交 1 项。比较包含未写区域。两批均在同一进程内分开维护缓存，未模拟进程间协商。

<a id="kv-20e3"></a>

**2026-12-22 第七批记录**　[在途写入与回载](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#kv-visibility)使用 C.67127049 的 V100 GPU 0、Qwen3-1.7B、TP1 和 NCCL 2.29.7 cu12。第七、八批共用基线 `15ebff0f` 与独立测试 worker，目录 `20261222T140821Z_kv_visibility_0010a373`，PID 174513，退出码 0。每种模式含一个无缓存基准。待确认组将同一份真实 KV 重新从独立 GPU 缓冲区提交，延迟确认至第三次请求查询返回。该请求未命中 CPU，重算 129 Token。对照组已写完时复用 128 Token。两组第五个请求都再次从 CPU 恢复 128 Token。

<a id="kv-20e4"></a>

**第八批发布记录**　同次任务中，整批预等和逐层等待共 4 项。在第 3 层 V 等待前，逐层组已有 5 个分量确认，预等组已有 56 个。独立线程此时及正式发布前均查不到 A 的 GPU 前缀，发布后 56 个索引均可见。两种模式每个请求的 8 个输出 Token 均与同模式基准一致。

<a id="kv-20e5"></a>

**第八批重试记录**　分量 0、5、55 分别对应第 1 层 K、第 3 层 V、第 28 层 V。提交失败在正式搬运前注入，完成失败在真实事件确认后注入。12 项每项都只多尝试指定分量一次。确认顺序为 0 至 55，有效回载 56 批共 14,680,064 字节。第 3 层 V 完成失败时已有 5 次等待返回。这里核对等待调用和生成结果，未单独统计各层 GEMM 次数。

<a id="kv-20b8"></a>

**2026-12-22 第九批记录**　[快照接口](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#kv-snapshots)使用 C.67127049 的 GPU 0，基线 `15ebff0f` 加独立测试程序，目录 `20261222T141202Z_kv_snapshot_55a52ce6`，PID 174849，22/22 PASS，退出码 0。输入来自构造的 FP32 状态，未加载 Qwen3.5 权重。

页长 128 时，间隔 255 被拒。显式指定 256 后记录位置为 256、512、768，优先于环境变量 3 页。省略 Token 间隔时首次记录在 128，随后为 384、768。三种写入策略分别在首次登记、另一请求复访和淘汰时完成备份。仅 Prompt 时主机保留 2 份，包含 Decode 时保留 3 份。Auto 在这些尺寸下卸载走 Direct、回载走 Kernel。提交与完成各注入一次故障，按 8 分量整批重试。

<a id="kv-20b9"></a>

**2026-12-22 第十批记录**　[共同恢复位置](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#kv-joint)在 C.67127049 的 GPU 0、1 上执行，基线 `15ebff0f` 加 `6567671e` 中的测试程序。目录 `20261222T142311Z_kv_joint_f4c60a0c`，PID 175182，13/13 PASS，退出码 0。断线重连后按任务锁和 PID 核对，未重复启动。

CPU KV 均覆盖 768 Token 时，最近的共同快照在 512 则恢复至 512，末份缺一个状态则退至 256，两份均不完整则不恢复。第 1 至第 6 页逐一缺失时，恢复位置依次为 0、0、256、256、512、512。第三页四个分片分别缺失时均退至 256。两张卡的四个页池索引与实际内容一致，包含零恢复时的未写区域检查。使用构造的混合层数据，未加载模型权重。

<a id="kv-20e6"></a>

**2026-12-22 第十一批记录**　[Qwen3.5-4B 整模回载](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#kv-qwen35)在 C.67127049 的 GPU 0 执行，基线 `15ebff0f`。官方模型 `Qwen/Qwen3.5-4B` 版本 `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`，下载和校验记录 `20261222T143250Z_kv_download35_9359f6ce`。测试目录 `20261222T143545Z_kv_qwen35_6d13ec24`，PID 175407，3/3 PASS，退出码 0。

32 层，预热后页长 128，三组各 3 个请求。首个请求实算 600 个 Prompt 和 200 个 Decode 位置，两组 GPU 快照均位于 256、512、768。CPU 仅写 Prompt 时保留 256、512，含 Decode 时另有 768。切换前缀后重访，两组分别记录 384 个 CPU 复用 Token 和 39,321,600 字节回载。对照无缓存生成共 6 次 exact，零告警。未启用 MTP。

<a id="kv-20e7"></a>

**2026-12-22 第十二批记录**　[真实快照逐层回读](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#kv-real-states)在 C.67127049 的四张 V100 上按单卡独立并行执行，推理基线 `15ebff0f`，模型版本同第十一批。初测 `20261222T144039Z_kv_states35_c476cc6c`，1/19，退出码 1。观测器只记录了 48 个分量的整批，漏掉回载时的 32、16 两批，18 例均因缺少观测证据失败。按位置核对两个批次及各自字节数，保留原始报告。

修正测试一次后复验 `20261222T144316Z_kv_retry35_ed1fba34`，PID 175936，19/19 PASS，退出码 0。共 38 次生成，36 次对照全部 exact，无告警。首次、复用和淘汰时备份位置与写入范围一致。45 份快照，每份 24 个线性层的 48 个分量，共 1,203,240,960 字节，最大、平均字节绝对误差均为 0.000，差异数 0。Auto 实测两向均为 Direct。复用触发使用独立恢复请求。

<a id="kv-20e8"></a>

**2026-12-22 第十三批记录**　[独立停算和前缀续算](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#kv-real-stops)在 C.67127049 的四张 V100 上并行运行单卡任务，基线 `15ebff0f`，权重同第十一批。目录 `20261222T145939Z_kv_stops35_d376abea`，PID 176279，17/17 PASS，退出码 0。8 个无缓存基准，10 次生成对照全部 exact，零告警。实算至 255 时无快照，256 和 257 时均只有 256。实算 800 的三种分块配置均保留 256、512、768。先输入 257 后重访，实际命中 256，续算至 800 的三份状态与逐位置独立停算一致。同分块累计核对 10 份状态，最大、平均字节绝对误差均为 0.000，差异数 0。未启用 MTP。

<a id="kv-20b10"></a>

**2026-12-22 第十四批记录**　[队列中断与满载](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#kv-interrupt)在 C.67127049 的主机执行，基线 `15ebff0f`，目录 `20261222T150552Z_kv_interrupt_befd474f`，PID 176579，7/7 PASS，退出码 0。第 4 项提交失败、旧代失效或空任务时，第 5 项在普通任务前提交。第 4 项已提交但完成失败时，普通任务排在第 5 项前。127 个普通任务满载时，腾位失败可重试，已有引用内容和序号不变。另验提升已有任务和释放请求后完成事件仍保护源页。未在该组模拟新紧急任务直接入队或活跃请求显式取消。

<a id="kv-20b11"></a>

**2026-12-22 第十五批记录**　[快照地址布局](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#kv-state-layout)在 C.67127049 的 GPU 0 上执行，推理基线 `15ebff0f`，目录 `20261222T150742Z_kv_layout35_efeee09b`，PID 176639，12/12 PASS，退出码 0。第十三批 Qwen3.5-4B 真实状态每层为 65,536 和 1,048,576 字节两份。三种配置分别命中 Direct、Kernel 和 Direct。累计检查 644,235,264 字节，含源和保护区，最大、平均字节绝对误差均为 0.000，差异数 0。

<a id="kv-19g17"></a>

**KV-19G17｜第十六批进程版长前缀**　C.67127049 目录 `20261222T151051Z_kv_long_a0b997e6`，PID 176752。无缓存输入 8192 被 [2048 Token 上限](../include/distributed/qwen3_limits.h#L8)拒绝，3 个依赖组未运行。长度限制见 [EP-14](#ep-14)，[线程版 KV-19G18](#kv-19g18) 单独验收。

<a id="kv-19g18"></a>

**KV-19G18｜第十六批线程版长前缀**　`20261222T151520Z_kv_long_thread_f7e4e3c2`，PID 176914，退出码 0。Qwen3-1.7B FP16 共 72 请求，含 18 个无缓存基准。每轮计算 128 个新位置，最长、动态每次均回载 924844032 字节。三种策略中位数与五轮样本见[长前缀](../docs/performance/kv_hierarchical_cache.md#kv-long8192)及工作簿 Long8192。

<a id="kv-07b2"></a>

**KV-07B2｜第十七批连续页数**　`20261222T152023Z_kv_iospan_a55568d2`，PID 177100。预制每段 1、2、4、8、16、32 页，256 KiB/页，双端连续和双端离散反序。36 例双向内容与后端均符合预期，退出码 0。

<a id="kv-07b3"></a>

**KV-07B3｜第十八批区段数量**　`20261222T152250Z_kv_iocount_691ae594`，PID 177298。与第十七批互补的 15 组单页形状，三后端 45 例，退出码 0。两批均为 [V100 双向微基准](../docs/performance/kv_hierarchical_cache.md#kv-real-pages)，预先连续的区段不代表 DMA 已自动合并。

<a id="kv-07b4"></a>

**KV-07B4｜第十九批并发卸载**　首次 `20261222T152526Z_kv_busy_45a8691e` 因 CUDA 分配指针类型不匹配未进入测试。修正测试程序后 `20261222T152557Z_kv_busy_retry_c7a082e2`，PID 177589，退出码 0。无背景及每批 16、64、256 段的三种后端同卡并发，核对主机窗口、实际后端、输出和保护区。结论仅适用于[给定背景流量](../docs/performance/kv_hierarchical_cache.md#kv-busy)。

<a id="kv-20e9"></a>

**KV-20E9｜第二十批 MTP 整模快照重访**　`20261222T152733Z_kv_mtp_6db8c5f5`，PID 177860，退出码 0。Qwen3.5-4B 真实权重，[单草稿模式](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#kv-mtp)。两组首个请求各有 104 次草稿验证，CPU 侧仅输入留 256 和 512，含生成再留 768。重访均从 CPU 恢复 512，搬运 45613056 字节、18 批，继续验证 7 次，8 个输出与无缓存基准一致。此次均用默认最长决策。

<a id="kv-20e10"></a>

**KV-20E10｜第二十一批 MTP 重算速率标定**　初测 `20261222T153034Z_kv_mtp_repeat_0fc9806b`，PID 177964。无缓存基准通过，两个缓存组输出均 exact，但 6 次回访都使用默认选择，末次之前 10 个回载样本、0 个预填充样本，退出码 1。

以 `15ebff0f` 为基线，将与修复提交 `06f2f6f0` 同内容的正式模型 C++ 源文件单独编译和链接，未改实例原构建目录。复测 `20261222T153301Z_kv_mtp_fixed_dc23383e`，PID 178085，3/3 PASS，退出码 0。两组各 13 请求与无缓存基准完全一致。六次重访前预填充样本依次为 2、3、4、5、6、7，回载样本为 0、2、4、6、8、10，均恢复 512。第 4 次开始已标定。验证范围限真实 MTP 单卡重访，未将全量回载等同于策略带来性能收益。

<a id="kv-06c"></a>

**KV-06C｜第二十二批 PD 环境**　`20261222T153544Z_kv_pd_ready_82d0524e`，PID 178232，3/3 PASS，退出码 0。先核对已有任务和 GPU 使用。原生模块编译、实际动态库路径及 ABI 1、四卡可达矩阵均符合要求。未重启既有服务，未计为交接成功。

<a id="kv-06d"></a>

**KV-06D｜第二十三批，DT-06、DT-07**　首轮 `20261222T153806Z_kv_pd_check_ac6ed061` 1/3，测试构造的短 ID 被正式采样上下文拒绝。改用协议生成 ID 后，`20261222T153943Z_kv_pd_retry_515774ab` 3/3、`20261222T154131Z_kv_pd_matrix_f9658ef7` 7/7 均退出 0。两组共享相同基准，不重复计数。单机 V100，两端各一个进程，分层开关各自独立，开启端的容量为正、关闭端计数为零。未测试多进程服务共享同一预算。

每组冷访 A、GPU 重访 A、B/C/D 挤出、CPU 重访 A。每个开启端卸载 234,881,024 字节、回载 58,720,256 字节。D 开启时，两次重访均从 512 开始接收，实传从 58,834,944 降至 114,688 字节，CPU 仅最后一次回载。D 关闭时全传。每组 6 次生成均与无缓存基准逐 Token 一致，后两级 SKIP，核对导出清空与进程回收。传输量来自原生管理器完成计数，不计作计时结果。

<a id="kv-06e"></a>

**KV-06E｜第二十五批，DT-08 可达部分**　首轮 `20261222T155052Z_kv_pd_leases_e0f29dbe`，PID 179542。D 没有本地 push 任务，P 仍持有待确认句柄时，D 的取消响应误报已排空。此处断言触发，随后关闭超时且解释器退出 139。没有证据表明发生了覆盖，也未独立确定段错误根因。

C++ 按远端确认判断推送排空。测试保留早期返回值，排空后再断言，避免提前关闭影响观察。复测 `20261222T155508Z_kv_pd_fix_5fb1c0b7`，PID 180171，退出 0。push、pull 在 D 恢复 512 后分别核对两种故障。取消时各 28 个原生句柄待确认，首次响应未排空，回收 28 个后再次取消返回已排空。第二批提交失败时各回收已提交的 1 个。四次均未提前释放源或目标，随后各请求恢复正常。正常输出均 exact，后两级 SKIP。注入的是提交失败与事件可见时差，未伪造成功事件。D 端正式入口先完成本地恢复再公布后缀，交接与本地传输交换完成顺序仍受接口限制。

<a id="kv-20h6"></a>

**KV-20H6｜第二十四批，Attention DP/EP 整模**　模型版本 `ec052fda178e241c7c443468d2fa1db6618996be`，权重和配置 15/15 校验通过。双卡 Eager `20261222T154652Z_kv_moe_c4f04f21` 3/3，Graph `20261222T155052Z_kv_moe_graph_8841b6dc` 3/3，四卡 `20261222T155812Z_kv_moe4_8a78b689` 6/6，退出码均为 0。命令、运行库、逐步候选、输入输出、各卡计数和清理证据随各目录归档。

轮转切换副本，32 个输入加上 32 个已计算的生成 Token。挤出后先访问相邻副本的历史，再重访自身。按副本核对跨副本无命中；仅输入时每次回载 6,291,456 字节，含生成时 12,582,912 字节。共 48 次基准、96 次对照。双卡 32 次 exact，四卡 60 次 exact、4 次 top5。四个 exact WARNING 均为副本 3 本地重访的第 3 个输出开始不同。通过等级之后的检查 SKIP。此处验证分层复用，历史并发不变性的失败记录仍保留。

<a id="kv-20e11"></a>

**KV-20E11｜MTP 状态与后继校验**　2026-12-22，V100，Qwen3.5-4B。首轮 `20261222T155457Z_kv_mtp_stops_95456421` 11 通过、3 失败、3 未执行。256 位置的两个输入在第 257 项分别为 220 和 1266，差异 3833 字节集中在草稿 K/V 的末行。C++ 登记、GPU 查询与 CPU 标识同步纳入右移输入的后继。对照请求也确保使用同一后继，额外加入 513 独立边界。复测 `20261222T160106Z_kv_mtp_next_c501b3a1`，PID 180920，底本 `15ebff0f` 加 `20c16be3` 的模型改动。256 分块和 128 分块共 17 项通过，不含下面 512 分块的两项。连续重访复验 `20261222T160414Z_kv_next_repeat_130379d7`，26 次 exact。只改后继时 GPU 拒绝原边界，CPU 从 512 回退到 256。

<a id="kv-20e12"></a>

**KV-20E12｜保留 512 分块生成失败**　同一目录 `stop_800_512` 对 `reference_800_512`，两次运行均在第 3 个输出分歧，复测为 330、279、82，对照 330、279、220。前者的 201 个输出与 256 分块无缓存组一致。实际预填充分割可能影响结果，尚未证实根因。MTP 无逐步 logits，不能按候选接受。15:57 UTC 开始排查，修正后继键和对照输入后仍有该差异，约 15 分钟到限，保留原始两轮非零报告。第二十六批复测合计 18/19，退出码 1。

<a id="kv-19g19"></a>

**KV-19G19｜线程跨批次预取**　首轮 `20261222T160425Z_kv_prefetch_wp_3bf46c8d` 多行 JSON 读取失败。第二轮 `20261222T161120Z_kv_prefetch2_196f732e` 混入挤出前仍可见的 GPU 前缀。第三轮 `20261222T161348Z_kv_prefetch3_70dfe455` 计划与实际均为 896，固定全量预期误判写回组。按实际决策、重查长度、页对齐及传输字节交叉核对，`20261222T161701Z_kv_prefetch4_a917ae76` 写回对照 4/4。选页修复后统一复测 `20261222T162204Z_kv_full_perf_0d51bdb7`，PID 183393，9/9，退出码 0，见[性能汇总](../docs/performance/kv_hierarchical_cache.md#kv-prefetch)和工作簿 Prefetch。重复预热、补测与故障报告不叠加计数。

<a id="kv-20e13"></a>

**KV-20E13｜两请求与重试**　首轮 `20261222T160416Z_kv_recovery_3d5e23ab` 将未绑定页池时的冷启动当作必有的规划记录。`20261222T161115Z_kv_recovery2_54eaace7` 仍错误地从强制重算组扣除了 GPU 驻留页。补测 `20261222T161344Z_kv_recovery3_b49aec68` 后，最终用 `20261222T162029Z_kv_final_dual_c1e1ad9d`，PID 183002，6/6。首批重新规划保留 GPU 256，随后独立挤出重访并在首层注入故障。重试一次成功复用 256，连续两次失败后重算，保留 5 次候选级接受。

<a id="kv-20e14"></a>

**KV-20E14｜三请求抢占**　`20261222T161346Z_kv_pressure_86665df3` 和修复后 `20261222T162031Z_kv_final_triple_1d4e2f15`，PID 183031，均 4/4。五页容纳四页输入，追加时最长请求被抢占，重新准入时强制重算保留 GPU 128，最长及动态补至 256。后续独立重访再复用 256，动态总计 384。该组标定不足。

<a id="kv-20e15"></a>

**KV-20E15｜已标定重入**　`20261222T161532Z_kv_cal_recovery_b7745c86` 预热后首条正式请求第 2 个输出 198 对 25，三级比对均未通过。原版批量追加从候选尾部取页，实际领页按无引用叶子的最近使用顺序选择。统一两端选页并在覆盖前兑现旧传输保护。第一次修复 `20261222T161914Z_kv_append_37ea84a5` 和清除 CPU 无效参数访问后的 `20261222T162019Z_kv_append_final_e84c1a89` 均为 2/2。最终 PID 182950，预热 6 次回载、12 次完整预填充，选页修复版本为 `15ebff0f` 加 `ab02c661` 的三个 C++ 对象，包含 18 个预热和 5 个正式请求。估时次数包括重新规划，不能当成 8 个独立请求。

<a id="kv-20b12"></a>

**KV-20B12｜写入顺序**　`20261222T160609Z_kv_order29_edde9ddd`，PID 181283，9/9。三种策略按顺序回收 C、B 时提交 C、B、A。无缺口或同前缀等布局快照场景按 A、B、C。直写及选择性直写普通组合为一批，写回等待各自回收。每项三份 K/V 共 196608 字节，内容一致。

<a id="kv-20b13"></a>

**KV-20B13｜追加页号**　`20261222T162117Z_kv_append_pages_29df569e`，PID 183193，8/8。CPU 和 V100 CUDA 各四组，覆盖混合页池、独立叶子、父子链及同龄页。核对预选、旧传输保护与实际领页，含不需领页的已有尾页。对照[正式入口](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#kv-stream)。

**2026-12-22 本实例执行范围核对**

本次按各批最终用例清单汇总，合计 463 项，458 通过、2 失败、3 跳过。第 1 至 10 批 214 项，第 11 至 20 批 160 项，第 21 至 25 批 32 项，第 26 至 30 批 57 项。采用各批验收报告的计数，包含各自基准。第二批独立配置回归 45 项和第二十六批附加重访回归 3 项单列，历史失败重试不重复累加。前期专项轮次、后续新环境和未实现能力不计入 463 项。

- 第 1 至 30 批已分批执行，按本轮范围保留失败与受阻项。第 26 至 30 批最终口径为 19、9、12、9、8 例，共 56/57 通过，另有旧组重访回归 3/3。第十六批进程版 8192 输入仍为 1 FAIL、3 SKIP，受 2048 上限约束，待 EP-14。线程组不能代替进程组。
- 实现依赖。PD 当前先恢复本地前缀再公布后缀，DT-08 反向同时完成待支持。连续 DMA 合并、跨请求层调度、同请求两页同时提升、满队列叠加新紧急任务、独立卸载取消与共享链路仲裁缺少对应正式入口。快照按批重试，尚无分量级重试或逐层计算次数证据。故障注入不代表真实设备失效。
- 外部依赖。当前 Qwen3.5-4B 组合没有滑动窗口和跨进程混合恢复路径。L3、全新实例安装及旧镜像升级分别待相应实现或环境。策略判优与默认值取舍仍待业务评审。以上限制不按通过计。

每个独立测试脚本展开后含基准最多 50 例。按组保存原始输出和报告，整批只回传一份摘要，列出通过、失败、未执行、证据目录和总退出码。失败后保留证据并继续无依赖组，受阻项注明原因。任一失败或计划内用例缺失均返回非零，后续仅补跑失败、未执行及受改动影响的用例。

2026-12-22 [第一批脚本](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#kv-batch1)将上述三个范围按构建依赖分为目录队列 25、GPU 页 12、正式生成 8、线程配置 5，共 50 个用例，关联 35 个验收项。线程库最后构建，按用例逐项保存报告。验收时根据具体用例和原始证据核对各项剩余范围。

本地静态及模拟检查均在后台执行，未编译或使用 GPU。批量启动器 `20261222T124514Z_kv_batch_launch_22c4e825` 5/5，原双卡入口兼容 `20261222T124616Z_kv_cancel_compat_fc261e0a` 5/5，矩阵和报告解析 `20261222T124555Z_kv_batch_static_47dfbfd4` 18/18，合成会话与失败隔离 `20261222T124704Z_kv_batch_mock_0fca9f5f` 10/10。模拟中的构建、设备和进程由测试替身提供，不计入服务器验收。

补测入口的本地后台检查采用相同限制。单卡启动模拟 `20261222T130117Z_kv_pages_launch_60846e50` 5/5，页组成功、构建受阻、单项失败和缺少校验字节的报告模拟 `20261222T130137Z_kv_pages_mock_8b18e812` 4/4。原批量与双卡启动模拟各 5/5，矩阵与解析复查 `20261222T130417Z_kv_batch_static_32b6062c` 18/18。

<a id="kv-03"></a>

**KV-03｜命令行总开关**

2026-12-15 用户确认 FT 采用 SGLang 的总开关模式，命令行参数与 SGLang 同名。

- 主参数为 `--enable-hierarchical-cache`，兼容 SGLang 的别名 `--enable-hicache`。两者是同一个布尔开关，无需附加参数值。
- 默认关闭，省略开关时保留现有 KV 缓存行为。单独指定 `--hicache-*` 子参数或[服务指标开关](#obs-05)不会开启分层缓存。
- 命令行验收覆盖省略开关、使用主参数、使用别名三种情况，检查正式服务入口解析并传递的开关值依次为关闭、开启、开启。

命名依据见 [SGLang 服务参数说明](https://docs.sglang.io/docs/advanced_features/server_arguments#hierarchical-cache)及 [memory.py:109–112](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/arg_groups/fields/memory.py#L109-L112)。

<a id="kv-03a"></a>

**KV-03A｜Python 启动配置、内存采样与指标聚合回归**

2026-12-22 补充 [TP 与独立 Attention 副本计数](../test/distributed/run_hicache_config.py#L111)，普通 TP 只取 Rank 0 的估时及默认选择次数，传输字节和采样数按物理分片累计。两张构造的 Rank 记录使用不同的选择来源，同时检查服务和测试汇总入口。本地后台 `test/distributed/results/20261222T032420Z_hicache_config_e2e7462e/` 完成 45/45 PASS，退出码 0。未运行 GPU 模型。

2026-12-21 本地后台运行 [run_hicache_config.py:130](../test/distributed/run_hicache_config.py#L130)，覆盖正式解析入口、模型 JSON、开关互斥、并行预览、容器文件快照和普通 DP 两副本各两进程的参数传递。开启分层时父进程采样一次，关闭时跳过采样并清除子进程环境中的旧配置。DP 使用模拟设备、分词器与会话，未加载原生模型。

追加 TP、Attention DP 逻辑 Token 和物理字节口径、分母为零、吞吐和利用率检查。原 37 项记录保留在 `test/distributed/results/20261221T104001Z_hicache_config_17b7e5d5/`。通过后台启动器复测的证据保存在 `test/distributed/results/20261221T113513Z_hicache_config_eb9d062e/`，含命令、PID、退出码、标准输出与错误、Markdown、CSV、JSON、XLSX。原生预算、真实分配、快照输出及传输不在本项验收范围内。

<a id="kv-04"></a>

**KV-04｜自动分配的主机内存占比上限**

2026-12-15 用户要求 FT 沿用 SGLang 的 `--hicache-host-memory-fraction` 参数。2026-12-16 用户确认自动分配时固定预留 10 GiB，再按比例计算[主机内存预算](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#capacity)，第一阶段不新增预留量参数。

- 接受浮点数，默认 `0.8`，取值范围为 `(0, 1]`。仅在开启 [KV 分层缓存](#kv-03) 且自动分配容量时生效。
- 按主机可用内存和容器剩余额度确定可用量。同一实例在本机只扣除一次 10 GiB，所有本地 Rank 的合计上限为 `max(0, 可用量 − 10 GiB) × 内存占比`。
- 例如预留前可用量为 100 GiB，默认比例下本机合计上限为 72 GiB，4 个 Rank 均分时每个 Rank 的预算为 18 GiB。
- 验收时核对省略参数、显式传入 `0.5` 和 `1` 的结果，检查拒绝零、负数和大于 1 的比例。核对可用量不超过 10 GiB 时预算为零，同机多 Rank 时只扣一次预留。
- 同机运行多个独立实例时，由部署方分别规划各实例的内存预算，避免合计超分。

2026-12-21 [原生检查](#kv-20a1) 使用模拟内存快照核对六组预算，包含可用量为 9 GiB
和 10 GiB 时预算归零。[启动配置回归](#kv-03a)核对默认值并拒绝零、负数和大于 1 的占比。
2026-12-22 [普通 DP 实测](#kv-04b)补充同机多 Rank 的预算分配与实际占用。

参数定义及自动分配条件见 SGLang [memory.py:133–136](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/arg_groups/fields/memory.py#L133-L136) 和 [hicache_hook.py:167–176](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/arg_groups/hicache_hook.py#L167-L176)。

<a id="kv-04a"></a>

**KV-04A｜CPU 槽位池分配、引用和回收**

[实施步骤 02](../docs/kv_hierarchical_cache/IMPLEMENTATION_PLAN.md#step-02) 中的内存池独立验收。使用小额共享预算创建多个层优先的池，核对分量偏移、容量耗尽、归还后复用及最后一个槽位解除引用后释放预算。注入尺寸溢出与分配失败，已有池数据和账本应保持不变。原生检查入口见 [hicache_check.cpp:25](../test/distributed/hicache_check.cpp#L25)，真实锁页内存和设备访问由 KV-07 单独验证。

2026-12-21 用户回传的 [原生检查](#kv-20a1) 包含 MM_layout、MM_shared、MM_overflow、
MM_lifetime 和 EX08_rollback 五项。使用主机测试分配器，真实 GPU 搬运另验。

<a id="kv-04b"></a>

**KV-04B｜普通 DP 同实例主机总预算**

复用 [DT-03、DT-04](#kv-20h) 的 6 组分层测量，每个服务实例核对一份可用量。
按 [预算计算](../test/distributed/run_hicache_dp.py#L71)只扣除一次 10 GiB，按占比取整，
再均分给本机所有 Rank。用[逐进程指标](../test/distributed/run_hicache_dp.py#L87)核对
容量、槽位实际占用、服务汇总及清理后归零。占用峰值限请求结束及清理时的采样点，未测进程 RSS 峰值。

2026-12-22 用户回传的 6 组均符合预算，不另计用例。DP2 × TP1 Eager 的实例预算为
300548397465 字节，每个 Rank 分得 150274198732 字节，合计 300548397464 字节，
取整余 1 字节。另 5 组合计均等于实例预算，其中 DP2 × TP2 Eager 显式占比 0.5 和 1
分别为 187834462208 和 375651917824 字节。各组 CPU 槽位合计采样峰值均为
469762048 字节（448.000 MiB），清理后对象数和占用均为零。未做满容量压力测试。

<a id="kv-05"></a>

**KV-05｜写入策略选择**

2026-12-15 讨论引入 SGLang 的 `--hicache-write-policy`。2026-12-16 用户确认默认采用直写 `write_through`。另外两种可选策略为选择性直写 `write_through_selective` 和淘汰时写回 `write_back`。三种策略的触发条件与示例见[写入策略说明](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#write-policy)。

本项验收命令行策略选择。核对省略参数与显式指定 `write_through` 等效、三个合法值的解析与传递、非法值的拒绝行为，以及单独指定策略时总开关保持关闭。实际 KV 传输与前缀复用需独立验证。

2026-12-21 用户回传的 [物理页往返](#kv-18c) 通过了首次直写、第二次访问后选择性直写和
物理回收时写回的传输量检查。检查程序直接构造原生配置，未验证服务入口的传参。

<a id="kv-05a"></a>

**KV-05A｜写入策略业务对照用例与判优规则评审**

2026-12-18 按用户要求将 WP-01 至 WP-06 写入[独立测试场景设计](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md)。本项只评审用例和评价口径，实际测量另行验收。核对每个场景的请求序列、GPU 命中与淘汰证据、预期 CPU 回载范围及重算量。

[WP-02](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#wp-02) 分为 GPU 历史驻留和历史淘汰两条独立序列。六类场景共 7 条序列，每条对比保留 GPU 前缀缓存的基线与三种分层写入策略。常规和高负载各 28 个用例，共 56 个，按负载拆分脚本。

先按[模块级统计方法](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#metrics)比较双向传输量、未复用率、页面回收等待、回载等待和需重算的 Token 数。后续端到端对照再比较 P95 TTFT、P95 ITL 和 Goodput，业务时延目标另定。[回载与重算决策](#kv-19e)单独验收。

<a id="kv-05b"></a>

**KV-05B｜是否将默认写入策略改为选择性直写**

[写入策略模块回放](#kv-20c)中，选择性直写在 14 组对照中有 10 组耗时最低。回放未执行模型重算，无法据此确定端到端收益。
按[业务判优口径](#kv-05a)对照三种策略，重点核对一次性请求节省的卸载量，以及长间隔复访时因首次未备份而增加的重算量和首 Token 延迟。结合实际业务占比评估是否调整[默认直写配置](#kv-05)。

<a id="kv-06"></a>

**KV-06｜P、D 独立配置分层缓存**

2026-12-16 用户确认[PD 分离场景的三项设计](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#pd-handoff)。P、D 各自使用分层缓存总开关，核对两端均关闭、仅 P 开启、仅 D 开启和两端均开启四种配置。启用本地分层缓存不会自动开启 D → P 历史回传。

<a id="kv-06a"></a>

**KV-06A｜D 端 CPU 前缀命中免重复传输**

在 [PD-36](#pd-36) 的范围协商中纳入 D 端 CPU 可回载的有效前缀。分别核对 push、pull 下 D 端已有的 GPU 页、从 CPU 回载的页和从 P 接收的页。三者应覆盖完整交接范围，已复用的部分不重复传输。核对实际传输字节数，全部所需 KV 就绪后才能开始生成。

<a id="kv-06b"></a>

**KV-06B｜P → D 交接与本地回载期间的页保护**

核对 P 端传输源页、D 端本地复用页、CPU 回载源页和 GPU 目标页的占用。正常完成、取消或失败时，都要等相应在途访问结束后才能解除传输占用。仍被计算或其他请求引用的页不得回收或覆盖。

<a id="kv-07"></a>

**KV-07｜KV 分层缓存传输后端选择**

2026-12-15 用户确认沿用 SGLang 的 `--hicache-io-backend` 参数名，FT 默认 `auto`，可用 `direct` 强制 DMA 拷贝或 `kernel` 强制 GPU 搬运算子。该参数同时控制卸载和回载，选择规则见[传输后端设计](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#io-backend)。

本项验收命令行解析与配置传递。核对省略参数时使用 `auto`、三个合法值原样传递、非法值被拒绝，以及单独指定后端时总开关保持关闭。实际 GPU 搬运路径和性能需独立验证。

<a id="kv-07a"></a>

**KV-07A｜Kernel 批量卸载 KV 页**

2026-12-17 用户确认 [GPU → CPU 搬运方案](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#kernel-offload)采用 Block 级并行、向量化读写和批量搬运，复用 `layer_first` 布局。通过正式入口指定 `kernel`，确认实际执行搬运算子。覆盖单页、连续多页和离散多页，逐层核对 CPU 目标页与 GPU 源页的 K、V 字节一致，未选中的目标页保持不变。调度层合批另见 [KV-15](#kv-15)。

<a id="kv-07b"></a>

**KV-07B｜Kernel 卸载性能对比**

在目标 GPU 上固定页大小、页号映射和卸载字节数，对比 `kernel` 与 `direct` 的卸载延迟、吞吐量及对并发推理的影响。分别测量不同页大小和批量，记录实际搬运路径。根据结果确定线程块分工、向量宽度和[单批任务数及字节数上限](#kv-15c)，不新增调优参数。

<a id="kv-07b1"></a>

**KV-07B1｜固定 16 个区段的双向搬运性能**

2026-12-22 用户补充 C.67127049 的 `test/distributed/results/20261221T133932Z_hicache_io_303bc332/summary.csv`。
4、16、64、256 KiB 各覆盖连续和离散地址，每组对照 Direct、Kernel 和 Auto。24 项全部通过。
每方向预热一次，正式 5 轮，每轮 10 次。已核对双向实际路径、有效带宽、往返中位耗时、P95、CV 及相对 Direct 的加速比。
Kernel 的往返中位耗时在 8 组中均最低。Auto 卸载全部走 Direct，回载有 6 组走 Kernel、2 组走 Direct。
详细数据见[性能对照](../docs/performance/kv_hierarchical_cache.md#transfer-io)和工作簿 Transfer 页。
固定批量微基准与 [KV-07C](#kv-07c) 共用一次复测。真实页、多批量及对并发推理的影响仍归 [KV-07B](#kv-07b)。

<a id="kv-07c"></a>

**KV-07C｜CUDA 双向搬运与边界哨兵**

单卡分别检查 direct、kernel、auto 在四种区段长度和连续、离散地址下的双向搬运。
核对强制后端、主机和设备端内容以及区段间的哨兵。页池覆盖后回载另见 [KV-18C](#kv-18c)。

2026-12-21 用户回传 C.67127049 的总任务日志末段，打印的结果目录为
`test/distributed/results/20261221T133013Z_hicache_io_2a6762c7/`。
同日用户补充提交 `48d052ff` 的报告。总任务和 io 退出码均为 1，24 项均通过子进程退出码检查，
随后在 Python 解析最后一行时触发 JSONDecodeError。原生程序输出多行 JSON，末行只有右花括号。
保留原 FAIL，不能据此认定 GPU 传输出错或通过。修正范围见 [KV-20A2](#kv-20a2)。

同日用户回传修正后的串行复测末段和总退出码 0。脚本等 io 完成并检查退出码为 0 后
才构建和运行 [roundtrip](#kv-18c)。2026-12-22 用户补充的[复测 CSV](#kv-07b1)逐项确认 24 项 PASS，
错误元素数、最大及平均绝对误差均为零。首次失败目录未计作复测证据。

<a id="kv-07d"></a>

**KV-07D｜DMA 连续区段合并（DMA Merged）**

2026-12-22 用户确认采用 DMA 连续区段合并。沿用现有后端选择规则，在 `direct` 路径内合并拷贝，覆盖显式选择和 `auto` 选中 DMA 的情况，不新增命令行参数。
在[卸载组批](#kv-15)或[按层回载组批](#kv-18b)后，按原顺序合并同批、同设备、同层同分量且布局兼容的相邻区段。源和目标地址都须同向连续，合并范围须在两端各自有效的分配范围内。遇到断点就分开提交。

双向验证时，16 个符合条件的 64 KiB 区段应合为 1 次 1 MiB 拷贝。仅一端连续且另一端处处断开时仍应提交 16 次。部分连续时按连续段分别提交。核对总字节数、目标内容和边界哨兵，保留逐对象完成状态、逐层就绪条件及在途页面保护。

<a id="kv-07d1"></a>

**KV-07D1｜DMA 合并前后与 Kernel 的性能对照**

保留 [KV-07B1](#kv-07b1) 的原始结果。按[搬运测试矩阵](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#transfer)，在相同输入、总字节数和计时条件下，分别对照逐段 DMA、合并 DMA 和 Kernel。覆盖卸载和回载、连续与离散地址、GPU 空闲与计算繁忙两种负载。
记录实际后端、输入区段数、实际拷贝或 Kernel 启动次数、延迟中位数、P95、CV 和有效带宽。区分连续区段的收益与无法合并时的额外开销。真实模型并发推理的影响另见 [KV-07B](#kv-07b)。

<a id="kv-07d2"></a>

**KV-07D2｜DMA 区段合并后是否调整 Auto 后端选择策略**

结合 [DMA 连续区段合并](#kv-07d)后的[性能对照](#kv-07d1)，分别讨论卸载和回载是否需要调整 Auto 的选择规则。
重点比较不同地址布局和 GPU 负载下，合并后的实际区段数、区段大小对 DMA 与 Kernel 延迟和有效带宽的影响。讨论结论确定前沿用现有规则。

<a id="kv-08"></a>

**KV-08｜主机内存缓存模式**

2026-12-15 用户确认第一阶段仅支持 `cache`，CPU 内存作为 L2 保留可复用的 KV 副本，无需配置 L3。

本项验收模式配置。开启分层缓存时，省略参数和显式指定 `--hicache-host-memory-mode cache` 均应选择 `cache`。单独指定模式不得开启分层缓存。第一阶段应拒绝 `buffer_only` 并提示需要 L3 支持，其他非法值也应报错。

<a id="kv-09"></a>

**KV-09｜主机内存中转模式**

2026-12-15 用户确认接入 L3 后再支持 `--hicache-host-memory-mode buffer_only`。L3 后端另行选型。

验收时验证未配置 L3 时拒绝中转模式。配置 L3 后，待 KV 写入完成，复用 CPU 中转缓冲区并淘汰 GPU 副本，再用相同前缀请求验证 KV 能从 L3 正确回载，且没有命中本机 L2 副本。

<a id="kv-10"></a>

**KV-10｜KV 分层缓存写入范围**

2026-12-16 用户要求借鉴 vLLM 的 `offload_prompt_only`。FT 采用 `--hicache-write-scope`，默认 `prompt` 仅允许备份本轮输入范围内的完整页，`all` 还允许备份含本轮生成 Token 的完整页。详见[写入范围与分页示例](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#write-scope)。

验收时核对省略参数与显式 `prompt` 等效，拒绝非法值，单独指定范围不会开启分层缓存。固定写入策略，分别用页对齐和未对齐的 Prompt 核对实际写入的页，确保 `prompt` 排除跨界页和纯 Decode 页，`all` 允许两类页按策略写入。

<a id="kv-11"></a>

**KV-11｜CPU KV 缓存布局**

2026-12-16 用户确认沿用 SGLang 的 `--hicache-mem-layout` 参数名，FT 默认且仅支持 `layer_first`。CPU 按层组织 KV，每层内部分页。[传输后端](#kv-07)的选择不改变[缓存布局](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#mem-layout)。

本项验收布局配置。省略参数与显式指定 `layer_first` 时，`auto`、`direct` 和 `kernel` 均应收到同一布局。指定 `page_first`、`page_first_direct` 或其他非法值时应拒绝启动并提示 `layer_first`。单独指定布局不会开启分层缓存。

<a id="kv-12"></a>

**KV-12｜CPU KV 缓存淘汰策略选择**

2026-12-16 用户要求 CPU KV 缓存淘汰策略与 vLLM 对齐。FT 参数命名为 [`--hicache-eviction-policy`](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#eviction-policy)，默认 `lru`，可选 `arc`。该参数只控制 CPU 副本的淘汰，不改变 GPU 淘汰策略和[写入时机](#kv-05)。

验收时核对省略参数与显式 `lru` 等效，指定 `arc` 时选择 ARC，非法值应报错。单独指定该参数不会开启分层缓存。

2026-12-17 用户确认 [ARC 行为](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#cpu-arc)对齐 vLLM 原生 CPU 卸载策略。以 `bf95372c` 为对照，固定缓存容量、请求顺序和保护条件，逐步核对队列顺序、目标值和实际淘汰对象。

<a id="kv-12a"></a>

**KV-12A｜ARC 请求级复用与队列更新**

新分配项进入 T1。仅查询、同一请求重复写入或遇到未完成的副本不晋升。其他请求回载或申请写入时遇到已有有效副本，即使[跳过重复传输](#kv-16a)也记录复用。每个请求对每项最多计一次，请求结束时从尾到头更新 T1、T2。对照 [test_manager.py:2033](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/tests/v1/kv_offload/cpu/test_manager.py#L2033-L2104)。

<a id="kv-12b"></a>

**KV-12B｜ARC 淘汰历史与目标容量**

分别触发 B1、B2 命中，核对写入分配前按队列长度比增减 `p`，保留小数并限制在 `[0, C]`。重试不重复调整，重新分配后移除历史标识并进入 T1。验证 B1、B2 各不超过 `C`，清空缓存后四个队列清空且 `p = 0`。对照 [test_manager.py:2209](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/tests/v1/kv_offload/cpu/test_manager.py#L2209-L2258)。

<a id="kv-12c"></a>

**KV-12C｜ARC 批量淘汰**

覆盖 T1 数量小于、等于和大于 `floor(p)`，相等时优先 T1。跳过在途、被引用及本批受保护项，首选队列无可选项时回退。预选时按剩余数量重判，候选不足时不得部分淘汰。核对成功淘汰才写入对应历史队列，失败写入清理不留下淘汰记录。对照 [test_manager.py:1317](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/tests/v1/kv_offload/cpu/test_manager.py#L1317-L1413)。

<a id="kv-12d"></a>

**KV-12D｜ARC 未结束请求的前缀保留顺序**

核对 T1 按请求最旧项确定先后，选中请求后从尾部开始淘汰。覆盖多个未结束请求共享前缀、分支尾页受保护，以及请求结束或缓存重置后清理关联。对照 [test_manager.py:2527](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/tests/v1/kv_offload/cpu/test_manager.py#L2527-L2567) 和 [test_manager.py:2715](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/tests/v1/kv_offload/cpu/test_manager.py#L2715-L2834)。

## 分布式 Decode KV 前缀缓存

2026-12-16 用户确认对齐 vLLM 和 SGLang 的多轮前缀复用能力。保留现有 Prompt KV 复用，并将上一轮 Decode 已计算的有效 KV 纳入本地 GPU 前缀缓存。下一轮输入包含相同的历史 Token 前缀时，Prefill 可跳过已命中的生成内容。该功能独立于 [CPU 卸载范围](#kv-10)和 [PD 多轮回传](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#pd-handoff)。

各路径分别用两轮请求验收。第二轮原样追加上轮回答和新问题，确保有足够的已计算生成 Token 可供复用。核对实际复用长度超过首轮 Prompt 长度，且不超过已计算的有效 KV 长度。修改历史回答中的一个 Token 后，复用范围不得越过首个差异。两组输出均与关闭前缀缓存的同输入结果比对。

<a id="kv-13a"></a>

**KV-13A｜Dense TP**

覆盖 Prompt 与 Decode 共同填满的页和纯 Decode 完整页。各 Rank 按共同可用的完整前缀恢复，排除未满页和仅采样、尚未计算 KV 的 Token。

<a id="kv-13b"></a>

**KV-13B｜普通 DP**

将下一轮请求送到原副本，验证命中上一轮生成内容。切换到没有该历史的副本时，核对其只复用本地有效前缀，缺失部分重新计算。

<a id="kv-13c"></a>

**KV-13C｜Attention DP/EP**

在现有分页前缀索引中登记有效的生成部分。让不同 Attention 副本处理不同历史，分别核对下一轮命中长度和输出，避免不同副本之间误用 KV。

## 线性注意力快照与分层卸载

<a id="kv-14"></a>

**KV-14｜按 Token 配置前缀快照间隔**

2026-12-17 用户确认新增 [`--prefix-cache-snapshot-interval-tokens N`](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#snapshot-interval)，按 Token 设定快照生成间隔，独立控制生成和卸载。通过正式入口核对正整数传递、混合模型按最终页长校验、同时显式指定页数与 Token 数时报错。省略新参数时沿用既有页数配置。指定间隔不自动开启分层缓存。

<a id="kv-14a"></a>

**KV-14A｜按指定位置生成快照**

设间隔为 256，分别检查 255、256、257 个已计算 Token 和单次跨多个间隔的 Prefill。覆盖命中前缀后续算、切换到 Decode 的情况。对照在对应位置单独停止的计算结果，核对每个快照中各线性层的递归状态和卷积历史（如有）。

<a id="kv-14b"></a>

**KV-14B｜快照生成与卸载入队解耦**

固定间隔 256、输入 600 个 Token、再计算 200 个 Decode Token。切换写入范围和三种策略时，快照位置均为 256、512、768。核对 `prompt` 排除第三份，`all` 允许第三份，分别在首次缓存、复用达标或淘汰时入队。检查延迟入队时原状态未被后续计算覆盖，已有副本和在途任务不重复写入。

<a id="kv-15"></a>

**KV-15｜KV 页与快照自动合批卸载**

2026-12-17 用户确认由框架[自动合批](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#batch-transfer)，第一阶段不新增合批参数。每轮 Forward 后，各 Rank 独立收集就绪任务。同优先级、同设备、同传输方向、同搬运后端且布局兼容的任务可跨请求合批。紧急任务就绪即可触发调度，与普通任务分批，提交顺序遵循 [KV-15D](#kv-15d)。

核对空队列跳过、同轮跨请求合批、单项与尾批不跨轮等待、不兼容任务分开提交。按设计示例检查 6 页合为 1 批、3 个区段，仅将 B 的目标页改为不连续时应为 1 批、4 个区段。交换源端和目标端的连续条件复验。分别检查 DMA 与 Kernel 的实际提交、各副本内容及前缀标识。失败或取消时，未完成副本不可命中，源和目标在访问结束后才可复用。

<a id="kv-15a"></a>

**KV-15A｜卸载队列优先级与写入策略解耦**

2026-12-17 用户确认[卸载优先级](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#offload-queue)按 GPU 页面回收是否等待该任务判断。分别用三种写入策略验证相同回收条件下的优先级一致。写回无回收等待时按普通任务处理，直写和选择性直写也可因回收等待提升优先级。

请求 A、B、C 的同级就绪任务依次入队，连续紧急批次计数从 0 开始。申请 5 页、空闲 3 页、无可立即回收页时，若仅 C 能在卸载后释放 2 页，应将 C 的两个兼容任务合为紧急批先提交，再按 FIFO 处理 A、B。若另有 2 页可立即回收，则无缺口，C 保持普通优先级。若 A 已提交，保持原传输。结合 [KV-16A](#kv-16a) 核对重复通知只更新原任务，任务数和传输字节数不增加，传输结束前源页仍受保护。

<a id="kv-15b"></a>

**KV-15B｜卸载队列满载调度**

按 Rank 核对普通任务占满可用位置时仍可接收紧急任务，达到总容量上限时先提交已就绪任务。验证紧急任务不跨轮等待凑批，队列长度不越界，任务不丢失，已有任务提升优先级无需额外队列位置。

<a id="kv-15c"></a>

**KV-15C｜卸载批次的任务数与字节数上限**

分别构造任务数先达上限、字节数先达上限和两者同时达上限的输入。核对恰好达到上限时提交，下一项会超限时先提交当前批，剩余任务当轮继续处理。拆批前后逐对象检查无重复、无遗漏、传输总字节数一致。上限取值见 [KV-07B](#kv-07b) 的性能测试安排，队列总容量另见 [KV-15B](#kv-15b)。

<a id="kv-15d"></a>

**KV-15D｜卸载队列防饥饿机制**

2026-12-21 用户确认采用[连续紧急批次上限](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#offload-fairness)。每个 Rank 独立计数，连续成功提交 `N` 个紧急批次后，下一批优先提交可用的普通任务，成功提交普通批次后清零。普通任务暂不可提交时继续处理紧急任务，计数保持在上限，待普通任务可提交后优先处理一批。

按 [OQ-05A 至 OQ-07F](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#offload-fairness-cases) 的 13 个功能场景逐批核对提交顺序与计数变化。用 `N = 4` 验证同级 FIFO、达到上限后的选择、跨 Forward 保留计数及各 Rank 互不干扰。仅对成功提交的非空批次更新计数，提交前取消、提交失败或异步完成均不改变计数。核对无任务丢失、无重复提交。

<a id="kv-15e"></a>

**KV-15E｜连续紧急批次上限性能对照**

2026-12-21 用户确认卸载队列防饥饿机制仅做[功能测试](#kv-15d)，取消原定的上限性能对照和端到端复核，不为该机制单独安排压力和稳定性测试。

<a id="kv-16"></a>

**KV-16｜CPU 副本的前缀识别**

2026-12-17 用户确认复用 FT 前缀树匹配规则，新增 [CPU 副本状态管理](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#write-dedup)，不新增命令行参数。核对同一前缀更换 GPU 页号后仍能识别有效副本。当前页 Token 相同但历史或位置起点不同、同一物理页被新内容覆盖、同一前缀下 KV 页与快照并存时，均不得误去重。

<a id="kv-16a"></a>

**KV-16A｜CPU 副本并发写入去重**

三种写入策略分别触发同一对象的并发备份。核对只有一个请求能将 `ABSENT` 原子切换为 `QUEUED`。在 `QUEUED`、`WRITING` 和 `VALID` 阶段重复触发均不新增任务或传输字节。仅在该对象的全部拷贝成功后允许 CPU 命中。

<a id="kv-16b"></a>

**KV-16B｜CPU 副本失效与重试**

核对入队失败时撤销占用，传输失败或任务取消时未完成的副本不可命中，且在途访问结束前不能重新写入。清理完成或有效副本被 CPU 淘汰后，状态恢复为 `ABSENT`，再次满足写入条件时可重新备份。

## KV 分层缓存回载

范围为[本实例 CPU → GPU 回载](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-flow)。跨实例交接另见 [KV-06A](#kv-06a) 和 [KV-06B](#kv-06b)。

<a id="kv-17"></a>

**KV-17｜按需回载与连续前缀匹配**

以 5 页 Full KV 为例，GPU 命中前 2 页、CPU 可补第 3、4 页时，最长可恢复位置为第 4 页末。若[回载决策](#kv-19e)选择全部回载，只搬这两页并计算第 5 页。移除 CPU 第 3 页后，应从第 3 页开始重算。覆盖 GPU 全命中、仅 CPU 命中、两级均未命中、CPU 尚未写完及抢占后重新匹配。正常连续 Decode 不应反复回载。

<a id="kv-17a"></a>

**KV-17A｜混合模型共同恢复位置**

Full KV 覆盖 768 个 Token、各线性层最近的共同快照在 512 时，核对最长可恢复位置为 512。分别移除该位置的窗口内页、窗口外旧页、一个线性层的快照或一个协作 Rank 的必要分片，验证只有缺少必需数据时才退回更早的共同位置。无共同位置时从头计算。

<a id="kv-17b"></a>

**KV-17B｜回载时的 GPU 空间分配**

分别覆盖空闲空间充足、可立即回收、依赖加急卸载和暂时无空间的场景。等待期间淘汰候选 CPU 副本，再次调度须重新匹配。核对已复用页受保护，未成功准入的请求不遗留临时占用。

<a id="kv-18"></a>

**KV-18｜回载队列调度**

在同一 Rank 交错加入不同层和不同请求的任务，核对即将读取的层优先，同层就绪任务保持 FIFO。队列满时先提交就绪任务，检查无越界、无丢失，其他 Rank 的队列独立。

<a id="kv-18a"></a>

**KV-18A｜并发回载去重**

两个请求同时命中相同只读前缀且能共用 GPU 目标时，核对同一对象只提交一份任务，两者都能看到完成结果。目标不兼容时分别搬运。让两个请求从同一快照继续不同输入，确认各自更新的线性状态互不覆盖。

<a id="kv-18b"></a>

**KV-18B｜按层合批回载**

核对同层兼容任务跨请求合批，不同层分批。分别打断 CPU 源地址和 GPU 目标地址的连续性，检查区段边界。触发内部任务数或字节数上限时，核对拆批前后映射、字节总量一致，单项和尾批不跨轮等待。

<a id="kv-18c"></a>

**KV-18C｜CPU → GPU 数据回载正确性**

2026-12-21 用户回传 C.67127049 的 `test/distributed/results/20261221T134337Z_hicache_roundtrip_33f306b0/`，
9/9 PASS，复测总退出码 0。三种写入策略分别配合 `direct`、`kernel` 和 `auto`。
每项覆盖两层 K/V 各一页，物理页被覆盖后重新加载，核对 131072 字节、发布边界及引用释放。
连续与离散区段的实际搬运路径见 [KV-07C](#kv-07c)，此轮不据 auto 配置推断选中的后端。

2026-12-22 用户回传[第十三轮重试](#kv-19e1)的 `roundtrip/` 组 9/9 PASS，覆盖原有三种写入和三种搬运组合，计入本轮 60 个功能用例。

<a id="kv-18c1"></a>

**KV-18C1｜再次淘汰后复用同一 CPU 副本**

核对首次回载后 CPU 源仍为有效副本。GPU 再次回收后，确认未新增备份即可从同一副本恢复，
核对两次恢复的字节内容及引用释放。

2026-12-22 [第一批补测](#kv-20b2)中，两次均先覆盖每个 K/V 分量的 3 个物理页，再从原 CPU 副本恢复 384 Token。核对每个副本序号、两次恢复的字节、卸载字节计数和清理后的页池占用。

<a id="kv-18c2"></a>

**KV-18C2｜混合模型状态回载内容**

分别走 `direct`、`kernel` 和 `auto`，记录实际后端，逐层对照连续和离散区段的递归状态及卷积历史。

<a id="kv-19"></a>

**KV-19｜逐层同步与完整对象发布**

延迟第 3 层最后一个回载区段，核对前两层可先算，第 3 层只在所有依赖成功后读取。并发查询时，完整对象发布前不得当作 GPU 命中。对照全量就绪后计算的结果，确认逐层等待未改变推理输出。

<a id="kv-19a"></a>

**KV-19A｜单层回载失败的局部重试**

2026-12-22 用户回传的 [TP2 试验](#kv-20h4a)验证了第 3 层单页 K 分量重试地址、次数及最终输出，未采集逐层计算执行次数。

在第 1、2 层已算完、第 4 层数据已就绪时，让第 3 层一页发生可定位、可恢复的拷贝失败。按 [EX-03、EX-04](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#exceptions) 核对仅重传该页，最多追加 1 次局部重试。等待新事件成功后从第 3 层继续，不重算前两层或重传第 4 层。对快照分量和共享页分别复验，检查共享任务没有重复重试。

<a id="kv-19b"></a>

**KV-19B｜回载无法局部恢复时的处理**

2026-12-22 用户回传的 [TP2 试验](#kv-20h4b)覆盖进程执行器在同一分量重试耗尽后的错误上报和进程回收。

覆盖失败范围不明、局部重试仍失败及设备无法继续执行。核对无效对象不可命中，相关访问结束后清理占用。可继续执行时从有效前缀重新调度或重算，不能反复提交同一失败传输。不可恢复时应明确报错。

<a id="kv-19b1"></a>

**KV-19B1｜多进程 TP 回载重试失败后整组回退重算**

2026-12-23 用户提出讨论多进程 TP 的回退方案。[DT-02 连续两次提交失败](#kv-20h4b)已验证整组报错、无 Token 输出及进程回收，未覆盖回退后完成原请求。

单个 Rank 的同一分量首次回载和一次局部重试均失败后，结合[回载失败处理规则](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-protection)讨论两个问题。

1. 如何判断设备和组内通信仍可用，哪些故障必须整组上报？
2. 可继续执行时，各 Rank 如何同步故障、等在途访问结束后清理无效目标，并绕过失败的回载路径，从共同有效前缀重算剩余 Token？没有共同有效前缀时，整组从头重算。

回退场景按 [EX-04](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#exceptions) 核对各 Rank 的恢复位置一致、失败数据未被使用、原请求完成且生成结果通过同模式无缓存基准对照。

<a id="kv-19c"></a>

**KV-19C｜回载期间的引用保护与取消**

在排队、传输、单层就绪时分别取消请求，核对 CPU 源、GPU 目标和已复用页的引用。共享任务取消一个依赖方后，其余请求仍可正常完成。最后一个依赖方离开后，仍须等在途读写结束才可复用目标空间。

2026-12-22 [TP2 取消对照](#kv-20h5)覆盖单个请求在首批提交后、前两层确认后发出取消。
该轮只确认这两个时点的引用及最终清理。随后[主机队列](#kv-20b1)验证一个依赖方退出后其他依赖方仍能完成。[单卡补测](#kv-20b2)在首个设备完成事件未就绪时发出取消，核对停止后续提交、拒绝发布和目标页回收。该事件证明仍有未完成依赖，无法确认当时硬件 DMA 是否已开始。

<a id="kv-19d"></a>

**KV-19D｜逐层回载与计算重叠性能**

固定输入、命中范围和搬运后端，对比全部回载后再计算与逐层等待。通过正式推理路径记录回载流、计算流时间线和 TTFT，分别报告实际重叠情况和端到端收益。

<a id="kv-19d1"></a>

**KV-19D1**　2026-12-22 第三批在 C.67127049 的 GPU 0 执行。基线 `15ebff0f` 加隔离测试程序。首轮 `20261222T134355Z_kv_overlap_684ebb4e`，PID 169032。无缓存基准和两项计时通过，Nsight 未生成两个时间线数据库，保留原报错和退出码 1。两组计时均在采集关闭时执行，未重复测量。[工作负载与原始结果](../docs/performance/kv_hierarchical_cache.md#kv-overlap)。

<a id="kv-19d2"></a>

**KV-19D2**　两项采集失败共用一次修复。13:44:55 UTC 开始排查，改用 CUPTI 直接记录目标 Prefill 的设备活动。补测 `20261222T134752Z_kv_cupti_1972b16c`，PID 170944，13:48:50 已输出 3/3 PASS，最终退出码 0。含 1 个重复基准。逐层组实际重叠量限于这一条时间线，不能用它解释全部 TTFT 差异。

<a id="kv-19e"></a>

**KV-19E｜CPU 命中后回载与重算的选择**

2026-12-18 用户确认 FT 采用[动态回载策略](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-decision)。用当前批次剩余计算时间和有效带宽估算下一批能提前回载的量，再比较全部回载、部分回载和直接重算的预计首 Token 延迟。

按[回载决策用例](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#reload-decision)核对选择结果、完整页与快照边界、各 Rank 的共同恢复位置和标定不足时的行为。确认 GPU 已复用的部分没有重复搬运，需重算的历史计入 Prefill 预算。分别记录 CPU 可补齐量与实际复用量。

<a id="kv-19e1"></a>

**KV-19E1｜CPU 决策与标定回归**

2026-12-22 用户回传第十三轮 `test/distributed/results/20261222T025219Z_kv_rd_3b0b4090/`，PID 43195。
服务器从 `48d052ff` 更新到 `10c97d4a` 时，Git 检测到两个本地脚本有未提交的修改，合并中止，退出码 1。
CPU 和 [GPU 检查](#kv-19e2)均未执行，本次不计入用例结果。

同日用户回传重试 `test/distributed/results/20261222T025426Z_kv_rd_retry_479c2d26/`，PID 44006。
保留服务器两份脚本的本地修改后，快进到 `10c97d4a73639d664b46d148c345d2f9d6553238`。增量构建目录检查和 GPU 回放目标。
`cpu/` 48/48、`decisions/` 3/3、`roundtrip/` 9/9，共 60/60 PASS，总退出码 0。该轮为功能检查，未执行 Qwen3 模型生成。
8192 Token 的两个构造场景分别选择回载 6144 和 8192，重算 2048 和 0。提前量为 500 Token 时恢复 384，其余 7808 重算。

[C++ 目录](../src/hicache_store.cpp#L191)以同一缓存从首次提交至在途归零为一个样本。物理提交只统计一次有效字节，失败区间不更新速率。
[采样检查](../test/distributed/hicache_store_check.cpp#L227)核对共享等待、失败后重新标定和关闭指标。
[边界检查](../test/distributed/hicache_store_check.cpp#L290)核对 8192 Token 中恢复 6144 或 8192、GPU 已有 256 后再补 0 或 128、提前量 500 向下对齐至 384。原 40 例证据只覆盖当时的用例集。

<a id="kv-19e2"></a>

**KV-19E2｜GPU 分页回载范围**

Python [独立入口](../test/distributed/run_hicache_roundtrip.py#L27)调用 [C++ 物理页用例](../test/distributed/hicache_replay.cpp#L53)，使用 CUDA C++ 真实搬运和构造的计算耗时，不强制改写选择。核对 512、384、128 三个恢复位置、未发布区域、引用与字节计数。无模型生成或吞吐结论。

2026-12-22 用户回传[第十三轮重试](#kv-19e1)结果。三例 GPU 均已有 128 Token、CPU 均能补 384 Token。全量、部分、重算分别实际复用 384、256、0 Token，恢复到 512、384、128，均通过[已标定选择与实际搬运检查](../test/distributed/hicache_replay.cpp#L176)。

<a id="kv-19e3"></a>

**KV-19E3｜Qwen3 进程正式实现的单卡决策**

2026-12-22 用户回传第十四轮 `test/distributed/results/20261222T030504Z_kv_formal_9cc91089/`，PID 47953，版本 `10c97d4a`。
脚本在不存在的 `/home/project/weaveinfer-env` 下查找 Transformers，命令退出码 1，尚未编译或运行模型。该结果不能判断当前 Python 是否已经具备分词器依赖。重试先离线加载本地分词器，保留原失败目录。

[Qwen3 进程](../src/distributed/qwen3_layer.cu#L420)排除已复用前缀的后缀计时，独立的 128 Token 完整输入仍可采样。与第七、十轮按固定长度过滤的诊断副本有差异。
两种速率各累计五个有效样本才启用估时。按每种输入的 35 个正式 CPU 命中记录[成本选择和未标定回退](../src/hicache_paged.cpp#L184)的次数，逐次核对匹配量、全量回载、实际复用、输出和退出码。只凭全量回载次数不能判定估时已生效。

同日用户回传第十四轮重试 `test/distributed/results/20261222T031538Z_kv_formal_retry_5b36d4fe/`，PID 51701，版本 `10c97d4a73639d664b46d148c345d2f9d6553238`。服务器重新编译并链接正式 worker，生成器构建成功。513 和 1920 Token 组各 5/5 PASS，总退出码 0。
两组 E3 均为 35 次正式 CPU 命中，31 次按估时选择、4 次默认回载。两组都没有部分回载或重算，分别复用 17920、62720 Token。E2 同量复用，强制重算各 35 次，复用为 0。生成比对通过，终端未列出逐条接受等级。见[性能对照](#kv-19g12)。

<a id="kv-19e4"></a>

**KV-19E4｜正式实现多配置决策复验**

沿用第十四轮输入与五种策略。TP1 Graph、TP2 和 TP4 的 Eager 与 Graph 各覆盖两种长度。按 Rank 保留各自 35 次 CPU 命中的匹配、决策、标定状态和实际复用量，跨 Rank 核对同一请求的共同恢复位置。逻辑请求按 Rank 0 计数，区分本地候选与最终恢复。第八轮独立程序结果另存。

<a id="kv-19e4a"></a>

**KV-19E4A｜TP1 Graph 两种输入**

2026-12-22 用户回传第十五轮 `test/distributed/results/20261222T033141Z_kv_tp_formal_56e7feef/` 的 `1G/513` 和 `1G/1920` 两份汇总，顶层状态均为 PASS，每组五种策略。该任务随后在 TP2 Eager 513 Token 组退出，总退出码 1。

<a id="kv-19e4b"></a>

**KV-19E4B｜TP2 Eager 513 Token**

第十五轮初次执行时，五种策略均在计时前的生成校验阶段失败。关闭前缀缓存和分层缓存的 E0 在进程 AllReduce 报错，其余四组在 Qwen3 层报错，均为 Rank 0 报告 NCCL `unhandled cuda error`。本次失败没有有效的动态决策或性能样本。

2026-12-22 用户回传复测 `test/distributed/results/20261222T034610Z_kv_nccl_694e9498/`，PID 63465，提交 `10c97d4a`。原环境下 worker 解析到系统库 `/lib/x86_64-linux-gnu/libnccl.so.2`，软件包版本 `2.28.3-1+cuda13.0`。校验并解压已有的 CUDA 12 版安装包后，两个 Rank 的日志均显示 NCCL `2.28.3+cuda12.9`，5/5 PASS，退出码 0。

E2 和 E3 各全量回载 35 次、复用 17920 Token。E3 按估时选择 31 次、默认选择 4 次。强制重算组重算 35 次、复用 0 Token。E3 和强制重算的命中 TTFT 中位数分别为 21.128 和 99.281 ms。复测开启 NCCL INFO 日志，E3 吞吐 CV 为 7.062%，本次用于功能验收。

<a id="kv-19e4c"></a>

**KV-19E4C｜第十五轮正式多卡决策续跑**

2026-12-22 用户回传 `test/distributed/results/20261222T060436Z_kv_tp_resume_90ef0a7f/`，PID 1209，正式版本 `10c97d4a73639d664b46d148c345d2f9d6553238`。沿用 [TP2 Eager 513 复测](#kv-19e4b)的 CUDA 12 版 NCCL。TP2 Eager 1920、TP2 Graph 513 和 1920、TP4 Eager 和 Graph 各两种长度均为 5/5 PASS，续跑退出码 0。

七组 E3 各 31 次估时、4 次默认，均全量回载。513 Token 每组实际复用 17920 Token，1920 Token 每组实际复用 62720 Token。各组 E2 复用量与 E3 相同，强制重算各 35 次且复用 0 Token。续跑汇总读取首次运行两组、复测一组、续跑七组的独立报告，逐组核对完整性与五种策略，去重共 50/50 PASS。首次 TP2 失败保留，不重复计入用例。未回传逐请求准确性接受等级。

<a id="kv-19f"></a>

**KV-19F｜跨批次预取与共享传输预算**

当前批次执行期间，为下一批已取得目标空间的请求提交[预取任务](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-batch)。核对同一链路的在途字节、共享前缀和新增传输只各计一次。当前批次依赖的回载优先。下一批开始时复用已完成和在途的任务，改批、取消或重新准入时复核依赖和保护引用。

<a id="kv-19g"></a>

**KV-19G｜动态回载策略性能对照**

以 8192 个输入 Token 中 CPU 命中 8064 个、剩余 128 个需计算为例，按[服务器性能对照](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#reload-benchmark)比较动态选择、全部回载和直接重算。结合 [KV-19D](#kv-19d) 区分传输总耗时和计算实际等待时间，核对预测误差与实测 TTFT，记录有效带宽、GPU 页回收等待和不同负载下的收益或退化。

2026-12-22 本阶段以第十七轮收尾，不再追加动态回载轮次。第十四至十七轮使用正式实现 `10c97d4a`，16 组共 80 个用例。每组 E3 的 35 次正式 CPU 命中均全量回载，按逻辑请求合计 496 次依据估时、64 次使用默认选择，复用 680960 Token。相对同组强制重算，命中 TTFT 中位数降低 39.178% 至 87.692%。相对最长回载 E2，E3 吞吐在 5 组较高、11 组较低。详见[正式验证汇总](../docs/performance/kv_hierarchical_cache.md#reload-final)。

第十四至十七轮的串行负载没有触发动态部分回载或重算。另测的 512 Token 命中场景见 [KV-19H1](#kv-19h1) 和 [KV-19H2](#kv-19h2)。两条分支的物理恢复边界见[第十三轮构造用例](#kv-19e2)。8192 Token 与存在提前计算窗口的负载不计入本阶段验收。

<a id="kv-19g1"></a>

**KV-19G1｜Qwen3-1.7B 短前缀动态回载决策核查**

2026-12-21 用户回传 [KV-20E](#kv-20e) 六组数据。按各组第四个请求的五轮 TTFT 中位数，
E1 仅使用 GPU 前缀缓存，E2 强制恢复最长前缀，E3 动态选择，重算组保留 CPU 备份。

| 配置 | E1（ms） | E2（ms） | E3（ms） | 重算（ms） |
| --- | ---: | ---: | ---: | ---: |
| TP1 Eager | 165.371 | 20.176 | 159.202 | 163.725 |
| TP1 Graph | 163.207 | 20.465 | 160.561 | 161.248 |
| TP2 Eager | 109.205 | 21.179 | 100.558 | 106.574 |
| TP2 Graph | 106.749 | 18.387 | 95.475 | 97.989 |
| TP4 Eager | 89.206 | 21.862 | 63.370 | 71.265 |
| TP4 Graph | 66.633 | 21.753 | 71.891 | 70.246 |

六组中 E2 每组累计回载 336.000 MiB、复用 3072 Token，E3 每组累计回载 56.000 MiB、复用
512 Token，重算组均为零。各组 E3 整体吞吐均低于同配置 E1。随后用户补充六组 14 个 Rank 的记录。
每个 Rank 均匹配 3072 Token，预热第 4 个请求复用 512 Token，全量回载 1 次、部分回载 0 次、
重算 5 次。各 Rank 本地选择一致，排除了仅因个别 Rank 限制共同恢复长度而放弃复用的解释。

第四轮用户回传 `test/distributed/results/20261221T141249Z_hicache_e2e_58b7730d/`，PID 34841，
TP1 Eager，五轮各连续回放三遍，5/5 PASS，总退出码 0。含预热时 E2、E3 与重算组各匹配
18432 Token。扣除预热一次 512 Token 命中后，35 次正式决策中 E2 全量回载 35 次，复用 17920 Token，
E3 重算 35 次，复用 0 Token。E2 吞吐 51.919 tok/s，E3 为 33.169 tok/s，E1 为 34.655 tok/s。
各请求位置时延和累计等待见[连续回放结果](../docs/performance/kv_hierarchical_cache.md#tp1-continuous)。

<a id="kv-19g2"></a>

**KV-19G2｜Qwen3 动态回载成本估算偏差定位**

2026-12-21 由 [KV-19G1](#kv-19g1) 发现动态决策持续放弃有效 CPU 前缀。
第五轮基线从 [48d052ff · hicache_store.cpp:633](https://github.com/moguizhizi/WeaveInfer/blob/48d052ff217c6e0aff5e625b35081f2456dac395/src/hicache_store.cpp#L633) 开始计时，
在 [48d052ff · hicache_store.cpp:678](https://github.com/moguizhizi/WeaveInfer/blob/48d052ff217c6e0aff5e625b35081f2456dac395/src/hicache_store.cpp#L678) 确认完成后按分量更新带宽。
提交与逐层等待之间的排队和计算可能降低估算带宽。连续重算期间没有新的回载样本来校正该估计。
第五轮[估时采集](#kv-19g2a)显示预热后首次正式命中即放弃回载。

2026-12-21 用户回传 C.67127049 第六轮 `test/distributed/results/20261221T144951Z_kv_span_c63668e9/`，
PID 48164，5/5 PASS，总退出码 0。C++ 独立副本改用从首批提交到在途归零的主机跨度及整组字节数更新带宽，
保留分量计数门槛、Prefill 估算和动态选择逻辑。Python 核对两轮 35 次正式命中的请求位置、
匹配 Token 数与候选字节数相同，均有有效预测，排除了样本不足时默认回载的影响。

E3 首次正式命中的预计回载从 488.178 ms 降至 13.818 ms，预计重算分别为 194.197 ms、193.192 ms。
正式全量回载从 0 次增至 35 次，实际复用从 0 增至 17920 Token。命中请求 TTFT 中位数从
161.334 ms 降至 20.310 ms。第六轮 E3 预计回载、主机跨度、实际等待中位数分别为
7.525 ms、7.400 ms 和 3.592 ms。原负载下按分量采样足以解释持续重算，不能据此区分排队、
计算和实际搬运各自的贡献。详见[单卡诊断对照](../docs/performance/kv_hierarchical_cache.md#tp1-cost)。

<a id="kv-19g2a"></a>

**KV-19G2A｜TP1 Eager 回载估时与等待采集**

2026-12-21 用户回传 C.67127049 的 `test/distributed/results/20261221T144322Z_kv_cost_d0587894/`，
PID 45742，5/5 PASS，总退出码 0。C++ 诊断副本采集主机计时与估算值，Python 在每个请求结束后取计数差。
Qwen3-1.7B 单卡 Eager，沿用第四轮负载。以下均为诊断数据。

E3 预热回载 56 批，从各批提交到确认的耗时合计 439.817 ms，首批提交到最后确认跨度
14.474 ms，逐层等待合计 1.345 ms。跨度包含排队和计算，不能作为设备侧纯传输时间。
首次正式命中预计回载 488.178 ms、重算 194.197 ms。35 次正式命中全部重算，预计回载与重算
中位数为 488.178 ms 和 194.148 ms，估算带宽中位数 0.120 GB/s，在途字节最大值为 0。
E2 正式命中 35 次均全量回载，主机跨度中位数 7.567 ms，等待中位数 3.583 ms。
正式命中请求 TTFT 中位数分别为 E2 20.077 ms、E3 161.334 ms、保留备份重算 162.114 ms。
E3 正式阶段没有实际回载样本，不能用其零等待衡量回载成本。

<a id="kv-19g3"></a>

**KV-19G3｜Qwen3 重算估时偏差定位**

2026-12-21 第六轮 E3 预计重算 512 Token 的中位数为 637.351 ms，强制重算组计算 513 Token 的
Prefill 中位数为 153.236 ms。两者用于判断偏差方向，不直接计算加速比。
[qwen3_layer.cu:403](../src/distributed/qwen3_layer.cu#L403) 扣除复用量，
[48d052ff · qwen3_layer.cu:418](https://github.com/moguizhizi/WeaveInfer/blob/48d052ff217c6e0aff5e625b35081f2456dac395/src/distributed/qwen3_layer.cu#L418) 上报实际计算量与耗时，
[48d052ff · hicache_store.cpp:714](https://github.com/moguizhizi/WeaveInfer/blob/48d052ff217c6e0aff5e625b35081f2456dac395/src/hicache_store.cpp#L714) 按请求更新同一份 Prefill 速率。

2026-12-21 用户回传 C.67127049 第七轮 `test/distributed/results/20261221T150435Z_kv_prefill_f2d48523/`，
PID 53490，5/5 PASS，总退出码 0。独立 C++ 副本保留整组回载采样与实际计时，仅在更新 Prefill
速率时跳过单 Token 样本。Python 核对两轮 E3 的 35 次正式命中位置与候选量一致，估时均有效。
第七轮 E3 正式命中时排除单 Token 样本 35 次，估算速率中位数从 803.000 升至 3200.000 tok/s，
预计重算中位数降至 159.974 ms，同轮强制重算组 Prefill 中位数为 154.648 ms。
两轮均复用 17920 Token，命中请求 TTFT 中位数分别为 20.310 和 20.339 ms。
本负载下，单 Token 样本会显著拉低长前缀的速率估计。将其排除未改变决策，不能推断其他长度也应采用同一规则。

<a id="kv-19g4"></a>

**KV-19G4｜Qwen3 诊断副本跨配置复验**

2026-12-21 用户回传 C.67127049 第八轮 `test/distributed/results/20261221T151328Z_kv_tp_dc62a5b1/`，
PID 56757。复用第七轮独立程序，补测 TP1 Graph 和 TP2、TP4 各自的 Eager、Decode Graph。
每种配置独立运行 E0、E1、E2、E3 和保留备份重算。五组共 25/25 PASS，总退出码 0。
未回传逐请求接受等级。扣除预热，E3 的 13 条 Rank 记录各有 35 次有效估时、35 次全量回载、
0 次部分回载、0 次重算、17920 个实际复用 Token、35 次整组采样和 35 次排除单 Token 样本。
按配置去重共 175 次正式 CPU 命中。吞吐与命中请求 TTFT 见[第八轮对照](../docs/performance/kv_hierarchical_cache.md#tp-cost)。
该结果限独立副本、513 Token 和串行回放。正式代码未改动。

<a id="kv-19g5"></a>

**KV-19G5｜1792 Token 前缀与 128 Token 新输入的回载对照**

2026-12-22 用户回传 C.67127049 第九轮 `test/distributed/results/20261222T005613Z_kv_1920_9da5d26d/`，
PID 1318，5/5 PASS，总退出码 0。沿用第七轮独立程序，TP1 Eager，1920 个输入 Token、8 个输出 Token，
页长 128，GPU 页池 2048 Token。每组正式测量 5 轮，每轮 12 个请求。生成对照未回传逐请求接受等级。

E2 和 E3 的 35 次正式 CPU 命中均复用 14 页，每次复用 1792 Token，累计 62720 Token。
E3 吞吐 26.218 tok/s，E1 为 16.226 tok/s。E3 命中 TTFT 中位数和 P95 为 84.308、96.106 ms，
强制重算组为 468.996、480.336 ms。E3 预计回载、主机跨度和逐层等待的中位数分别为
61.339、61.087 和 11.357 ms。详见[第九轮对照](../docs/performance/kv_hierarchical_cache.md#tp1-1920)。
[qwen3_limits.h:8](../include/distributed/qwen3_limits.h#L8) 的单请求上限为 2048 Token，
[qwen3_generation.cpp:85](../src/distributed/qwen3_generation.cpp#L85) 计入输出所需容量。本轮不覆盖 [KV-19G](#kv-19g) 的 8192 Token 目标。

<a id="kv-19g6"></a>

**KV-19G6｜128 Token 后缀对重算估时的影响**

第九轮 E3 预计重算 1792 Token 的中位数为 693.029 ms。强制重算组计算全部 1920 Token 的 Prefill
中位数为 450.431 ms。两者范围不同，不能直接作为预测误差。全量回载后只计算 128 Token，
[48d052ff · qwen3_layer.cu:418](https://github.com/moguizhizi/WeaveInfer/blob/48d052ff217c6e0aff5e625b35081f2456dac395/src/distributed/qwen3_layer.cu#L418) 采集的耗时还可能包含逐层等待。
[离线复核](#kv-19g6a)确认相邻命中时速率下降。

2026-12-22 用户回传 C.67127049 第十轮 `test/distributed/results/20261222T011847Z_kv_skip128_599bb746/`，
PID 9409，5/5 PASS，总退出码 0。C++ 独立副本保留第九轮的整组采样和单 Token 排除规则，
仅从速率更新中排除 128 Token 样本，仍执行推理和计时。Python 按请求序号核对两轮 E3 的 35 次正式命中。
第十轮均有有效估时，每次实际复用 1792 Token 并排除 128 Token 样本，累计复用 62720 Token。

同轮 20 对相邻命中中，速率下降从 20 对变为 0 对，预计重算耗时增量中位数从 33.270 ms 变为 0.000 ms。
预计重算中位数从 693.029 ms 降至 425.772 ms，预计回载从 61.339 ms 降至 60.072 ms。
同轮强制重算组计算 1920 Token 的 Prefill 中位数为 450.718 ms，不能直接验证 1792 Token 预测精度。
该排除规则仅用于诊断，未合入正式实现。见[第十轮对照](../docs/performance/kv_hierarchical_cache.md#tp1-skip128)。

<a id="kv-19g6a"></a>

**KV-19G6A｜第九轮相邻请求速率更新与配对延迟复核**

2026-12-22 用户在服务器上复核 [KV-19G5](#kv-19g5) 已有记录。E3 与强制重算各取 35 个相同序号的正式命中，
配对 TTFT 节省中位数 384.375 ms。E3 逐请求回载预测与主机跨度的绝对差中位数为 0.387 ms。
按实际计算量和 Prefill 耗时得到的速率中位数分别为 2035.774 tok/s（128 Token）和 4262.579 tok/s（1920 Token）。

排除跨轮及中间夹有其他请求的情况后，20 对 E3 相邻命中的下一次速率估计均下降。
按 [48d052ff · hicache_store.cpp:719](https://github.com/moguizhizi/WeaveInfer/blob/48d052ff217c6e0aff5e625b35081f2456dac395/src/hicache_store.cpp#L719) 的 0.800 和 0.200 权重复算，
与下一次决策记录的速率最大绝对差为 0.719 tok/s。下一次预计重算耗时的增量中位数为 33.270 ms。
详见[第九轮逐请求复核](../docs/performance/kv_hierarchical_cache.md#tp1-1920-pairs)。

<a id="kv-19g7"></a>

**KV-19G7｜1920 Token 同负载吞吐波动核查**

2026-12-22 用户回传的第九、十轮 E3 均全量回载 35 次，命中 TTFT 中位数从 84.308 ms 增至 84.977 ms，
P95 从 96.106 ms 增至 102.608 ms。E3 吞吐下降 5.714%，第十轮 E2 吞吐为 26.356 tok/s。
用户在 C.67127049 读取两轮已有报告，回传每组五次测量。按 [run_hicache_e2e.py:35](../test/distributed/run_hicache_e2e.py#L35)
的时间戳和 [run_hicache_e2e.py:108](../test/distributed/run_hicache_e2e.py#L108) 的请求顺序，将整轮耗时
拆为 CPU 命中请求 TTFT、其他请求 TTFT、后续 Token 间隔和末 Token 回调至生成返回的时间。
第十轮 E3 第 3 次与第九轮 E3 第 2 次分别是各组整轮总耗时居中的测量。
整轮增加 221.938 ms，四段依次增加 17.834、79.033、98.859、26.212 ms。
第十轮 E3 前三次平均 3908.584 ms，后两次平均 3671.263 ms。后两次均在第九轮 E3 的范围内。
保留全部样本。见[耗时拆解](../docs/performance/kv_hierarchical_cache.md#tp1-replay-timing)。

<a id="kv-19g8"></a>

**KV-19G8｜1920 Token 速率采样交错复测**

第十轮 E3 较同轮 E2 多用 241.154 ms。两组均实际全量复用 35 次，现有报告不足以判断耗时差是否随采样规则重复出现。
2026-12-22 用户回传 C.67127049 第十一轮，调度目录 `test/distributed/results/20261222T013943Z_kv_abba_7545d36f/`，
PID 16917。沿用第九轮测试入口和五组对照，A 复用第七轮独立程序，B 复用第十轮独立程序。
按 A、B、B、A 串行运行，四组各 5/5 PASS，合计 20/20 PASS，退出码 0。
E2 与 E3 每组各 35 次 CPU 命中，全部全量回载。E3 累计复用 250880 Token，A 保留 70 次短样本，B 排除 70 次。
2B 对 1A、3B 对 4A 的预计重算时间分别降低 37.414% 和 38.179%，吞吐变化分别为 +4.307% 和 −1.595%。
两次变化方向不同，不能据此确认稳定收益或回退。详见[第十一轮交错复测](../docs/performance/kv_hierarchical_cache.md#tp1-abba)。

<a id="kv-19g9"></a>

**KV-19G9｜末次 Token 回调后耗时波动核查**

第十一轮 E3 每组取总耗时居中的一次回放。2B 对 1A 整轮减少 155.892 ms，其中末次回调至返回减少 106.125 ms。
3B 对 4A 整轮增加 59.084 ms，其中该段增加 51.110 ms。分别占整轮差值的 68.076% 和 86.504%。
按 [run_hicache_e2e.py:35](../test/distributed/run_hicache_e2e.py#L35) 的时间戳边界，
从每次回放总耗时扣除 12 项 TTFT 和 84 项回调间隔。核对四组全部 20 次 E3 回放及同一时段的 GPU 采样。
终端进度只有秒级精度，缺失采样须单列，不能从时间上的相关性推断底层原因。

2026-12-22 用户回传第十一轮 20 个窗口，每窗 3 或 4 个采样，共 76 个。1A、2B、3B、4A 的收尾耗时中位数
分别为 206.537、99.481、151.296、99.403 ms。1A 第 2 次与 2B 第 4 次的采样最低频率和最高温度均为
1425 MHz、58°C，收尾分别为 216.664、99.481 ms。见[监控复核](../docs/performance/kv_hierarchical_cache.md#tp1-abba-gpu)。

<a id="kv-19g10"></a>

**KV-19G10｜五种缓存策略的收尾耗时对照**

沿用第十一轮四个用例目录，逐次复核五种策略的末次回调至返回累计耗时，保留全部样本。
[run_hicache_e2e.py:90](../test/distributed/run_hicache_e2e.py#L90) 为各策略启用指标。
[tp_worker.cpp:853](../tools/src/tp_worker.cpp#L853) 在请求结束时按配置写入指标，
[tp_worker.cpp:869](../tools/src/tp_worker.cpp#L869) 随后才回复。尚无证据判断写入是否造成波动。
不同策略仍按固定顺序运行。此次离线对照用于确定进一步分段计时的范围。

2026-12-22 用户回传第十一轮全部 100 个收尾样本。五种策略在四组中的收尾中位数范围分别为
E0 31.358–31.996、E1 95.079–96.886、E2 62.715–116.426、E3 99.403–206.537、
保留备份重算 99.347–100.939 ms。每次覆盖 12 个请求。见[五种策略对照](../docs/performance/kv_hierarchical_cache.md#tp1-abba-tail)。

<a id="kv-19g11"></a>

**KV-19G11｜请求结束、状态查询与指标发布分段计时**

2026-12-22 用户回传 C.67127049 的 `test/distributed/results/20261222T022204Z_kv_tail_886828b5/`，PID 32347。独立收尾诊断使用不存在的 `build-kv-v100-48d052ff` 作为工作目录，子进程启动失败，退出码 1。保留原日志，重试优先检查此前 I/O 报告使用的 `build-kv70` 和实际 worker 构建文件。本次没有回放样本。

[tp_worker.cpp:513](../tools/src/tp_worker.cpp#L513) 执行请求结束操作，
[tp_worker.cpp:516](../tools/src/tp_worker.cpp#L516) 获取状态。
正常结束后 [tp_generate.cpp:177](../tools/src/tp_generate.cpp#L177) 又依次读取缓存和图状态。
采用 C++ 独立 worker 记录分段耗时，保留原有同步、三次状态读取及指标发布，退出前保存样本。
Python 沿用第九轮五策略测量与输出检查，扣除 4 次预热，核对各组 60 次正式请求。
末次回调至返回由客户端计时，worker 记录本进程的时间。两者可重叠，差值不能直接解释为网络或响应等待。

同日用户回传重试 `test/distributed/results/20261222T023730Z_kv_tail_retry_6fa7c24a/`，PID 37817，5/5 PASS，退出码 0。每组 5 次回放，共 25 条记录。E3 全量回载 35/35，命中 TTFT 中位数 82.991 ms，吞吐 26.403 tok/s。
每 12 个请求 E3 收尾中位数为 100.631 ms，E2 为 100.044 ms。E3 三次状态查询合计、指标统计、文件发布和差额的中位数分别为 11.927、0.364、2.086、83.285 ms。
本轮未复现第十一轮 E3 的大幅收尾波动。详见[分段结果](../docs/performance/kv_hierarchical_cache.md#tp1-tail-breakdown)。独立 worker 未覆盖[正式实现复验](#kv-19e3)。

<a id="kv-19g12"></a>

**KV-19G12｜正式实现单卡性能对照**

2026-12-22 用户回传[第十四轮正式单卡](#kv-19e3)同轮对照。513、1920 Token 下 E3 的命中 TTFT 中位数分别为 20.164、83.905 ms，强制重算为 163.827、467.290 ms。E3 吞吐为 51.836、26.238 tok/s，较 E1 分别高 48.980%、61.574%，较 E2 分别变化 −0.108%、+1.674%。见[正式结果](../docs/performance/kv_hierarchical_cache.md#tp1-formal)。仅覆盖这两个单卡串行负载。

<a id="kv-19g13"></a>

**KV-19G13｜正式多卡回载对照数据归档**

2026-12-22 第十五轮[复测](#kv-19e4b)与[续跑](#kv-19e4c)合计 8 个多卡配置。E3 的 280 次 CPU 命中中，248 次按估时选择、32 次默认选择，全部回载，共复用 322560 Token。相对 E2 的整轮吞吐在 2 组较高、6 组较低。各组数据和日志级别见[第十五轮性能对照](../docs/performance/kv_hierarchical_cache.md#tp-formal)。

<a id="kv-19g14"></a>

**KV-19G14｜正式 TP1 Graph 对照数据归档**

2026-12-22 用户回传[首次任务](#kv-19e4a)的 TP1 Graph 标准输出。两种长度均为 5/5 PASS，每组 E3 的 35 次命中含 31 次按估时选择、4 次默认选择。513 和 1920 Token 各复用 17920 和 62720 Token，吞吐分别为 47.263 和 25.344 tok/s，较 E2 变化 −3.261% 和 +0.783%。

E3 的命中 TTFT 中位数分别为 21.303 和 84.750 ms，强制重算为 162.106 和 470.466 ms。[第十五轮性能对照](../docs/performance/kv_hierarchical_cache.md#tp-formal)已包含这两组，沿用原始运行目录和用例编号。

<a id="kv-19g15"></a>

**KV-19G15｜同卡 H2D 竞争下的动态回载**

第十六轮沿用 Qwen3-1.7B 正式 TP1 Eager 进程、1792 Token 前缀和 128 Token 新输入。先无额外搬运，再由推理进程外的测试程序向同一张 GPU 连续复制 64 MiB 锁页内存。两组均执行 E0、E1、E2、E3 和保留备份的强制重算，每种策略预热 4 个请求，正式测量 5 轮，每轮 12 个请求。保留相同的输入顺序、缓存容量和计时边界。

分别核对背景复制完成量、三种 CPU 策略的 35 个命中位置、逐请求选择和实际复用量。对照 E2 的回载跨度、逐层等待和强制重算的命中 TTFT，区分回载变慢与整体运行变慢。背景吞吐为 estimated，独立 CUDA 上下文也可能影响调度。只在有实际干扰且已标定的 E3 决策发生变化时记录切换，未切换照实保留。测试退出码与是否观察到策略切换分别记录。

[进程 TP](../src/distributed/qwen3_layer.cu#L377)沿用[默认并行计算量 0](../include/hicache_store.h#L166)。本负载各候选都要传输数据，[成本比较](../src/hicache_store.cpp#L33)排除有额外等待的部分回载候选。验证部分回载需另用有真实并行计算的[预取路径](../src/models/basellm.cpp#L2572)。

2026-12-22 用户回传 `test/distributed/results/20261222T063914Z_kv_h2d_645ff2a7/`，PID 14963，提交 `10c97d4a73639d664b46d148c345d2f9d6553238`。idle 和 busy 各 5/5，退出码 0。E2 的回载跨度中位数由 61.281 增至 83.020 ms。E3 加压时背景流量为 estimated 11.811 GB/s，逐层等待中位数由 10.687 增至 23.006 ms。

两组 E3 各 31 次按估时选择、4 次默认选择，全部回载且各复用 62720 Token。已标定的重算请求列表两组均为空。加压时 E3 与强制重算的命中 TTFT 中位数分别为 109.279 和 484.992 ms。该负载实测支持继续回载，未观察到重算切换。见[同卡 H2D 竞争结果](../docs/performance/kv_hierarchical_cache.md#tp1-h2d)。

<a id="kv-19g16"></a>

**KV-19G16｜降低前缀复用比例后的动态决策**

第十七轮固定总输入 1920 Token，把可复用前缀从 14 页减至 8 页，剩余 896 Token 为逐请求变化的新输入。沿用第十六轮的空载与同卡 H2D 两组、五种策略和计时方式。每组 E2 应复用 35 × 1024 = 35840 Token，强制重算组应为 0。E3 不预设选择，按命中位置、标定状态和实际复用量核对。只在同一前缀长度内比较两种负载的切换，另与各自的 E2 和强制重算验证实际时延。

2026-12-22 用户回传 `test/distributed/results/20261222T065554Z_kv_h2d1024_df0bb8ef/`，PID 21113，提交 `10c97d4a73639d664b46d148c345d2f9d6553238`。idle、busy 各 5/5 PASS，总退出码 0。两组 E3 各 31 次估时、4 次默认，均复用 35840 Token，与 E2 一致。强制重算各 35 次，复用 0 Token。两组 E3 已标定重算请求列表均为空。

E2 回载跨度中位数从 217.926 增至 240.115 ms。E3 加压时背景流量为 estimated 12.049 GB/s，逐层等待中位数从 4.607 增至 12.015 ms。空载和加压下 E3 命中 TTFT 中位数分别为 305.399、329.247 ms，较同组强制重算分别降低 41.828%、39.178%。见[第十七轮性能数据](../docs/performance/kv_hierarchical_cache.md#tp1-prefix1024)。

<a id="kv-19h1"></a>

**KV-19H1｜部分回载的首 Token 时延收益**

2026-12-22 用户要求验证部分回载和主动重算的实际收益。两项采用 Qwen3-1.7B、TP1 Eager、FP16、128 Token 页、2048 Token 页池。三种策略分别为最长回载、动态选择、强制重算。每个样本重启独立进程，以相同的 12 个请求准备缓存，目标输入 1920 Token，CPU 匹配 512 Token。轮换策略执行顺序，独立测量五次。计时从目标请求提交到首个 Token 回调，未覆盖持续解码。与无缓存正式进程的生成输出逐请求比对。

[启动脚本:1](../test/distributed/start_hicache_benefit.sh#L1) 在服务器复用已验证的 H2D 测试环境，后台运行并在前台跟踪日志。[Python 驱动:39](../test/distributed/run_hicache_benefit.py#L39) 按原构建参数独立链接测试进程。[C++ 试验调度:102](../test/distributed/hicache_benefit.cpp#L102) 把真实伴随输入的长度交给原决策逻辑，[页绑定后:117](../test/distributed/hicache_benefit.cpp#L117) 执行独立的 640 Token 预填充。重算组在目标预填充前也执行相同工作。使用原始速率样本，保留逐层等待。该场景只能评价此调度实验，不能据此认定串行 TP 已支持并发调度或传输已完全隐藏。

[路径检查:135](../test/distributed/run_hicache_benefit.py#L135) 要求每次动态决策均已标定，实际复用为 128、256 或 384 Token，物理回载字节、决策、页边界与生成结果均须一致。未触发时保留原始证据并判为未通过。

2026-12-22 用户回传 `20261222T074850Z_kv_benefit_f241fdbb` 的第 5 次部分回载组。动态选择实际复用 128/512 Token，首 Token 时延 721.443 ms，最长回载 616.582 ms，强制重算 699.627 ms。本次动态比最长回载慢 104.861 ms，仅为单次观测。

恢复汇总中，五次部分回载均慢于最长回载。动态、最长回载和强制重算的 TTFT 中位数分别为 720.168、616.582、704.217 ms。动态对最长回载加速比 0.856×，配对节省中位数 −104.861 ms。相对强制重算为 0.978×，2/5 胜。其余四次的具体复用量未单独回传。

<a id="kv-19h2"></a>

**KV-19H2｜主动重算的首 Token 时延收益**

沿用 KV-19H1 的长度、输入、计时与输出检查，取消伴随计算。每次动态决策必须在实际 CPU 命中且完成标定后主动选择重算，实际复用、回载批次、回载字节均为零。强制重算仅作对照，不能替代主动选择。

[Python 结果汇总:198](../test/distributed/run_hicache_benefit.py#L198) 按场景分别比较五次首 Token 时延，记录中位数、P95、CV、同轮节省时间及胜次。加速比为对照组中位数除以动态组中位数。首要对照为最长回载，另报相对强制重算的数据。通过路径及输出检查仅说明测量有效，收益正负由实测结果判断。

同次任务的串行组第 5 次最长回载 458.385 ms、强制重算 564.156 ms。回传片段没有该次动态组结果。两项汇总均受零回载字节计数缺省影响，原任务退出码 1。修复 `eb4c03a7` 增加[离线汇总:249](../test/distributed/run_hicache_benefit.py#L249)，保留原报告，重新核对每次决策和生成比对记录。本地合成回归 13/13 通过，已用服务器版本的 Python 工具和合成数据验证后台入口。

2026-12-22 用户回传恢复目录 `20261222T080744Z_kv_benefit_recover_0f38bffb`，PID 47230，两组共 6/6 PASS，退出码 0，未重复测量。串行组五次均主动重算。动态、最长回载和强制重算的 TTFT 中位数分别为 554.842、458.385、559.408 ms。动态相对最长回载加速比 0.826×，配对节省中位数 −93.215 ms，0/5 胜。相对强制重算为 1.008×，4/5 胜。两项验收确认测量和路径有效，同场景均以最长回载更快。见[首 Token 收益对照](../docs/performance/kv_hierarchical_cache.md#reload-benefit)。

## 分层缓存构建与专项验证

对应[实施计划](../docs/kv_hierarchical_cache/IMPLEMENTATION_PLAN.md)、[实现边界](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#runtime-scope)及[服务器检查入口](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#startup-checks)。

<a id="kv-20a"></a>

**KV-20A｜分层缓存原生构建**

核对线程库、进程 worker、CUDA 和独立检查目标均可构建。保留运行配置、原始日志和独立结论。

2026-12-21 用户回传 Vast.ai 实例 C.67127049 的环境盘点。单机四张 V100-SXM2-32GB，
卡间均显示 NV2，采样时无 GPU 进程。Ubuntu 24.04.5、Python 3.12.16、驱动 580.159.03，
根分区可用约 32 GiB，锁页软上限 64 KiB。系统 NVCC 13.0.88 未列出 sm_70，
NCCL 为 2.28.3+cuda13.0，未发现项目及模型目录。计划使用独立 CUDA 12.6 和
CUDA 12 版 NCCL，先跑无需模型的主机检查、双向搬运和物理页覆盖回载。
该回显只覆盖环境，未包含构建、实际锁页分配、P2P 或测试结果。

同日用户回传 `test/distributed/results/20261221T132852Z_kv_v100_a4e9aa29/` 的日志与退出码。
首次构建 native、store 和 CUDA 双向搬运检查目标，前两组通过，流程在 [KV-07C](#kv-07c)
报告解析时退出。用户随后回传复测末段，复用 io 产物并完成 [回放目标](#kv-18c) 构建与运行，
总退出码 0。独立目标的构建不涵盖线程共享库和进程 worker 链接。

同日用户回传 [KV-20E](#kv-20e) 的进程推理结果，确认生成器和 worker 已实际运行。
线程共享库未在该轮中验证。

<a id="kv-20a1"></a>

**KV-20A1｜原生启动配置、预算、槽位池及分块检查**

2026-12-21 用户回传 C.67127049 的 `test/distributed/results/20261221T133003Z_hicache_native_4bb8f57f/`。
总脚本检查退出码、报告完整性及数量后输出 13/13 PASS。包含关闭配置 1 项、预算 6 项、
[主机池](#kv-04a) 5 项和快照分块 1 项。模型实际快照内容不在此范围。

<a id="kv-20a2"></a>

**KV-20A2｜分层缓存原生报告的 Python 解析**

2026-12-21 修正 IO、回放和回载的 Python 入口，使用 [run_process_tp.py:138](../test/distributed/run_process_tp.py#L138)
解析完整对象，保留原始输出及非零退出码。未改动 CUDA C++ 搬运逻辑。
本地后台目录 `test/distributed/results/20261221T133743Z_hicache_json_reader_7bee8657/`，
三条入口分别验证多行、前置日志、单行、截断、外层损坏、进程非零退出和空输出。
21 个合成输入检查通过，退出码 0。未执行原生程序，服务器 GPU 复测见 [KV-07C](#kv-07c)。

<a id="kv-20b"></a>

**KV-20B｜缓存目录与队列功能**

在 CPU 上核对真实目录、调度和注入事件。保留运行配置、原始日志和独立结论。

2026-12-21 用户回传 C.67127049 的 `test/distributed/results/20261221T133008Z_hicache_store_aef5aa0e/`。
总脚本在核对该组退出码 0、报告完整、状态 PASS 及用例数后输出 `PASS 40/40`，
随后进入 CUDA 检查目标构建。范围仅限该组主机用例，不推断真实 CUDA 传输结果。

2026-12-22 用户回传[第十三轮 CPU 组](#kv-19e1) 48/48 PASS，包含原 40 个用例，归档时仅计一次。

<a id="kv-20c"></a>

**KV-20C｜写入策略模块性能**

核对目标设备实际淘汰、传输、CPU 复用量及原始时延。保留运行配置、原始日志和独立结论。

2026-12-21 用户回传 Vast.ai C.67127049 的 `test/distributed/results/20261221T135122Z_kv_policy_e4624041/`，
PID 25716。wp、wp_high、[ep](#kv-20d)、[stress](#kv-20f) 共 84 项，四组及总退出码均为 0。
同级目录 `20261221T135123Z_hicache_wp_4e476a54/` 和 `20261221T135135Z_hicache_wp_high_985b9303/`
各 28/28 PASS。按用户贴出的中位时延，仅比较启用 CPU 缓存的三种策略，选择性直写在
14 组中有 10 组最低，回写在两档 WP02A 和 WP06 最低。终端未逐项展示传输与复用计数。
本轮仅测模块回放，模型生成收益与[业务判优](#kv-05a)另行验证。

<a id="kv-20d"></a>

**KV-20D｜淘汰策略模块性能**

在固定流量和容量下对照 LRU、ARC。保留运行配置、原始日志和独立结论。

2026-12-21 用户回传 C.67127049 的 `test/distributed/results/20261221T135150Z_hicache_ep_a22ca51e/`，
22/22 PASS，退出码 0。EP01 至 EP05 及 EP06 的六档容量均完成两种策略的回放。
11 组中 LRU 有 7 组中位时延较低，ARC 有 4 组较低。仅凭时延无法判断业务命中率优劣。

<a id="kv-20e"></a>

**KV-20E｜Qwen3 正式生成一致性**

核对生成三级判定、真实回载及 Graph、Eager 兼容性。保留运行配置、原始日志和独立结论。

2026-12-21 用户回传 C.67127049 的 Qwen3-1.7B 结果，六组各 5/5 PASS，总退出码 0。
每组分别运行 E0、E1、E2、E3 和保留备份的重算组，输入 513 Token、生成 8 Token。
每个用例的 4 次正确性比对全部 exact，含 E0 自比 24 次和其余配置对 E0 的 96 次比对。
Top5 和 near-tie 均无需执行。未做不同 TP 或执行模式间的输出比对。正式计时样本不计入
这 120 次正确性比对。实际回载与时延见 [KV-19G1](#kv-19g1)。

以下目录均位于服务器 `test/distributed/results/`，按 Eager、Graph 顺序列出。

- TP1 运行目录为 `20261221T140019Z_hicache_e2e_52aa91e2/`、`20261221T140205Z_hicache_e2e_c0f59b7e/`。
- TP2 运行目录为 `20261221T140352Z_hicache_e2e_cda00835/`、`20261221T140505Z_hicache_e2e_22ee5a91/`。
- TP4 运行目录为 `20261221T140620Z_hicache_e2e_613c4f8a/`、`20261221T140722Z_hicache_e2e_c201d92a/`。

<a id="kv-20f"></a>

**KV-20F｜容量及传输压力**

验证反复回收和回载、无容量越界或传输错误。保留运行配置、原始日志和独立结论。

2026-12-21 用户回传 C.67127049 的 `test/distributed/results/20261221T135204Z_hicache_stress_2e9d154b/`，
ST01 至 ST03 的 LRU、ARC 共 6/6 PASS，退出码 0。ST03 的两项中位时延分别为 237.762 ms、
239.281 ms。仅覆盖本次压力回放，未验证长时间运行的资源变化。

<a id="kv-20g"></a>

**KV-20G｜长时间持续运行**

2026-12-22 用户指定首轮 30 分钟。按 [ST-10](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md) 使用 Qwen3-1.7B。
四张 V100 各运行一个独立 TP1 会话，LRU 和 ARC 分别配 Eager、CUDA Graph。使用直写、直接拷贝和最长回载。
预热两轮后开始计时，期间不清缓存。每轮十个请求，输入 257 至 897 Token，输出固定四个 Token。
每四轮并发后轮换一张卡单独回放一轮，观察冷热复访、异步写出、双向传输和两级淘汰。

- Bash 复用已通过的 CUDA 12 环境，后台启动并保留命令、PID、日志和退出码。独立 worker 在本轮目录生成。
- [Python 测试](../test/distributed/run_hicache_soak.py) 调用进程会话，以原版无缓存输出为基准，逐请求核对 exact、Top5、近似并列。三项均未通过或执行异常则失败。
- [C++ 采样](../test/distributed/hicache_soak_probe.h) 读取队列、槽位引用和整卡显存，统计原 CUDA C++ 搬运路径的流与事件创建和销毁。请求结束后活动页、读任务和读引用须归零。清理后两级缓存占用、任务、事件和流须归零，关闭后须回收进程。
- 同负载四卡并发回放至少 25 轮，按顺序分五段。每轮延迟取十个请求从发出至末 Token 的耗时之和，包含 Top5 采集。末两段中位数均比首段高出 20% 的延迟、128 MiB 的 worker RSS 或 256 MiB 的整卡显存，任一持续越界则失败。只对本次窗口和阈值下的漂移作判断。
- 四个会话均通过、完整报告 PASS 且退出码为 0 才通过首轮。TP 多卡协作、故障注入和取消不在本轮范围。

2026-12-22 用户回传 [长稳结果](../docs/performance/kv_hierarchical_cache.md#kv-soak)，目录 `20261222T083742Z_kv_soak_a26ce4b3`，PID 57846，推理版本 `10c97d4a`。
正式计时 1802 秒，571 轮并发、142 轮单卡轮转，含预热共 24340 个请求。四路均完成逐请求核对、清缓存和进程回收。仅两组 Eager 报 RSS 持续越界，总退出码 1。

<a id="kv-20g1"></a>

**KV-20G1｜Graph 长稳**

首轮使用 NCCL 2.28.3，GPU 2 LRU、GPU 3 ARC 首末段 RSS 中位数分别增加 145.879、144.832 MiB。末段均超过 128 MiB，但未连续两段越界。两卡首末段显存均为 4887.375 MiB。

[换库复验](#kv-20g7)中，两卡 RSS 增量分别为 0.027、0.020 MiB，回放耗时分别变化 −0.684%、+0.789%。

<a id="kv-20g2"></a>

**KV-20G2｜Eager 长稳**

首轮使用 NCCL 2.28.3，GPU 0 LRU、GPU 1 ARC 首末段 RSS 中位数分别增加 186.828、186.461 MiB，末两段相对首段均超出 128 MiB。两卡首末段显存均为 4883.375 MiB。首轮两项失败记录保留。

[换库复验](#kv-20g7)沿用原判据，两卡 RSS 增量分别为 0.020、0.012 MiB，回放耗时分别变化 −0.319%、−0.970%。

<a id="kv-20g3"></a>

**KV-20G3｜四组主机 RSS 增长对照**

长稳首轮四组的 30 个进度采样点均逐次上升。固定请求、执行模式和输出长度，比较缓存配置及探针对推理进程 RSS 增量的影响。

2026-12-22 用户选择独立命令，不推送。复用首轮的无缓存生成对照和采样 worker。GPU 0 关闭前缀，GPU 1 仅用 GPU 前缀，GPU 2 和 GPU 3 使用相同的 LRU 直写、最长回载与原生指标，只有 GPU 3 使用带资源探针的 worker。预热 2 轮，每组独立回放 60 轮，每轮 10 请求。记录 worker 的 RSS、匿名页、文件映射、共享内存、锁页和清理前后读数。以预热后到清理前的增量按每千请求折算。采集通过仅确认路径、输出与采样完整，单轮观察不能区分活跃分配与分配器保留。未进行本地编译或 GPU 实测。

2026-12-22 用户回传[四卡短测](../docs/performance/kv_hierarchical_cache.md#kv-rss)，目录 `20261222T092342Z_kv_rss_b10540c3`，PID 74290，推理版本 `10c97d4a`，退出码 0。G0 至 G3 的 RSS 增量依次为 22.895、23.227、23.109、23.246 MiB，均等于匿名内存增量。清理后两组分层缓存的 RSS 分别下降约 335.793 和 335.965 MiB。短测共 2400 个正式请求，未复验 30 分钟长稳。

<a id="kv-20g4"></a>

**KV-20G4｜单卡堆内存增量与回收对照**

关闭前缀缓存即可复现增长。优先检查该配置下推理进程的堆分配和匿名映射，按请求数对照活跃分配与空闲保留量。需有分配栈或映射来源等证据才能确定具体原因。未据此修改缓存策略或长稳阈值。

2026-12-22 用户采纳单卡诊断建议。复用长稳首轮的七种输入及生成对照，仅在服务器结果目录编译独立的 C++ 推理进程副本。预热 20 个请求，正式 300 个请求，每 50 个请求采集 glibc 分配统计与进程内存映射。预热结束和正式请求结束时各调用一次 `malloc_trim(0)`，比较两次回收后的净增量，并保留各自回收前的读数。采集通过只确认样本、生成校验和进程回收完整。无法归还的匿名页仍可能来自碎片、缓存或其他映射，需独立证据确认泄漏。

2026-12-22 用户回传[单卡堆诊断](../docs/performance/kv_hierarchical_cache.md#kv-heap)，目录 `20261222T094201Z_kv_heap_d8344570`，PID 80975，退出码 0。末次回收归还约 2.312 MiB RSS。首末回收后 RSS 净增 11.391 MiB，全部来自主堆匿名页。glibc 已分配量增加 11.284 MiB，空闲量增加 0.107 MiB，映射量不变。

<a id="kv-20g5"></a>

**KV-20G5｜NCCL 空组主机内存复现**

2026-12-22 本地 CPU 独立进程对照，目录 `20261222T094809Z_kv_nccl_heap_2668f321`，PID 104470，退出码 0。预编译 cu12 库仅解压到临时目录。两版各运行空组和查询版本两项，每项预热 1024 次，正式 6 轮各 11200 次。2.28.3 空组每轮增加 1971200 字节。2.29.7 空组及两个版本查询对照每轮均为 0。各项原始采样与[源码依据](../docs/performance/kv_hierarchical_cache.md#kv-heap)分开记录。本地没有编译或执行模型。

<a id="kv-20g6"></a>

**KV-20G6｜单卡推理中验证 NCCL 对内存增长的影响**

按 KV-20G4 的模型结构和请求数推算，单卡每请求执行 224 次归约，300 个请求对应 67200 次。若每次增长 176 字节，合计 11.279 MiB，接近已分配量实测值。

2026-12-22 用户回传[换库复验](../docs/performance/kv_hierarchical_cache.md#kv-heap)，目录 `20261222T095558Z_kv_nccl229_30d60f94`，PID 86073，推理版本 `10c97d4a`，退出码 0。复用 KV-20G4 二进制副本、输入及采样点，包校验通过。推理进程实际加载本轮 2.29.7 cu12。第 50 至 300 请求的六次采样均为 RSS 625.633 MiB、glibc 已分配量 255.816 MiB。预热后和正式结束时回收后的 RSS 均为 623.477 MiB，glibc 已分配量净增 0.001 MiB。结合 KV-20G5 确认原版单卡通信组释放问题是本配置线性增长的主因。

<a id="kv-20g7"></a>

**KV-20G7｜NCCL 2.29.7 四卡长稳复验**

2026-12-22 用户回传[四卡长稳复验结果](../docs/performance/kv_hierarchical_cache.md#kv-soak229)，目录 `20261222T100751Z_kv_soak229_58bc0eb4`，PID 90442。复用首轮推理与采样程序（推理版本 `10c97d4a`）、负载、清理流程及判据。独立命令校验 KV-20G6 的 NCCL 2.29.7 cu12 动态库 SHA256，核对无缓存基准与四个测量进程的实际加载路径及运行时版本号。仅在对应进程启用新版库，未改系统环境。

第 1681 秒后 SSH 连接中断，重连后读取到第 1742、1802 秒的记录及最终结果。正式计时 1802 秒，四路并发 574 轮，单卡轮转 143 轮，共 24470 个请求，含 80 个预热请求。四组均通过生成校验、缓存清理与进程回收检查，报告 `complete=true`、4/4 PASS，退出码 0。

按四路并发窗口比较首末段中位数，各组 RSS 增量为 0.012 至 0.027 MiB，显存增量均为 0.000 MiB，耗时变化为 −0.970% 至 +0.789%。本轮覆盖四个独立 TP1 会话。TP2、TP4 通信见 [KV-20G11](#kv-20g11)，安装及镜像流程另验。

<a id="kv-20g8"></a>

**KV-20G8｜V100 NCCL 版本锁与进程检查**

2026-12-22 为防止重装后回到 KV-20G4 的旧库，V100 安装、镜像及长稳入口共享
[版本与校验值](../tools/weaveinfer/v100_nccl.py)。Python 校验 C++ 进程上报的
运行时版本、Linux 内存映射和实际库 SHA256。镜像与 V100 DP 入口启用严格检查，
长稳脚本还独立核对基准和四路会话，兼容旧推理工作树。手动启动方法见
[环境准备](../tools/vast_image/README.md#新实例先固定-nccl)。

本地目录 `20261222T102148Z_kv_nccl_guard_09ec998d`，PID 147788，退出码 0。
使用已校验的官方 Ubuntu 24.04 运行包解压件，在本地 CPU 进程加载及读取子进程映射。
动态库与 KV-20G6 的 cu12 wheel 所含库 SHA256 相同。39 项包括安装流程模拟、
APT 索引解析、真实库加载、Python 会话与拒绝路径回归。未安装系统包、编译或执行 GPU 通信。

<a id="kv-20g9"></a>

**KV-20G9｜新实例安装与锁定 NCCL**

在空闲的 Ubuntu 24.04 x86_64 实例执行安装。核对运行库与开发包均为
`2.29.7-1+cuda12.9` 且处于 hold，再执行一次应复用安装结果，并通过动态库检查。

<a id="kv-20g10"></a>

**KV-20G10｜Vast 镜像恢复 NCCL**

从固定版本的实例重新导出，使用独立标签构建。验证系统包、恢复后的 Python 环境和
镜像默认搜索路径实际加载的 NCCL，保留旧版本的历史验收证据。

<a id="kv-20g11"></a>

**KV-20G11｜NCCL 2.29.7 多卡通信**

2026-12-22 用户回传 `20261222T105843Z_kv_tp229_3262155e`，PID 107732，推理版本
`10c97d4a`，4/4 PASS，退出码 0。首次命令提取长稳环境时在创建目录前报“环境入口不匹配”，
未启动 GPU 任务。重试复用[第十五轮](#kv-19e4c)的环境和正式推理程序，使用
`20261222T060436Z_kv_tp_resume_90ef0a7f` 中 NCCL 2.28.3 cu12 的同配置 E3 输出作基线。
TP2、TP4 各测 Eager 和 Decode CUDA Graph，每组 4 条 Qwen3-1.7B 请求，每条输入
1920 Token、输出 8 Token。16/16 逐 Token 一致，均按 exact 接受，后两级比对均跳过。

启动前环境检查显示旧库。新版库 SHA256 校验通过，四组共 12 个 Rank 进程均上报 22907，
各进程只映射本次指定的 NCCL 2.29.7 cu12。组内各 Rank 的 NCCL AllReduce 累计调用数一致，
两个 Eager 组各为 448、896、1344、1792，两个 Graph 组各为 504、1008、1512、2016。
未启用自定义规约，四组均完成缓存清理和进程回收。仅验证按进程换库后的通信和生成，
不计入性能用例，未测多卡长稳或系统安装。

<a id="kv-20h"></a>

**KV-20H｜分布式多副本兼容**

按[分布式兼容性场景](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#distributed)分部署运行。
DT-03、DT-04 使用同一份 Qwen3-1.7B 对照 DP 副本隔离、主机总预算和 TP 组内协同恢复。
分片缺失、传输失败和取消分别验证。保留运行配置、原始日志和独立结论。

2026-12-22 [专项入口](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#dp-isolation)共 10 组，
含 4 组无缓存基准。使用已有正式推理程序及 NCCL 2.29.7 cu12，独立核对[主机预算](#kv-04b)。
本地启动配置复查 45/45，目录 `20261222T110654Z_hicache_config_8b07e3fb`。
使用服务器版本 `10c97d4a` 的 Python 工厂和模拟设备、会话，验证完整流程、预算和分片异常、
清理、误命中、回收及输出判定，目录 `20261222T111149Z_kv_dp_check_8bdc631d`，8/8。
模拟启动器检查正常结束、错误码传递、缺报告和互斥锁，目录 `20261222T111327Z_kv_dp_launch_a9adb29f`，
4/4。上述检查退出码均为 0，不计入服务器验收。

2026-12-22 用户回传 Vast.ai C.67127049 四张 V100-SXM2-32GB 的运行日志，
目录 `20261222T111549Z_kv_dp_235c01b5`，PID 114004。推理版本 `10c97d4a`，
专项版本 `536119c4`，各组 worker 均校验加载 NCCL 2.29.7 cu12。共 10/10 PASS，退出码 0。
4 组无缓存基准生成 16 条，6 组分层配置生成 84 条，合计 100 条请求。84 条对照输出均与
同 TP、同执行模式的基准逐 Token 一致。12 次交叉查询均未误用对方前缀，12 次原副本回载
合计复用 6144 Token，12 次清理后重访均冷算。本轮只验证功能，未测吞吐量。

<a id="kv-20h1"></a>

**KV-20H1｜DT-03 普通 DP 缓存隔离**

DP2 × TP1，Eager 和 Decode CUDA Graph 各取同模式 TP1 无缓存输出作基准。
每组两副本各处理 7 个请求。验证本地 GPU 命中，竞争淘汰后交叉访问对方前缀须冷算，
原副本从 CPU 回载 512 Token，清空后再访问不得命中。逐请求按生成三级规则判定。

用户回传的 [2026-12-22 专项](#kv-20h)中，2 组基准和 2 组分层配置均通过。
28 条对照请求均为 exact，4 次原副本 CPU 回载合计复用 2048 Token。

<a id="kv-20h2"></a>

**KV-20H2｜DT-04 副本隔离及 TP 组内协同回载**

DP2 × TP2，设备 0、1 和 2、3 各为一个副本。Eager、Decode CUDA Graph 各用同模式
TP2 无缓存基准。Eager 另测主机占比 0.5 和 1。复用 DT-03 序列，逐分片核对恢复边界与
FP16 KV 实际传输量。每个副本的逻辑复用量只计一次，物理字节按 Rank 求和。

用户回传的 [2026-12-22 专项](#kv-20h)中，2 组基准和 4 组分层配置均通过。
56 条对照请求均为 exact。8 次原副本 CPU 回载的两个 Rank 均恢复至 512 Token，
各自回载量与本地分片大小一致，逻辑复用合计 4096 Token。

<a id="kv-20h3"></a>

**KV-20H3｜DT-02 单 Rank 缺少 KV 分片**

按[TP 恢复位置](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#distributed)构造 Qwen3-1.7B
双 Rank 对照。让一个 Rank 缺少部分前缀，记录各自可用的连续前缀和实际回载字节，
检查双方从同一可恢复位置继续推理，禁止把缺片区间计为命中。输出与同模式无缓存基准逐请求比对。
传输失败见 [KV-20H4](#kv-20h4)，请求取消见 [KV-20H5](#kv-20h5)。

2026-12-22 按用户要求使用独立命令，不推送脚本。复用上轮环境与正式程序，GPU 0、1
组成 TP2。启动时仅对指定 Rank 使用选择性直写，另一 Rank 正常直写。对目标前缀先访问
0、256 或 512 Token 的重合内容，再访问完整前缀，用两条其他前缀挤出 GPU 页面后重访。
验证两个 Rank 都查询 512 Token，指定 Rank 的 CPU 匹配量依次为 0、256、512，另一 Rank
均匹配 512。两边实际恢复长度应相同，各自按共同长度搬运 FP16 本地分片。每种执行模式各有
1 组无缓存基准、2 个指定 Rank × 3 种长度，共 14 组，含 8 条基准和 56 条对照请求。

本地使用 `10c97d4a` 的 Python 接口和模拟会话核对脚本，目录
`20261222T112918Z_kv_dt02_check_9b317165`，8/8，退出码 0。覆盖正常输出、近似并列接受、
错误回载字节、错误匹配量、恢复位置异常、进程未回收、清理残留及生成差异。仅检查脚本判定与报告。

2026-12-22 用户回传 C.67127049 的 GPU 0、1 实测，推理版本 `10c97d4a`，
目录 `20261222T113053Z_kv_dt02_46a9ee13`，PID 119740，14/14 PASS，退出码 0。
Eager 和 Decode CUDA Graph 各 7 组，56 条对照请求全部逐 Token 一致。
12 组分层配置的末次重访中，两卡均查询 512 Token。两边都匹配 512 的 4 组各卡回载
29360128 字节。一边仅匹配 256 的 4 组两卡都恢复 256，各回载 14680064 字节。
一边匹配 0 的 4 组两卡均从头计算，回载量均为 0。合计逻辑复用 3072 Token，
两卡实际回载合计 336.000 MiB。上述统计只含末次重访。

<a id="kv-20h4"></a>

**KV-20H4｜DT-02 单 Rank 回载传输失败**

在两卡均有完整 CPU 前缀时，让一个 Rank 的 CPU 到 GPU 回载发生传输失败。
对照[局部重试](#kv-19a)和[不可恢复错误处理](#kv-19b)，核对成功恢复时两卡继续计算的位置
及输出。无法恢复时核对整组错误上报与资源释放，禁止把未完成的回载发布为可用前缀。

2026-12-22 独立命令复用 [DT-02 缺片对照](#kv-20h3) 的环境，服务器只编译结果目录中的
C++ 存储副本并链接独立 worker。注入位置在[提交接口](../src/hicache_store.cpp#L455)，
保留[原生重试](../src/hicache_store.cpp#L652)和 CUDA 搬运。Python 启动 TP2 会话，
核对每次提交的源、目标、大小和各 Rank 的指标增量。故障由测试程序构造，未模拟硬件损坏。
每种模式含一组无缓存基准、一组无故障回载和两卡各三种故障，合计 16 组。使用 128 Token
单页前缀，56 个 K/V 分量，每个分量 131072 字节。有效回载量不重复计入重试流量。

本地模拟目录 `20261222T114037Z_kv_fault_check_28fd350d`，13/13，退出码 0。
模拟了会话和构建参数检查，未编译。覆盖异常字节数、恢复位置、重试次数和地址、
缺少完成确认证据、超时、错误输出、清理及进程回收。修复启动时日志尚未创建导致的退出码误判后复核。

2026-12-22 用户回传 Vast.ai C.67127049 的 GPU 0、1 运行日志，目录
`20261222T114308Z_kv_retry_fa9fb0ff`，PID 124463。推理版本 `10c97d4a`，模型 Qwen3-1.7B。
Eager 与 Decode CUDA Graph 各 8 组，共 16/16 PASS，退出码 0。62 条请求中，6 条生成无缓存基准，
52 条对照输出均为 exact，4 条按预期报错，单独计入故障处理验证。两组无故障回载均无重试。

<a id="kv-20h4a"></a>

**KV-20H4A｜单次失败后的协同恢复**

在第 3 层 K 分量首次提交前，或原拷贝已完成、尚未向调用方确认成功时抛出测试异常。
核对重试使用同一源和目标，其他分量没有重复提交。两卡各恢复 128 Token，余下 1 Token
重新计算。成功生成的请求与同模式无缓存基准逐条对照。

用户回传的[故障注入试验](#kv-20h4)中，首次提交失败与完成确认失败各 4 组，均通过。
8 次末次重访中，只有故障 Rank 的第 3 层 K 分量重试一次，另一 Rank 零重试。
每卡 56 批成功，最终失败计数为零，有效回载 7340032 字节（7.000 MiB），共同恢复 128 Token。

<a id="kv-20h4b"></a>

**KV-20H4B｜同一分量连续两次提交失败**

第 3 层 K 分量首次提交和重试均失败。要求最后一个请求明确返回故障 Rank 与注入错误，
没有输出 Token，会话不可复用且两个 worker 已回收。超时或无关异常不能判为通过。
Graph 配置下故障发生在 Prefill，失败请求尚未进入 Decode。

用户回传的[故障注入试验](#kv-20h4)中，两种执行模式各轮流选择 Rank 0 和 Rank 1。
4 组目标分量均在第二次提交失败后终止，返回指定 Rank 的错误，无 Token 输出，
会话不可复用，组内两个 worker 均已回收。各组故障前 3 条请求的输出均为 exact。

<a id="kv-20h5"></a>

**KV-20H5｜TP2 回载期间取消请求**

用 Qwen3-1.7B 核对[已提交传输后的取消](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#exceptions)。
记录取消信号与回载进度，区分取消发出和实际生效时点。检查在途访问结束前的引用保护、
取消后的资源释放和同一会话后续请求的生成结果。共享任务的其他依赖方见 [KV-19C](#kv-19c)。

2026-12-22 独立命令沿用传输失败对照的编译参数，使用单独的 C++ worker 副本。
Eager 和 Decode Graph 各含无缓存基准、正常回载、首批提交后取消、前两层 K/V 确认后取消。
两卡分别记录尚未逐层确认的分量、目标页引用和 CPU 槽位引用。Python 客户端等两卡均到达
指定位置，经正式取消通道发出信号后再放行。记录的是软件确认进度，不能推断 DMA 仍在执行。

版本 `10c97d4a` 预期在首个 Token 采样前处理取消。检查零输出、两卡活动页归零、会话可复用，
已完整回载的 128 Token 可在同会话直接命中 GPU，清理后重访从头计算。两次生成分别与
同模式基准比对，最后检查缓存清空及进程回收。取消请求本身不计为生成对照。
本地目录 `20261222T115657Z_kv_cancel_check_8e051b94`，使用模拟会话和本地数据报套接字
检查命令拼接、双卡触发顺序、错误判定、退出码与四种报告，15/15，退出码 0。未编译，
未使用 GPU，不计入服务器验收。

2026-12-22 用户回传 Vast.ai C.67127049 的 GPU 0、1 实测，目录
`20261222T115905Z_kv_cancel_089b52f7`，PID 126565，推理版本 `10c97d4a`，Qwen3-1.7B。
Eager 和 Decode CUDA Graph 各 4 组，共 8/8 PASS，退出码 0。42 条请求中，6 条为无缓存基准，
32 条生成对照均为 exact，4 条按预期取消、输出 0 Token。两卡在取消信号发送前后均持有
CPU 槽位和 56 个 GPU 目标页的引用。取消响应时两卡均无活动页，随后同会话重访命中
128 Token 且未追加回载，清空后重访复用 0 Token。两次生成均与基准一致，进程已回收。
该脚本按完整回载后处理取消来判定安全清理，提前停止提交单独核对。

<a id="kv-20h5a"></a>

**KV-20H5A｜最后一个依赖请求取消后停止多余提交**

按 [EX-06](../docs/kv_hierarchical_cache/TEST_SCENARIOS.md#exceptions) 核对无其他依赖时的提交行为。
2026-12-22 [同轮实测](#kv-20h5)中，Eager 和 Graph 的首批提交用例均在每卡提交 1 批、
逐层确认 0 批时发出取消。最终每卡成功 56 批、7340032 字节，重试和失败均为 0。
信号发出后每卡新增 55 批，每批 131072 字节，合计每卡 6.875 MiB、每请求双卡 13.750 MiB。
另两组在前两层共 4 个分量确认后发出取消，此时每卡已提交全部 56 批，新增 0 批无法证明提前停止。

版本 `10c97d4a` 在[预填充前](../src/distributed/qwen3_generation.cpp#L99)和
[首次采样前](../src/distributed/qwen3_generation.cpp#L108)检查取消。
[回载提交循环](../src/hicache_paged.cpp#L237)期间没有检查该信号。上述批次以客户端发送为界，
未测协调器收到信号的时间。复验需检查各 Rank 一致停止后续提交、在途任务安全结束、
未完成的目标不会被当作完整前缀命中，并按实际完成量检查后续请求，不能沿用固定 56 批的断言。

2026-12-22 接入[普通 TP 提前取消](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#reload-protection)。
协调器等待 Prefill 时转发同序号取消帧。worker 提交前逐批检查，所有 Rank 在绑定前表决。
提前停止后保留 CPU 副本，排空全部已提交分量，不发布目标。表决后到达的信号沿用采样边界取消。

[服务器复验](../test/distributed/run_hicache_cancel.py)每种模式含无缓存基准、正式程序正常回载、
双卡各提交 1 批、双卡分别提交 1 和 5 批、前两层已确认时取消共 5 组。提前取消时，
各卡完成量必须等于指定批次数，逻辑复用为零，同会话重访应重新回载全部 56 批。
迟到取消时允许已完成的完整页命中。各组还核对零输出、模型规约进度、后续生成、热读、
清空后冷读及进程回收。独立观测副本用于控制时点，不用于性能计时。

本地 Python 模拟与静态检查均未编译，未连接服务器。常驻会话回归
`20261222T121132Z_kv_session_regression_eb739aef` 20/20，专项判定
`20261222T121515Z_kv_cancel_mock_4f4881ac` 20/20，[启动器](../test/distributed/start_hicache_cancel.sh)
模拟 `20261222T121556Z_kv_cancel_launcher_69dba406` 5/5，配置及逻辑计数汇总
`20261222T121720Z_kv_cancel_config_6d6b8054` 45/45，退出码均为 0。

2026-12-22 用户回传 C.67127049 双卡 V100 的复验输出，10/10 PASS，退出码 0。
Eager、Decode CUDA Graph 各 5 组。各模式正常对照 7 条，三个取消用例各 6 条生成对照，
合计 50/50 exact。两种模式下，首批取消停在 [1, 1]，错峰取消停在 [1, 5]，
两卡均未追加批次，复用均为 0，重访各自重新回载 56 批。正常与迟到取消均完成
[56, 56]，每卡复用 128 Token。日志未包含本轮目录和版本头，不推断额外的硬件时序。

<a id="kv-20i"></a>

**KV-20I｜清理 C.67127049 上的 Qwen3-1.7B**

2026-12-21 用户要求后续测试不再使用 Qwen3-1.7B 时删除该模型。第三轮
[正式生成对照](#kv-20e)、第四轮[动态回载核查](#kv-19g1)、第五至六轮[估时复验](#kv-19g2)、第七轮[重算估时核查](#kv-19g3)、第八轮[跨配置复验](#kv-19g4)、第九轮[较长前缀复验](#kv-19g5)、第十轮[短后缀采样对照](#kv-19g6)、第十一轮[交错复测](#kv-19g8)及第十二轮[分段计时](#kv-19g11)已使用此模型。第十四轮[正式单卡](#kv-19e3)、第十五轮[跨配置复验](#kv-19e4)、第十六轮[同卡竞争](#kv-19g15)及第十七轮[降低复用比例](#kv-19g16)也已使用该模型。[长稳复验](#kv-20g7)和 [NCCL 2.29.7 多卡通信](#kv-20g11)均已使用此模型。
[双副本专项](#kv-20h)、[DT-02 缺片对照](#kv-20h3)、[传输失败对照](#kv-20h4)、
[两轮 TP2 取消对照](#kv-20h5a)和[第一批生成组](#kv-20e1)均已使用同一模型。[第二批](#kv-batch2)纯 Decode 对照已结束。此后已用于逐层回载、分离推理、预取和抢占复测。

2026-12-22 所有本机用例结束，四卡显存占用均为零。取得 13 把任务锁，核对下载清单、仓库版本 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`、文件大小、哈希和链接。检查可读的文件描述符与内存映射，另有 4 个 Syncthing 服务进程的映射不可读。仅删除 `/home/models/Qwen3-1.7B` 下原始 9 个文件，共 4,079,423,234 字节。确认目录已移除，Qwen3.5-4B、报告和依赖保留。

<a id="kv-20j"></a>

**KV-20J｜KV 分层缓存性能结果独立归档**

2026-12-21 用户希望集中存放性能测试结果，明确将发布到 GitHub，要求减少文件数量。
根据后续双格式方案，在[现有索引](../docs/performance/README.md#已有对比)登记同名 Markdown 和 XLSX。
第二至第四轮 11 个独立目录共 119 个用例。已校验两份汇总的运行标识和关键数据，回读工作簿核对
8 个工作表、35 项端到端数据、17 条 Rank 记录、56 项写入与 28 项淘汰和压力数据。
同日追加第五至七轮 15 个独立诊断用例，使用现有工作簿的第 9 页 Diagnostics 和
[诊断汇总](../docs/performance/kv_hierarchical_cache.md#tp1-cost)，保留原版数据，按轮次区分计时与适用范围。
第八轮的 25 个诊断用例归于同一父目录，分 5 个配置子目录。工作簿第 10 页 TPReview 记录各组数据和 13 条 Rank 记录。
2026-12-22 追加第九轮 5 个诊断用例。工作簿第 11 页 Prefix1920 保留吞吐、轮间 CV、命中 TTFT 中位数与 P95、回载决策和分段计时。
同日追加第十轮 5 个诊断用例。工作簿第 12 页 Skip128 保留第十轮分组数据及与第九轮的对照。
同日复核第九、十轮已有记录，第 13 页 ReplayTiming 保存 20 条整轮样本与两组差值，不增加用例或运行目录数量。
同日追加第十一轮 20 个诊断用例，第 14 页 ABBA 收录四组结果、E2 与 E3 的 40 次整轮测量和两对 E3 差值，另记调度目录。
第 15 页 GPU 保留第十一轮 E3 的 20 个监控窗口和收尾统计。复核复用已有数据，未增加用例和目录。
第 16 页 Tail 收录同一轮五策略的 100 个收尾耗时，按四组分别复核中位数。
第 17 页 TailDetail 收录第十二轮重试的 5 个独立诊断用例、25 条收尾分段记录和各组中位数。首次启动失败未计入用例。
第 18 页 Formal 记录第十四轮两种长度共 10 个正式用例和估时、默认选择的分项计数。第十三轮 60 个功能用例另计。
第 19 页 FormalTP 记录第十五轮去重后的 50 个正式用例，含 40 个多卡用例和 10 个 TP1 Graph 用例的性能明细。History 页按任务区分首次失败、成功复测与续跑。
第 20 页 H2D 记录第十六轮空载与持续搬运共 10 个用例，列出命中 TTFT、回载跨度、逐层等待、背景估算吞吐和标定后重算次数。两组共用一个任务目录。
第 21 页 H2D1024 记录第十七轮降低前缀复用比例后的 10 个用例。Overview 页汇总第十四至十七轮的正式用例、逻辑选择次数和复用量。
第 22 页 Benefit 记录 6 个首 Token 专项用例。第 23 页 Soak 记录长稳首轮 4 个用例和 30 次进度采样，保留两项失败。
第 24 页 Transfer 补录首轮复测的 24 项双向搬运性能。IO 页保留模型累计传输量。每次运行的独立报告、日志与原始样本留在测试端。
第 25 页 RSS 记录四路 TP1 Eager 对照的 28 个终端采样点、各类内存增量与清理前后读数，单独列明采集结果。
第 26 页 Heap 记录 V100 上 NCCL 2.28.3、2.29.7 各 9 个堆内存采样点，另列本地 CPU 空组与版本查询对照。
第 27 页 Soak229 记录 4 个复验用例、各组五段 RSS 中位数、首末段显存与耗时，以及用户回传的 5 次进度采样。首轮数据保留在 Soak 页。

## 实例内部请求路由统一

<a id="rt-01"></a>

<details>
<summary>RT-01｜实例内路由统一与默认 load｜未验收</summary>

**当前状态（2026-11-27）**：实现：部分实现（PD/配置已接入）；验证：待验证；验收：未验收。
**下一步**：核对完整服务共用与默认/显式策略。

后续 PD 接入已添加 Attention DP/EP 的 load 路径，配置允许并默认选择 load。完整推理服务与 PD 是否全面共用仍需核对；下面“load 尚未实现”为较早记录。

原始需求与历史记录：

- [ ] **统一普通 DP 与 Attention DP/EP 的请求分配接口和路由策略。**
  更新日期：2026-11-24。状态：待实现。
  仅规定单个 FT 推理服务内部的 DP 副本选择；完整推理服务以及 P、D 服务内部共同适用。
  跨服务 Router 的八种策略见 [Router 策略支持](../docs/pd_disaggregation/README.md#router-策略支持)，不由本条决定。
  统一实例内部请求分配入口，复用轮询、前缀匹配和 `load` 的目标选择逻辑，
  由两种后端分别提供候选目标、前缀命中和负载信息；补齐 Attention DP/EP 的 `load` 路由。
  `load` 按排队请求数、运行请求数和 KV 占用率计算负载分数，优先选择分数低的目标；
  具体统计口径与评分适配方案后续补充。
  **统一实例内部默认路由策略为 `load`。** 普通 DP、Attention DP/EP 的多副本场景，未显式指定
  `--dp-routing` 时默认使用 `load`；Attention DP/EP 支持 `load` 时，同步将默认策略切换为 `load`。
  用户显式指定 `round_robin` 或 `prefix` 时，按指定策略执行；完整推理服务以及 P、D 服务内部共用上述默认规则。
  底层继续复用现有执行调度：普通 DP 各模型副本独立推进，Attention DP/EP 的各 rank
  保持同一 EP 组的共同轮次与通信顺序，不把两种执行机制强行合并。
  实现：统一目标已确认，尚未实施；普通进程 DP>1 已支持并默认使用 `load`，
  Attention DP/EP 的 `load` 支持与默认切换仍待实现。
  验证：暂无统一接口及 Attention DP/EP `load` 的功能或性能通过结果，默认策略统一与显式覆盖尚待验收。
  下一步：明确公共接口、后端指标与队列适配；补齐 Attention DP/EP `load` 时同步切换默认，
  验证默认选择、显式策略覆盖、请求分配、并发取消和组内执行顺序。

</details>

<a id="rt-02"></a>

<details>
<summary>RT-02｜健康副本轮询与忙碌目标排队｜未验收</summary>

**当前状态（2026-11-27）**：实现：待核对；验证：待核对；验收：未验收。
**下一步**：核对两类后端与完整服务的覆盖。

服务级 Router 的健康轮询不等于实例内部普通 DP / Attention DP/EP 已统一。本轮不据局部代码判定整项完成。

原始需求与历史记录：

- [ ] **实例内部轮询策略对齐 vLLM Router：按健康副本选择，支持忙碌副本排队。**
  `round_robin` 在实例内部的健康副本中轮询，忙碌不作为排除条件；不健康副本退出候选集合。
  选定目标后，请求进入该目标对应的队列，由内部调度执行；健康与空闲分别表示服务可用性和执行状态。
  普通 DP 与 Attention DP/EP 统一此规则，保留各自内部执行和组内同步机制；完整推理服务以及 P、D 服务内部共同复用。
  记录日期：2026-11-24。状态：待实现。
  实现：要求已确认，尚未修改现有轮询行为。验证：无健康实例轮询、忙碌目标排队及不健康目标排除的验收结果。
  下一步：补充健康状态、候选集合和目标队列的适配方案。

</details>

## 推理服务监控指标与验收范围

2026-12-13 用户确认将以下四类指标列入[推理服务可观测性与性能监控](#推理服务可观测性与性能监控)。
建议用同一时间段的服务运行记录逐项核验，便于定位延迟上升或吞吐量下降的原因。

<a id="obs-01"></a>

**OBS-01｜推理性能**

首 Token 延迟（TTFT）从服务收到请求算到发出首个 Token。相邻 Token 间隔（ITL）按同一请求相邻输出 Token 的发送时间差计算。
用统计窗口内发出的 Token 总数除以窗口时长，核对输出吞吐量（Token/s）。只有一个输出 Token 的请求没有 ITL 样本。

<a id="obs-02"></a>

**OBS-02｜资源利用**

GPU 硬件指标由外部工具独立采集，不受 [`--enable-metrics`](#obs-05) 控制。
用 nvidia-smi 或 DCGM 逐卡核对 GPU 利用率和显存占用。内存带宽注明测量对象、单位和采样区间。
估算值标记为 `estimated`，实际 GPU 显存带宽以 Nsight Compute 采集的硬件指标核验。

<a id="obs-03"></a>

**OBS-03｜缓存监控**

用同一 KV 页池的已用页数和总页数核对使用率。用首次请求和重复前缀请求核对命中率，
注明按请求还是按 Token 统计，并保留命中数和对应总数。

<a id="obs-04"></a>

**OBS-04｜调度监控**

按请求核对每段入队至获调度的等待时间，按同一时刻运行中的请求数核对并发数。
按实际抢占事件计次，区分首次排队与抢占后重新排队。

<a id="obs-05"></a>

**OBS-05｜推理服务指标采集开关**

2026-12-16 用户确认采用 `--enable-metrics` 作为服务级开关。默认关闭，显式指定后开启推理性能、缓存及调度指标采集。[KV 分层缓存](../docs/kv_hierarchical_cache/kv_hierarchical_cache.md#metrics)与指标采集独立启用。

验收时用同一组请求分别核对开关两种状态。关闭时跳过仅用于监控的计时、计数和汇总，保留调度和缓存策略所需的状态。开启时核对服务指标随请求更新。两种状态均不自动启动 GPU 硬件分析工具。

## Attention DP/EP 后续功能与优化

详细功能范围见 [独立功能清单](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md)，当前状态见 [Attention DP/EP 汇总表](#attention-dp-ep-checklist)。
以下保留历史记录和原编号入口。

<a id="ep-09"></a>

<details>
<summary>EP-09｜固定 Split-K 专家 GEMM 评估｜未验收</summary>

**当前状态（2026-11-27）**：实现：未实现；验证：待验证；验收：未验收。
**下一步**：先明确固定归约，再验不变性与性能。

原始需求与历史记录：

- [ ] **评估保持批次不变性的固定 Split-K 专家 GEMM。**
  实现：仅记录优化方向，候选未实现；现有严格模式使用不拆分 K 的基线。
  验证：暂无 Split-K 候选的正确性、跨批次一致性或性能结果，现有 GEMM PASS 属于基线。
  下一步：明确固定拆分与合并顺序，先验证不变性，再测量完整开销和实际收益。

</details>

<a id="ep-10"></a>

<details>
<summary>EP-10｜MoE 按目标 rank 按需分发与回收（Eager 通信正确性）</summary>

功能范围、实现职责与验收条件已移至
[独立功能清单：EP-10](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md#ep-10)。
当前状态见上方 Attention DP/EP 汇总表。

</details>

<a id="ep-11"></a>

<details>
<summary>EP-11｜按需分发的 CUDA Graph 与缓冲区生命周期</summary>

功能范围、实现职责与验收条件已移至
[独立功能清单：EP-11](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md#ep-11)。
当前状态见上方 Attention DP/EP 汇总表。

</details>

<a id="ep-12"></a>

<details>
<summary>EP-12｜按需分发的正式模型生成对照</summary>

功能范围、实现职责与验收条件已移至
[独立功能清单：EP-12](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md#ep-12)。
当前状态见上方 Attention DP/EP 汇总表。

</details>

<a id="ep-13"></a>

<details>
<summary>EP-13｜按需分发的通信量与端到端性能对比</summary>

功能范围、实现职责与验收条件已移至
[独立功能清单：EP-13](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md#ep-13)。
当前状态见上方 Attention DP/EP 汇总表。

</details>

<a id="ep-14"></a>

<details>
<summary>EP-14｜Prompt 最多 2048 Token 的硬限制</summary>

限制现状、代码依据和待讨论边界见
[独立功能清单：EP-14](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md#ep-14)。
2026-11-29 用户要求记录问题，修改方案待定；当前状态见上方 Attention DP/EP 汇总表。

2026-12-23 用户要求将本项纳入 [KV 分层缓存待讨论事项](#kv-discussion)。[KV-19G17](#kv-19g17) 的进程版 8192 Token 输入在无缓存基准阶段即被拒绝。讨论时需明确改造是否覆盖普通 TP 进程路径，以及如何复测该组长前缀动态回载。

</details>

<a id="ep-15"></a>

<details>
<summary>EP-15｜Prefill CUDA Graph 支持</summary>

现有 Decode Graph 边界、Prefill 功能目标与待设计范围见
[独立功能清单：EP-15](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md#ep-15)。
2026-11-29 用户要求列入功能清单；方案待定，当前状态见上方 Attention DP/EP 汇总表。

</details>

<a id="ep-16"></a>

<details>
<summary>EP-16｜混合 Prefill/Decode 轮次的 Graph 协商差异</summary>

当前整组 Eager 行为、vLLM / SGLang 对照、待讨论方案及独立验收边界见
[独立功能清单：EP-16](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md#ep-16)。
2026-11-29 用户要求记录差异；修改方案待定，当前状态见上方 Attention DP/EP 汇总表。

</details>
