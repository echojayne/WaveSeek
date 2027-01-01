# WaveSeek-A2_075-20261229

阅读 report.html 或 report.md。main.csv 与 main.tex 是使用各自停机策略的完整主表。failures.csv 对应 A2 直接闭环 1 m 的 35 个失败任务。tables.zip 内含逐任务数据、分组汇总、区间、定位与审计记录。不同条件复用任务，不能相加成独立样本数。

## 实验版本

snapshot.zip 包含冻结的控制器、仿真源码、三个世界模型 ONNX、配置、脚本和环境清单。snapshot/frozen.json 给出唯一版本入口和阈值。选择 data/simple_range_1229/run_simple.py 的 A2_075 分支。进程内替换停机函数，保留原有工程默认行为。frozen.json 的 stop.success、fs 和 mean_t 来自验证。共享诊断用的 stop.json 不属于 A2。

## 记录来源

- records/simple-experiments.zip 包含主 A2 及消融、扩展、训练和验证轨迹，主表取 online_ep.csv 中的 A2_075。七个对照按 comparison_ep.csv 的原评估日志计分。原主表与消融的复算见 READ_simple.md。
- records/rf-lidar.zip 包含重跑的四种完整控制器与共享停机实验，以及原七种对照的逐任务来源、定位检查与审计脚本。读取其中的 README.md。archive 为直接闭环及历史对照，own 是 4 种近期复核，common 和 continue 是共享停机与持续运行。extension 及 legacy_ablation 仅用于扩展和旧版消融。
- 历史任务日志与当前封版的合并依据为场景、任务 ID 和同一等增益设置。归档保留两次结果，不能按方法挑选更好成绩。这里只做冻结与复算，无新仿真。

## 校验与环境

在解压目录用 Python 3.11 或更新版本运行 python3 verify.py，校验三个归档的完整性和各表统计。Linux 也可运行 sha256sum -c SHA256SUMS。重新做完整仿真还需要原服务器的软件环境、原始 ICASSP 输入和项目路径，外部输入的校验值见 snapshot/external-inputs.sha256。请在副本工作目录复算，原始文件用于查验。
