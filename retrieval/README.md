# 下一篮推荐需要等第一份检索结果吗？

机器学习课程项目 · 三个教育平台的成本敏感推荐。研究对象是下一次首次接触的物品集合。我们比较每次调用两个检索工具、提前选择组合、等第一个工具返回再决定是否继续三种策略，并检验岭回归与梯度提升树的决策表现。

本目录包含课程实验的全部训练与评估入口、图表脚本和匿名汇总。无需本仓库其他目录。没有上传学生明细、单条预测、模型权重或论文。数据由复查者按各发布方条件获取。

## 先核对报告中的数字

在 Linux 终端执行，第一步复算只需 Python 3.11 标准库。

```bash
git clone --depth 1 --branch ml-retrieval https://github.com/Moraxusio/MLtask.git
cd MLtask/retrieval
python3 verify.py
```

`verify.py` 逐表核对可评分率、费用、四项策略差、改判收益、候选贡献和样本数。它读取发布的 CSV，可以检查算术和报告口径。重新估计参数或区间须执行训练。主种子为 1729，主价格为每次 0.005。

| 主样本 | 测试请求 | 两步相对双调节省调用 | 两步减一次的效用差 | 岭回归减一次的效用差 |
|---|---:|---:|---:|---:|
| MOOCCube | 53,742 | 36.3% | −0.000265 | +0.001580 |
| Junyi | 15,523 | 28.9% | +0.000658 | +0.001282 |
| EdNet-KT1 | 60,279 | 42.9% | −0.000212 | +0.000068 |

一次决策基准是 10 个初始特征的 LightGBM。第二批用户沿用原日期边界并独立训练。两批合计 269,165 次请求，其中 259,250 次有下一篮。不同种子重复使用同一批主样本。

## 复画报告插图

图形需 Noto Sans CJK SC 和 DejaVu Sans 字体。只画图时只需安装 NumPy、Matplotlib。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install numpy==1.26.4 matplotlib==3.11.2
.venv/bin/python charts.py
```

## 从原始压缩包训练

使用 Linux、Bash、curl、unzip、sha256sum、OpenMP 与 Python 3.11。脚本优先使用可用的 CUDA，也可以显式设置 DEVICE=cpu。训练脚本默认只跑 Junyi，仍包含该数据集的两组用户与全部种子。完整模式需为压缩包、解压、模型及预测留出磁盘空间。每次运行在 runs/ 下新建隔离目录。

```bash
.venv/bin/python -m pip install -r requirements.txt
bash run.sh junyi
# 或运行全部三个数据集
bash run.sh full
```

运行时如需使用其他解释器，设置环境变量 PY 为解释器路径。自动下载遇到登录或镜像限制时，将对应文件放在下列相对路径，再执行相同命令。程序根据 [校验清单](agent_paper/source/data.sha256) 检查版本。不要把私有数据目录提交到仓库。

| 数据 | 放置位置 | 事件及来源 |
|---|---|---|
| [MOOCCube](https://aclanthology.org/2020.acl-main.285/) | data/mooc.zip | user_video_act.json 中的视频开始记录，脚本使用 AMiner 下载地址 |
| [Junyi Academy](https://www.kaggle.com/datasets/junyiacademy/learning-activity-public-dataset-by-junyi-academy) | data/junyi.zip | Log_Problem.csv 中的 uuid、ucid、timestamp_TW |
| [EdNet-KT1](https://github.com/riiid/ednet) | private/agent/ednet.zip | 用户文件内的 question_id 与 timestamp，[压缩包镜像](https://huggingface.co/datasets/Lucy9999/EdNet-KT1/tree/main) |

运行结束后会自动检查同刻读写、候选与用户历史是否相交、未调用服务的特征隔离、三种策略的逐请求得分以及汇总恒等式。首行打印运行目录，汇总结果在该目录下的 agent_paper/tables/，可用下列命令复核，与本目录的 summary/ 对照。发布表仅保留报告相关行，运行表还含其他策略和价格。报告使用 RTX A4000、PyTorch 2.4.1+cu121，计时使用 Xeon Silver 4210R。设备、浮点内核、线程与负载可能影响数值和计时。

```bash
python3 verify.py runs/train.XXXXXXXX/agent_paper/tables
```

## 实验流程和表格定位

脚本主体在 [agent_paper/code](agent_paper/code)，下表的文件名相对此处，带 scripts/ 的路径相对本项目目录。文件名保留原实验约定。

| 步骤 | 实现 | 汇总表与口径 |
|---|---|---|
| 清洗、抽样、切片 | scripts/contacts.py、prepare.py | cleaning 为前两个全量源表清洗统计，datasets 为抽样后计数。t0 到 t3 为包含右端点的时刻，前两份用秒，EdNet 用毫秒。a 表示段内训练对或可评分数，b 表示篮数。后缀 2 为复核用户 |
| 检索和排序 | memory.py、scripts/sequence.py、rank.py | training 记录训练交叉熵。rankings 的 h、s 为原始榜，pool 为累计图，closed 为排序后过滤目录外物品，idealhs 和 ideal 仅供测量上界。0、1、2、3 分别使用 H、H+L、H+S、H+L+S |
| 策略和区间 | policy.py、evaluate.py | policies 中 H 默认可用，L 实时图，S 序列模型，Both 固定双调，Commit 一次选择，Agent 两步决策，Matched 组内随机继续，Blind 仅隐藏首次返回。contrasts 中 delta 为 method 减 base，lo_adj 与 hi_adj 用于六项主比较。routes 记录第一步选择，strata 记录新目标、末次请求等分组 |
| 机制与稳健性 | audit.py、probe.py、benchmark.py | audit 以相同首步比较可见与隐藏返回。unblind 在主价格下比较，quota 匹配组内调用数，area 在第二次价格区间 [0,0.04] 上取平均。probe 扩充返回特征，timing 单位为微秒 |
| 课程扩展 | extension.py | profile 为测试请求分布。ablation 的 delta 和区间方向为 Commit 减该行方法，图示岭回归优势时取反并交换端点。RawRidge 仅标准化，Ridge 先做对数变换。Context4 与 Graph6 分别保留初始特征前四维和后六维。switches 的 extra 与 skip 分别表示看到返回后改为追加或停止，贡献按全部请求平均 |
| 验证与整理 | check_data.py、collect.py、verify.py（根目录） | 候选隔离、逐请求独立算分、汇总表生成与复算 |

效用以全部请求为分母，对没有段内下一篮的请求记零毛收益并扣除实际调用费。NDCG@10 和 Recall@10 只在有目标的请求上报告。候选可随时间更新，所有预测严格早于同刻共享图写入。该任务评估已记录的行为序列，不能证明推荐干预的教学效果。
