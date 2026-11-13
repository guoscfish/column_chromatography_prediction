# 科学等价验收与资源收敛

2026-11-12任务；最终复核日期2026-11-13。原分支 `codex/repository-architecture-20261109`，起点 `15dec20993df59a72dca8772431417fe0f864591`；开始fetch后origin同分支仍为该HEAD，main为 `44be2c0070219d71b2560604f8234a390cc14304`。科学来源固定 `b1a6ed7a7bdca05487eb13ddd7b62c8a70870b28`（M），Nov9手动401例外版本另固定44be2c。未创建项目分支、修改或合并main。

**FULL_READY=false。** 真实重训和限定历史离线闭环已经通过；在线网络栈、未覆盖profile的完整长轨迹仍不具备资格。[逐profile矩阵](CAPABILITY_MATRIX.md)、[版本/原配置/入口](LEGACY_TO_NEW_CAPABILITY_MATRIX.md)、[标准命令](ARCHITECTURE.md)分别说明范围。

## 四种资格分别计量

| 资格 | 已实测范围 | 结论与限制 |
| --- | --- | --- |
| FROZEN_MODEL_EQUIVALENCE | 五seed L333输入/4163图/全U六输出；五seed L333/L365共30个原K3 checkpoint、3330-row latent与选点 | PASS；这是旧权重回放，独立于下行 |
| TRAINING_EQUIVALENCE | 15次真实完整fit、14个不同科学状态、2814完整epoch；另做原/新各1epoch首step诊断 | PASS，所有完整history文件原字节相同、3270个命名state张量比较零差异；只对本CPU环境及下表状态有效 |
| SELECTION_EQUIVALENCE | 常设30个真实录制case，另Scientist157 r2补充1个；3批LCMD历史bank；新训K3的实际全U→Hybrid32 | PASS；Screen原outgoing transcript仍UNKNOWN；数值核反事实一致不等于各法完整轨迹 |
| END_TO_END_EQUIVALENCE | Scientist157 L333→365→397：实际新训模型→新packet→原回答/纠错→全32 freeze→历史已揭示标签→next fit→validation/AULC→resume | PASS，仅两次历史离线转换；无新provider/oracle。其它profile完整新轨迹NOT_VERIFIED |

共享L333训练不能冒充NoCW/Random/IVR等各自后续L365训练；Free-CW五seed L365是原Free-CW轨迹，不是Numerical Hybrid。Scientist157 L333与直接训练回归各独立优化一次，计两次执行、同一个科学状态。K3真实成员重训只覆盖157/L333，不扩张为五seed各轮K3重训。

## 真实训练合同与结果

模型458,952参数、六输出及application原件不变。14个生产科学文件绑定实际执行SHA；原核心AST、初始化与首步独立原函数对照。原单位、数据过滤、sample ID/角色、有序L、7列公开X、outer-train公开X归一化、L0固定ddof=0目标尺度全部保留。333 L0、2997 U0、416 validation、417 test互斥；训练/选best不消费test。

init=`s+2000003+m*1000033`；epoch-order seed=`s+3000017+m*1000033`，`default_rng(seed*10000+epoch)`；sketch=`s+4000037`。Torch只按原初始化生命周期设种，不额外用epoch-order seed重置。Adam lr=.001、wd=0、betas=(.9,.999)、eps=1e-8；B2048/max1000/patience100；V1/V2各原q10 pinball+q50 MSE+q90 pinball+两项soft crossing，权重均原样。每轮从指定初始化，validation Combined Row NRMSE严格`<`保存best，不warm-start。

| 轨迹 | seed | L | member | best epoch / epochs | 原=新 validation NRMSE | history / tensor diff |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| freecw | 157 | 365 | 0 | 99 / 199 | 0.77466954182874181 | PASS / 0 |
| freecw | 887 | 365 | 0 | 80 / 180 | 0.58309504097111065 | PASS / 0 |
| freecw | 2357 | 365 | 0 | 60 / 160 | 0.58100821062848196 | PASS / 0 |
| freecw | 6101 | 365 | 0 | 151 / 251 | 1.062117202202923 | PASS / 0 |
| freecw | 12203 | 365 | 0 | 58 / 158 | 0.64209364307040928 | PASS / 0 |
| numerical | 157 | 333 | 0 | 82 / 182 | 0.85388656558271869 | PASS / 0 |
| numerical | 157 | 333 | 1 | 92 / 192 | 0.82878077849725551 | PASS / 0 |
| numerical | 157 | 333 | 2 | 58 / 158 | 0.81016433388615827 | PASS / 0 |
| numerical | 887 | 333 | 0 | 81 / 181 | 0.58460359243843052 | PASS / 0 |
| numerical | 2357 | 333 | 0 | 134 / 234 | 0.64195404031463821 | PASS / 0 |
| numerical | 6101 | 333 | 0 | 136 / 236 | 1.0208867471225853 | PASS / 0 |
| numerical | 12203 | 333 | 0 | 56 / 156 | 0.65565677520439314 | PASS / 0 |
| scientist | 157 | 333 | 0 | 82 / 182 | 0.85388656558271869 | PASS / 0 |
| scientist | 157 | 365 | 0 | 73 / 173 | 0.81998924236256343 | PASS / 0 |
| scientist | 157 | 397 | 0 | 72 / 172 | 0.70464265475373133 | PASS / 0 |

`numerical/L333`为各方法共享初始状态。所有15case的原/新有序训练与validation IDs、canonical positions、float32 C-layout目标hash、完整epoch shuffle hash均重建到实际fit_contract_hash。参数及buffer逐dtype/shape/tensor精确比较；每case全部epoch/所有loss和validation列、所有checkpoint非权重payload值均一致。保存的新validation CSV再与原checkpoint在同416批准行的新前向比较，六输出0差；没有读取原417行test预测/真值表来补结果。

权重比较预先固定native float32，rtol=atol=0；整型buffer亦精确。原/新checkpoint物理SHA有14/15不同，但全部218个state张量和所有payload值相同：pickle首次差异为同值字符串别名的BINGET/BINUNICODE，不是权重差异。legacy/public state hash对shape JSON空格编码不同，分别同格式比较，不混为物理SHA。

首step对照还捕获初始化后的Torch/NumPy/Python RNG、DataLoader实际行序/标签、train/val forward RNG与输出、两target loss、梯度及Adam前后参数/optimizer tensor；原/新完全相同且与历史第1epoch全部列一致。没有声称保存了原历史每个Adam中间状态。

环境：macOS26.6.2 arm64，Python3.11.14，Torch2.10.0/PyG2.7.0，NumPy2.4.6/Pandas3.0.5/RDKit2025.9.3；CPU intra2、interop10、float32，原deterministic_algorithms=false；实际OMP2/OPENBLAS1/MKL1，未改原训练确定性开关。GPU和跨版本逐位复现未验证。

输入字节/顺序/hash及完整旧新checkpoint SHA在独立只读训练manifest：`/private/tmp/framework_final_20261112/training/manifest.json`，SHA256 `17a76e6e623ea26ccd5359abf209f04c0358cb08ed1f027009c3dc5c1d6c3450`。外部manifest绑定14个实际生产训练源SHA，由 [长期训练回归](../tests/test_training_equivalence.py) 核对当前文件；15组原checkpoint/history SHA另外固定在该测试常量中。实际7X派生快照为`e9094ddc91b961b09361b1f585d3a22dc35c9c8bcc3ee19a79d0444050bcecfb`；权威canonical原件为`6cbe81311177ae178d10ff75a8f07c41c99a18648ec6104d2ffedca6e912d51c`，不把派生文件冒充原字节。图/cache/划分/label批准源各自独立hash绑定。

## 实际首偏差及修复

1. Row workflow验证曾默认把JSON标签推断成float64，L333 NRMSE为0.8538865858614704，原值0.8538865655827187，差2.02787516778713e-8；L365差3.871892151341427e-8。训练内部始终float32，权重/early stop没有偏差。RowBackend.validate现显式native float32；新真实forward及workflow指标严格0差，没有放宽容差。
2. canonical账本重排nested JSON键，r1 packet字典及canonical hash虽相同，完整user消息在第242字符出现hypothesis字段顺序差异。历史memory现从已保存accepted_raw_response还原原顺序，并校验语义等于结构化accepted_response；缺raw明确BLOCKED，不猜原序。完整新请求及纠错重新逐字通过。
3. workflow冻结边界原来只验set长度，扩展selector可给重复扩展列表；现在统一validate_plan，冻结前检查真实长度/重复/有序合法U。selector只收到round/L/U/已揭示labels/fit的深拷贝，不含validation aggregate。正式provider原本未见该aggregate，现宿主扩展边界也收紧。

前两次失败的原ledger/首偏差证据保留在临时FIRST_DIVERGENCE.json；不是只给最终接近指标。修复不改变训练数学，因此已在本轮真正新训、输入合同完整的L333/L365模型可验证复用，再以修复后正式workflow继续新训L397；没有拷贝原历史模型代替训练。

## 真实离线闭环与K3

唯一RoundWorkflow的13个实际阶段、三次fit调用、两次全32-ID freeze/reveal、原三turn（r1非法evidence后纠错）、源反馈与L/U链均核对。新full-pool packet、完整messages和最终ID顺序精确；全部32（含pending CW16）冻结后才打开对应历史32条已揭示反馈。只用原批准749行L0/validation与冻结批次标签，不解析整个U/test目标列。

实际新权重validation曲线为[0.8538865655827187,0.8199892423625634,0.7046426547537313]，预算[333,365,397]，normalized AULC=0.7996269262653942，原=新。尺度始终原L0，不能外推1005/1485或把已暴露test评分混入Agent。完整resume全部artifact/state hash无变，0 fit/provider/reveal/recorded dispatch。真实回归调用正式RowBackend/AgentSelector/RecordedTransport/LabelBroker/同一状态机；不是新在线provider CLI实验。

独立只读E2E manifest：`/private/tmp/framework_final_20261112/end_to_end_snapshot/MANIFEST.json`，SHA `a8af362053e7280b3e0b08e8cfb0bfa0812d6f9249f1db74b4875ec3bad8200e`；[4项长期真实回归](../tests/test_real_workflow.py)还重新加载新三权重forward验证float32指标、消息/纠错和恢复，0skip。

新训K3另外实际执行3×2997×6原生输出、3330×128 member0 latent、uncertainty全排序、750 shortlist及32-ID顺序，全部精确。旧npz是float64 CSV转存，尾差max1.42e-14；native原模型/新模型float32比较预定0容差仍全等，未据CSV尾差放宽标准。其它五seed两轮30原权重的冻结回放另列，不能替代K3重训。

补充L397/r2在两次真实反馈后重新生成全U2933×6预测（0差）和packet，连原input文件字节也完全相同（SHA `7a332111734ea076f77b2572524f4b0a5312141374bec10f5d5045c2c8c77ecd`）；原两个turn/hash/纠错/ordered32通过。该检查没有创建r2 freeze/reveal/fit，不能称多一轮真实AL。补充manifest SHA `ea0cb3c6643678399336f1ec4bb035885239fb1fa2bcd3a819521a7474c4a724`，目录`/private/tmp/framework_final_20261112/extended_scientist157_r2/`。

## LLM协议回放与明确差异

| Profile | 常设精确case / 可用case | 覆盖 | 未覆盖 |
| --- | ---: | --- | --- |
| free32_cwaware | 10/10 | 五seed r0/r1，全池、CW可见、Prompt/消息/反馈/纠错/ordered32 | 后续完整轨迹、在线网络 |
| free32_nocw | 10/10 | 五seed r0/r1，原NoCW独立Prompt、字段/记忆/错误/纠错无CW通道 | 后期无界/hash-hint全部对话、在线网络 |
| cw16_llm16_screen_v1 | 6/6 | 157/6101各r0/r1/r2，原128 shortlist/合法项保留/fallback/pending16+16 | 原outgoing transcript UNKNOWN，不能把重建消息冒充原记录 |
| cw16_llm16_scientist_v2 | 4/4，另r2补充1/1 | 157/6101各r0/r1；新训157两轮反馈后的r2亦精确 | 更长完整重训/在线采样 |

共30个常设case（内置8+外部22），另1个独立补充；不把alias或fresh同一case重测再加数量。Screen与Scientist、Free32 CW-visible与CW16+LLM16、五seed实际Free/NoCW与paired_v1各自独立。内置golden字节未改，SHA `88acf5925945f59c5938391c864ffb3c43aea73a6d5da6e51dbb05c205aa1c11`。

Free历史请求为gpt-6.1-sol/xhigh/32768 token，Scientist为gpt-6-astra/high/不显式token上限，endpoint均https://token4research.cn/v1，served alias由原receipt绑定；完整build版本UNKNOWN。只要求固定输入/固定原回答的执行一致，不要求新在线LLM逐字产生旧回答。

[版本化兼容层](../src/qgeognn_al/al/agents/compatibility.py)固定11个SSE、H2/403/upstream、NoCW及手动401版本来源SHA，原函数96/96离线决策差分通过；手动401仅绑定原receipt fingerprint。原raw SSE事件未包含于本轮批准fixture，不能声称其真实stream完整回放。r2原request物理文件未保存，但完整重建messages/config精确匹配原turn request hash；不虚称原outgoing文件存在。

当前线上为SDK Responses，原httpx direct-SSE的trust_env=False/连接/keepalive/journal/调度等未获得网络栈等价资格；历史未知结果/owner死亡后的自动重试与无界循环只离线验证。当前started-only失败关闭、quota显式有界，故 **ONLINE_TRANSPORT_LEGACY_EXACT=false**。成功响应新增在stream关闭前的validated completed sidecar，close失败或outer receipt中断恢复不再付费/重复选点；非法/模糊状态不自动重发。所有本轮provider调用=0。

## 资源、目录与main保护

功能门槛后退出47个旧tracked文件，移入/合并为8个原字节资源、37个仅由固定归档恢复，另恢复5个真正Row划分。只对确认空目录执行rmdir，共22个；36个ignored文件的路径、inode、mtime、bytes及SHA全部保持不变。

[resources/manifest.json](../resources/manifest.json)逐文件保存原路径/blob/SHA/bytes；54个原件（47旧experiments+5真Row划分+2原保护/消费合同）已实际独立只读恢复，30,266,454B全部精确。远端旧tag重新ls-remote确认：archive/framework-v2-pretrim-20261111→973ccaf8cb436e129ba3facc79d42853263923ce，V3 main-source→M，pre-migration→33f0ab46020c9175b23aff9741d143cb4a869e9a。没有新增归档分支或复制旧controller进src。

4g canonical/graph/metadata、五seed真Row划分、三个历史source checkpoint及共享scaler/row42 anchor保留原字节；这些source anchors不是当前L的K3，也不是warm-start。d28的L375及8g划分不冒充当前L333；8g缓存/迁移预注册/过程表退出，必要数据审计结论见 [资源说明](../resources/README.md)。原始dataset九份CSV、历史消费事实保留。src无资源目录硬编码，真实运行显式独立只读快照。

预期最终日常布局：application/、configs/、dataset/、docs/、research/、resources/4g/、scripts/run_al.py、src/qgeognn_al/{predictor,al,infra}/、tests/、tools/。清理前182 tracked文件；完成后155，experiments 7组47文件→0，resources 13个科学原件+README/manifest=15文件，科学资源26,443,974B。没有sparse checkout；ignored/物理非空目录不当作tracked冗余或空目录删除，完整计数与移除路径见临时retirement receipt。

main起点44be2c的代码/模型/配置/数据1055个跟踪文件SHA与inode已建立保护基线；两项既有未提交runtime状态及其它外部untracked结果均不stage/覆盖。最终检查另见FINAL_MAIN_CHECK.json；本任务只对B写入/提交，不向main的实验进程发信号、不停/重启或清理main。保留main、迁移学习archive-transfer、原重构分支三条项目branch。

## 可重复命令与验收记录

无网络/provider/optimizer的新旧录制回放：

```sh
python -m scripts.run_al offline_replay --fixture tests/fixtures/llm_recorded_replay.json.gz
python -m scripts.run_al offline_replay --fixture /private/tmp/framework_v3_20261112/private_llm_snapshots/manifest.json
python -m scripts.run_al offline_replay --fixture /private/tmp/framework_v3_20261112/private_scientist_snapshots/manifest.json
python -m scripts.run_al offline_replay --fixture /private/tmp/framework_final_20261112/extended_scientist157_r2/manifest.json
QGEOGNN_TRAINING_EQUIVALENCE_MANIFEST=/private/tmp/framework_final_20261112/training/manifest.json \
QGEOGNN_END_TO_END_MANIFEST=/private/tmp/framework_final_20261112/end_to_end_snapshot/MANIFEST.json \
python -m pytest -q tests/test_training_equivalence.py tests/test_real_workflow.py
```

最后一条只核验已真实训练工件并做forward，不再优化。完整外部frozen/historical回归所需manifest环境名见README与tests/support；缺资源明确BLOCKED，不自动借main。

最终独立浅克隆：**332 passed / 0 skipped / 0 failures / 0 errors，373.703秒**；组成236 unit、39 historical_archive、57 frozen（包括17训练和4真实闭环回归）。clone无共享objects/alternates、无sparse，全部155文件独立展开，当前model/row_fit/workflow/application导入路径逐项位于clone。历史AST仅经显式QGEOGNN_HISTORY_REPOSITORY读取B中的固定Git对象；模型与批准标签均来自声明的独立readonly snapshot，没有借live main文件。清空全部私有manifest与PYTHONPATH、禁用user site时，另测236 passed，57外部工件明确BLOCKED skips，39历史项未选择；内置8case及补充r2的CLI真实回放另通过。

资源后复验 **33 passed / 0 skip**；文档18份、140链接全部通过。第一次整套331 pass、1个旧registry断言失败（仍要求所有轨迹NOT_VERIFIED）；更新为仅允许已实测Scientist157及谱系别名的有限offline资格后，236项unit重跑通过，最终独立clone完整332项通过。未删科学断言或放宽容差。

本机复用已准备的fish依赖，未声称空白环境安装或GPU资格。完整最终证据为临时CLONE_FULL_TESTS.xml/log、CLONE_COLD_TESTS.xml/log、POST_RESOURCE.xml、DOCUMENTATION.json、FINAL_ACCEPTANCE.json。除本报告外的路径/模式/blob摘要 **`f48007c6b8212d0f8ed616a60dc5da41148b3b562175f014abad979fad22bddb`** 绑定实际测试字节；最终只补充本验收记录，不改变代码、资源、配置或测试。

真实新AL采用 [ARCHITECTURE](ARCHITECTURE.md) 的schema3配置：validate/dry_run不打开标签或secret；authorized_real_run/resume需精确config/output授权，数值training+reveal，LLM另需provider；新请求、新候选标签和test策略开发未在本轮授权范围。未来NumericalAdvisor只有只读FeatureSnapshot接口，free32_numerical_guided_v1尚未注册，独立版本/配置/输出，不改baseline Prompt或新增科学算法。

临时证据统一位于`/private/tmp/framework_final_20261112/`，可能被系统清理；它们不是永久私有备份。原main私有runtime/checkpoint/请求及唯一原件保持原位，未上传Git。Git可恢复tracked原字节，不能据此宣称ignored、secret或旧环境已备份。
