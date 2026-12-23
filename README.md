# 美国六州县级冬小麦单产预测与减产风险分析

本项目面向 2004–2023 年的 CY-Bench 六州子集。每个样本为一个县在一个收获年的单产（t/ha）。提出的模型用环境时序查询后续冠层响应，再聚合同年邻县的表征。正式主模型在两路时滞注意力前逐日拼接农学知识，风险分析全程不调用生成模型。

## 运行

Linux，建议 Python 3.11 或 3.12。进入仓库根目录，在独立环境中运行。GPU 服务器可先安装匹配驱动的 PyTorch。数据目录直接放九张表，文件名格式为 meteo_wheat_US_filtered.csv 等。输入不随代码分发。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
DATA=/data/US-processed
python -m wheat.prepare "$DATA"
```

默认不收费、不联网训练。完整知识实验需设置以下环境变量，服务需兼容 chat/completions 与 embeddings，地址含版本前缀。仅在授权后使用。先生成 13 份 JSON，检查知识内容后再批量嵌入。接口需支持 JSON 对象和批量嵌入。仅发送指标元数据、提示词和生成文本。未核实的单位不猜测。

```bash
export WHEAT_API_BASE=https://your-provider.example/v1
export WHEAT_CHAT_MODEL=your-chat-model
export WHEAT_EMBED_MODEL=your-embedding-model
read -rs -p 'API key: ' WHEAT_API_KEY
export WHEAT_API_KEY
python -m wheat.knowledge generate
# 暂停，逐项复核打印目录中各 JSON 的 note，必要时修订后继续
python -m wheat.knowledge embed
unset WHEAT_API_KEY
python -m wheat.train --mode proposed
python -m wheat.risk artifacts_daily/proposed_knowledge/42
python -m wheat.explain artifacts_daily/proposed_knowledge/42
python -m wheat.report artifacts_daily/proposed_knowledge/42
```

`bash run.sh "$DATA"` 在已有知识库时重建面板并只训练正式主模型，兼容原有 --llm 参数。仅做无知识试跑用 `python -m wheat.train --mode no_llm`。相同目录与种子会覆盖旧结果。切换预测日、数据版本或超参数时，请给 prepare 和 train 同时传入新的 --out 目录，后续分析指向对应子目录。勿将试跑与正式结果混合。配置在预处理时写入面板，修改 settings.json 后须重新预处理。

## 章节与实现

|章节|入口|方法与输出|
|---|---|---|
|4.2 数据质量与对齐|wheat/prepare.py|按县与收获年构建面板，输出 coverage.csv、review.csv 和 panel.npz|
|4.3 农学知识|prompt.txt、wheat/knowledge.py|10 项动态环境变量及 3 项静态土壤属性分别生成七维度文本，按指标嵌入|
|4.4 多模态滞后|wheat/model.py 中 LagAttention|气象和水分作为查询，BiLSTM 编码 NDVI、FPAR，学习县年、日期及注意力头特异的偏移|
|4.5 空间融合|CountyTransformer|Haversine 距离最近 8 县加自身，用负平方距离偏置和残差前馈层更新|
|4.6 输出|Forecast、objective|拼接静态属性，输出非负均值及有序 Q10、Q50、Q90，优化 MSE、分位损失及延迟正则|
|5 实验|wheat/train.py、report.py|验证 RMSE 早停，保存权重、历史、注意力与预测，汇总误差和区间覆盖率，输出 PNG/PDF|
|6 风险|wheat/risk.py、explain.py|风险混淆矩阵、分类指标、空间统计及积分梯度|

### 数据边界

- 科罗拉多、堪萨斯、内布拉斯加、俄克拉荷马、南达科他和得克萨斯。原标签 winter_wheat 已统一为 wheat。2004–2016 训练，2017–2019 验证，2020–2023 测试。县空间范围固定，评估已知地区跨年份预测，未验证跨州迁移。
- 输入按县历 SOS 至收获年 5 月 15 日（不晚于 EOS）逐日保留，不做月平均。该历无法代表上年秋播到收获的全周期。遥感按合成结束日归档，NDVI 加 7 天，FPAR 取旬末。真实发布延迟、产品回溯平滑和静态掩膜年份仍需核实，实验属于历史回测。
- 动态输入为 8 个气象变量、2 个水分变量、2 个遥感变量及对应观测标记。缺测填训练期各变量全期均值，遥感均缺的键被屏蔽。土壤排水等级独热编码，作物面积取 log1p。静态掩膜面积为零仅标记。未对真实极端气候裁剪。产量、总产量及收获面积不作为输入。
- 空间层每次输入一年全体县。无标签县可贡献同时可用的特征，损失和精度仅统计有效标签。未核实零值不参与训练评估。县质心距离并不等于地块相邻。
- days 为年积日，0 表示尾部填充。两路遥感分别提取有效观测按日期排序，独立 BiLSTM 编码，不插值。对每个环境日 i，按遥感可用日 j 计算 Δ=j−i，屏蔽负值。注意力附加 −(Δ−τ)²/(2σ²)，τ 范围 0–30 天，前 5 轮固定 15 天（短试跑最多总轮数的三分之一），σ 范围 2–14 天。这些是可调模型假设。两路响应门控相加，缺失分支贡献为零，保留环境残差，再进入时间 Transformer 和空间层。临近截止日的候选窗口被截短。编码器可利用预报日前整段上下文，注意力与 τ 仅表征模型关联，无法证明生理因果或精确响应时间。

### 知识与数值如何结合

prompt.txt 以独占一行的三个短横线分隔系统与用户消息。完整字段定义见 wheat/knowledge.py。生成缓存按提示词签名分目录，已有文件会复用。更换服务或模型请使用新输出目录并为 prepare、knowledge 和 train 统一指定 --out。embed 验证字段、长度和顺序，无法自动保证农学正确性。训练读取 knowledge.npz，保存实际使用的 knowledge_used.npy 供归因复现。

13 行语义向量分别做 L2 归一化，共享投影到 32 维。由投影生成各指标的门控斜率和截距，对逐日标准化观测计算 sigmoid，缺测变量权重为零。静态土壤属性的权重广播至各有效日。每天独立归一化 13 项权重，得到 32 维知识表示。与当天 48 维环境表示拼接，经 80→48 线性投影、LayerNorm、GELU 和 Dropout 后，供两路注意力查询、滞后中心估计和环境残差使用。遥感仅参与后续响应编码。空间输出只与静态特征拼接。预热时滞后中心固定，解除预热且滞后层权重更新后才随输入变化。

此前逐日版的 panel.npz 和同提示词的 knowledge.npz 可以复用。旧知识融合权重必须重新训练，训练前请备份同名输出。旧 artifacts 中的阶段面板和权重不能复用。新训练请从 prepare 开始。注意力图横轴为产品可用日，纵轴为环境日，每个环境日仅对有可用响应的县求平均。

### 实验与解释

基线 xgboost、lstm、bilstm、transformer、cross。cross 关闭知识、空间和滞后核，保留方向掩码。完整模型 proposed 默认加载本地知识库。逐项消融 no_lag、no_space、no_llm、no_water、no_remote。no_water 将两项水分的数值和知识权重同时置零。no_remote 同时绕过跨模态层。可选批量入口 --mode all 需加 --llm 才包含主模型。报告建议并列 RMSE、MAE、R²、80% 区间覆盖率和平均宽度。分位数不直接等于减产概率。

风险基准只使用训练年份。至少 8 年的县使用线性趋势，外推限制在历史均值的 70% 至 130%。其余按 5 个州均值伪观测收缩。预测和实际都用 1−单产/基准，按 10%、20% 划分 0、1、2 级，无标签实际类别为 −1。规则属于研究假设，应对阈值做敏感性分析。评估以有标签县为准，空间统计覆盖全部特征县。Moran's I 和 LISA 使用不含自己的等权近邻、双侧置换和年度内 BH 校正。正式局部分析建议提高置换次数至 19999 以上，999 次时最小 p 值为 0.001。

积分梯度固定邻域、静态属性和缺测位置，以训练期全县各变量均值为参照，解释本县预测均值的变量贡献（t/ha）。检查 integration_error，必要时增加 --steps 至 64 或 128。它不解释全部空间来源。后端没有 LLM 管理建议。

数据与变量出处见 [CY-Bench](https://github.com/WUR-AI/AgML-CY-Bench)。盲审时建议提供代码快照、配置、运行环境、随机种子、匿名化的日志与数据获取方式，不提交密钥、原始数据或个人路径。
