# K=2 五种聚类算法实验记录

[结果表](report.md) · [原始精度汇总](summary.csv) · [运行脚本](run.py) · [环境与参数](manifest.json)

## 1. 固定输入

复用 [K=4 实验输入](../../formal/a_shared_baseline_v1/model_input.csv)。原预处理对 Frequency、Monetary、AvgOrderValue、ProductDiversity 取 log1p，再与 Recency、ActiveDays 一起标准化。已变换的矩阵直接使用，客户编号只作索引。校验编号唯一、4338 行 6 列及连续 float64 矩阵 SHA256 与原实验一致。

## 2. 从参数实验选择配置

|算法|参数|选择理由|
|---|---|---|
|K-means|K=2，k-means++，初始化 10 次|[K 扫描](../../study/a_shared_v1/configuration_summary.csv)三指标一致|
|GMM|2 个分量，full，初始化 3 次|同表中按几何指标选择，BIC 偏好 8 个分量|
|谱聚类|K=2，RBF，γ=0.1|[谱聚类报告](../../../docs/spectral_parameter_experiments.md)推荐，γ=0.5 时小簇仅 10 人|
|层次聚类|Ward，K=2|[21 组实验](../../b/full_20261124_v2/clustering/hierarchical/parameter_summary.csv)中 CH 最高，average 二分时小簇仅 4 人|
|DBSCAN 主实验|eps=1.25，min_samples=5|沿用[项目选优](../../b/full_20261124_v2/clustering/dbscan/selection.json)，已放宽最小簇限制|
|DBSCAN 备选|eps=0.65，min_samples=20|[30 组实验](../../b/full_20261124_v2/clustering/dbscan/parameter_summary.csv)中 CH 最高，覆盖率低于 80%|

DBSCAN 不接收 K。两种配置均实际产生两个非噪声簇。各选择基于已有扫描，未进行新一轮调参。

## 3. 复现与计时

在 Customer_Clustering 目录使用装有项目依赖的 Python。本次命令如下，重跑会更新本目录结果，原 K=4 目录保持不变。

```bash
/opt/anaconda3/bin/python results/comparison/k2_five/run.py
```

统一调用 algorithms.registry.cluster，threads=1。六种配置各预热一次，再按 0、42、2026 三个种子轮换执行顺序。perf_counter 只包围拟合和标签生成调用。18 次计时见 [timing.csv](timing.csv)，全量标签见 [labels.csv](labels.csv)。检查每次均有两簇，且 Ward 和两种 DBSCAN 重复输出一致。运行环境提示 numexpr 版本偏低和物理核探测警告，实验正常结束。耗时仅作本机参考。

## 4. 评分和验证

- native 使用各自有效客户。main 用主 DBSCAN 排除 32 人，alternative 用备选排除 918 人。保留全量拟合标签，仅在评分时筛选，各表之间不直接排名。
- 在同一六维空间用 evaluate_full 计算全样本欧氏轮廓系数、DBI 和 CH。[scores.csv](scores.csv) 共 34 行。coverage 和 noise 对应原始全量分配，small 和 large 对应评分集合。
- 三种随机算法计算均值、样本标准差和三个种子对的 ARI，见 [ari.csv](ari.csv)。确定性算法只计一次质量分，标准差及跨种子 ARI 留空。末尾另做跨算法 ARI 核验。
- 已核对 4338 名客户的 18 列标签无缺失，27 组跨种子 ARI 完整。全量 K-means、GMM、Ward、两种 DBSCAN 和种子 42 的谱聚类结果与既有参数表一致。

## 5. 如何解读

主表中谱聚类与 K-means 的轮廓系数相差约 0.0002，CH 也很接近。K-means 耗时更短。主 DBSCAN 覆盖 99.26%，但只分出 4 人的小簇，不能仅凭轮廓系数认定它更适合客户细分。备选覆盖 78.84%，其余 3420 人上与 GMM 的分组完全一致，结论不延伸到被排除的人群。共同样本由 DBSCAN 决定，调参与评价沿用同一数据，结果描述本批客户。

[实验一与实验二独立记录及评分表](experiments_1_2/README.md)
