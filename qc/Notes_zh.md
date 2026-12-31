# 比利时站点分片的观测覆盖核验

本说明保留早期复核的来源与方法，以下离线步骤适用于恢复上游输入之后的研究副本。精简版的完整目录和执行顺序以根目录 EDITION.md 为准。

本目录用于离线复算 6 小时降水研究的事后质量检验。EUPPBench 的 belgium 分片包含 28 个比利时站及卢森堡 06590。RMI 指比利时皇家气象研究所。这里只核验公开记录及固定评分的敏感性，重新拟合的结果由模型实验另行给出。

## 最重要的结果

+24 h 与 +48 h 都落在 00 UTC。每个时效对应 28 个 RMI 站 × 4,074 个训练日期，验证期各覆盖 28 × 730 个站日。两时效的验证日期有 729 天重合，不能把两列相加作为独立观测量。

| RMI 与 EUPPBench 同站号、同有效时刻匹配 | +24 h | +48 h |
|---|---:|---:|
| 训练期 RMI 缺整行 | 19,288 | 19,320 |
| 训练期有行但降水字段为空 | 11,520 | 11,608 |
| 以上两类中 EUPPBench 为精确零 | 30,808 / 30,808 | 30,926 / 30,928 |
| 训练期 RMI 有雨量 | 83,264 | 83,144 |
| 其中时长字段明确标为 6 小时 | 65,672 | 65,548 |
| 验证期 RMI 缺整行 | 273 | 273 |
| 验证期有行但降水字段为空 | 1,466 | 1,471 |
| 以上两类中 EUPPBench 为精确零 | 1,739 / 1,739 | 1,744 / 1,744 |
| 验证期 RMI 有雨量且标为 6 小时，数值与 EUPPBench 相同 | 18,701 | 18,696 |
| 全 116 站归档评分的 M2 减调整后原始集合，mm | −0.002656 | −0.000612 |
| 仅在验证时去掉 RMI 无对应雨量的站日，mm | −0.002267 | −0.000186 |

合并两个验证时效后，2017-01-02 至 2019-01-02 去重有 20,468 个 RMI 站日，其中 1,745 个在公开表无对应雨量，在 EUPPBench 全为零。其余 18,723 个的时长码均为 1，数值全部相符。比较绝对容差为 10⁻⁷ mm。未用数值是否相等来选择训练时段或构建报量可得性表。

RMI 的公开接口与 EUPPBench 可能使用同一批气象报告，且归档修订日期可能不同。上述重合支持把缺乏公报支持的零单列为不确定观测。无法据此区分上传前、转换中或公共接口的数据处理，也无法判定每个有争议的时窗实际降水多少。保留有报量的样本会改变日期、站点、季节和事件构成。单独删去验证样本的变化包含样本组成变化。此处不把任何完整案例子集当作无偏真值。

## 三种筛选怎样使用

1. **公开序列起点。** 以站号匹配 RMI 的 SYNOP 与 AWS 元数据，取任一网络下所有同号历史记录最早的 date_begin。仅在 12 个后起站剔除严格早于 mask_end_exclusive 的有效时刻。6447 的前后两段均计入，保留旧址资料。同一区域另一个站号 6446 不拼接。保留所有内部空档及 06590。+24/+48 两个训练集合分别排除 15,640 / 15,636 条，全为零。date_begin 指已查公开记录起点，不能等同于首次建站、每个传感器可用日或首次正式投运日。
2. **有报量。** 仅对 28 个 RMI 站，以站号和 00 UTC 有效日期为键，保留 record_mask.csv.gz 中出现的行。该表包含所有非空 PRECIP_QUANTITY，包括明确报零的记录和少数未标时长的记录。其他站不受该表约束。
3. **明确标记 6 小时。** 上一项再要求 PRECIP_RANGE = 1。RMI 当前文档将 1、2、4 分别定义为过去 6、12、24 小时，00 UTC 报量名义覆盖 17:50 至 23:50 UTC。1997–2002 年 28 站 00 UTC 的 28,997 个非空报量全部标 2。Deurne 1997 年有 296 个与 NOAA 受限 6 小时报量配对的 RMI 值均标 2，其中 265 个数值一致。历史字段与现行解释间有歧义，不能推断所有旧报量实际都是 12 小时。此项会压缩早期样本，解释时需同时考虑年代变化。

三项均不替换 EUPPBench 的雨量。两种基于公开报量的方案在验证期选中完全相同的样本。训练期少数配对有差异，详见 amount_exceptions.csv。RMI 无量且 EUPPBench 为正的两个 +48 h 样本也在表中。各方案的训练和验证分母应分开报告。

## 核实到的具体案例

- **Stabroek 06438** 的 RMI SYNOP 与 AWS 均从 2012-08-05 起。WIGOS 为 0-20000-0-06438，SYNOP 经纬度与 EUPPBench 一致。RMI 和 EUPPBench 首个非零 00 UTC 报量都在 2012-08-14。更早的 22,775 个去重后六小时样本在两网公开起点前，全部是零。RMI 另记 2014 年 2 月投入业务的新自动站，不能据此否定 2012 年已有公开观测。+24 h 的 3,158 个连续采样零中，3,154 个在公开起点前，同一组日期距该站约 16.05 km 的 Deurne 报正降水 654 次。仅按公开起点筛去前段，+24/+48 样本的 95% 分位数从 0.1/0.1 升到 2.90/2.76 mm。阈值采用 median_unbiased 方法，验证期严格超阈计数由 162/161 降至 44/45。这里用原 730 日固定验证样本单独考察阈值，未同步删去验证期无报量日。
- **Spa 06490 和 Saint-Hubert 06476** 在 2003-10-27 至 2007-11-07 的 843 个 +24 h 采样日期 00 UTC 都为零，同日 12 UTC 分别有 255 和 286 个正值。2005 全年两站在 RMI 和 NOAA ISD 都不见 00 UTC 报告，NOAA 在 12 UTC 分别有 341 和 364 个报告。其他时次与邻站有雨只能揭示零值异常，不能直接填补对应 6 小时。
- **Saint-Hubert 验证期** 的 +24/+48 样本有量记录仅 21/20 条。2018 年 RMI 365 条 00 UTC 报告的雨量全部为空，NOAA 361 个 00 UTC 报告中有 276 个带 6 小时字段，全部写作缺测码 9999。EUPPBench 2018 年四个时次共 1,460 个值全部为零。
- **卢森堡 06590** 不在比利时 RMI 表中。2002 年 EUPPBench 365 个 00 UTC 值全为零，NOAA 同号码有 104 个受限正雨量记录。落在 +24/+48 样本的分别为 63/58 个，其中 ≥1 mm 有 34/33 个。NOAA 与 EUPPBench 所列坐标略有差异，同号不能证明同仪器。不要把 RMI 两套筛选外的资料称为已通过全站质量控制。建议保留整体排除该分片 29 站的对照。
- 所查 NOAA ISD 历史站表中未见 064380 的行，不以邻站替代 06438 的台站历史，也不把 ISD 的收录起点作为 RMI 站点的建站日。

## 复算

推荐使用已安装 NumPy、pandas、PyArrow 的 Python 3.12 环境。运行时填写本包中同时含 evidence/ 和 results/ 的输入路径，结果目录需是新目录。主脚本仅从本地读取，输出与 tables/ 同结构的结果。比较 gzip 压缩表时应比较解压后的内容。

```sh
python -B audit.py ../package/inputs_local ../replay_qc
```

- coverage_summary.csv 和 coverage_by_station.csv 给出两个时效、训练与验证的逐组及逐站计数。verification_unique.csv 按相同验证日期去重。
- station_mask.csv、record_mask.csv.gz 是两种外部条件表。站号以整数存储，四位数前补 0 即五位 WMO 站号。record_mask 中 valid_time 均为 UTC 00 时。缺整行与降水量为空分别统计。rmi_annual.csv 的 range1 和 range2 统计时长字段非空且等于对应代码的行，包括有时长但雨量为空的行。主表只统计时长与报量均可用的行。
- beginnings.csv 与 long_runs.csv 提供各站最早记录、连续零段、其他时次、邻站比较。连续零按同一时效的连续**采样日期**定义，未要求相邻两条记录恰好间隔一天。采样零段 ≥300 条时，另用该段首尾日期内全部日历日核验。邻站按大圆距离选择历史公开起点不晚于 1997-01-01 的另外三个 RMI 站。排除目标站，未用雨量决定远近。邻站本身也可能缺报。
- threshold_sensitivity.csv 只重算阈值和超阈个数。score_sensitivity.csv 保持原分数及训练不变，仅剔除指定验证记录。负差值表示原归档上 M2 平均损失较低。不能把这份表与重拟合后的结果混用。
- noaa_check.csv 按站、年、UTC 时次汇总独立档案抽查。2000、2002、2005、2015、2018 年对照五个站，另查 Deurne 1997 年和 Saint-Hubert 2017 年，合计 27 个站年。ISD 与 RMI 可能接收相同原始报告。按整点同一时刻计一次，AA1–AA4 的时长 06、深度非 9999 构成 AA6_numeric。受限比较另要求状态码 9，质量码 1 或 5，排除同一时刻互相冲突的量。此保守子集会系统排除部分年份的带状态码正值，restricted_wet6 不用于估计湿日比例。深度单位为 0.1 mm。AA6_missing9999 专计标 06 且雨量为 9999 的记录。不同年、站点、档案及状态码不可简单互换。

## 资料来源和可选重新获取

本次公共资料于 2026-12-28 UTC 访问。原始站点开放数据由比利时皇家气象研究所（Royal Meteorological Institute of Belgium）提供。SYNOP 及站表在此选取字段、筛选 UTC 时刻、排序和压缩，保留原始量与缺测区别。[RMI 条款](https://opendata.meteo.be/termsandconditions)及[联邦数据目录](https://publish.geo.be/geonetwork/srv/api/records/RMI_DATASET_SYNOP)列出 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名要求。本说明和分析未经资料提供方审定。

- [RMI 站表与 WFS 说明](https://opendata.meteo.be/faq) · [SYNOP 站表](https://opendata.meteo.be/service/ows?service=wfs&version=2.0.0&request=GetFeature&typenames=synop:synop_station&outputformat=csv) · [AWS 站表](https://opendata.meteo.be/service/ows?service=wfs&version=2.0.0&request=GetFeature&typenames=aws:aws_station&outputformat=csv)
- [SYNOP 时长和降水定义](https://opendata.meteo.be/documentation/?dataset=synop&lang=en) · [AWS 说明](https://opendata.meteo.be/documentation/?dataset=aws&lang=en) · [RMI 机构史 2014 年条目](https://regclim.meteo.be/nl/over-het-kmi/geschiedenis/het-koninklijk-meteorologisch-instituut-van-belgie-de-uitdagingen-van-de-21ste-eeuw-2011)
- [NOAA NCEI ISD](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) · [站表](https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv) · [格式手册第 13–14 页](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf) · [2018 年 Saint-Hubert 文件](https://noaa-global-hourly-pds.s3.amazonaws.com/2018/06476099999.csv) · [2002 年 Luxembourg 文件](https://noaa-global-hourly-pds.s3.amazonaws.com/2002/06590099999.csv)
- [EUPPBench 项目](https://eupp-benchmark.github.io/pages/datasets-description.html) · [站点观测来源](https://github.com/EUPP-benchmark/intake-eumetnet-postprocessing-benchmark/blob/main/DATA_LICENSE)。站点观测摘自 EUPPBench v1.0，保留数值，将米转为毫米，按有效时间去重。时刻依据实际数组而非网页的起报时次概述。核验 81,477 个训练候选窗口及 14,600 个预报候选窗口，共享相同时刻的数值完全一致。归档中 29,215 个历史和 2,936 个预报唯一时次用于跨时次检查。原始来源及许可随总包保留。

如需刷新数据，在空目录按下列命令获取，遵守 RMI 下载限额，达到限制后等待官方窗口恢复。更新后接口可能修订结果。第 4 条命令需要本地 Zarr 归档和 zarr 2.x。离线复算不需要执行以下操作。

```sh
python retrieve.py data metadata
python retrieve.py data rmi
python retrieve.py data noaa
python extract.py /path/to/station_zarr_parent ../package/inputs_local data/eupp_6h.csv.gz
```
