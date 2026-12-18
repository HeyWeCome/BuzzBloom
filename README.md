# BuzzBloom 🌼🐝

> **🚧 Major Overhaul in Progress / 全面重构公告**
>
> We are currently conducting a **ground-up refactoring of BuzzBloom** to address longstanding methodological issues in microscopic Information Diffusion Prediction (IDP), including **temporal/structural data leakage**, **unfair evaluation protocols**, and **unrealistic closed-world assumptions**.
>
> The brand-new version of **BuzzBloom** is scheduled for release **before Chinese New Year 2027 (Spring Festival 2027)**.

---

## Why We Are Rebuilding BuzzBloom

After a thorough audit of existing IDP benchmarks and evaluation pipelines, we identified several systemic pitfalls that have long undermined fair comparison and real-world applicability in this field:

1. **Temporal & Structural Data Leakage**
   - Un-timestamped external social graphs (e.g., static `.net` follow tables) mix future edges into historical graphs, leaking future structural connections.
   - End-of-horizon entity aggregates and post-hoc feedback fields (e.g., final scores, comment counts, or unversioned user profiles) leak future popularity and activity into training and inference.
2. **Unfair & Unrealistic Evaluation Protocols**
   - **Closed-vocabulary assumption**: Traditional setups rely on fixed global user ID tables, preventing genuine inductive generalization to newly emerging users in open streaming environments.
   - **Artificial deduplication & masking**: Forcing one-shot participation by filtering or masking out prior participants distorts real-world participatory diffusion (where multi-round discussion and re-engagement drive ongoing spread) and hides memory shortcuts.
   - **Inconsistent splits & candidate pools**: Lack of strict global chronological splitting, concurrent-event isolation, and unified full-candidate ranking makes cross-model results difficult to compare fairly.

### What to Expect in the Next-Generation BuzzBloom
- **Strictly Leakage-Free Streaming Protocol**: Global chronological train/valid/test splits, strict concurrent-event isolation, pure causal temporal bipartite multigraphs without future-leaking static `.net` graphs, and audited zero-leakage intrinsic features.
- **Fair Dual-Dimension Diagnostics**: Exact full-candidate ranking over the dynamic streaming candidate pool $\mathcal{C}(t) = \mathcal{U}_{<t}$, reporting both **Seen / Unseen** (transductive vs. inductive generalization) and **Novel / Repeat** (new-audience diffusion vs. re-engagement) slices.
- **Decoupled & Extensible Architecture**: A clean modular framework separating *Representation*, *Network Backbone*, and *Scoring/Evaluation*, enabling seamless switching between **Transductive** and **Inductive** paradigms across modern real-world IDP benchmarks.

---

## Requesting Legacy Code

To avoid spreading outdated benchmarks and leaky evaluation practices during this transition, previous repository files have been temporarily archived offline.

If you need the **previous version of BuzzBloom** (e.g., for reproducing earlier experiments), please feel free to contact me via email:

📧 **Email**: [heywecome@gmail.com](mailto:heywecome@gmail.com)

I will be glad to send you the archived codebase directly via email. Thank you for your patience, support, and interest in BuzzBloom!

---

## 中文说明

我们目前正在对 **BuzzBloom** 进行**全面重构**，旨在从根本上解决微观信息传播预测（Information Diffusion Prediction, IDP）领域长期存在的若干关键问题：

- **数据泄露问题**：彻底剔除无时间戳的静态社交关注图（`.net`）以及采集末期汇总统计量、事后累积反馈等存在未来信息穿越的特征，确保严格因果性。
- **评估不公正与脱离现实的问题**：摒弃封闭式静态用户 ID 词表假设、不合理的划分方式及人为过滤/屏蔽历史重复参与的做法，在严格全局时间切分与同刻隔离下，基于开放流式候选池 $\mathcal{C}(t)=\mathcal{U}_{<t}$ 进行全候选精确排序，并同步拆解 **Seen / Unseen（归纳泛化）** 与 **Novel / Repeat（新受众扩散与老用户回流）** 诊断指标。
- **架构与基准升级**：引入全新清洗的原生信息传播数据集，构建完全解耦的「表征 + 网络结构 + 打分/评估」模块化框架，支持 **Transductive** 与 **Inductive** 双范式一键切换与公平对比。

**发布计划**：全新版本的 BuzzBloom 预计将于 **2027 年春节之前** 正式发布。

**获取历史版本代码**：为避免旧版协议继续带来误导，原仓库内容已暂时下线归档。如果您因复现实验等需要获取**以前版本的 BuzzBloom 代码**，欢迎通过邮件联系我（**[heywecome@gmail.com](mailto:heywecome@gmail.com)**），我会直接通过邮件将完整历史代码发送给您。感谢您的理解与关注！
