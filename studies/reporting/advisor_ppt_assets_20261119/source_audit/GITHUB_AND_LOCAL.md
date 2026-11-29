# GitHub 与本地来源核对

2026-11-19（北京时间）对两个配置远端执行 `git ls-remote --symref`，并在独立临时裸仓库执行 `git fetch --no-tags --filter=blob:none` 验证所有分支引用。工作仓库的 `.git/FETCH_HEAD` 在当前沙箱只读，因此正式抓取写入临时目录。两次读取得到相同结果。

| 引用 | GitHub 抓取 SHA | 本地对应引用 | 对照 |
|---|---|---|---|
| origin/main（默认） | `dff586d0d59e6821cee0a83f4fabae5a79a16d0a` | 当前 main 及 origin/main | GitHub、工作树 HEAD、附件基准一致 |
| origin/codex/archive-transfer-20261028 | `dadd2281fba01eb4414128cbf9feb2859c78544b` | codex/archive-transfer-20261028 | 一致 |
| origin/codex/repository-architecture-20261109 | `15dec20993df59a72dca8772431417fe0f864591` | origin 同名远端跟踪引用 | 一致；本地同名分支额外有 `6953e44612acb4fc74f45c212d5833be2eb811d6`，比远端领先 1 条提交 |
| upstream/main（默认） | `2b9c611fedc4f80104555821fb8122b8314bd8f5` | upstream/main | 一致 |

`main` 与远端架构分支为分叉关系，分别有 18 与 11 条独有提交。本次以已合并五 seed EPIG 和导师图源的 origin/main 为研究基准。归档转移分支和架构工作树仅核对引用。附件的基准与当前 origin/main 无新旧差异。

使用本地额外归档时，输出源清单会把未由 Git 跟踪的输入标为本地文件，并记录 SHA-256。研究文件最后修改提交与审计基准提交分别记录。开始时的两个状态文件的路径见 [初始盘点](../SOURCE_INVENTORY.md)。
