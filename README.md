# 柱色谱研究归档 · 2026-12-24

这里保存整理前额外留存的研究资料和 [17 份汇报与复算材料](柱色谱实验/)。日常使用请看 [main](https://github.com/guoscfish/column_chromatography_prediction/tree/main)。归档分支有独立的提交历史，无需合入主分支。

## 恢复原始文件

本分支保留原始[归档说明](归档说明.md)和 [SHA256SUMS](SHA256SUMS)。说明中「仅保存在本机」描述的是上传前的状态。大压缩包按原始字节顺序分成 12 卷，每卷最多 48 MiB，无需 Git LFS。

在仓库外运行以下命令，将分支下载到新目录并还原全部 20 个文件。需要 Git 和 Python 3.9 或以上版本。

```bash
git clone --depth 1 --single-branch --branch archive/pre-cleanup-20261224 https://github.com/guoscfish/column_chromatography_prediction.git column-archive
cd column-archive
python3 restore.py
```

脚本先核对每一卷，再检查拼接后的压缩包和所有原文件。默认恢复到当前目录下的 `柱色谱整理前_20261224/`。如需指定其他位置，可用 `python3 restore.py 新目录`，目标路径不能已存在。

进入恢复目录后，可用以下命令独立复核压缩包和 17 份资料，并列出其中的研究记录。

```bash
cd 柱色谱整理前_20261224
shasum -a 256 -c SHA256SUMS
tar -tzf 新增研究资料.tar.gz
```

`新增研究资料.tar.gz` 含 7,959 个条目。整理前已经提交的项目文件另见 [28924262b](https://github.com/guoscfish/column_chromatography_prediction/tree/28924262b76af9c5542ac193dcaf3a003923af6d)。旧缓存、临时模型和全部服务请求不在本次归档范围内。
