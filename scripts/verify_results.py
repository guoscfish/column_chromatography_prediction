"""在空的临时目录离线复算结果。保留当前目录中的每份原表。"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Historical fits, predictions and replay receipts, stored without checkpoints.
ARCHIVES = {
    "studies/4g/loading/model/fits": "57785a5c06ef0feb9984418d5d0027209e5c4524296c510f4d123eb052da9f8e",
    "studies/4g/sampling/runs": "73df5a83614480ee55979c204ab84c1340c70be6039c9d1edeabfd45be322845",
    "studies/chiral/results/replay": "e267757b050c982cf46976dc988cc0892c1b504fe9c935f27cbbf9075cbfd07e",
}


def restore(work, directory, expected):
    archive = ROOT / f"{directory}.tar.xz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError(f"压缩包校验失败 {archive}")
    dest = work / directory
    with tarfile.open(archive, "r|xz") as stream:
        for entry in stream:
            path = (dest / entry.name).resolve()
            if not entry.isfile() or not path.is_relative_to(dest.resolve()):
                raise ValueError(f"意外的归档路径 {entry.name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as output:
                shutil.copyfileobj(stream.extractfile(entry), output)


def verify(work, full):
    def run(script, *args):
        print(f"复算 {script}", flush=True)
        result = subprocess.run([sys.executable, "-B", script, *args], cwd=work,
                                stdout=subprocess.PIPE, text=True)
        if result.returncode:
            print(result.stdout, file=sys.stderr)
            result.check_returncode()

    ignore = shutil.ignore_patterns("__pycache__", ".mpl", "*.tar.xz", "runtime", "raw",
                                    "logs", "input", "fits", "runs", "replay", "smoke")
    for folder in ("studies/4g", "studies/astra", "studies/chiral", "studies/external"):
        shutil.copytree(ROOT / folder, work / folder, ignore=ignore)
    for name in ("scripts/results.py", "studies/active_learning/long_horizon/per_round.csv",
                 "dataset/4g_baseline/canonical_4g.csv"):
        (work / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, work / name)

    if full:
        for folder in ("studies/active_learning/qgeognn_v2_row_sequential_b32",
                       "studies/active_learning/qgeognn_v2_row_small_batch_benchmark/splits"):
            shutil.copytree(ROOT / folder, work / folder, ignore=ignore)
        for name in ("studies/active_learning/graph_inputs.py", "docs/data_consumption_register.json"):
            (work / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / name, work / name)
        # Start without the summaries used by the quick path.
        for name in ("4g/loading/model/tables/seed_primary.csv", "4g/sampling/analysis/rounds.csv",
                     "4g/sampling/analysis/simple_areas.csv", "4g/reference/overview.csv",
                     "chiral/results/summary.csv", "chiral/results/subjects_all.csv",
                     "chiral/A3/overlap.csv", "chiral/A3/summary.csv"):
            (work / "studies" / name).unlink(missing_ok=True)
        for table in (work / "studies/chiral/opportunity").glob("*.csv"):
            table.unlink()
        for folder, expected in ARCHIVES.items():
            restore(work, folder, expected)
        for script in ("4g/loading/model/prepare", "4g/loading/model/analyze",
                       "4g/sampling/summarize", "4g/sampling/simple", "4g/reference/summarize",
                       "chiral/evaluate", "chiral/A3/evaluate", "chiral/opportunity/bounds"):
            run(f"studies/{script}.py")

    for script in ("studies/astra/replay.py", "studies/4g/controls/analyze.py",
                   "studies/external/mcmrt.py", "studies/external/odh.py", "scripts/results.py"):
        run(script)
    tables = {p.relative_to(ROOT) for p in (ROOT / "结果").rglob("*.csv")}
    actual = {p.relative_to(work) for p in (work / "结果").rglob("*.csv")}
    if len(tables) != 11 or tables != actual:
        raise ValueError(f"请检查结果文件列表 {tables ^ actual}")
    if full:
        tables.update(Path("studies/chiral") / p for p in (
            "A3/overlap.csv", "A3/summary.csv", "opportunity/A1_all.csv",
            "opportunity/A2_all.csv", "opportunity/A3_all.csv", "opportunity/overlap_other.csv",
        ))
    for table in sorted(tables):
        expected, actual = pd.read_csv(ROOT / table), pd.read_csv(work / table)
        pd.testing.assert_frame_equal(actual, expected, obj=str(table), rtol=1e-8, atol=1e-9)
    print(f"已核对 {len(tables)} 张表，列名、行序和数据一致。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="从逐批记录、预测和训练历史重新统计")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("请用默认 Python 模式运行，保留统计脚本中的断言。")
    with TemporaryDirectory() as temporary:
        verify(Path(temporary).resolve(), args.full)
