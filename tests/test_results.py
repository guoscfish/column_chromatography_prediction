"""Check the offline report against the same seed-level records as the CSV files."""
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "结果"


def test_offline_charts_match_seed_curves():
    page = (RESULTS / "实验图表.html").read_text(encoding="utf-8")
    payload = re.search(r'<script id="payload" type="application/json">(.*?)</script>', page, re.S)
    curves = json.loads(payload[1])["bench"]
    table = pd.read_csv(RESULTS / "01_4g选样逐轮误差.csv")
    columns = {
        "iv": "IVR", "ra": "随机", "co": "核心集", "cw": "CW-LCMD",
        "hy": "混合选样 K3", "che": "固定化学覆盖",
        "a63": "全程 Astra 6.3", "a63n": "Astra 6.3 三轮后换 IVR",
    }
    assert set(curves) == set(columns)
    for key, name in columns.items():
        values = table.pivot(index="划分", columns="轮次", values=name).dropna(axis=1, how="all")
        assert list(values.index) == [157, 887, 2357, 6101, 12203]
        assert list(values.columns) == list(range(11 if key.startswith("a63") else 37))
        np.testing.assert_allclose(curves[key]["y"], values, rtol=0, atol=1e-9)
    figures = re.findall(r'<option value="([^"]+)"[^>]* data-note=', page)
    assert len(figures) == 8
    for path in [f"{name}.png" for name in figures] + re.findall(r'data-table="([^"]+)"', page):
        assert (RESULTS / path).is_file(), path


def test_handoff_discloses_recovered_and_guided_batches():
    handoff = pd.read_csv(ROOT / "studies/astra/handoff.csv")
    assert len(handoff) == 70
    assert not handoff.duplicated(["arm", "seed", "L"]).any()
    # Only the IVR arm was matched to local receipts. Both arms have linked checkpoints.
    assert handoff.local_receipt_checked.equals(handoff.arm.eq("N"))
    first = pd.read_csv(ROOT / "studies/astra/rounds.csv")
    start = first[(first.arm == "6.3 Astra/xhigh") & (first.budget == 429)].set_index("seed")
    assert len(start) == 5
    for (_, seed), chain in handoff.groupby(["arm", "seed"]):
        chain = chain.sort_values("L")
        assert chain.L.tolist() == list(range(461, 654, 32))
        assert chain.source_checkpoint.tolist() == [start.loc[seed, "checkpoint_sha256"], *chain.checkpoint.iloc[:-1]]
    assert handoff[handoff.arm == "N"].completion_source.eq("ivr").all()
    assert handoff[handoff.arm == "S"].completion_source.value_counts().to_dict() == {
        "original": 17, "recovered_original": 2, "recovered_patch": 1,
        "guided": 14, "guided_resubmission": 1,
    }
