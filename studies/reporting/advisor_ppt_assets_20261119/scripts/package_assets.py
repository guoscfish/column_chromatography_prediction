"""Build human and machine-readable provenance and a checked Work handoff ZIP."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from urllib.parse import urlparse
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from PIL import Image
from pypdf import PdfReader

OUTPUT = Path(__file__).resolve().parents[1]
REPO = OUTPUT.parents[2]
LEGACY = REPO / "studies/reporting/advisor_ppt_20261118"
ATTACHMENTS = Path("/Users/fish/Downloads/柱色谱汇报_内容与指令")
BASIS = "dff586d0d59e6821cee0a83f4fabae5a79a16d0a"
VERIFIED_PDF_HASHES = {
    "https://proceedings.iclr.cc/paper_files/paper/2026/file/85381f4549b5ddf1d48e2e287d7d3d15-Paper-Conference.pdf":
        "9bce8ffa9362367ff366522d10e36977722848c2f8e2059def63b0cf0b27ef5f",
}
P24_AUDIT_SOURCES = (
    "studies/active_learning/gollum_adaptation_fusion_20261106/NEXT_STAGE_DECISION.md",
    "studies/active_learning/gollum_adaptation_fusion_20261106/PHASE3_RESULTS.md",
)
FIELDS = (
    "id", "ppt_page", "title_cn", "source_paths", "commit_sha", "source_sha256",
    "protocol", "seeds", "budget", "metric", "denominator",
    "what_claim_supported", "what_claim_not_supported", "status", "disposition",
    "files", "file_sha256", "data_paths", "script_paths", "qa",
)
REQUIRED_DOCS = (
    "SOURCE_INVENTORY.md", "NUMERIC_AUDIT.md", "MISSING_AND_PENDING.md",
    "FACT_CORRECTIONS.md", "README.md",
)
EXPECTED_PAGES = {
    "P03", "P06", "P07", "P08", "P10", "P11", "P12", "P13", "P15", "P16",
    "P17", "P18", "P19", "P20", "P26", "P27", "P28", "P30", "P31",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def record(identifier):
    if urlparse(identifier).scheme in ("http", "https"):
        return {"kind": "external_primary_source", "url": identifier,
                "sha256": VERIFIED_PDF_HASHES.get(identifier), "last_change_commit": None}
    if identifier.startswith("附件/"):
        path = ATTACHMENTS / identifier.removeprefix("附件/")
        return {"kind": "user_attachment", "sha256": digest(path),
                "last_change_commit": None, "bytes": path.stat().st_size}
    path = REPO / identifier
    if not path.is_file():
        raise FileNotFoundError(identifier)
    tracked_commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", identifier],
        cwd=REPO, text=True,
    ).strip()
    kind = "repository_snapshot" if tracked_commit else "local_archive"
    if path.is_relative_to(OUTPUT):
        kind = "generated_asset"
    result = {"kind": kind, "sha256": digest(path),
              "last_change_commit": tracked_commit or None, "bytes": path.stat().st_size}
    if tracked_commit:
        in_head = subprocess.check_output(["git", "show", f"{BASIS}:{identifier}"], cwd=REPO)
        result["matches_basis_blob"] = sha256(in_head).hexdigest() == result["sha256"]
    return result


def archive_name(identifier, display=False):
    path = REPO / identifier
    if display:
        return f"plots/{path.name}"
    if path.is_relative_to(OUTPUT):
        return str(path.relative_to(OUTPUT))
    if path.is_relative_to(LEGACY):
        return f"legacy/{path.relative_to(LEGACY)}"
    return f"repo_sources/{identifier}"


def as_list(value):
    return value if isinstance(value, list) else [value] if value else []


def display(value):
    if isinstance(value, list):
        return " · ".join(str(item) for item in value)
    return str(value)


def checked_formats(paths):
    by_format = {Path(path).suffix: REPO / path for path in paths}
    # Every display triplet has one figure; supplementary assets can have their own CSV fields.
    assert by_format.keys() == {".png", ".svg", ".pdf"}, paths
    with Image.open(by_format[".png"]) as png:
        assert png.size in ((3840, 2160), (4000, 2250)), (paths, png.size)
        png_size = png.size
        png.verify()
    pdf = PdfReader(by_format[".pdf"])
    assert len(pdf.pages) == 1, paths
    page = pdf.pages[0]
    assert abs(float(page.mediabox.width) / float(page.mediabox.height) - 16 / 9) < 0.01, paths
    svg = ElementTree.parse(by_format[".svg"]).getroot()
    width, height = (float(n) for n in svg.attrib["viewBox"].split()[-2:])
    assert abs(width / height - 16 / 9) < 0.01, paths
    ns = {"svg": "http://www.w3.org/2000/svg"}
    assert not svg.findall(".//svg:image", ns), f"Raster image embedded in SVG {paths}"
    return {"png_pixels": list(png_size), "svg_live_text": bool(svg.findall(".//svg:text", ns)),
            "pdf_pages": len(pdf.pages), "svg_has_raster_images": False}


def add(member, source, package):
    if member in package and package[member] != source:
        raise ValueError(f"Conflicting archive member {member}: {source}")
    package[member] = source


def generate():
    current_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    assert current_commit == BASIS, (current_commit, BASIS)
    rows = [
        row
        for part in sorted((OUTPUT / "qa").glob("*_assets.json"))
        for row in json.loads(part.read_text())
    ]
    rows.sort(key=lambda row: (row["ppt_page"], row["id"]))
    assert len({row["id"] for row in rows}) == len(rows), "Duplicate figure IDs"
    assert {row["ppt_page"] for row in rows} == EXPECTED_PAGES, "Missing or unexpected display pages"
    sources, package, stats = {}, {}, {}
    for row in rows:
        for key in ("source_paths", "files", "data_paths", "script_paths"):
            row[key] = as_list(row[key])
        for key in ("source_paths", "files", "data_paths", "script_paths"):
            for identifier in row[key]:
                if identifier not in sources:
                    sources[identifier] = record(identifier)
                if key != "source_paths":
                    add(archive_name(identifier, display=key == "files"), REPO / identifier, package)
        source_records = {identifier: sources[identifier] for identifier in row["source_paths"]}
        row["commit_sha"] = BASIS
        row["source_sha256"] = {key: item["sha256"] for key, item in source_records.items()}
        row["file_sha256"] = {key: sources[key]["sha256"] for key in row["files"]}
        row["archive_files"] = [archive_name(path, display=True) for path in row["files"]]
        stats[row["id"]] = checked_formats(row["files"])
        assert row["status"] in {"verified", "exploratory", "proposed"}, row["id"]
        for key in FIELDS:
            assert key in row, (row["id"], key)
    for folder, suffixes in [
        ("source_audit", {".csv", ".json", ".md"}),
        ("scripts", {".py"}),
        ("paper_requests", {".csv", ".md", ".json"}),
        ("qa", {".json"}),
    ]:
        for path in sorted((OUTPUT / folder).rglob("*")):
            if path.is_file() and path.suffix in suffixes:
                add(str(path.relative_to(OUTPUT)), path, package)

    for identifier in P24_AUDIT_SOURCES:
        sources[identifier] = record(identifier)

    source_manifest = {
        "basis_commit": BASIS,
        "source_records": sources,
        "figures": rows,
        "format_checks": stats,
        "supplementary_reads": {"source_audit/p24_local_adaptation.csv": list(P24_AUDIT_SOURCES)},
        "source_hash_note": "null SHA-256 identifies a primary publication URL with no frozen local copy; "
                            "the figure-specific source table lists attachment and local file hashes.",
    }
    (OUTPUT / "source_manifest.json").write_text(json.dumps(source_manifest, ensure_ascii=False, indent=2) + "\n")
    with (OUTPUT / "ASSET_MANIFEST.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS + ("archive_files",))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row[key], ensure_ascii=False) if isinstance(row[key], (dict, list)) else row[key]
                             for key in writer.fieldnames})
    write_markdown(rows, stats)
    for filename in REQUIRED_DOCS + ("ASSET_MANIFEST.md", "ASSET_MANIFEST.csv", "QA_REPORT.md", "source_manifest.json"):
        add(filename, OUTPUT / filename, package)
    dest = OUTPUT / "PPT_ASSETS.zip"
    with ZipFile(dest, "w", compression=ZIP_DEFLATED, compresslevel=7) as archive:
        for member, path in sorted(package.items()):
            entry = ZipInfo(member)
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, path.read_bytes())
    with ZipFile(dest) as archive:
        assert archive.testzip() is None
        names = set(archive.namelist())
        assert names == set(package)
        for row in rows:
            for origin, member in zip(row["files"], row["archive_files"]):
                assert sha256(archive.read(member)).hexdigest() == row["file_sha256"][origin]
    print(f"{len(rows)} figures, {len(names)} members, {dest.stat().st_size:,} bytes, SHA-256 {digest(dest)}")


def write_markdown(rows, stats):
    lines = [
        "# 导师汇报图件清单", "",
        f"审计基准 `{BASIS}`。页码对应 01。下列文件路径为 ZIP 内路径，逐文件及逐输入的 SHA-256 与最后修改提交见 [source_manifest.json](source_manifest.json)。", "",
        "| 页码 | 图件 | 名称 | 状态 | 处理 |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(f"| {row['ppt_page']} | `{row['id']}` | {row['title_cn']} | {row['status']} | {row['disposition']} |")
    qa = [
        "# QA 报告", "",
        f"审计基准 `{BASIS}`。PNG 尺寸、单页 PDF、16:9 画幅及 SVG 矢量性已自动检查。"
        "各图的投影检查、数据一致性与边界见下表。已复用图沿用归档矢量路径，修改原文字可通过生成脚本重导。", "",
        "| 页码与图件 | 格式检查 | 人工检查与源图核对 |",
        "|---|---|---|",
    ]
    for row in rows:
        sizes = "×".join(map(str, stats[row["id"]]["png_pixels"]))
        svg = "SVG 文字可编辑" if stats[row["id"]]["svg_live_text"] else "SVG 文字为轮廓路径"
        result = display(row["qa"]).replace("|", "／").replace("\n", " ")
        qa.append(f"| {row['ppt_page']} · `{row['id']}` | {sizes} · {svg} · PDF 1 页 | {result} |")
        lines.extend(["", f"## {row['ppt_page']} · {row['title_cn']}", "",
                      f"协议  {row['protocol']}  ",
                      f"种子  {display(row['seeds'])}  ",
                      f"预算  {row['budget']}  ",
                      f"指标  {row['metric']}  ",
                      f"分母  {row['denominator']}  ",
                      f"支持  {row['what_claim_supported']}  ",
                      f"适用边界  {row['what_claim_not_supported']}", "",
                      "### 包内图件与 SHA-256", ""])
        for original, member in zip(row["files"], row["archive_files"]):
            lines.append(f"- `{member}` · `{row['file_sha256'][original]}`")
        lines.extend(["", f"### 来源与 SHA-256（审计基准 `{row['commit_sha']}`）", ""])
        for item, source_hash in row["source_sha256"].items():
            if item.startswith("https://"):
                hash_text = f" · `{source_hash}`" if source_hash else ""
                lines.append(f"- [论文原始入口]({item}){hash_text}")
            else:
                lines.append(f"- `{item}` · `{source_hash}`")
        if row["data_paths"]:
            lines.extend(["", "随包数据"] + [f"- `{archive_name(item)}`" for item in row["data_paths"]])
        if row["script_paths"]:
            lines.extend(["", "随包脚本"] + [f"- `{archive_name(item)}`" for item in row["script_paths"]])
    qa.extend([
        "", "ZIP 解压校验逐项核对图件 SHA-256，相关审计表和可编辑文件与图件一同交付。",
        "在独立解压目录用随包读数重绘 14 张新图，PNG 与交付版逐字节相同。六张历史图也从包内读数和旧绘图模块重导出三种格式，重导的 SVG 均含文本节点。",
    ])
    (OUTPUT / "ASSET_MANIFEST.md").write_text("\n".join(lines) + "\n")
    (OUTPUT / "QA_REPORT.md").write_text("\n".join(qa) + "\n")


if __name__ == "__main__":
    generate()
