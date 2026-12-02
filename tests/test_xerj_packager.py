"""测试 XERJ Corpus Hub 语料清单封装与 SHA-256 完整性校验。"""

from __future__ import annotations

import json
from pathlib import Path

from antimatter.corpus.xerj_packager import build_xerj_manifest, verify_xerj_manifest


def test_xerj_manifest_roundtrip_and_tamper_detection(tmp_path: Path):
    res_dir = tmp_path / "results"
    cor_dir = tmp_path / "corpus"
    res_dir.mkdir()
    cor_dir.mkdir()

    (res_dir / "best_configs_gfx1100_48g.json").write_text('{"ok": true}\n', encoding="utf-8")
    (cor_dir / "edge_cases_gfx1100.jsonl").write_text('{"case_id": "c1"}\n{"case_id": "c2"}\n', encoding="utf-8")

    manifest = build_xerj_manifest(tmp_path, results_dir=res_dir, corpus_dir=cor_dir)
    assert manifest["corpus_id"] == "CORPUS LIANGCHENXU--ANTIMATTER"
    assert manifest["artifact_count"] == 2

    ok, errs = verify_xerj_manifest(tmp_path)
    assert ok and errs == []

    # 篡改文件后必须能检测出 SHA-256 失败
    (res_dir / "best_configs_gfx1100_48g.json").write_text('{"ok": false}\n', encoding="utf-8")
    ok2, errs2 = verify_xerj_manifest(tmp_path)
    assert not ok2 and len(errs2) >= 1
    assert json.loads((cor_dir / "xerj_manifest.json").read_text(encoding="utf-8"))["artifact_count"] == 2


def test_xerj_manifest_cross_platform_crlf_lf_consistency(tmp_path: Path):
    res_dir = tmp_path / "results"
    cor_dir = tmp_path / "corpus"
    res_dir.mkdir()
    cor_dir.mkdir()

    csv_path = res_dir / "sample.csv"
    jsonl_path = cor_dir / "sample.jsonl"
    # 模拟 Windows CRLF 生成的文本产物
    csv_path.write_bytes(b"col1,col2\r\n1,2\r\n3,4\r\n")
    jsonl_path.write_bytes(b'{"id": 1}\r\n{"id": 2}\r\n')

    manifest = build_xerj_manifest(tmp_path, results_dir=res_dir, corpus_dir=cor_dir)
    assert manifest["artifact_count"] == 2
    # 打包后磁盘上必须已经统一规范化为 LF
    assert b"\r\n" not in csv_path.read_bytes()
    assert b"\r\n" not in jsonl_path.read_bytes()
    assert b"\r\n" not in (cor_dir / "xerj_manifest.json").read_bytes()

    ok_lf, errs_lf = verify_xerj_manifest(tmp_path)
    assert ok_lf and errs_lf == []

    # 即使外部工具将其改回 CRLF，跨平台规范哈希校验依然保持一致
    csv_path.write_bytes(b"col1,col2\r\n1,2\r\n3,4\r\n")
    ok_crlf, errs_crlf = verify_xerj_manifest(tmp_path)
    assert ok_crlf and errs_crlf == []
