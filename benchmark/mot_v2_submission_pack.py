r"""Track B clean-room official submission zip packer (deterministic, self-verifying).

Hard contracts (Track B protocol `mot-trackb-system-sota-protocol.md` §3.4/§3.6/§7/§8):
- One `.zip` with `.txt` files directly at zip root (`arcname == "<name>.txt"`, no `./` or
  subdirectory prefixes, no `..`), exact case-sensitive member set == `expected_members`.
- Each line strictly 10 comma-separated values matching `write_mot_results`:
  `<frame>,<id>,<left:.2f>,<top:.2f>,<width:.2f>,<height:.2f>,<conf:.4f>,-1,-1,-1`.
- `min_box_area` / `max_aspect_wh` filters (if configured) applied explicitly here and counted.
- Fixed `ZipInfo` timestamp/metadata => identical member contents produce identical zip SHA-256.
- Exclusive creation (`open('xb')`), never overwrites.
- `prepare_upload_candidate_pack` requires an inspected public reference zip SHA-256 and explicit
  `dummy_rule_verified_from_public_reference=True`. Neither function uploads anything.
"""
from __future__ import annotations

import hashlib
import math
import re
import zipfile
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence

_INT_RE = re.compile(r"^[0-9]+$")
_FIXED_ZIP_DT = (2026, 1, 1, 0, 0, 0)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest().upper()


def assert_valid_member_name(name: str) -> None:
    if not isinstance(name, str) or not name.endswith(".txt"):
        raise ValueError(f"成员名必须以 .txt 结尾: {name!r}")
    if "/" in name or "\\" in name or name.startswith(".") or ".." in name:
        raise ValueError(f"成员名必须是 zip 根目录纯文件名（禁止路径前缀/..）: {name!r}")
    if PurePosixPath(name).name != name or len(name) <= 4:
        raise ValueError(f"非法成员文件名: {name!r}")


def format_and_validate_rows(
    rows: Sequence[Sequence[float | int]],
    *,
    min_box_area: float = 0.0,
    max_aspect_wh: float | None = None,
) -> tuple[bytes, dict]:
    """Sort by (frame, track_id), apply explicit filters, format 10 columns and self-validate text."""
    if float(min_box_area) < 0.0:
        raise ValueError(f"min_box_area 不能为负: {min_box_area}")
    if max_aspect_wh is not None and float(max_aspect_wh) <= 0.0:
        raise ValueError(f"max_aspect_wh 必须为正: {max_aspect_wh}")

    parsed_in = []
    for r in rows:
        if len(r) != 7:
            raise ValueError(f"内部输入行必须为 7 元组 (frame,id,x,y,w,h,conf)，实际 {r!r}")
        frame, tid, x, y, w, h, conf = r
        if int(frame) != frame or int(tid) != tid:
            raise ValueError(f"frame/track_id 必须为整数: {r!r}")
        frame_i, tid_i = int(frame), int(tid)
        if frame_i < 1 or tid_i < 1:
            raise ValueError(f"frame 和 id 必须 >=1: {r!r}")
        fx, fy, fw, fh, fc = (float(v) for v in (x, y, w, h, conf))
        if not all(math.isfinite(v) for v in (fx, fy, fw, fh, fc)):
            raise ValueError(f"坐标或置信度含非有限值: {r!r}")
        if fw <= 0.0 or fh <= 0.0:
            raise ValueError(f"宽高必须 >0: {r!r}")
        parsed_in.append((frame_i, tid_i, fx, fy, fw, fh, fc))

    parsed_in.sort(key=lambda t: (t[0], t[1]))
    kept_lines: list[str] = []
    filtered_area = 0
    filtered_aspect = 0
    for (frame_i, tid_i, fx, fy, fw, fh, fc) in parsed_in:
        if fw * fh < float(min_box_area):
            filtered_area += 1
            continue
        if max_aspect_wh is not None and (fw / fh) > float(max_aspect_wh):
            filtered_aspect += 1
            continue
        line = f"{frame_i},{tid_i},{fx:.2f},{fy:.2f},{fw:.2f},{fh:.2f},{fc:.4f},-1,-1,-1"
        kept_lines.append(line)

    text = ("\n".join(kept_lines) + "\n") if kept_lines else ""
    stats = validate_mot10_text(text)
    assert stats["num_rows"] == len(kept_lines)
    return text.encode("ascii"), {
        "rows_in": len(parsed_in), "rows_written": len(kept_lines),
        "filtered_by_min_box_area": filtered_area, "filtered_by_max_aspect_wh": filtered_aspect,
        "max_frame": stats["max_frame"], "unique_track_ids": stats["unique_track_ids"],
    }


def validate_mot10_text(text: str) -> dict:
    """Strictly validate official 10-column text format (all values finite, w/h>0, tail -1)."""
    num_rows = 0
    max_frame = 0
    prev_frame = 0
    ids: set[int] = set()
    for ln_no, raw in enumerate(text.splitlines(), start=1):
        if raw.strip() == "":
            raise ValueError(f"存在空白行（第 {ln_no} 行）——所有行都会被服务器计入，禁止空行")
        parts = raw.split(",")
        if len(parts) != 10:
            raise ValueError(f"第 {ln_no} 行不是 10 列（实际 {len(parts)} 列）: {raw}")
        if not _INT_RE.fullmatch(parts[0]) or not _INT_RE.fullmatch(parts[1]):
            raise ValueError(f"第 {ln_no} 行 frame/id 非非负整数字面量: {raw}")
        frame, tid = int(parts[0]), int(parts[1])
        if frame < 1 or tid < 1:
            raise ValueError(f"第 {ln_no} 行 frame/id < 1: {raw}")
        vals = []
        for p in parts[2:]:
            try:
                v = float(p)
            except ValueError as e:
                raise ValueError(f"第 {ln_no} 行含非数值字段: {raw}") from e
            if not math.isfinite(v):
                raise ValueError(f"第 {ln_no} 行含非有限值: {raw}")
            vals.append(v)
        if vals[2] <= 0.0 or vals[3] <= 0.0:  # vals[2]=w (parts[4]), vals[3]=h (parts[5])
            raise ValueError(f"第 {ln_no} 行宽高 <=0: {raw}")
        if vals[5] != -1.0 or vals[6] != -1.0 or vals[7] != -1.0:  # parts[7..9]
            raise ValueError(f"第 {ln_no} 行尾三列必须为 -1,-1,-1: {raw}")
        if frame < prev_frame:
            raise ValueError(f"第 {ln_no} 行 frame 未按升序排列: {prev_frame} -> {frame}")
        prev_frame = frame
        max_frame = max(max_frame, frame)
        ids.add(tid)
        num_rows += 1
    return {"num_rows": num_rows, "max_frame": max_frame, "unique_track_ids": len(ids)}


def mot17_member_names(mode: str) -> tuple[list[str], list[str]]:
    """Return (real_result_members, expected_dummy_members) for MOT17 member mode."""
    test_ids = ("01", "03", "06", "07", "08", "12", "14")
    train_ids = ("02", "04", "05", "09", "10", "11", "13")
    suffixes = ("DPM", "FRCNN", "SDP")
    if mode == "7_frcnn_only":
        real = [f"MOT17-{i}-FRCNN.txt" for i in test_ids]
        return real, []
    if mode == "21_test_ids_all_suffixes":
        real = sorted(f"MOT17-{i}-{s}.txt" for i in test_ids for s in suffixes)
        return real, []
    if mode == "42_all_suffixes":
        real = sorted(f"MOT17-{i}-{s}.txt" for i in test_ids for s in suffixes)
        dummy = sorted(f"MOT17-{i}-{s}.txt" for i in train_ids for s in suffixes)
        return real, dummy
    raise ValueError(f"未知 MOT17 member mode: {mode}")


def mot20_member_names(mode: str) -> tuple[list[str], list[str]]:
    test_ids = ("04", "06", "07", "08")
    non_test_ids = ("01", "02", "03", "05")
    if mode == "4_test_only":
        return [f"MOT20-{i}.txt" for i in test_ids], []
    if mode == "8_all":
        real = sorted(f"MOT20-{i}.txt" for i in test_ids)
        dummy = sorted(f"MOT20-{i}.txt" for i in non_test_ids)
        return real, dummy
    raise ValueError(f"未知 MOT20 member mode: {mode}")


def build_submission_zip(
    *,
    out_zip: Path | str,
    real_results_by_test_member: Mapping[str, Sequence[Sequence[float | int]]],
    expected_real_members: Sequence[str],
    expected_dummy_members: Sequence[str],
    dummy_text_by_member: Mapping[str, str] | None = None,
    min_box_area: float = 0.0,
    max_aspect_wh: float | None = None,
    metadata: Mapping | None = None,
) -> dict:
    """Build a deterministic submission zip into a NEW path and verify it by reading back."""
    out_zip = Path(out_zip)
    if out_zip.exists():
        raise FileExistsError(f"目标 zip 已存在（拒绝覆盖）: {out_zip}")

    exp_real = sorted(expected_real_members)
    exp_dummy = sorted(expected_dummy_members)
    if len(set(exp_real)) != len(exp_real) or len(set(exp_dummy)) != len(exp_dummy):
        raise ValueError("expected 成员列表含重复项")
    if set(exp_real) & set(exp_dummy):
        raise ValueError("real 成员与 dummy 成员存在交集")
    for name in exp_real + exp_dummy:
        assert_valid_member_name(name)
    if set(real_results_by_test_member.keys()) != set(exp_real):
        raise ValueError("输入真实结果键集合与 expected_real_members 不一致")

    dummy_map = dummy_text_by_member or {}
    extra_dummy_keys = set(dummy_map) - set(exp_dummy)
    if extra_dummy_keys:
        raise ValueError(f"dummy_text_by_member 含未声明的 dummy 成员: {sorted(extra_dummy_keys)}")

    expected_all = sorted(exp_real + exp_dummy)
    if not expected_all:
        raise ValueError("expected 成员集合不能为空")

    exp_real_set = set(exp_real)
    member_bytes: dict[str, bytes] = {}
    per_member_stats = {}
    for name in exp_real:
        data, st = format_and_validate_rows(real_results_by_test_member[name], min_box_area=min_box_area, max_aspect_wh=max_aspect_wh)
        member_bytes[name] = data
        per_member_stats[name] = {**st, "role": "real_result", "content_sha256": sha256_bytes(data)}

    for name in exp_dummy:
        txt = dummy_map.get(name, "")
        if txt:
            validate_mot10_text(txt)
            b = txt.encode("utf-8")
        else:
            b = b""
        member_bytes[name] = b
        per_member_stats[name] = {"role": "dummy", "bytes": len(b), "content_sha256": sha256_bytes(b)}

    with out_zip.open("xb") as fh:
        with zipfile.ZipFile(fh, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for name in expected_all:
                zi = zipfile.ZipInfo(filename=name, date_time=_FIXED_ZIP_DT)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.create_system = 3
                zi.external_attr = 0o100644 << 16
                zf.writestr(zi, member_bytes[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)

    with zipfile.ZipFile(out_zip, "r") as zf:
        names_in_zip = zf.namelist()
        assert len(names_in_zip) == len(expected_all), "zip 成员数量不符"
        assert set(names_in_zip) == set(expected_all), "zip 成员集合与 expected 不一致"
        assert len(set(names_in_zip)) == len(names_in_zip), "zip 含重复成员名"
        assert zf.testzip() is None, "zip CRC 校验失败"
        for name in expected_all:
            assert zf.getinfo(name).filename == name
            b = zf.read(name)
            assert b == member_bytes[name], f"成员字节回读不一致: {name}"
            if name in exp_real_set:
                st2 = validate_mot10_text(b.decode("ascii"))
                assert st2["num_rows"] == per_member_stats[name]["rows_written"]

    zip_sha = sha256_file(out_zip)
    return {
        "record_type": "track_b_submission_pack_report",
        "zip_path": str(out_zip.resolve()),
        "zip_bytes": out_zip.stat().st_size,
        "zip_sha256": zip_sha,
        "member_count": len(expected_all),
        "expected_members_sorted": expected_all,
        "expected_members_sha256": sha256_bytes(("\n".join(expected_all) + "\n").encode("utf-8")),
        "real_member_count": len(exp_real),
        "dummy_member_count": len(exp_dummy),
        "zip_root_flat_all_txt": True,
        "crc_testzip_passed": True,
        "per_member_format_selfcheck_passed": True,
        "min_box_area": float(min_box_area),
        "max_aspect_wh": (float(max_aspect_wh) if max_aspect_wh is not None else None),
        "per_member": per_member_stats,
        "metadata": dict(metadata or {}),
        "upload_performed": False,
    }


def prepare_upload_candidate_pack(
    *,
    out_zip: Path | str,
    public_reference_zip_path: Path | str,
    public_reference_zip_sha256: str,
    dummy_rule_verified_from_public_reference: bool,
    real_results_by_test_member: Mapping[str, Sequence[Sequence[float | int]]],
    expected_real_members: Sequence[str],
    expected_dummy_members: Sequence[str],
    dummy_text_by_member: Mapping[str, str] | None = None,
    min_box_area: float = 0.0,
    max_aspect_wh: float | None = None,
    metadata: Mapping | None = None,
) -> dict:
    """Upload-candidate-only pack guard (still NEVER uploads; requires inspected reference zip)."""
    if dummy_rule_verified_from_public_reference is not True:
        raise ValueError("生成上传候选包要求 dummy_rule_verified_from_public_reference=True（先在已登录浏览器核对公开提交包）")
    ref_p = Path(public_reference_zip_path)
    if not ref_p.is_file():
        raise FileNotFoundError(f"参考公开提交 zip 不存在: {ref_p}")
    actual_ref_sha = sha256_file(ref_p)
    if actual_ref_sha != str(public_reference_zip_sha256).upper():
        raise ValueError(f"参考公开提交 zip SHA-256 不匹配: {actual_ref_sha} != {public_reference_zip_sha256}")
    with zipfile.ZipFile(ref_p, "r") as zf:
        ref_names = sorted(zf.namelist())
        ref_non_root = [n for n in ref_names if "/" in n or "\\" in n]
    report = build_submission_zip(
        out_zip=out_zip,
        real_results_by_test_member=real_results_by_test_member,
        expected_real_members=expected_real_members,
        expected_dummy_members=expected_dummy_members,
        dummy_text_by_member=dummy_text_by_member,
        min_box_area=min_box_area,
        max_aspect_wh=max_aspect_wh,
        metadata={
            **dict(metadata or {}),
            "dummy_rule_verified_from_public_reference": True,
            "public_reference_zip_path": str(ref_p.resolve()),
            "public_reference_zip_sha256": actual_ref_sha,
            "public_reference_zip_member_count": len(ref_names),
            "public_reference_zip_names_sha256": sha256_bytes(("\n".join(ref_names) + "\n").encode("utf-8")),
            "public_reference_had_nonroot_names_count": len(ref_non_root),
        },
    )
    report["upload_authorized_by_this_function"] = False
    report["next_gate"] = "Write open('x') upload prereg with this zip SHA-256 and obtain explicit user consent for THIS single submission before any upload."
    return report
