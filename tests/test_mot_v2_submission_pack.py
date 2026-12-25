# -*- coding: utf-8 -*-
"""Unit tests for clean-room official submission zip packer."""
from __future__ import annotations

import hashlib
import tempfile
import zipfile
from pathlib import Path

import pytest

from tests._runtime_checks import assert_import_clean
from benchmark.mot_v2_eval import write_mot_results
from benchmark.mot_v2_submission_pack import (
    build_submission_zip,
    format_and_validate_rows,
    mot17_member_names,
    mot20_member_names,
    prepare_upload_candidate_pack,
    validate_mot10_text,
)


def test_import_clean():
    assert_import_clean(["benchmark.mot_v2_submission_pack"], ["torch", "cv2", "ultralytics", "transformers", "sklearn", "trackeval"])


def test_format_matches_write_mot_results_and_validation():
    rows = [
        (2, 5, 10.126, 20.555, 30.0, 40.0, 0.87654),
        (1, 3, 0.0, 0.0, 10.0, 20.0, 0.5),
    ]
    b, st = format_and_validate_rows(rows)
    assert st["rows_written"] == 2
    with tempfile.TemporaryDirectory() as td:
        p = write_mot_results(sorted(rows, key=lambda r: (r[0], r[1])), Path(td) / "ref.txt")
        expected_bytes = p.read_bytes()
    assert b == expected_bytes, "Packer format must be byte-identical to write_mot_results"
    assert b.decode("ascii").splitlines()[0] == "1,3,0.00,0.00,10.00,20.00,0.5000,-1,-1,-1"

    fb, fst = format_and_validate_rows(rows, min_box_area=300.0, max_aspect_wh=0.7)
    assert fst["rows_in"] == 2 and fst["rows_written"] == 0 and fst["filtered_by_min_box_area"] == 1 and fst["filtered_by_max_aspect_wh"] == 1

    for bad in (
        "1,2,10,10,0,20,0.5,-1,-1,-1",
        "0,2,10,10,10,20,0.5,-1,-1,-1",
        "1,2,10,10,10,20,nan,-1,-1,-1",
        "1,2,10,10,10,20,0.5,-1,-1",
        "1,2,10,10,10,20,0.5,-1,-1,-2",
        "2,2,10,10,10,20,0.5,-1,-1,-1\n1,2,10,10,10,20,0.5,-1,-1,-1\n",
        "1,2,10,10,10,20,0.5,-1,-1,-1\n\n",
    ):
        with pytest.raises(ValueError):
            validate_mot10_text(bad)


def test_zip_deterministic_sha_exclusive_and_member_set_refusal(tmp_path: Path):
    real_m = ["MOT20-04.txt", "MOT20-06.txt"]
    dummy_m = ["MOT20-01.txt", "MOT20-02.txt"]
    rr = {"MOT20-04.txt": [(1, 1, 5, 5, 20, 40, 0.9)], "MOT20-06.txt": [(2, 1, 6, 5, 20, 40, 0.8)]}

    z1 = build_submission_zip(out_zip=tmp_path / "a.zip", real_results_by_test_member=rr, expected_real_members=real_m, expected_dummy_members=dummy_m)
    z2 = build_submission_zip(out_zip=tmp_path / "b.zip", real_results_by_test_member=rr, expected_real_members=real_m, expected_dummy_members=dummy_m)
    assert z1["zip_sha256"] == z2["zip_sha256"]
    assert (tmp_path / "a.zip").read_bytes() == (tmp_path / "b.zip").read_bytes()
    assert z1["member_count"] == 4 and z1["crc_testzip_passed"]

    with pytest.raises(FileExistsError):
        build_submission_zip(out_zip=tmp_path / "a.zip", real_results_by_test_member=rr, expected_real_members=real_m, expected_dummy_members=dummy_m)

    with pytest.raises(ValueError):
        build_submission_zip(out_zip=tmp_path / "never.zip", real_results_by_test_member=rr, expected_real_members=["MOT20-04.txt"], expected_dummy_members=dummy_m)
    assert not (tmp_path / "never.zip").exists()

    with pytest.raises(ValueError):
        build_submission_zip(out_zip=tmp_path / "never2.zip", real_results_by_test_member=rr, expected_real_members=["sub/MOT20-04.txt", "MOT20-06.txt"], expected_dummy_members=dummy_m)
    assert not (tmp_path / "never2.zip").exists()


def test_modes_and_upload_candidate_guard(tmp_path: Path):
    r17, d17 = mot17_member_names("42_all_suffixes")
    assert len(r17) == 21 and len(d17) == 21 and not (set(r17) & set(d17))
    assert len(r17) + len(d17) == 42
    r7, d7 = mot17_member_names("7_frcnn_only")
    assert len(r7) == 7 and not d7
    r20, d20 = mot20_member_names("8_all")
    assert len(r20) == 4 and len(d20) == 4 and r20 == ["MOT20-04.txt", "MOT20-06.txt", "MOT20-07.txt", "MOT20-08.txt"]

    rr = {m: [(1, 1, 10, 10, 20, 40, 0.9)] for m in r20}
    ref_zip = tmp_path / "ref_public_sub.zip"
    with zipfile.ZipFile(ref_zip, "w") as zf:
        for m in r20 + d20:
            zf.writestr(m, "")
    ref_sha = hashlib.sha256(ref_zip.read_bytes()).hexdigest().upper()

    with pytest.raises(ValueError, match="dummy_rule_verified"):
        prepare_upload_candidate_pack(
            out_zip=tmp_path / "cand_no.zip", public_reference_zip_path=ref_zip, public_reference_zip_sha256=ref_sha,
            dummy_rule_verified_from_public_reference=False, real_results_by_test_member=rr,
            expected_real_members=r20, expected_dummy_members=d20,
        )
    assert not (tmp_path / "cand_no.zip").exists()

    with pytest.raises(ValueError, match="SHA-256"):
        prepare_upload_candidate_pack(
            out_zip=tmp_path / "cand_badsha.zip", public_reference_zip_path=ref_zip, public_reference_zip_sha256="00" * 32,
            dummy_rule_verified_from_public_reference=True, real_results_by_test_member=rr,
            expected_real_members=r20, expected_dummy_members=d20,
        )
    assert not (tmp_path / "cand_badsha.zip").exists()

    rep = prepare_upload_candidate_pack(
        out_zip=tmp_path / "cand_ok.zip", public_reference_zip_path=ref_zip, public_reference_zip_sha256=ref_sha,
        dummy_rule_verified_from_public_reference=True, real_results_by_test_member=rr,
        expected_real_members=r20, expected_dummy_members=d20,
    )
    assert rep["upload_performed"] is False and rep["upload_authorized_by_this_function"] is False
    assert rep["metadata"]["dummy_rule_verified_from_public_reference"] is True
