#!/usr/bin/env python3
"""构建 MotCore-V2 评测/消融缓存（检测候选 + OSNet/P3 外观 + GMC 相机矩阵）。

顶层仅 import 标准库与 numpy；torch/cv2/onnx/onnxruntime/ultralytics 在运行时延迟导入。
默认输出到仓库外 `<cache-root>/<dataset>/<split>/<det_key>/`（契约见 docs/mot-v2-tracker-design.md §3.2）。

一次 YOLO `predict` 前向同时产出：
- 私有低分候选检测（默认 conf=0.03, NMS iou=0.7, classes=[0] 行人）+ 对应未白化 P3 描述子；
- 官方公开 `det.txt` 检测框对应的未白化 P3 描述子（复用同一帧 P3 张量，零额外 YOLO 前向）；
OSNet 外观向量使用动态 batch 转换后的 ONNX（CPU EP 批推理，数值与原 batch=1 模型一致）在 CPU 侧计算。

用法示例：
    venv\\Scripts\\python.exe benchmark/build_mot_v2_caches.py \
        --dataset mot17 --split train \
        --gt-root "G:\\基准测试\\MOTChallenge\\MOT17\\train" \
        --seqs all-frcnn --modes private,public
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.mot_v2_cache import (  # noqa: E402
    load_mot_det_txt,
    read_seq_meta,
    save_sequence_cache,
    write_cache_meta,
)
from benchmark.mot_v2_types import CACHE_SCHEMA_VERSION, DetFrame, SeqMeta  # noqa: E402


def ensure_dynamic_osnet(src: Path, dst: Path) -> Path:
    """生成输入/输出 batch 维为动态的 OSNet ONNX 副本（幂等）。"""
    if dst.is_file():
        return dst
    import onnx
    from onnx import numpy_helper

    dst.parent.mkdir(parents=True, exist_ok=True)
    m = onnx.load(str(src))
    for vi in list(m.graph.input) + list(m.graph.output):
        shape = vi.type.tensor_type.shape
        if len(shape.dim) == 0:
            continue
        d0 = shape.dim[0]
        if d0.HasField("dim_value"):
            d0.ClearField("dim_value")
            d0.dim_param = "batch"
    init_map = {i.name: i for i in m.graph.initializer}
    for node in m.graph.node:
        if node.op_type == "Reshape" and len(node.input) >= 2:
            sname = node.input[1]
            if sname in init_map:
                arr = numpy_helper.to_array(init_map[sname])
                if arr.ndim == 1 and arr[0] == 1 and len(arr) >= 2:
                    new_arr = arr.copy()
                    new_arr[0] = -1
                    init_map[sname].CopyFrom(numpy_helper.from_array(new_arr, name=sname))
    m.graph.ClearField("value_info")
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    tmp = dst.with_suffix(".tmp.onnx")
    onnx.save(m, str(tmp))
    tmp.replace(dst)
    return dst


def _public_rows_to_detframe(rows: list[tuple[np.ndarray, float]], p3: np.ndarray | None, reid: np.ndarray | None) -> DetFrame:
    if not rows:
        return DetFrame(
            xyxy=np.zeros((0, 4), dtype=np.float32),
            conf=np.zeros((0,), dtype=np.float32),
            feat_p3=np.zeros((0, 64), dtype=np.float32) if p3 is not None else None,
            feat_reid=np.zeros((0, 512), dtype=np.float32) if reid is not None else None,
        )
    xyxy = np.stack([np.asarray(r[0], dtype=np.float32) for r in rows], axis=0)
    conf = np.asarray([float(r[1]) for r in rows], dtype=np.float32)
    return DetFrame(xyxy=xyxy, conf=conf, feat_p3=p3, feat_reid=reid)


def pending_write_targets(targets: list[tuple]) -> list[tuple]:
    """只返回本轮需要写入（need=True）的缓存目标，不修改入参。

    断点续跑时已完成的目标必须完全跳过写盘：若重写 need=False 的目标且不
    传 GMC，save_sequence_cache 会按覆盖语义删除其已有 gmc.npz。
    """
    return [t for t in targets if t[3]]


def inspect_public_conf_scores(conf_values: np.ndarray, seq_name: str) -> dict:
    """审计公开检测置信度列分布（非有限值报错；官方合法二值列不误伤）。

    经官方 MOT20Labels.zip（SHA-256 95decf629c332f80ace18024bf876996e6be89908ec593f05cda000270d6d9ad）
    与本地 det.txt 逐字节 SHA-256 比对证实，MOT20 官方公开 det.txt 的第 7 列本身
    就是 {0,1} 二值标记，且两组框对 GT 的匹配精度均 >91%（0 组 91.46% 甚至略高于
    1 组 90.37%），并非 int() 截断污染。因此只拒绝 NaN/inf 这类真正损坏的数据，
    二值列返回 is_binary_01=True 由调用方决定是否显式统一映射置信度。
    """
    vals = np.asarray(conf_values, dtype=np.float64).reshape(-1)
    if vals.size and not np.all(np.isfinite(vals)):
        raise ValueError(f"{seq_name}: 置信度列包含非有限值 NaN/inf")
    u = np.unique(vals) if vals.size else np.zeros(0, dtype=np.float64)
    is_bin = bool(vals.size >= 10 and u.size <= 2 and np.all((u == 0.0) | (u == 1.0)))
    return {
        "n": int(vals.size),
        "n_unique": int(u.size),
        "min": float(vals.min()) if vals.size else None,
        "max": float(vals.max()) if vals.size else None,
        "is_binary_01": is_bin,
        "seq_name": str(seq_name),
    }


def validate_public_conf_scores(conf_values: np.ndarray, seq_name: str) -> dict:
    """向后兼容入口：仅拒绝 NaN/inf，返回审计 dict（二值列不再抛错）。"""
    return inspect_public_conf_scores(conf_values, seq_name)


def remap_public_conf_rows(rows: list, target_conf: float | None) -> list:
    """把 [(xyxy, conf), ...] 的置信度统一映射为 target_conf（None 时原样返回）。"""
    if target_conf is None:
        return rows
    tc = float(target_conf)
    if not (0.0 <= tc <= 1.0):
        raise ValueError("binary_conf_as 必须在 [0,1] 内")
    return [(np.asarray(xy, dtype=np.float32), tc) for xy, _c in rows]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--gt-root", type=Path, required=True, help="包含 <seq>/seqinfo.ini 与 <seq>/img1 的数据集 split 目录")
    p.add_argument("--cache-root", type=Path, default=Path(r"G:\基准测试\_mot_v2_cache"))
    p.add_argument("--seqs", default="all-frcnn", help="all-frcnn / all / 逗号分隔序列名")
    p.add_argument("--modes", default="private,public", help="private,public 任意组合")
    p.add_argument("--model", default="models/yolo26s.pt")
    p.add_argument("--device", default="auto")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.03)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--classes", default="0", help="COCO 类别 id 逗号分隔，none 表示全部")
    p.add_argument("--private-det-key", default=None)
    p.add_argument("--public-det-key", default="public-frcnn")
    p.add_argument("--public-det-rel", default="det/det.txt")
    p.add_argument("--binary-conf-as", type=float, default=None,
                   help="公开 det.txt 为官方二值标记列时，把全部公开框 conf 显式统一映射为该常数（推荐 1.0）")
    p.add_argument("--osnet-model", type=Path, default=Path(r"G:\基准测试\_models\osnet_x0_25_dynbatch.onnx"))
    p.add_argument("--osnet-src", type=Path, default=ROOT / "models" / "osnet_x0_25_256x128_msmt17.onnx")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--osnet-threads", type=int, default=None,
                   help="OSNet CPU EP intra_op 线程数（默认取进程可用亲和核数；须为正整数）")
    p.add_argument("--osnet-min-conf", type=float, default=0.1,
                   help="仅对 conf>=该阈值的框计算 OSNet 向量（其余行保持零向量表示无外观；BoT-SORT 等只在高分轨用 ReID）")
    p.add_argument("--with-gmc", action="store_true", help="同时计算并缓存 GMC 相机运动矩阵")
    p.add_argument("--max-frames", type=int, default=0, help=">0 时仅处理前 N 帧（smoke 测试用，meta 记录 partial_max_frames）")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    import cv2  # noqa: F401 延迟导入确认环境可用
    # 小 ROI 预处理并发线程池开销大；收敛 OpenCV 线程避免与 ORT 互相抢占
    cv2.setNumThreads(2)
    import torch
    from benchmark.mot_v2_features import (
        BatchedOSNetExtractor,
        P3FeatureExtractor,
        available_cpu_count,
        compute_sequence_gmc,
    )
    # PyTorch CPU 线程同样按进程实际可用亲和核数收敛，避免绑核下默认线程池空转争抢
    torch.set_num_threads(available_cpu_count())

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not modes or any(m not in ("private", "public") for m in modes):
        raise SystemExit(f"--modes 只能是 private,public 的组合，收到 {args.modes}")

    classes = None if args.classes.lower() == "none" else [int(x) for x in args.classes.split(",") if x.strip()]
    private_key = args.private_det_key or f"yolo26s_c{int(round(args.conf*1000)):03d}"
    if args.private_det_key is None and Path(args.model).stem != "yolo26s":
        private_key = f"{Path(args.model).stem}_c{int(round(args.conf*1000)):03d}"

    available = sorted(x.name for x in args.gt_root.iterdir() if x.is_dir() and (x / "seqinfo.ini").is_file())
    if args.seqs == "all-frcnn":
        seqs = [s for s in available if s.endswith("-FRCNN")]
    elif args.seqs == "all":
        seqs = available
    else:
        seqs = [s.strip() for s in args.seqs.split(",") if s.strip()]
    for s in seqs:
        if s not in available:
            raise SystemExit(f"序列 {s} 不在 {args.gt_root}（可选 {available}）")

    args.osnet_model = ensure_dynamic_osnet(args.osnet_src, args.osnet_model)

    extractor = P3FeatureExtractor(
        model_path=args.model,
        device=args.device,
        imgsz=args.imgsz,
        p3_dim=64,
        conf=args.conf,
        iou=args.iou,
        classes=classes,
    )
    reid_ext = BatchedOSNetExtractor(
        model_path=args.osnet_model,
        providers=["CPUExecutionProvider"],
        batch_size=args.batch_size,
        cpu_threads=args.osnet_threads,
    )
    print(
        f"[init] OSNet batched_runtime={reid_ext.batched_runtime} providers={reid_ext.providers} "
        f"cpu_threads={reid_ext.cpu_threads} torch_threads={torch.get_num_threads()}",
        flush=True,
    )

    for det_key in [private_key if m == "private" else args.public_det_key for m in modes]:
        cdir = args.cache_root / args.dataset / args.split / det_key
        cdir.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    for seq_name in seqs:
        seq_dir = args.gt_root / seq_name
        full_meta = read_seq_meta(seq_dir)
        frame_paths = sorted((seq_dir / "img1").glob("*.jpg"))
        if len(frame_paths) < full_meta.seq_length:
            raise RuntimeError(f"{seq_name}: img1 帧数 {len(frame_paths)} < seqLength {full_meta.seq_length}")
        frame_paths = frame_paths[: full_meta.seq_length]
        n_frames = min(full_meta.seq_length, args.max_frames) if args.max_frames > 0 else full_meta.seq_length
        eff_meta = SeqMeta(seq_name, full_meta.im_width, full_meta.im_height, n_frames, full_meta.frame_rate)
        fp_common = {
            "seqinfo": str(seq_dir / "seqinfo.ini"),
            "seqLength_full": full_meta.seq_length,
            "partial_max_frames": args.max_frames,
            "feature_imgsz": int(args.imgsz),
            "feature_model": Path(args.model).name,
        }

        targets = []
        skip_all = True
        for m in modes:
            det_key = private_key if m == "private" else args.public_det_key
            out_seq = args.cache_root / args.dataset / args.split / det_key / seq_name
            npz = out_seq / "detections.npz"
            need = args.overwrite or args.max_frames > 0 or not npz.is_file()
            if not need and args.with_gmc and not (out_seq / "gmc.npz").is_file():
                need = True
            targets.append((m, det_key, out_seq, need))
            if need:
                skip_all = False
        if skip_all:
            print(f"[skip] {seq_name} 所有目标缓存已存在", flush=True)
            continue

        pending_targets = pending_write_targets(targets)
        need_public = any(m == "public" for m, *_ in pending_targets)
        pub_by_frame = {}
        pub_conf_audit = None
        if need_public:
            det_txt = seq_dir / args.public_det_rel
            if not det_txt.is_file():
                raise FileNotFoundError(f"公开检测文件不存在: {det_txt}")
            pub_by_frame_raw = load_mot_det_txt(det_txt, seq_length=full_meta.seq_length)
            raw_confs = np.asarray(
                [c for rows in pub_by_frame_raw.values() for _xy, c in rows],
                dtype=np.float64,
            )
            pub_conf_audit = inspect_public_conf_scores(raw_confs, seq_name)
            pub_by_frame = {
                f: remap_public_conf_rows(rows, args.binary_conf_as)
                for f, rows in pub_by_frame_raw.items()
            }
            if pub_conf_audit["is_binary_01"] and args.binary_conf_as is None:
                print(
                    f"[warn] {seq_name} 公开 det.txt 为官方二值标记列，未指定 --binary-conf-as "
                    "将保留原二值并导致 score 阈值基线失真",
                    flush=True,
                )

        with ThreadPoolExecutor(max_workers=1) as pool:
            gmc_future = pool.submit(compute_sequence_gmc, frame_paths) if args.with_gmc else None

            priv_frames: list[DetFrame] = []
            pub_frames: list[DetFrame] = []
            t0 = time.time()
            for idx in range(n_frames):
                img = cv2.imread(str(frame_paths[idx]))
                if img is None:
                    raise RuntimeError(f"无法读取图像: {frame_paths[idx]}")
                orig_hw = (img.shape[0], img.shape[1])

                # 一次 predict 同时得到私有检测与 P3 特征图（供私有和公开框共用）
                import torch
                with torch.no_grad():
                    results = extractor._yolo.predict(
                        img,
                        imgsz=extractor.imgsz,
                        conf=extractor.conf,
                        iou=extractor.iou,
                        classes=extractor.classes,
                        device=extractor.device,
                        verbose=False,
                    )
                res = results[0]
                p3_tensor = extractor._p3_box[0]

                # 私有框
                xyxy_priv = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32) if res.boxes is not None else np.zeros((0, 4), np.float32)
                conf_priv = res.boxes.conf.detach().cpu().numpy().astype(np.float32) if res.boxes is not None else np.zeros((0,), np.float32)
                xyxy_priv, conf_priv = extractor._filter_boxes(xyxy_priv, conf_priv, res.orig_shape)
                p3_priv = extractor._describe(p3_tensor, orig_hw, xyxy_priv) if p3_tensor is not None else np.zeros((len(xyxy_priv), 64), np.float32)
                reid_priv = np.zeros((len(xyxy_priv), 512), np.float32)
                if len(xyxy_priv):
                    sel_priv = conf_priv >= args.osnet_min_conf
                    if np.any(sel_priv):
                        reid_priv[sel_priv] = reid_ext.extract(img[:, :, ::-1], xyxy_priv[sel_priv])
                priv_frames.append(DetFrame(xyxy=xyxy_priv, conf=conf_priv, feat_p3=p3_priv, feat_reid=reid_priv))

                # 公开框（复用同一 P3 张量；仅在本轮确有 public 目标待写时计算）
                if need_public:
                    rows = pub_by_frame.get(idx + 1, [])
                    if rows:
                        pub_boxes = np.stack([np.asarray(r[0], dtype=np.float32) for r in rows], axis=0)
                    else:
                        pub_boxes = np.zeros((0, 4), dtype=np.float32)
                    p3_pub = extractor._describe(p3_tensor, orig_hw, pub_boxes) if p3_tensor is not None else np.zeros((len(pub_boxes), 64), np.float32)
                    pub_conf = np.asarray([float(r[1]) for r in rows], dtype=np.float32) if rows else np.zeros((0,), np.float32)
                    reid_pub = np.zeros((len(pub_boxes), 512), np.float32)
                    if len(pub_boxes):
                        sel_pub = pub_conf >= args.osnet_min_conf
                        if np.any(sel_pub):
                            reid_pub[sel_pub] = reid_ext.extract(img[:, :, ::-1], pub_boxes[sel_pub])
                    pub_frames.append(_public_rows_to_detframe(rows, p3_pub, reid_pub))

                if (idx + 1) % 200 == 0 or idx + 1 == n_frames:
                    dt = time.time() - t0
                    print(
                        f"[{seq_name}] {idx+1}/{n_frames} 帧 ({(idx+1)/dt:.1f} FPS, 本段 {dt:.1f}s)",
                        flush=True,
                    )

            gmc_mat = gmc_future.result()[:n_frames].copy() if gmc_future is not None else None

        for m, det_key, out_seq, _need in pending_targets:
            frames = priv_frames if m == "private" else pub_frames
            det_desc = (
                f"{Path(args.model).name} conf={args.conf} nms_iou={args.iou} classes={classes} (低分候选全量保留)"
                if m == "private"
                else f"官方公开检测 {args.public_det_rel}（原始框）+ 共享帧的 OSNet 与未白化 P3 特征"
            )
            is_private = m == "private"
            fps = {
                **fp_common,
                "det_source": str(seq_dir / args.public_det_rel) if m == "public" else f"YOLO predict({Path(args.model).name}, conf={args.conf}, iou={args.iou})",
                "osnet_model": str(args.osnet_model),
                "p3_centering": "none_uncentered_l2",
                "osnet_min_conf": args.osnet_min_conf,
                "det_conf": float(args.conf) if is_private else None,
                "det_nms_iou": float(args.iou) if is_private else None,
                "binary_conf_as": (float(args.binary_conf_as) if (not is_private and args.binary_conf_as is not None) else None),
                "public_conf_is_binary_source": (bool(pub_conf_audit["is_binary_01"]) if (not is_private and pub_conf_audit is not None) else None),
            }
            seq_info = save_sequence_cache(out_seq, eff_meta, frames, gmc=gmc_mat, source_fingerprints=fps)
            # 合并 meta.json（单进程顺序处理，无写竞争）
            meta_path = out_seq.parent / "meta.json"
            if meta_path.is_file():
                meta_dict = json.loads(meta_path.read_text(encoding="utf-8"))
            else:
                meta_dict = {
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "dataset": args.dataset,
                    "split": args.split,
                    "det_key": det_key,
                    "det_description": det_desc,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "sequences": [],
                    "seq_meta": {},
                    "source_fingerprints": {},
                }
            meta_dict["has_p3"] = True
            meta_dict["p3_dim"] = 64
            meta_dict["has_reid"] = True
            if not is_private:
                meta_dict["conf_is_binary_source"] = fps["public_conf_is_binary_source"]
                meta_dict["binary_conf_as"] = fps["binary_conf_as"]
            meta_dict["reid_dim"] = 512
            if seq_name not in meta_dict["sequences"]:
                meta_dict["sequences"].append(seq_name)
                meta_dict["sequences"].sort()
            meta_dict["has_gmc"] = all(
                (out_seq.parent / s / "gmc.npz").is_file()
                for s in meta_dict["sequences"]
            )
            meta_dict["seq_meta"][seq_name] = seq_info["seq_meta"]
            meta_dict["source_fingerprints"][seq_name] = fps
            write_cache_meta(out_seq.parent, meta_dict)
            print(f"[done] {seq_name} -> {out_seq} (n_dets={sum(len(f) for f in frames)})", flush=True)

    print(f"ALL DONE in {time.time()-t_all:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
