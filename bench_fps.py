"""Render-only FPS benchmark for a trained LiteGS / AdaKeep model.

Reports novel-view rendering throughput on the held-out test views: the metric the
compaction literature quotes (3DGS, Mini-Splatting, Speedy-Splat, Compact-3DGS, Taming all
report FPS) and the payoff for training a smaller model.

Model loading mirrors example_metrics.py exactly, so this measures the same model the
quality numbers come from. The timed region is the full render path a viewer would pay for,
cluster-AABB frustum culling plus rasterization, with no loss, no metrics and no backward.

Writes <model_path>/fps.json. The counterpart for the 3DGS-derived baselines is
<repo>/code/bench_fps.py.

Usage:
    python bench_fps.py --sh_degree 3 --eval -s <SOURCE> -i <IMG_DIR> -m <MODEL_DIR>
"""
from argparse import ArgumentParser
import json
import os
import statistics
import sys
import time

import torch
from torch.utils.data import DataLoader

import litegs
import litegs.config
import litegs.utils

if __name__ == "__main__":
    parser = ArgumentParser(description="LiteGS render-only FPS benchmark")
    lp_cdo, op_cdo, pp_cdo, dp_cdo = litegs.config.get_default_arg()
    litegs.arguments.ModelParams.add_cmdline_arg(lp_cdo, parser)
    litegs.arguments.OptimizationParams.add_cmdline_arg(op_cdo, parser)
    litegs.arguments.PipelineParams.add_cmdline_arg(pp_cdo, parser)
    litegs.arguments.DensifyParams.add_cmdline_arg(dp_cdo, parser)
    parser.add_argument("--repeats", type=int, default=10,
                        help="timed passes over the test set; the median pass is reported")
    parser.add_argument("--warmup", type=int, default=5, help="untimed warm-up views")
    args = parser.parse_args(sys.argv[1:])

    lp = litegs.arguments.ModelParams.extract(args)
    op = litegs.arguments.OptimizationParams.extract(args)
    pp = litegs.arguments.PipelineParams.extract(args)
    dp = litegs.arguments.DensifyParams.extract(args)

    cameras_info, camera_frames, _, _ = litegs.io_manager.load_colmap_result(lp.source_path, lp.images)
    for camera_frame in camera_frames:
        camera_frame.load_image(lp.resolution)

    # same split as example_metrics.py
    if os.path.exists(os.path.join(lp.source_path, "train_test_split.json")):
        with open(os.path.join(lp.source_path, "train_test_split.json"), "r") as f:
            split = json.load(f)
            training_frames = [c for c in camera_frames if c.name in split["train"]]
            test_frames = [c for c in camera_frames if c.name in split["test"]]
    else:
        training_frames = [c for i, c in enumerate(camera_frames) if i % 8 != 0]
        test_frames = [c for i, c in enumerate(camera_frames) if i % 8 == 0]
    trainingset = litegs.data.CameraFrameDataset(cameras_info, training_frames, lp.resolution, pp.device_preload)
    testset = litegs.data.CameraFrameDataset(cameras_info, test_frames, lp.resolution, pp.device_preload)
    test_loader = DataLoader(testset, batch_size=1, shuffle=False, pin_memory=not pp.device_preload)

    ply = os.path.join(lp.model_path, "point_cloud", "finish", "point_cloud.ply")
    xyz, scale, rot, sh_0, sh_rest, opacity = litegs.io_manager.load_ply(ply, lp.sh_degree)
    xyz, scale, rot, sh_0, sh_rest, opacity = (torch.Tensor(t).cuda() for t in
                                               (xyz, scale, rot, sh_0, sh_rest, opacity))
    num_primitives = int(xyz.shape[-1])
    cluster_origin = cluster_extend = None
    if pp.cluster_size > 0:
        xyz, scale, rot, sh_0, sh_rest, opacity = litegs.scene.point.spatial_refine(
            False, None, xyz, scale, rot, sh_0, sh_rest, opacity)
        xyz, scale, rot, sh_0, sh_rest, opacity = litegs.scene.cluster.cluster_points(
            pp.cluster_size, xyz, scale, rot, sh_0, sh_rest, opacity)
        cluster_origin, cluster_extend = litegs.scene.cluster.get_cluster_AABB(
            xyz, scale.exp(), torch.nn.functional.normalize(rot, dim=0))
        num_primitives = int(xyz.shape[-2] * xyz.shape[-1])

    # materialise the views once so the timed loop never touches the dataloader or the host
    views = []
    for view_matrix, proj_matrix, frustumplane, gt_image, idx in test_loader:
        views.append((view_matrix.cuda(), proj_matrix.cuda(), frustumplane.cuda(),
                      tuple(gt_image.shape[2:])))

    def render_one(view_matrix, proj_matrix, frustumplane, hw):
        visible_chunkid, cx, cs, cr, cc, co = litegs.render.render_preprocess(
            cluster_origin, cluster_extend, frustumplane, view_matrix,
            xyz, scale, rot, sh_0, sh_rest, opacity, op, pp, lp.sh_degree)
        return litegs.render.render(view_matrix, proj_matrix, cx, cs, cr, cc, co,
                                    lp.sh_degree, hw, pp)

    with torch.no_grad():
        for i in range(args.warmup):
            render_one(*views[i % len(views)])
        torch.cuda.synchronize()

        pass_times = []
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for v in views:
                render_one(*v)
            torch.cuda.synchronize()
            pass_times.append(time.perf_counter() - t0)

    median_pass = statistics.median(pass_times)
    fps = len(views) / median_pass
    out = {"fps": fps,
           "ms_per_view": 1000.0 * median_pass / len(views),
           "n_views": len(views),
           "repeats": args.repeats,
           "num_primitives": num_primitives,
           "pass_times_s": pass_times}
    with open(os.path.join(lp.model_path, "fps.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("  Scene:{0}".format(lp.model_path))
    print("  FPS  : {:>12.3f}".format(fps))
    print("  ms/view: {:>10.4f}".format(out["ms_per_view"]))
    print("  views: {}  primitives: {}".format(len(views), num_primitives))
