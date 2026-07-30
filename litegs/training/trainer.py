import torch
from torch.utils.data import DataLoader
import fused_ssim
from torchmetrics.image import psnr
from tqdm import tqdm
import numpy as np
import math
import os
import torch.cuda.nvtx as nvtx
import time
import matplotlib.pyplot as plt
import json
import wandb
from .lpipsPyTorch import lpips

from .. import arguments
from .. import data
from .. import io_manager
from .. import scene
from . import optimizer
from . import lp3dgs_mask
from ..data import CameraFrameDataset
from .. import render
from ..utils.statistic_helper import StatisticsHelperInst
from . import densify
from .. import utils


def __l1_loss(network_output:torch.Tensor, gt:torch.Tensor)->torch.Tensor:
    return torch.abs((network_output - gt)).mean()

def start(lp:arguments.ModelParams,op:arguments.OptimizationParams,pp:arguments.PipelineParams,dp:arguments.DensifyParams,
          test_epochs=[],save_ply=[],save_checkpoint=[],start_checkpoint:str=None):
    
    VERBOSE = dp.verbosity

    # E28: the LP-3DGS mask gates opacity with a dense elementwise transform, which is
    # incompatible with the sparse-gradient path (autograd ends up dividing a sparse grad
    # by a dense tensor). The choice must be made HERE, before get_optimizer below, because
    # that builds SparseGaussianAdam vs the dense optimizer from this same flag and the two
    # have different step() signatures. Note pp.sparse_grad is a store_true with default
    # True, so it cannot be turned off from the command line at all.
    # Both E28 arms (ours and the LP-3DGS mask) are run with --lp3dgs_dense_grad so they
    # share one substrate configuration; this changes neither method's algorithm.
    if getattr(dp,"lp3dgs_mask",False) or getattr(dp,"lp3dgs_dense_grad",False):
        if pp.sparse_grad:
            pp.sparse_grad=False
            print("[LP-3DGS] sparse_grad disabled for this run (dense gradients)")
    
    densification_pruning_start = torch.cuda.Event(enable_timing=True)
    densification_pruning_end = torch.cuda.Event(enable_timing=True)
    backward_start = torch.cuda.Event(enable_timing=True)
    backward_end = torch.cuda.Event(enable_timing=True)
    preprocess_start = torch.cuda.Event(enable_timing=True)
    preprocess_end = torch.cuda.Event(enable_timing=True)
    
    cameras_info:dict[int,data.CameraInfo]=None
    camera_frames:list[data.ImageFrame]=None
    cameras_info,camera_frames,init_xyz,init_color=io_manager.load_colmap_result(lp.source_path,lp.images)

    #preload
    for camera_frame in camera_frames:
        camera_frame.load_image(lp.resolution)

    #Dataset
    if lp.eval:
        if os.path.exists(os.path.join(lp.source_path,"train_test_split.json")):
            with open(os.path.join(lp.source_path,"train_test_split.json"), "r") as file:
                train_test_split = json.load(file)
                training_frames=[c for c in camera_frames if c.name in train_test_split["train"]]
                test_frames=[c for c in camera_frames if c.name in train_test_split["test"]]
        else:
            training_frames=[c for idx, c in enumerate(camera_frames) if idx % 8 != 0]
            test_frames = [camera_frames[idx] for idx in range(0, 40, 8)]
    else:
        training_frames=camera_frames
        test_frames=None
    trainingset=CameraFrameDataset(cameras_info,training_frames,lp.resolution,pp.device_preload)
    train_loader = DataLoader(trainingset, batch_size=1,shuffle=True,pin_memory=not pp.device_preload)
    test_loader=None
    if lp.eval:
        testset=CameraFrameDataset(cameras_info,test_frames,lp.resolution,pp.device_preload)
        test_loader = DataLoader(testset, batch_size=1,shuffle=False,pin_memory=not pp.device_preload)
    norm_trans,norm_radius=trainingset.get_norm()

    #torch parameter
    cluster_origin=None
    cluster_extend=None
    init_points_num=init_xyz.shape[0]
    if start_checkpoint is None:
        init_xyz=torch.tensor(init_xyz,dtype=torch.float32,device='cuda')
        init_color=torch.tensor(init_color,dtype=torch.float32,device='cuda')
        xyz,scale,rot,sh_0,sh_rest,opacity=scene.create_gaussians(init_xyz,init_color,lp.sh_degree)
        if pp.cluster_size:
            xyz,scale,rot,sh_0,sh_rest,opacity=scene.cluster.cluster_points(pp.cluster_size,xyz,scale,rot,sh_0,sh_rest,opacity)
        xyz=torch.nn.Parameter(xyz)
        scale=torch.nn.Parameter(scale)
        rot=torch.nn.Parameter(rot)
        sh_0=torch.nn.Parameter(sh_0)
        sh_rest=torch.nn.Parameter(sh_rest)
        opacity=torch.nn.Parameter(opacity)
        opt,schedular=optimizer.get_optimizer(xyz,scale,rot,sh_0,sh_rest,opacity,norm_radius,op,pp)
        start_epoch=0
    else:
        xyz,scale,rot,sh_0,sh_rest,opacity,start_epoch,opt,schedular=io_manager.load_checkpoint(start_checkpoint)
    if pp.cluster_size:
        cluster_origin,cluster_extend=scene.cluster.get_cluster_AABB(xyz,scale.exp(),torch.nn.functional.normalize(rot,dim=0))
    actived_sh_degree=0

    #learnable view matrix
    if op.learnable_viewproj:
        noise_extr=torch.cat([frame.extr_params[None,:] for frame in trainingset.frames])
        denoised_training_extr=torch.nn.Embedding(noise_extr.shape[0],noise_extr.shape[1],_weight=noise_extr.clone(),sparse=True)
        noise_intr=torch.tensor(list(trainingset.cameras.values())[0].intr_params,dtype=torch.float32,device='cuda').unsqueeze(0)
        denoised_training_intr=torch.nn.Parameter(torch.tensor(list(trainingset.cameras.values())[0].intr_params,dtype=torch.float32,device='cuda').unsqueeze(0))
        view_opt=torch.optim.SparseAdam(denoised_training_extr.parameters(),lr=1e-4)
        proj_opt=torch.optim.Adam([denoised_training_intr,],lr=1e-5)

    #init
    total_epoch=int(op.iterations/len(trainingset))
    # The control points below are epoch numbers fit on 125-311 view scenes. The epoch
    # budget is iterations//views, so on a scene with thousands of views they fall outside
    # it and the controller goes inert without erroring. schedule_mode='fraction' reads
    # them as positions in a schedule_ref_epochs-long reference schedule and rescales.
    # 'absolute' is the default and leaves every published run bit-identical.
    if getattr(dp,'schedule_mode','absolute')=='fraction':
        _ref=float(getattr(dp,'schedule_ref_epochs',150))
        _s=total_epoch/_ref
        _scale=lambda v,lo:max(lo,int(round(v*_s)))
        dp.opacity_reset_interval=_scale(dp.opacity_reset_interval,1)
        dp.densify_from        =_scale(dp.densify_from,1)
        dp.soft_prune_from_epoch=_scale(dp.soft_prune_from_epoch,dp.densify_from+1)
        dp.soft_prune_epoch_interval=_scale(dp.soft_prune_epoch_interval,1)
        dp.hard_prune_epoch_interval=_scale(dp.hard_prune_epoch_interval,1)
        if dp.densify_until>0:
            dp.densify_until=_scale(dp.densify_until,dp.soft_prune_from_epoch+1)
        print(f"[schedule] fraction mode: total_epoch={total_epoch} ref={_ref:.0f} "
              f"scale={_s:.3f} -> densify_from={dp.densify_from} "
              f"soft_prune_from={dp.soft_prune_from_epoch} "
              f"soft_interval={dp.soft_prune_epoch_interval} "
              f"hard_interval={dp.hard_prune_epoch_interval} "
              f"opacity_reset_interval={dp.opacity_reset_interval}")
    if dp.densify_until<0:
        dp.densify_until=int(total_epoch*0.8/dp.opacity_reset_interval)*dp.opacity_reset_interval+1
    density_controller=densify.DensityControllerTamingGS(norm_radius,dp,pp.cluster_size>0,init_points_num)
    # The controller needs the epoch budget to count how many hard prunes the schedule
    # will fire (hard_prune_norm_k).
    density_controller.total_epoch=total_epoch
    # E28: LP-3DGS's learned prune mask, for comparing their adaptation with ours on the
    # same substrate. Inert unless dp.lp3dgs_mask is set (see training/lp3dgs_mask.py).
    lp_mask_ctrl=lp3dgs_mask.LPMaskController(dp,op,density_controller,op.iterations,len(trainingset),pp)
    if lp_mask_ctrl.enabled:
        # Statistics are only accumulated on epochs the density controller asks for, which
        # are densification/hard-prune epochs. The mask window sits after densification, so
        # extend the predicate to cover it or the importance score is never available.
        # Shadowing the bound method on the instance also survives densify.py's own
        # StatisticsHelperInst.reset() calls, which re-register self.is_stats_needed.
        _orig_is_stats_needed=density_controller.is_stats_needed
        density_controller.is_stats_needed=(
            lambda epoch,_o=_orig_is_stats_needed:_o(epoch) or lp_mask_ctrl.needs_stats(epoch))
    StatisticsHelperInst.reset(xyz.shape[-2],xyz.shape[-1],density_controller.is_stats_needed)
    progress_bar = tqdm(range(start_epoch, total_epoch), desc="Training progress")
    progress_bar.update(0)

    #variables for wandb
    with torch.no_grad():
        iteration = 0
        sum_time=0
        sum_time_with_prune=0

    # benchmark accumulators
    _WARMUP_ITERS = min(100, max(10, op.iterations // 300))
    _all_iter_ms: list[float] = []
    _all_densify_ms: list[float] = []
    _all_rend_ms: list[float] = []

    # Calibration schedule for calibrate_ADP_from_quality:
    #   1) start of soft pruning window
    #   2) 1/3 through the soft pruning window
    #   3) 1 epoch before hard pruning starts
    #   4) every hard pruning epoch (handled dynamically via hard_prune_bool)
    _soft_prune_window = max(1, dp.densify_until - dp.soft_prune_from_epoch)
    _fixed_calibration_epochs = {
        dp.soft_prune_from_epoch,
        dp.soft_prune_from_epoch + _soft_prune_window // 3,
        max(0, dp.densify_until - 1),
    }
    _train_psnr_metric = psnr.PeakSignalNoiseRatio(data_range=(0.0, 1.0)).cuda()
    _epoch_train_psnr_sum = 0.0
    _epoch_train_ssim_sum = 0.0
    _epoch_train_n        = 0

    for epoch in range(start_epoch,total_epoch):

        with torch.no_grad():
            if pp.cluster_size>0 and (epoch-1)%dp.densification_interval==0:
                xyz,scale,rot,sh_0,sh_rest,opacity=scene.spatial_refine(pp.cluster_size>0,opt,xyz)
                cluster_origin,cluster_extend=scene.cluster.get_cluster_AABB(xyz,scale.exp(),torch.nn.functional.normalize(rot,dim=0))
            if actived_sh_degree<lp.sh_degree:
                actived_sh_degree=min(int(epoch/5),lp.sh_degree)

            total_iteration_with_pruning_time=0
            total_iteration_time=0
            densification_pruning_time=0

            # adp_components='none' disables ADP entirely (no calibration, no
            # score pruning) -> baseline LiteGS behavior with fixed densify target.
            _adp_off = getattr(dp, "adp_components", "full") == "none"
            soft_prune_bool = (not _adp_off) and (
                epoch >= dp.densify_from and epoch < dp.densify_until and
                epoch >= dp.soft_prune_from_epoch and epoch % dp.soft_prune_epoch_interval == 0
            )
            hard_prune_bool = (not _adp_off) and (
                dp.hard_prune and epoch >= dp.densify_until and
                (epoch - dp.densify_until) % dp.hard_prune_epoch_interval == 0
            )
            prune_bool = soft_prune_bool or hard_prune_bool
            _cal_sched = getattr(dp, "calibration_schedule", "default")
            if _cal_sched == "once":
                _should_calibrate = (not _adp_off) and epoch == dp.soft_prune_from_epoch
            elif _cal_sched == "every":
                _should_calibrate = not _adp_off
            elif _cal_sched == "every_densify":
                # Calibrate whenever the controller acts, so the schedule carries no
                # epoch numbers of its own. The metrics are already computed for the loss.
                _should_calibrate = (not _adp_off) and (
                    (epoch >= dp.densify_from and epoch < dp.densify_until and
                     epoch % dp.densification_interval == 0) or hard_prune_bool)
            else:
                _should_calibrate = (not _adp_off) and ((epoch in _fixed_calibration_epochs) or hard_prune_bool)

            scores = torch.zeros(opacity.numel(), device=opacity.device, dtype=opacity.dtype) if prune_bool else None
            if prune_bool:
                print(f"Start soft/hard pruning at epoch {epoch} ####")

        _epoch_score_accum_ms = 0.0
        torch.cuda.synchronize()
        with StatisticsHelperInst.try_start(epoch):
            for i,(view_matrix,proj_matrix,frustumplane,gt_image,idx) in enumerate(train_loader):
                
                _iter_t0 = time.perf_counter()

                nvtx.range_push("Iter Init")
                view_matrix=view_matrix.cuda()
                proj_matrix=proj_matrix.cuda()
                frustumplane=frustumplane.cuda()
                gt_image=gt_image.cuda()/255.0
                idx=idx.cuda()
                if op.learnable_viewproj:
                    extr=denoised_training_extr(idx)
                    intr=denoised_training_intr
                    view_matrix,proj_matrix,viewproj_matrix,frustumplane=utils.wrapper.CreateViewProj.apply(extr,intr,gt_image.shape[2],gt_image.shape[3],0.01,5000)
                nvtx.range_pop()

                #cluster culling
                if VERBOSE:
                    preprocess_start.record()
                # E28 hook 1/3: gate opacity by LP-3DGS's learned mask. Returns `opacity`
                # unchanged unless the mask is live, so the default path is untouched.
                gated_opacity=lp_mask_ctrl.gate(opacity)
                visible_chunkid,culled_xyz,culled_scale,culled_rot,culled_color,culled_opacity=render.render_preprocess(cluster_origin,cluster_extend,frustumplane,view_matrix,xyz,scale,rot,sh_0,sh_rest,gated_opacity,op,pp,actived_sh_degree)
                if VERBOSE:
                    preprocess_end.record()

                img_scores = (
                    torch.zeros((1, culled_opacity.numel()), device=culled_opacity.device,
                                dtype=culled_opacity.dtype, requires_grad=True).contiguous()
                    if prune_bool else None
                )
                img,transmitance,depth,normal,primitive_visible,elapsed_times=render.render(view_matrix,proj_matrix,culled_xyz,culled_scale,culled_rot,culled_color,culled_opacity,
                                                        actived_sh_degree,gt_image.shape[2:],pp,scores=img_scores)
                                                            
                l1_loss=__l1_loss(img,gt_image)
                ssim_loss:torch.Tensor=1-fused_ssim.fused_ssim(img,gt_image)
                loss=(1.0-op.lambda_dssim)*l1_loss+op.lambda_dssim*ssim_loss
                loss+=(culled_scale).square().mean()*op.reg_weight
                if pp.enable_transmitance:
                    loss+=(1-transmitance).abs().mean()
                # E28 hook 2/3: LP-3DGS's sparsity term on the mask. Returns 0.0 when the
                # mask is not live, so this is a no-op on the default path.
                loss=loss+lp_mask_ctrl.regularisation()

                backward_start.record()
                loss.backward()
                backward_end.record()
                # E28 hook 3/3: advance the mask's own optimizer (separate from the
                # Gaussian optimizer, matching LP-3DGS).
                lp_mask_ctrl.step(iteration)

                if StatisticsHelperInst.bStart:
                    StatisticsHelperInst.backward_callback() 
                if pp.sparse_grad:
                    opt.step(visible_chunkid,primitive_visible)
                else:
                    opt.step()
                opt.zero_grad(set_to_none = True)
                if op.learnable_viewproj:
                    view_opt.step()
                    view_opt.zero_grad()
                schedular.step()

                if _should_calibrate:
                    with torch.no_grad():
                        _epoch_train_ssim_sum += 1.0 - ssim_loss.item()
                        _epoch_train_psnr_sum += _train_psnr_metric(img.detach(), gt_image).item()
                        _epoch_train_n        += 1

                torch.cuda.synchronize()
                _iter_ms = (time.perf_counter() - _iter_t0) * 1000
                _all_iter_ms.append(_iter_ms)
                total_iteration_time = _iter_ms

                sum_time += _iter_ms

                # get the mean, median, and std of the rendering of the last epoch! This is the inference speed??
                if epoch == total_epoch - 1:
                    if i == 0:
                        print("Start logging render time! We are at the last epoch.")
                    _all_rend_ms.append(elapsed_times["render_time"])

                wandb.log({
                    "train/total_loss":                          loss.item(),
                    "gaussians/count":                           xyz.shape[1] * xyz.shape[2],
                    "time/backward [ms]":                        backward_start.elapsed_time(backward_end),
                    "time/render [ms]":                          elapsed_times["render_time"],
                    "time/render/rasterize_forward [ms]":        elapsed_times["GaussiansRasterFunc_time"],
                    "time/total_iteration [ms]":                 _iter_ms,
                    "time/train_accumulated [ms]":               sum_time,
                }, iteration)
                if VERBOSE:
                    wandb.log({
                        "train/L1":                                          l1_loss.item(),
                        "time/render_preprocess(cluster culling) [ms]":     preprocess_start.elapsed_time(preprocess_end),
                    }, iteration)
                
                if prune_bool:
                    torch.cuda.synchronize()
                    _accum_t0 = time.perf_counter()
                    density_controller.accumulate_scores(scores, visible_chunkid, img_scores, pp.cluster_size)
                    torch.cuda.synchronize()
                    _epoch_score_accum_ms += (time.perf_counter() - _accum_t0) * 1000
                    del img_scores
                
                iteration+=1

        if _should_calibrate and _epoch_train_n > 0:
            density_controller.calibrate_ADP_from_quality(
                _epoch_train_psnr_sum / _epoch_train_n,
                _epoch_train_ssim_sum / _epoch_train_n,
                epoch,
            )
            _epoch_train_psnr_sum = 0.0
            _epoch_train_ssim_sum = 0.0
            _epoch_train_n        = 0

        if epoch in test_epochs or epoch==total_epoch-1:
            with torch.no_grad():
                _cluster_origin=None
                _cluster_extend=None
                if pp.cluster_size:
                    _cluster_origin,_cluster_extend=scene.cluster.get_cluster_AABB(xyz,scale.exp(),torch.nn.functional.normalize(rot,dim=0))
                psnr_metrics=psnr.PeakSignalNoiseRatio(data_range=(0.0,1.0)).cuda()
                loaders={"Trainingset":train_loader}
                if lp.eval:
                    loaders["Testset"]=test_loader
                for name,loader in loaders.items():
                    l1_loss_test_list=[]
                    psnr_list=[]
                    ssim_list=[]
                    lpips_list=[]
                    logged_images = []
                    num_log_images = 6
                    log_indices = set(np.linspace(0, len(loader) - 1, num_log_images, dtype=int).tolist())
                    for batch_i,(view_matrix,proj_matrix,frustumplane,gt_image,idx) in enumerate(loader):
                        view_matrix=view_matrix.cuda()
                        proj_matrix=proj_matrix.cuda()
                        frustumplane=frustumplane.cuda()
                        gt_image=gt_image.cuda()/255.0
                        idx=idx.cuda()
                        if op.learnable_viewproj:
                            if name=="Trainingset":
                                extr=denoised_training_extr(idx)
                                intr=denoised_training_intr
                            else:
                                nearest_idx=(extr-denoised_training_extr._parameters['weight']).abs().sum(dim=1).argmin()
                                delta=denoised_training_extr(nearest_idx)-noise_extr[nearest_idx]
                                extr=extr+delta
                            view_matrix,proj_matrix,viewproj_matrix,frustumplane=utils.wrapper.CreateViewProj.apply(extr,intr,gt_image.shape[2],gt_image.shape[3],0.01,5000)

                        visible_chunkid,culled_xyz,culled_scale,culled_rot,culled_color,culled_opacity=render.render_preprocess(cluster_origin,cluster_extend,frustumplane,view_matrix,xyz,scale,rot,sh_0,sh_rest,opacity,op,pp,actived_sh_degree)
                        img,transmitance,depth,normal,primitive_visible,elapsed_times=render.render(view_matrix,proj_matrix,culled_xyz,culled_scale,culled_rot,culled_color,culled_opacity,
                                                                    actived_sh_degree,gt_image.shape[2:],pp)
                        l1_loss_test_list.append(__l1_loss(img,gt_image).unsqueeze(0))
                        psnr_list.append(psnr_metrics(img,gt_image).unsqueeze(0))
                        ssim_list.append(fused_ssim.fused_ssim(img,gt_image).unsqueeze(0))
                        if epoch==total_epoch-1:
                            lpips_list.append(lpips(img,gt_image).unsqueeze(0))

                        if VERBOSE: 
                            if name == "Testset" and batch_i in log_indices:
                                rendered_np = img[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                                gt_np       = gt_image[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                                panel       = np.concatenate([rendered_np, gt_np], axis=1)
                                panel_uint8 = (panel * 255).astype(np.uint8)
                                logged_images.append(
                                    wandb.Image(
                                        panel_uint8,
                                        caption=f"epoch {epoch} | {name} | frame {batch_i} | left: render  right: GT"
                                    )
                                )

                    l1_loss_test_mean=torch.concat(l1_loss_test_list,dim=0).mean()
                    psnr_mean=torch.concat(psnr_list,dim=0).mean()
                    ssim_mean=torch.concat(ssim_list,dim=0).mean()

                    # MAX_GAUSSIANS = 1_000_000
                    # MAX_PSNR = 30.0

                    # _gaussian_count = xyz.shape[1] * xyz.shape[2]

                    # _psnr_score    = psnr_mean.item() / MAX_PSNR
                    # _density_score = 1.0 - (_gaussian_count / MAX_GAUSSIANS)

                    # _alpha = 0.7
                    # _sweep_objective = _alpha * _psnr_score + (1.0 - _alpha) * _density_score

                    # wandb.log({
                    #     f"test/l1_loss_{name}" : l1_loss_test_mean.item(),
                    #     f"test/psnr_{name}" : psnr_mean.item(),
                    #     f"test/ssim_{name}" : ssim_mean.item(),
                    #     f"sweep/objective_{name}" : _sweep_objective,
                    #     f"sweep/psnr_score_{name}"    : _psnr_score,
                    #     f"sweep/density_score_{name}" : _density_score,
                    #     f"test/lpips_{name}" : lpips_mean.item(),
                    # }, iteration)

                    if epoch==total_epoch-1:
                        lpips_mean=torch.concat(lpips_list,dim=0).mean()

                    wandb.log({
                        f"test/l1_loss_{name}" : l1_loss_test_mean.item(),
                        f"test/psnr_{name}" : psnr_mean.item(),
                        f"test/ssim_{name}" : ssim_mean.item(),
                    }, iteration)

                    if name=="Testset":
                        wandb.log({
                            f"test/renders_{name}" : logged_images,   # <-- 6 side-by-side images
                        }, iteration)

                    if epoch==total_epoch-1:
                        wandb.log({
                            f"test/lpips_{name}" : lpips_mean.item(),
                        }, iteration)

                    if VERBOSE:
                        if name=="Testset":
                            wandb.log({
                                f"test/renders_{name}" : logged_images,
                            }, iteration)
                            
                    tqdm.write("\n[EPOCH {}] {} Evaluating: PSNR {} with xyz.shape {}".format(epoch,name,psnr_mean, str(xyz.shape)))

        _densify_t0 = time.perf_counter()
        xyz,scale,rot,sh_0,sh_rest,opacity=density_controller.step(opt,epoch,epoch,scores,len(trainingset))
        # E28 hook 4/4: LP-3DGS mask lifecycle, at epoch boundaries so it composes with the
        # density controller's own parameter surgery. Both calls are no-ops when disabled.
        if lp_mask_ctrl.enabled:
            _lp_importance=lp3dgs_mask.radsplat_importance(StatisticsHelperInst)
            if _lp_importance is not None:
                lp_mask_ctrl.maybe_build(iteration,_lp_importance)
            _lp_pruned=lp_mask_ctrl.maybe_prune(iteration,opt)
            if _lp_pruned is not None:
                xyz,scale,rot,sh_0,sh_rest,opacity=_lp_pruned
                with torch.no_grad():
                    cluster_origin,cluster_extend=scene.cluster.get_cluster_AABB(xyz,scale.exp(),torch.nn.functional.normalize(rot,dim=0))
        if (dp.hard_prune and epoch >= dp.densify_until and (epoch - dp.densify_until) % dp.hard_prune_epoch_interval == 0 and pp.cluster_size > 0):
            with torch.no_grad():
                cluster_origin,cluster_extend=scene.cluster.get_cluster_AABB(xyz,scale.exp(),torch.nn.functional.normalize(rot,dim=0))
        torch.cuda.synchronize()
        densification_pruning_time = (time.perf_counter() - _densify_t0) * 1000 + _epoch_score_accum_ms
        _all_densify_ms.append(densification_pruning_time)
        total_iteration_with_pruning_time=total_iteration_time+densification_pruning_time
        sum_time_with_prune+=total_iteration_with_pruning_time

        wandb.log({
                "time/densification_pruning [ms]": densification_pruning_time,
                "time/total_iteration_with_pruning [ms]": total_iteration_with_pruning_time,
                "time/sum_time_with_prune [ms]": sum_time_with_prune,
            }, iteration)

        progress_bar.update()

        if epoch in save_ply or epoch==total_epoch-1:
            if epoch==total_epoch-1:
                progress_bar.close()
                print("{} takes: {} seconds.".format(lp.model_path,progress_bar.format_dict['elapsed']))
                save_path=os.path.join(lp.model_path,"point_cloud","finish")
            else:
                save_path=os.path.join(lp.model_path,"point_cloud","iteration_{}".format(epoch))    

            if pp.cluster_size:
                tensors=scene.cluster.uncluster(xyz,scale,rot,sh_0,sh_rest,opacity)
            else:
                tensors=xyz,scale,rot,sh_0,sh_rest,opacity
            param_nyp=[]
            for tensor in tensors:
                param_nyp.append(tensor.detach().cpu().numpy())
            io_manager.save_ply(os.path.join(save_path,"point_cloud.ply"),*param_nyp)
            if op.learnable_viewproj:
                torch.save(list(denoised_training_extr.parameters())+[denoised_training_intr],os.path.join(save_path,"viewproj.pth"))

        if epoch in save_checkpoint:
            io_manager.save_checkpoint(lp.model_path,epoch,opt,schedular)

    # --- Benchmark Summary ---
    _bench_iters = np.array(_all_iter_ms[_WARMUP_ITERS:]) if len(_all_iter_ms) > _WARMUP_ITERS else np.array(_all_iter_ms)
    _bench_rend = (
        np.array(_all_rend_ms[_WARMUP_ITERS:])
        if len(_all_rend_ms) > _WARMUP_ITERS
        else np.array(_all_rend_ms)
    )
    _densify_arr = np.array(_all_densify_ms) if _all_densify_ms else np.zeros(1)
    _total_iter_s    = np.array(_all_iter_ms).sum() / 1000
    _total_densify_s = _densify_arr.sum() / 1000

    _gpu_name = torch.cuda.get_device_name(0)
    _bench_scalars = {
        "benchmark/iter_mean_ms":                   float(np.mean(_bench_iters)),
        "benchmark/iter_median_ms":                 float(np.median(_bench_iters)),
        "benchmark/iter_std_ms":                    float(np.std(_bench_iters)),
        "benchmark/final_epoch_render_mean_ms":     float(np.mean(_bench_rend)),
        "benchmark/final_epoch_render_median_ms":   float(np.median(_bench_rend)),
        "benchmark/final_epoch_render_std_ms":      float(np.std(_bench_rend)),
        "benchmark/densify_mean_ms":                float(np.mean(_densify_arr)),
        "benchmark/densify_total_s":                round(_total_densify_s, 3),
        "benchmark/total_training_s":               round(_total_iter_s, 3),
        "benchmark/total_with_densify_s":           round(_total_iter_s + _total_densify_s, 3),
    }
    wandb.log({
        **_bench_scalars,
        "benchmark/iter_time_histogram":     wandb.Histogram(np.array(_bench_iters)),
        "benchmark/densify_time_histogram":  wandb.Histogram(_densify_arr),
    })
    wandb.summary.update({
        "benchmark/gpu":          _gpu_name,
        "benchmark/warmup_iters": _WARMUP_ITERS,
        "benchmark/measured_iters": len(_bench_iters),
        **_bench_scalars,
    })
    print("\n=== Training Benchmark ===")
    print(f"  GPU:            {_gpu_name}")
    print(f"  Iters measured: {len(_bench_iters):,}  (excl. {_WARMUP_ITERS} warmup)")
    print(f"  Iter time:      mean {np.mean(_bench_iters):.2f} ms  |  median {np.median(_bench_iters):.2f} ms  |  std {np.std(_bench_iters):.2f} ms")
    print(f"  Densification:  mean {np.mean(_densify_arr):.2f} ms  |  total {_total_densify_s:.2f} s  ({len(_all_densify_ms)} steps)")
    print(f"  Pure training:  {_total_iter_s:.1f} s")
    print(f"  Incl. densify:  {_total_iter_s + _total_densify_s:.1f} s")
    print("==========================\n")
    return