from argparse import ArgumentParser

class GroupParams:
    pass

class ParamGroup:
    
    @classmethod
    def add_cmdline_arg(cls, DefaultObj:GroupParams, parser: ArgumentParser, fill_none = False):
        group = parser.add_argument_group(cls.__name__)
        for key, value in vars(cls).items():
            if hasattr(value,"__call__") or value.__class__==classmethod:
                continue
            if key.startswith("__"):
                continue

            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = getattr(DefaultObj,key,None) if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                    # store_true alone cannot express "off" for a True-default flag, which
                    # is what a scene too large to preload every frame onto the GPU needs.
                    # Same dest, so extract() picks it up under the original name.
                    group.add_argument("--no_" + key, dest=key, action="store_false")
                else:
                    group.add_argument("--" + key, default=value, type=t)
        return

    @classmethod
    def extract(cls, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(cls) or ("_" + arg[0]) in vars(cls):
                setattr(group, arg[0], arg[1])
        return group
    
    @classmethod
    def get_class_default_obj(cls):
        group = GroupParams()
        for key, value in vars(cls).items():
            if hasattr(value,"__call__") or value.__class__==classmethod:
                continue
            if key.startswith("__"):
                continue
            if key.startswith("_"):
                key = key[1:]
            setattr(group, key, value)
        return group

class ModelParams(ParamGroup): 

    sh_degree = 3
    _source_path = ""
    _model_path = ""
    _images = "images"
    _resolution = -1
    _white_background = False
    data_device = "cuda"
    eval = True # False CHANGED

class PipelineParams(ParamGroup):
    cluster_size = 128
    tile_size = (8,16)
    sparse_grad = True
    device_preload = True
    enable_transmitance=False
    enable_depth=False
    input_color_type='sh'#'rgb' or 'sh'
    def __init__(self, parser):
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    iterations = 30000
    position_lr_init = 0.00016
    position_lr_final = 0.0000016
    position_lr_max_steps = 30000
    feature_lr = 0.0025
    opacity_lr = 0.025
    scaling_lr = 0.005
    rotation_lr = 0.001
    lambda_dssim = 0.2
    reg_weight = 0.0
    learnable_viewproj = False
    def __init__(self, parser):
        super().__init__(parser, "Optimization Parameters")

class DensifyParams(ParamGroup):
    """Density-control parameters. The defaults are the configuration the paper reports.

    The controller maps training-view PSNR to a keep ratio through one affine expression,

        rho = 1/s + C * (P - P*)   ==   rho_a + rho_c * P,   rho_a = 1/s - C*P*

    with P* = 20 dB (RMSE 0.1, the quality floor below which a scene is exempt from
    post-densification pruning), C = rho_c = -0.0075, and s = hard_prune_strength = 1.7.
    That one ratio scales the densification target (t_min = 0, so T_adapt = rho*T) and
    sets both prune phases.

    Several parameters below are legacy: they are consumed only by
    calibration_form='window', which reproduces the earlier seven-constant controller and
    is kept so its results remain reproducible. They are marked as such individually.
    """
    # How the epoch-valued control points below are interpreted.
    #   'absolute'  use them verbatim, as every run up to and including E44 does.
    #   'fraction'  read them as positions in a reference schedule of schedule_ref_epochs
    #               epochs and rescale to the scene's actual epoch budget, which is
    #               iterations//views and therefore varies with view count.
    # The constants were fit on 125-311 view scenes, where the budget lands at 96-240
    # epochs and every control point falls inside it. On a several-thousand-view scene
    # the budget collapses (5616 views at 30k iterations gives 5 epochs) and densify_until
    # drops below densify_from, so densification, soft pruning and calibration all go
    # silently inert while the run still reports a PSNR. 'fraction' is what makes the
    # frozen constants meaningful outside the view-count range they were fit in.
    # Check any scene with repro/schedule_preflight.py before spending a GPU on it.
    schedule_mode = 'absolute'
    schedule_ref_epochs = 150   # 30k iterations over ~200 views, the in-distribution regime
    densification_interval = 5
    densify_from = 3
    densify_until = -1
    opacity_reset_interval = 10
    opacity_reset_mode='decay'#'decay','reset'

    prune_mode='weight'#'weight','threshold'
    soft_prune_from_epoch = 13 #1 #8
    soft_prune_epoch_interval = 5
    hard_prune = True
    hard_prune_epoch_interval = 12
    hard_prune_strength = 1.7  # rho(P*) = 1/s: the keep ratio at the quality floor

    # Goal for densification
    target_primitives=3000000
    # Floor of the adaptive densification target T_adapt = t_min + (T - t_min)*rho.
    # 0 makes the target simply rho*T, removing the constant (campaign stage E35).
    t_min = 0
    # How the hard-prune keep ratio is derived from the calibrated one:
    #   'scale_nocap' rho_hard = rho * s                 [default, the paper]
    #   'scale'       rho_hard = min(rho * s, 0.95)      the pre-2026-07 form
    #   'complement'  rho_hard = 1 - (1 - rho) / s
    # The cap existed only because rho*s could exceed 1. Under the anchored map
    # rho = 1/s + C(P - P*) it cannot, above the quality floor: rho*s = 1 + s*C*(P - P*)
    # and C < 0. Below the floor rho*s > 1 and the scene is exempt from post-densification
    # pruning, which is the intended behaviour rather than the degenerate case.
    hard_prune_form = 'scale_nocap'
    # Divide the per-event hard-prune aggressiveness by the number of hard-prune events
    # the schedule will fire, so the total post-densification factor no longer depends on
    # hard_prune_epoch_interval (stage E36b).
    hard_prune_norm_k = False
    
    # Retired. Pruning ranks on the Speedy-Splat sensitivity score alone. This once
    # blended in opacity at 1 - lambda_s; every run in the paper set it to 1.0, and at
    # 1.0 the blend and its winsorisation cannot change the selected set, so both were
    # removed. Kept as an accepted no-op so existing batch files still parse.
    lambda_s = 1.0

    # --- ADP ablation switches (CVPR paper experiments E2/E9/E10) ---
    # fixed_keep_ratio > 0 disables quality calibration and uses this constant
    # keep ratio everywhere (pruning AND adaptive densification target). 0.0 = off.
    fixed_keep_ratio = 0.0
    # Legacy, consumed only by calibration_form='window'. The affine form reads PSNR
    # alone; set rho_b to weight SSIM if you want it back.
    calibration_signal = 'fused'
    # Legacy, consumed only by calibration_form='window'. Note the upper bound was
    # binding on two benchmark scenes whose training PSNR reaches 35 dB, so the window
    # was not the inert normalisation it was described as.
    psnr_clip_lo = 15.0
    psnr_clip_hi = 35.0
    # Which half of density control the calibrated ratio steers:
    # 'full' (default), 'target_only' (adaptive densify target, prune keep frozen at
    # frozen_keep_ratio), 'prune_only' (adaptive pruning, densify target fixed at T), or
    # 'none' (ADP off entirely: no calibration, no score pruning -> LiteGS baseline).
    adp_components = 'full'
    # The frozen prune keep ratio used by adp_components='target_only'. 0.60 was exactly
    # (rho_lo + rho_hi)/2 under the window parameterisation; the affine form has no rho_lo
    # or rho_hi, so it is orphaned and must be restated as the mean calibrated ratio of
    # whatever configuration is being ablated (0.52 on the accepted stack).
    frozen_keep_ratio = 0.60
    # Legacy, consumed only by calibration_form='window'.
    rho_lo = 0.45
    rho_span = 0.30
    # How rho is built from the two quality readings:
    #   'window'  the historical route: window PSNR onto [0,1] through psnr_clip_*,
    #             average it with 1-SSIM, then push the result through rho_lo/rho_span.
    #   'affine'  the same function written out directly,
    #                 rho = rho_a + rho_b*(1 - SSIM) + rho_c*PSNR
    #             Composing the window, the 0.5/0.5 average and the affine map gives an
    #             affine function of the two readings, so the clip bounds, the divisor
    #             and the fusion weights are redundant with rho_lo/rho_span. Seven
    #             constants become three, and A = rho_lo + 0.875*span, B = 0.5*span,
    #             C = -0.025*span reproduces the shipped controller exactly (stage E34e).
    calibration_form = 'affine'
    # Where the affine map is anchored, i.e. the quality P* at which rho*s = 1 and a scene
    # stops being pruned after densification.
    #   'absolute'    P* is the constant baked into rho_a below.
    #   'scene_first' P* is the scene's own first calibration reading; rho_a is then
    #                 derived as 1/s - rho_c*P*_scene and the value below is unused.
    # The benchmark scenes train from 23.3 to 36.6 dB, so no single absolute P* can avoid
    # both exempting the low scenes from pruning and starving the high ones. 'scene_first'
    # sidesteps that by measuring each scene against itself.
    pstar_mode = 'absolute'
    rho_a = 0.7382   # = 1/s - C*P* with P* = 20 dB, i.e. RMSE 0.1
    rho_b = 0.0      # SSIM does not enter the controller
    rho_c = -0.0075
    # Calibration schedule: 'default' (3 fixed points + every hard prune),
    # 'once' (only at soft_prune_from_epoch), 'every' (every epoch)  (E11 ablation),
    # 'every_densify' (every densification event + every hard prune), which needs no
    # epoch arithmetic and so removes the W/3 fraction (stage E37).
    calibration_schedule = 'every_densify'
    # Calibration mode (coarse-bin ablation, CVPR review pass): 'continuous' (default,
    # the affine map rho=lo+span*r) vs. 'coarse_bin' (quantize the complexity signal r
    # into coarse_bin_count equal bins and map each bin's midpoint through the SAME
    # affine map). coarse_bin_count=2 emulates a hand-set indoor/outdoor step function;
    # the ablation tests whether continuous per-scene adaptivity beats a coarse split.
    calibration_mode = 'continuous'
    coarse_bin_count = 2
    # Under calibration_form='affine' the coarse-bin control quantises the PSNR reading
    # itself, so these bound the range it is binned over. Defaults span the training-view
    # PSNRs the benchmark actually produces (23.7 to 35.1 dB) with a little headroom.
    coarse_bin_psnr_lo = 20.0
    coarse_bin_psnr_hi = 36.0

    # --- LP-3DGS port (paper experiment E28) ------------------------------------
    # Replaces our calibrated keep ratio with LP-3DGS's learned prune mask, so their
    # adaptation and ours can be compared on the SAME substrate instead of across
    # different base renderers. Off by default: with lp3dgs_mask=False nothing here is
    # allocated and the training loop is unchanged. See training/lp3dgs_mask.py.
    # Values are LP-3DGS's own defaults, and keep their names so provenance is obvious.
    lp3dgs_mask = False
    lp3dgs_mask_lr = 0.05            # their set_mask() hardcodes 0.05 on a separate AdamW
    lp3dgs_lambda_mask = 0.0005      # sparsity weight on mean(sigmoid(mask))
    lp3dgs_gumbel_temp = 0.5         # their opt.gumbel_temp
    lp3dgs_train_mask_iters = 500    # length of the mask-training window
    # Forces the dense-gradient path without enabling the mask, so the AdaKeep control
    # arm of E28 runs on exactly the same substrate configuration as the masked arm.
    lp3dgs_dense_grad = False

    verbosity = True # False to disable irrelevant WandB logs in trainer.py and densify.py. Only shows: final Testing PSNR, Testing SSIM, Gaussian count, render time, rasterize time, backward time, and total time.

    #discard
    densify_grad_threshold = 0.00015
    opacity_threshold=0.005
    screen_size_threshold=128#tile
    percent_dense = 0.01
    def __init__(self, parser):
        super().__init__(parser, "Densify Parameters")
        