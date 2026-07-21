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
    hard_prune_strength = 1.8 # < 1.0 → prune harder than soft prune; > 1.0 → prune softer than soft prune; = 1.0 → same as soft prune

    # Goal for densification
    target_primitives=3000000
    
    # mass_threshold = 0.94
    lambda_s = 0.95 # 95% speedy-splat and 5% opacity (canonical, selected by ablation)

    # --- ADP ablation switches (CVPR paper experiments E2/E9/E10) ---
    # fixed_keep_ratio > 0 disables quality calibration and uses this constant
    # keep ratio everywhere (pruning AND adaptive densification target). 0.0 = off.
    fixed_keep_ratio = 0.0
    # Which training-quality signal drives calibration: 'fused' (0.5*SSIM + 0.5*PSNR,
    # default), 'psnr', or 'ssim'.
    calibration_signal = 'fused'
    # Which half of density control the calibrated ratio steers:
    # 'full' (default), 'target_only' (adaptive densify target, constant 0.60 prune
    # keep ratio), 'prune_only' (adaptive pruning, fixed densify target), or
    # 'none' (ADP off entirely: no calibration, no score pruning -> LiteGS baseline).
    adp_components = 'full'
    # Keep-ratio affine map rho = clip(lo + span*r, lo, lo+span)  (E8 ablation)
    rho_lo = 0.45
    rho_span = 0.30
    # Calibration schedule: 'default' (3 fixed points + every hard prune),
    # 'once' (only at soft_prune_from_epoch), 'every' (every epoch)  (E11 ablation)
    calibration_schedule = 'default'
    # Calibration mode (coarse-bin ablation, CVPR review pass): 'continuous' (default,
    # the affine map rho=lo+span*r) vs. 'coarse_bin' (quantize the complexity signal r
    # into coarse_bin_count equal bins and map each bin's midpoint through the SAME
    # affine map). coarse_bin_count=2 emulates a hand-set indoor/outdoor step function;
    # the ablation tests whether continuous per-scene adaptivity beats a coarse split.
    calibration_mode = 'continuous'
    coarse_bin_count = 2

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
        