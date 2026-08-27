from argparse import ArgumentParser, Namespace
import sys
import os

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
                    # store_true alone cannot express "off" for a True-default
                    # flag; same dest, so extract() picks it up unchanged.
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
    eval = False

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
    target_primitives=1000000

    # --- AdaKeep (port of the method only; ablation switches were not carried).
    # adp_components: 'full' = AdaKeep, 'none' = upstream LiteGS baseline on this
    # exact substrate (with weight_prune on, step() is upstream's verbatim).
    adp_components = 'full'
    soft_prune_from_epoch = 13
    soft_prune_epoch_interval = 5
    hard_prune = True
    hard_prune_epoch_interval = 12
    hard_prune_strength = 1.7   # rho_hard = rho * s ('scale_nocap', the only form here)
    hard_prune_form = 'scale_nocap'
    # Affine calibration rho = rho_a + rho_b*(1 - SSIM) + rho_c*PSNR, recomputed
    # on every densification and hard-prune epoch ('every_densify').
    calibration_form = 'affine'
    calibration_schedule = 'every_densify'
    rho_a = 0.7382
    rho_b = 0.0
    rho_c = -0.0075
    pstar_mode = 'absolute'     # parse-compat; only 'absolute' is implemented
    lambda_s = 1.0              # retired no-op, kept so official batch lines parse
    # Adaptive densification target T_adapt = t_min + (T - t_min) * rho.
    t_min = 0
    # Upstream's zero-weight prune (removes primitives that touched no pixel,
    # each densification interval). True reproduces upstream substrate behavior
    # exactly in the 'none' arm; whether AdaKeep keeps it is settled by A/B
    # (campaign 22) via --no_weight_prune.
    weight_prune = True
    # Campaign 18's growth correction, re-implemented from its README: on epochs
    # a soft prune follows, the growth budget aims at ramp - rho*N.
    prune_aware_growth = False



    #discard
    densify_grad_threshold = 0.00015
    opacity_threshold=0.005
    screen_size_threshold=128#tile
    percent_dense = 0.01
    def __init__(self, parser):
        super().__init__(parser, "Densify Parameters")
        