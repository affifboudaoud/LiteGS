import torch
import wandb
import math

from ..arguments import DensifyParams
from ..utils.statistic_helper import StatisticsHelperInst
from ..scene import cluster
from ..utils import wrapper

class DensityControllerBase:
    def __init__(self,densify_params:DensifyParams,bCluster:bool) -> None:
        self.densify_params=densify_params
        self.bCluster=bCluster
        return
    
    def accumulate_scores(self, scores: torch.Tensor, visible_chunkid: torch.Tensor,
                          img_scores: torch.Tensor, cluster_size: int) -> None:
        ar = torch.arange(cluster_size, device=visible_chunkid.device, dtype=torch.long)
        culled_idx = (visible_chunkid.to(torch.long).unsqueeze(-1) * cluster_size + ar).reshape(-1).detach()
        scores.index_add_(0, culled_idx, img_scores.grad.detach().reshape(-1))
        del culled_idx

    @torch.no_grad()
    def step(self,optimizer:torch.optim.Optimizer,epoch:int,iteration,scores,num_training_views):
        return self._get_params_from_optimizer(optimizer)

    @torch.no_grad()
    def _get_params_from_optimizer(self,optimizer:torch.optim.Optimizer)->list[torch.Tensor]:
        param_dict:dict[str,torch.Tensor]={}
        for param_group in optimizer.param_groups:
            name=param_group['name']
            tensor=param_group['params'][0]
            param_dict[name]=tensor
        xyz=param_dict["xyz"]
        rot=param_dict["rot"]
        scale=param_dict["scale"]
        sh_0=param_dict["sh_0"]
        sh_rest=param_dict["sh_rest"]
        opacity=param_dict["opacity"]
        return xyz,scale,rot,sh_0,sh_rest,opacity

    @torch.no_grad()
    def _cat_tensors_to_optimizer(self, tensors_dict:dict,optimizer:torch.optim.Optimizer):
        cat_dim=-1
        if self.bCluster:
            cat_dim=-2
        for group in optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = optimizer.state.get(group['params'][0], None)
            assert stored_state["exp_avg"].shape == stored_state["exp_avg_sq"].shape and stored_state["exp_avg"].shape==group["params"][0].shape
            if stored_state is not None:
                stored_state["exp_avg"].data=torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=cat_dim).contiguous()
                stored_state["exp_avg_sq"].data=torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=cat_dim).contiguous()
            new_param=torch.cat((group["params"][0], extension_tensor), dim=cat_dim).contiguous()
            optimizer.state.pop(group['params'][0])#pop param
            group["params"][0]=torch.nn.Parameter(new_param)
            optimizer.state[group["params"][0]]=stored_state#assign to new param
            assert stored_state["exp_avg"].shape == stored_state["exp_avg_sq"].shape and stored_state["exp_avg"].shape==group["params"][0].shape
        return
    
    @torch.no_grad()
    def _replace_tensor_to_optimizer(self, tensor:torch.Tensor, name:str,optimizer:torch.optim.Optimizer):
        for group in optimizer.param_groups:
            if group["name"] in ["appearance_embeddings", "appearance_network"]:
                continue
            if group["name"] == name:
                stored_state = optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)
                #stored_state["step"]=0#bugfix

                del optimizer.state[group['params'][0]]
                group["params"][0] = torch.nn.Parameter(tensor.requires_grad_(True))
                optimizer.state[group['params'][0]] = stored_state
        return
    
    @torch.no_grad()
    def _prune_optimizer(self,valid_mask:torch.Tensor,optimizer:torch.optim.Optimizer):
        for group in optimizer.param_groups:
            stored_state = optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                if self.bCluster:
                    chunk_size=stored_state["exp_avg"].shape[-1]
                    uncluster_avg,uncluster_avg_sq=cluster.uncluster(stored_state["exp_avg"],stored_state["exp_avg_sq"])
                    uncluster_avg=uncluster_avg[...,valid_mask]
                    uncluster_avg_sq=uncluster_avg_sq[...,valid_mask]
                    new_avg,new_avg_sq=cluster.cluster_points(chunk_size,uncluster_avg,uncluster_avg_sq)
                else:
                    new_avg=stored_state["exp_avg"][...,valid_mask]
                    new_avg_sq=stored_state["exp_avg_sq"][...,valid_mask]
                stored_state["exp_avg"].data=new_avg
                stored_state["exp_avg_sq"].data=new_avg_sq
            
            if self.bCluster:
                chunk_size=group["params"][0].shape[-1]
                uncluster_param,=cluster.uncluster(group["params"][0])
                uncluster_param=uncluster_param[...,valid_mask]
                new_param,=cluster.cluster_points(chunk_size,uncluster_param)
            else:
                new_param=group["params"][0][...,valid_mask]
            optimizer.state.pop(group['params'][0])#pop param
            group["params"][0]=torch.nn.Parameter(new_param)
            optimizer.state[group["params"][0]]=stored_state#assign to new param
        return
    
class DensityControllerOfficial(DensityControllerBase):
    @torch.no_grad()
    def __init__(self,screen_extent:float,densify_params:DensifyParams,bCluster:bool,init_points_num:int)->None:
        self.grad_threshold=densify_params.densify_grad_threshold
        self.min_opacity=densify_params.opacity_threshold
        self.percent_dense=densify_params.percent_dense
        self.screen_extent=screen_extent
        self.max_screen_size=densify_params.screen_size_threshold
        self.init_points_num=init_points_num
        # Quality anchor latched from the scene itself under pstar_mode='scene_first';
        # stays None in the default 'absolute' mode. See calibrate_ADP_from_quality.
        self._pstar_scene=None
        super(DensityControllerOfficial,self).__init__(densify_params,bCluster)
        return
    
    @torch.no_grad()
    def get_clone_mask(self,actived_scale:torch.Tensor)->torch.Tensor:
        mean2d_grads=StatisticsHelperInst.get_mean('mean2d_grad').squeeze()
        abnormal_mask = mean2d_grads >= self.grad_threshold
        tiny_pts_mask = actived_scale.max(dim=0).values <= self.percent_dense*self.screen_extent
        selected_pts_mask = abnormal_mask&tiny_pts_mask
        return selected_pts_mask
    
    @torch.no_grad()
    def get_split_mask(self,actived_scale:torch.Tensor)->torch.Tensor:
        mean2d_grads=StatisticsHelperInst.get_mean('mean2d_grad').squeeze()
        abnormal_mask = mean2d_grads >= self.grad_threshold
        large_pts_mask = actived_scale.max(dim=0).values > self.percent_dense*self.screen_extent
        selected_pts_mask=abnormal_mask&large_pts_mask
        return selected_pts_mask

    @torch.no_grad()
    def calibrate_ADP_from_quality(
        self,
        train_psnr: float,
        train_ssim: float,
        iteration: int
    ) -> None:
        """
        Set the keep ratio from achieved training-view quality.

        Fires on the schedule the trainer decides (calibration_schedule): by default the
        start of the soft-pruning window, one third of the way through it, one epoch
        before densification ends, and every hard-prune epoch after that, which works out
        to 5 to 8 calls depending on how many hard prunes the scene's epoch budget
        allows. Each call overwrites the keep ratio, so the controller tightens as
        quality improves: high SSIM -> low keep ratio -> prune harder.

        Ablation switches (see DensifyParams):
          - fixed_keep_ratio > 0 bypasses the formula entirely and pins the keep
            ratio to that constant (fixed-ratio baselines, experiment E2).
          - calibration_signal selects which quality signal drives `raw` (E9).
          adp_components is handled downstream (prune_speedysplat and the
          TamingGS adaptive-target override), after the ratio is set.
        """
        fixed = float(getattr(self.densify_params, "fixed_keep_ratio", 0.0))
        if fixed > 0.0:
            self._calibrated_keep_ratio = fixed
            self._calibrated = True
            print(f"[ADP] calib iter={iteration}: keep_ratio={fixed:.3f} (FIXED; psnr={train_psnr:.2f}, ssim={train_ssim:.3f})")
            wandb.log({
                "score_mass/calibrated_keep_ratio": self._calibrated_keep_ratio,
                "score_mass/calibration_psnr":      train_psnr,
                "score_mass/calibration_ssim":      train_ssim,
                "score_mass/fixed_keep_ratio":      fixed,
            }, iteration)
            return

        # SSIM signal: already in [0,1]
        ssim_keep = 1.0 - float(train_ssim)

        if getattr(self.densify_params, "calibration_form", "window") == "affine":
            # rho straight from the two readings, with no window, no fusion weight and
            # no separate affine map. See DensifyParams.calibration_form.
            _psnr_used = float(train_psnr)
            _mode = getattr(self.densify_params, "calibration_mode", "continuous")
            if _mode == "coarse_bin":
                # Two-level control: quantise the PSNR reading into coarse_bin_count bins
                # spanning the range the controller actually sees, then map each bin's
                # midpoint through the same affine map. This is the discretised version of
                # the continuous rule, so it isolates whether per-scene adaptivity earns
                # its keep over a hand-set indoor/outdoor step.
                _blo = float(getattr(self.densify_params, "coarse_bin_psnr_lo", 20.0))
                _bhi = float(getattr(self.densify_params, "coarse_bin_psnr_hi", 36.0))
                _k = max(1, int(getattr(self.densify_params, "coarse_bin_count", 2)))
                _u = min(1.0, max(0.0, (_psnr_used - _blo) / (_bhi - _blo)))
                _b = min(_k - 1, int(_u * _k))
                _psnr_used = _blo + (_bhi - _blo) * (_b + 0.5) / _k
            elif _mode != "continuous":
                raise ValueError(
                    f"Unknown calibration_mode: {_mode!r} (expected 'continuous' or 'coarse_bin')")
            # Where the affine map is anchored. Writing it as rho = 1/s + C*(P - P*), the
            # intercept rho_a is 1/s - C*P*, so P* is the quality at which rho*s = 1 and a
            # scene stops being pruned after densification.
            #   'absolute'    P* is the constant baked into rho_a. One dB level has to
            #                 serve every scene, and the benchmark scenes train anywhere
            #                 from 23.3 to 36.6 dB, so any choice exempts some of them
            #                 from pruning entirely and starves the rest.
            #   'scene_first' P* is the scene's own first calibration reading. rho*s = 1
            #                 there by construction, so pruning engages only as a scene
            #                 improves on where it started. Absolute difficulty drops out
            #                 and rho_a is unused, which removes a constant rather than
            #                 retuning one.
            _pmode = getattr(self.densify_params, "pstar_mode", "absolute")
            if _pmode == "scene_first":
                if self._pstar_scene is None:
                    self._pstar_scene = _psnr_used
                _rho_a_eff = (1.0 / float(self.densify_params.hard_prune_strength)
                              - float(self.densify_params.rho_c) * self._pstar_scene)
            elif _pmode == "absolute":
                _rho_a_eff = float(self.densify_params.rho_a)
            else:
                raise ValueError(
                    f"Unknown pstar_mode: {_pmode!r} (expected 'absolute' or 'scene_first')")
            self._calibrated_keep_ratio = float(
                _rho_a_eff
                + float(self.densify_params.rho_b) * ssim_keep
                + float(self.densify_params.rho_c) * _psnr_used
            )
            self._calibrated = True
            _pstar_txt = (f"P*={self._pstar_scene:.2f}(scene)" if _pmode == "scene_first"
                          else "P*=abs")
            print(f"[ADP] calib iter={iteration}: keep_ratio={self._calibrated_keep_ratio:.3f} "
                  f"(affine/{_mode}, {_pstar_txt}, rho_a={_rho_a_eff:.4f}, "
                  f"psnr={train_psnr:.2f}->{_psnr_used:.2f}, ssim={train_ssim:.3f})")
            wandb.log({
                "score_mass/calibrated_keep_ratio": self._calibrated_keep_ratio,
                "score_mass/calibration_psnr":      train_psnr,
                "score_mass/calibration_ssim":      train_ssim,
            }, iteration)
            return

        # PSNR signal, windowed onto [0,1]. The window width is the controller's only
        # means of turning an absolute dB reading into a relative one, so it sets how
        # far apart two scenes can land: narrower separates more, wider separates less.
        _plo = float(getattr(self.densify_params, "psnr_clip_lo", 15.0))
        _phi = float(getattr(self.densify_params, "psnr_clip_hi", 35.0))
        psnr_norm = (max(_plo, min(_phi, float(train_psnr))) - _plo) / (_phi - _plo)
        psnr_keep = 1.0 - psnr_norm   # high PSNR -> simple -> prune more -> low keep

        signal = getattr(self.densify_params, "calibration_signal", "fused")
        if signal == "fused":
            raw = 0.5 * ssim_keep + 0.5 * psnr_keep
        elif signal == "psnr":
            raw = psnr_keep
        elif signal == "ssim":
            raw = ssim_keep
        else:
            raise ValueError(f"Unknown calibration_signal: {signal!r} (expected 'fused', 'psnr', or 'ssim')")


        # The affine map rho = lo + span * r. Candidate ranges are swept from the command
        # line via --rho_lo / --rho_span (E8, E31), not by editing this function.
        _lo = float(getattr(self.densify_params, "rho_lo", 0.45))
        _span = float(getattr(self.densify_params, "rho_span", 0.30))
        # Coarse-bin ablation (CVPR review pass): quantize the complexity signal r into
        # `coarse_bin_count` equal bins over [0,1] and map each bin's midpoint through the
        # SAME affine map, so 'coarse_bin' is exactly a discretized version of 'continuous'.
        # coarse_bin_count=2 emulates a hand-set indoor/outdoor step function; the ablation
        # tests whether continuous per-scene adaptivity earns its keep over a coarse split.
        _mode = getattr(self.densify_params, "calibration_mode", "continuous")
        if _mode == "coarse_bin":
            _k = max(1, int(getattr(self.densify_params, "coarse_bin_count", 2)))
            _raw_c = max(0.0, min(1.0, raw))
            _b = min(_k - 1, int(_raw_c * _k))      # bin index 0..k-1
            _raw_q = (_b + 0.5) / _k                 # bin midpoint in (0,1)
            raw_used = _raw_q
        elif _mode == "continuous":
            raw_used = raw
        else:
            raise ValueError(f"Unknown calibration_mode: {_mode!r} (expected 'continuous' or 'coarse_bin')")
        # Both complexity signals lie in [0,1], so r does too and the map needs no clip.
        self._calibrated_keep_ratio = float(_lo + _span * raw_used)

        self._calibrated = True

        print(f"[ADP] calib iter={iteration}: keep_ratio={self._calibrated_keep_ratio:.3f} "
              f"(signal={signal}, mode={_mode}, r={raw:.3f}, r_used={raw_used:.3f}, "
              f"psnr={train_psnr:.2f}, ssim={train_ssim:.3f})")
        wandb.log({
            "score_mass/calibrated_keep_ratio": self._calibrated_keep_ratio,
            "score_mass/calibration_psnr":      train_psnr,
            "score_mass/calibration_ssim":      train_ssim,
        }, iteration)

    @torch.no_grad()
    def get_prune_mask_score_mass(
        self,
        scores:     torch.Tensor,
        iteration:  int,
        keep_ratio: float,
    ) -> torch.Tensor:
        """
        Keeps the top-keep_ratio fraction of Gaussians by sensitivity score.

        The score was previously blended 95/5 with opacity, both winsorised to their
        1st/99th percentiles first. That blend is gone: every run in the paper sets
        lambda_s to 1, and at lambda_s = 1 the winsorisation cannot change which
        primitives are selected. It is order preserving except on the saturated tails,
        and the selection boundary sits at keep_ratio, which is 0.457 to 0.682 for soft
        prunes and 0.823 to 0.950 for hard ones. All of that lies inside (0.01, 0.99),
        so the ranking at the boundary is untouched and topk returns the same set.
        """
        # Bounded by the population, not by a tuned floor: you cannot keep more
        # primitives than exist, and keeping none is not a state training survives.
        keep_count = min(scores.shape[0], max(1, int(keep_ratio * scores.shape[0])))
        top_vals, top_idx = torch.topk(scores, keep_count, largest=True, sorted=False)

        prune_mask = torch.ones(scores.shape[0], device=scores.device, dtype=torch.bool)
        prune_mask[top_idx] = False

        wandb.log({
            "score_mass/keep_ratio_target": keep_ratio,
            "score_mass/keep_ratio_actual": keep_count / scores.shape[0],
            "score_mass/keep_count":        keep_count,
            "score_mass/total_count":       scores.shape[0],
            # "score_mass/threshold":         top_vals.min().item(),
        }, iteration)

        return prune_mask
    
    def n_hard_prune_events(self) -> int:
        """How many hard prunes the schedule will fire, given the epoch budget.

        Only meaningful once the trainer has published total_epoch; before that the
        controller cannot know, and 1 is the neutral answer (no k-normalisation).
        """
        total_epoch = getattr(self, "total_epoch", None)
        if total_epoch is None:
            return 1
        dp = self.densify_params
        return max(1, sum(
            1 for e in range(dp.densify_until, total_epoch)
            if (e - dp.densify_until) % dp.hard_prune_epoch_interval == 0
        ))

    def hard_prune_keep_ratio(self, rho: float) -> float:
        """Keep fraction for a hard prune, from the calibrated soft-prune ratio.

        'scale' is the original min(rho * s, 0.95). Its cap binds above rho = 0.95/s,
        which on the benchmark falls inside the observed range of rho, so hard pruning
        is markedly harsher on the scenes that sit below the crossing than on those
        above it. 'complement' maps into [rho, 1) on its own and so needs no cap.
        """
        dp = self.densify_params
        s = float(dp.hard_prune_strength)
        if getattr(dp, "hard_prune_norm_k", False):
            s = s * self.n_hard_prune_events()
        form = getattr(dp, "hard_prune_form", "scale")
        if form == "scale":
            return float(min(rho * s, 0.95))
        if form == "scale_nocap":
            # The cap only exists because rho * s can exceed 1. Choosing s below
            # 1/max(rho) makes it unreachable, so it can be dropped rather than tuned.
            return float(rho * s)
        if form == "complement":
            return float(1.0 - (1.0 - rho) / s)
        raise ValueError(
            f"Unknown hard_prune_form: {form!r} "
            "(expected 'scale', 'scale_nocap' or 'complement')")

    @torch.no_grad()
    def prune_speedysplat(
        self,
        optimizer:     torch.optim.Optimizer,
        scores:        torch.Tensor,
        iteration:     int,
        is_hard_prune: bool = False,
    ) -> None:
        if not getattr(self, "_calibrated", False):
            raise RuntimeError(
                "calibrate_ADP_from_quality() must be called before pruning."
            )

        # Component ablation (E10): with 'target_only', pruning ignores the
        # calibrated ratio and uses a constant base keep ratio (midpoint of the
        # calibration range), so only the densification target stays adaptive.
        components = getattr(self.densify_params, "adp_components", "full")
        if components not in ("full", "target_only", "prune_only", "none"):
            raise ValueError(f"Unknown adp_components: {components!r} (expected 'full', 'target_only', 'prune_only', or 'none')")
        base_keep_ratio = (float(getattr(self.densify_params, "frozen_keep_ratio", 0.60))
                           if components == "target_only" else self._calibrated_keep_ratio)

        if is_hard_prune:
            keep_ratio = self.hard_prune_keep_ratio(base_keep_ratio)
        else:
            keep_ratio = base_keep_ratio

        wandb.log({
            "score_mass/is_hard_prune":  int(is_hard_prune),
            "score_mass/keep_ratio_used": keep_ratio,
        }, iteration)

        xyz, scale, rot, sh_0, sh_rest, opacity = self._get_params_from_optimizer(optimizer)
        chunk_size = 1
        if self.bCluster:
            chunk_size = xyz.shape[-1]
            xyz, scale, rot, sh_0, sh_rest, opacity = cluster.uncluster(
                xyz, scale, rot, sh_0, sh_rest, opacity)

        N = xyz.shape[-1]

        prune_mask = self.get_prune_mask_score_mass(
            scores     = scores,
            iteration  = iteration,
            keep_ratio = keep_ratio,
        )

        if prune_mask.shape[0] < N:
            prune_mask = torch.cat([
                prune_mask,
                prune_mask.new_zeros(N - prune_mask.shape[0])
            ])
        elif prune_mask.shape[0] > N:
            raise RuntimeError("scores has more elements than current Gaussians")

        n_pruned = int(prune_mask.sum())
        if n_pruned > 0.9 * N:
            raise RuntimeError(
                f"Would prune {n_pruned}/{N} Gaussians. "
                f"keep_ratio={keep_ratio:.3f}, is_hard_prune={is_hard_prune}"
            )

        if self.bCluster:
            del_limit   = (n_pruned // chunk_size) * chunk_size
            del_indices = prune_mask.nonzero(as_tuple=False)[:del_limit, 0]
            prune_mask  = torch.zeros_like(prune_mask)
            prune_mask[del_indices] = True

        self._prune_optimizer(~prune_mask, optimizer)

    
    # for g in optimizer.param_groups:
    #     p = g["params"][0]
    #     print(g["name"], p.shape)
    # sys.exit()

    # Unclustered params in optimizer:
    # xyz torch.Size([3, 665, 128])
    # sh_0 torch.Size([1, 3, 665, 128])
    # sh_rest torch.Size([15, 3, 665, 128])
    # opacity torch.Size([1, 665, 128])
    # scale torch.Size([3, 665, 128])
    # rot torch.Size([4, 665, 128])

    @torch.no_grad()
    def split_and_clone(self,optimizer:torch.optim.Optimizer,epoch:int):
        
        xyz,scale,rot,sh_0,sh_rest,opacity=self._get_params_from_optimizer(optimizer)
        if self.bCluster:
            chunk_size=xyz.shape[-1]
            xyz,scale,rot,sh_0,sh_rest,opacity=cluster.uncluster(xyz,scale,rot,sh_0,sh_rest,opacity)

        clone_mask=self.get_clone_mask(scale.exp())
        split_mask=self.get_split_mask(scale.exp())

        #split
        stds=scale[...,split_mask].exp()
        means=torch.zeros((3,stds.size(-1)),device="cuda")
        samples = torch.normal(mean=means, std=stds).unsqueeze(0)
        transform_matrix=wrapper.CreateTransformMatrix.call_fused(torch.ones_like(scale[...,split_mask].exp()),torch.nn.functional.normalize(rot[...,split_mask],dim=0))
        transform_matrix=transform_matrix[:3,:3]
        shift=(samples.permute(2,0,1))@transform_matrix.permute(2,0,1)
        shift=shift.permute(1,2,0).squeeze(0)
        
        split_xyz=xyz[...,split_mask]+shift
        clone_xyz=xyz[...,clone_mask]
        append_xyz=torch.cat((split_xyz,clone_xyz),dim=-1)
        
        split_scale = (scale[...,split_mask].exp() / (0.8*2)).log()
        clone_scale = scale[...,clone_mask]
        append_scale = torch.cat((split_scale,clone_scale),dim=-1)

        split_rot=rot[...,split_mask]
        clone_rot=rot[...,clone_mask]
        append_rot = torch.cat((split_rot,clone_rot),dim=-1)

        split_sh_0=sh_0[...,split_mask]
        clone_sh_0=sh_0[...,clone_mask]
        append_sh_0 = torch.cat((split_sh_0,clone_sh_0),dim=-1)

        split_sh_rest=sh_rest[...,split_mask]
        clone_sh_rest=sh_rest[...,clone_mask]
        append_sh_rest = torch.cat((split_sh_rest,clone_sh_rest),dim=-1)

        split_opacity=opacity[...,split_mask]
        clone_opacity=opacity[...,clone_mask]
        append_opacity = torch.cat((split_opacity,clone_opacity),dim=-1)

        if self.bCluster:
            N=append_xyz.shape[-1]
            chunk_num=int(N/chunk_size)
            append_limit=chunk_num*chunk_size
            append_xyz,append_scale,append_rot,append_sh_0,append_sh_rest,append_opacity=cluster.cluster_points(
                chunk_size,append_xyz[...,:append_limit],append_scale[...,:append_limit],
                append_rot[...,:append_limit],append_sh_0[...,:append_limit],
                append_sh_rest[...,:append_limit],append_opacity[...,:append_limit])

        dict_clone = {"xyz": append_xyz,
                      "scale": append_scale,
                      "rot" : append_rot,
                      "sh_0": append_sh_0,
                      "sh_rest": append_sh_rest,
                      "opacity" : append_opacity}
        
        #print("\n#clone:{0} #split:{1} #points:{2}".format(clone_mask.sum().cpu(),split_mask.sum().cpu(),xyz.shape[-1]+append_xyz.shape[-1]*append_xyz.shape[-2]))
        self._cat_tensors_to_optimizer(dict_clone,optimizer)
        return
    
    @torch.no_grad()
    def reset_opacity(self,optimizer:torch.optim.Optimizer,epoch:int):
        xyz,scale,rot,sh_0,sh_rest,opacity=self._get_params_from_optimizer(optimizer)
        def inverse_sigmoid(x):
            return torch.log(x/(1-x))
        actived_opacities=opacity.sigmoid()
        if self.densify_params.opacity_reset_mode=='decay':
            decay_rate=0.5
            opacity.data=inverse_sigmoid((actived_opacities*decay_rate).clamp_min(1.0/128))
            optimizer.state.clear()
        elif self.densify_params.opacity_reset_mode=='reset':
            opacity.data=inverse_sigmoid(actived_opacities.clamp_max(0.005))
            self._replace_tensor_to_optimizer(opacity,"opacity",optimizer)

        return
    
    @torch.no_grad()
    def is_densify_actived(self,epoch:int):

        return epoch<self.densify_params.densify_until and epoch>=self.densify_params.densify_from and (
            epoch%self.densify_params.densification_interval==0)

    @torch.no_grad()
    def is_stats_needed(self, epoch: int):
        return self.is_densify_actived(epoch) or (
            self.densify_params.hard_prune and
            epoch >= self.densify_params.densify_until and
            (epoch - self.densify_params.densify_until) % self.densify_params.hard_prune_epoch_interval == 0
        )

    @torch.no_grad()
    def step(self,optimizer:torch.optim.Optimizer,epoch:int,iteration:int,scores,num_training_views):
        # adp_components='none' -> no score-based pruning at all (LiteGS baseline)
        _adp_off = getattr(self.densify_params, "adp_components", "full") == "none"
        if epoch<self.densify_params.densify_until and epoch>=self.densify_params.densify_from:
            bUpdate=False
            if epoch%self.densify_params.densification_interval==0:

                self.split_and_clone(optimizer,epoch)

                # Speedy-Splat soft pruning during densification
                if  (not _adp_off) and \
                    (epoch >= self.densify_params.soft_prune_from_epoch) and \
                    (epoch % self.densify_params.soft_prune_epoch_interval == 0):
                    print(f"Soft pruning at epoch {epoch} ####")
                    self.prune_speedysplat(optimizer,scores,iteration)

                bUpdate=True
            if epoch%self.densify_params.opacity_reset_interval==0:
                self.reset_opacity(optimizer,epoch)
                bUpdate=True
            if bUpdate:
                xyz,scale,rot,sh_0,sh_rest,opacity=self._get_params_from_optimizer(optimizer)
                StatisticsHelperInst.reset(xyz.shape[-2],xyz.shape[-1],self.is_stats_needed)
                torch.cuda.empty_cache()

        # Speedy-Splat hard pruning after densification
        if ((not _adp_off) and self.densify_params.hard_prune and
        epoch >= self.densify_params.densify_until and
        (epoch - self.densify_params.densify_until) % self.densify_params.hard_prune_epoch_interval == 0):
            print(f"Hard pruning at epoch {epoch} ####")
            self.prune_speedysplat(optimizer, scores, iteration, is_hard_prune=True)

            xyz,scale,rot,sh_0,sh_rest,opacity=self._get_params_from_optimizer(optimizer)
            StatisticsHelperInst.reset(xyz.shape[-2],xyz.shape[-1],self.is_stats_needed)
            torch.cuda.empty_cache()

        return self._get_params_from_optimizer(optimizer)
    

class DensityControllerTamingGS(DensityControllerOfficial):
    @torch.no_grad()
    def __init__(self,screen_extent:int,densify_params:DensifyParams,bCluster:bool,init_points_num:int)->None:

        assert(densify_params.target_primitives!=0.0)
        self.target_points_num=densify_params.target_primitives
        super(DensityControllerTamingGS,self).__init__(screen_extent,densify_params,bCluster,init_points_num)
        return
    
    @torch.no_grad()
    def calibrate_ADP_from_quality(self, train_psnr: float, train_ssim: float, iteration: int) -> None:
        # Sets self._calibrated_keep_ratio and self._calibrated on this object
        super().calibrate_ADP_from_quality(train_psnr, train_ssim, iteration)

        # Adaptive densification target — needs self.target_points_num from this class
        # Component ablation (E10): with 'prune_only', the densification budget
        # stays at the configured target and only pruning is adaptive.
        if getattr(self.densify_params, "adp_components", "full") == "prune_only":
            self._adaptive_target_primitives = int(self.target_points_num)
        else:
            t_min = float(getattr(self.densify_params, "t_min", 600_000))
            self._adaptive_target_primitives = int(
                t_min + (self.target_points_num - t_min) * self._calibrated_keep_ratio
            )
        print(f"[ADP] calib iter={iteration}: adaptive_target={self._adaptive_target_primitives} "
              f"(original={self.target_points_num}, components={getattr(self.densify_params, 'adp_components', 'full')})")
        wandb.log({
            "densify/adaptive_target_primitives": self._adaptive_target_primitives,
            "densify/original_target_primitives": self.target_points_num,
        }, iteration)
    
    def get_score(self,xyz,scale,rot,sh_0,sh_rest,opacity)->torch.Tensor:
        var,frag_count=StatisticsHelperInst.get_var('fragment_err')
        #score=(var*frag_count).sqrt()*(opacity.sigmoid())
        score=var*frag_count*(opacity.sigmoid()*opacity.sigmoid())
        score=score.squeeze().nan_to_num(0)
        score.clamp_min_(0)
        return score
    
    @torch.no_grad()
    def split_and_clone(self,optimizer:torch.optim.Optimizer,epoch:int):
        
        xyz,scale,rot,sh_0,sh_rest,opacity=self._get_params_from_optimizer(optimizer)
        if self.bCluster:
            chunk_size=xyz.shape[-1]
            xyz,scale,rot,sh_0,sh_rest,opacity=cluster.uncluster(xyz,scale,rot,sh_0,sh_rest,opacity)

        # Use adaptive target if calibrated, else fall back to configured target.
        # Calibration fires after epoch 0, well before densification starts.
        effective_target = getattr(self, "_adaptive_target_primitives", self.target_points_num)
        cur_target_count = (
            (effective_target - self.init_points_num)
            / (self.densify_params.densify_until - self.densify_params.densify_from)
            * (epoch - self.densify_params.densify_from)
            + self.init_points_num
        )
        budget = min(max(int(cur_target_count - xyz.shape[-1]), 1), xyz.shape[-1])

        score=self.get_score(xyz,scale,rot,sh_0,sh_rest,opacity)
        densify_index = torch.multinomial(score, budget, replacement=False)
        clone_index=densify_index[(scale[:,densify_index].exp().max(dim=0).values <= self.percent_dense*self.screen_extent)]
        split_index=densify_index[(scale[:,densify_index].exp().max(dim=0).values > self.percent_dense*self.screen_extent)]

        #split
        shift = torch.zeros((3, 0), device=xyz.device)  # default empty
        if split_index.numel() > 0:
            stds = scale[..., split_index].exp()
            means = torch.zeros((3, stds.size(-1)), device="cuda")
            samples = torch.normal(mean=means, std=stds).unsqueeze(0)
            transform_matrix = wrapper.CreateTransformMatrix.call_fused(
                torch.ones_like(scale[..., split_index].exp()),
                torch.nn.functional.normalize(rot[..., split_index], dim=0)
            )
            transform_matrix = transform_matrix[:3, :3]
            shift = (samples.permute(2, 0, 1) @ transform_matrix.permute(2, 0, 1)).permute(1, 2, 0).squeeze(0)
        
        parts = []
        if split_index.numel() > 0:
            parts.append(xyz[..., split_index] + shift)
        if clone_index.numel() > 0:
            parts.append(xyz[..., clone_index])
        append_xyz = torch.cat(parts, dim=-1)

        parts = []
        if split_index.numel() > 0:
            parts.append((scale[..., split_index].exp() / (0.8 * 2)).log())
        if clone_index.numel() > 0:
            parts.append(scale[..., clone_index])
        append_scale = torch.cat(parts, dim=-1)

        parts = []
        if split_index.numel() > 0:
            parts.append(rot[..., split_index])
        if clone_index.numel() > 0:
            parts.append(rot[..., clone_index])
        append_rot = torch.cat(parts, dim=-1)

        parts = []
        if split_index.numel() > 0:
            parts.append(sh_0[..., split_index])
        if clone_index.numel() > 0:
            parts.append(sh_0[..., clone_index])
        append_sh_0 = torch.cat(parts, dim=-1)

        parts = []
        if split_index.numel() > 0:
            parts.append(sh_rest[..., split_index])
        if clone_index.numel() > 0:
            parts.append(sh_rest[..., clone_index])
        append_sh_rest = torch.cat(parts, dim=-1)

        parts = []
        if split_index.numel() > 0:
            parts.append(opacity[..., split_index])
        if clone_index.numel() > 0:
            parts.append(opacity[..., clone_index])
        append_opacity = torch.cat(parts, dim=-1)

        if self.bCluster:
            N=append_xyz.shape[-1]
            chunk_num=int(N/chunk_size)
            append_limit=chunk_num*chunk_size
            append_xyz,append_scale,append_rot,append_sh_0,append_sh_rest,append_opacity=cluster.cluster_points(
                chunk_size,append_xyz[...,:append_limit],append_scale[...,:append_limit],
                append_rot[...,:append_limit],append_sh_0[...,:append_limit],
                append_sh_rest[...,:append_limit],append_opacity[...,:append_limit])

        dict_clone = {"xyz": append_xyz,
                      "scale": append_scale,
                      "rot" : append_rot,
                      "sh_0": append_sh_0,
                      "sh_rest": append_sh_rest,
                      "opacity" : append_opacity}
        
        self._cat_tensors_to_optimizer(dict_clone,optimizer)
        return
    