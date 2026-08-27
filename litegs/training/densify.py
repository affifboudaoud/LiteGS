import torch
import math

from ..arguments import DensifyParams
from ..utils.statistic_helper import StatisticsHelperInst
from ..utils import qvec2rotmat
from ..scene import cluster
from ..utils import wrapper

try:
    import wandb
except ImportError:
    wandb = None

def _wlog(data:dict,step:int)->None:
    """Log to wandb only when a run is active, so imports and entry points that
    never call wandb.init (example_metrics.py, analysis scripts) stay usable."""
    if wandb is not None and wandb.run is not None:
        wandb.log(data,step)

class DensityControllerBase:
    def __init__(self,densify_params:DensifyParams,bCluster:bool) -> None:
        self.densify_params=densify_params
        self.bCluster=bCluster
        return

    @torch.no_grad()
    def step(self,optimizer:torch.optim.Optimizer,epoch:int,iteration:int=0,scores:torch.Tensor|None=None):
        return
    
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
        super(DensityControllerOfficial,self).__init__(densify_params,bCluster)
        return
    
    @torch.no_grad()
    def get_prune_mask(self,actived_opacity:torch.Tensor,actived_scale:torch.Tensor)->torch.Tensor:
        transparent = (actived_opacity < self.min_opacity).squeeze()
        invisible = StatisticsHelperInst.get_global_culling()
        invisible.shape[0]
        prune_mask=transparent
        prune_mask[:invisible.shape[0]]|=invisible
        return prune_mask

    @torch.no_grad()
    def get_clone_mask(self,actived_scale:torch.Tensor)->torch.Tensor:
        mean2d_grads=StatisticsHelperInst.get_mean('mean2d_grad').squeeze()
        abnormal_mask = mean2d_grads >= self.grad_threshold
        tiny_pts_mask = actived_scale.max(dim=0).values <= self.percent_dense*self.screen_extent
        selected_pts_mask = abnormal_mask&tiny_pts_mask
        return selected_pts_mask
    
    @torch.no_grad()
    def get_split_mask(self,actived_scale:torch.Tensor,N=2)->torch.Tensor:
        mean2d_grads=StatisticsHelperInst.get_mean('mean2d_grad').squeeze()
        abnormal_mask = mean2d_grads >= self.grad_threshold
        large_pts_mask = actived_scale.max(dim=0).values > self.percent_dense*self.screen_extent
        selected_pts_mask=abnormal_mask&large_pts_mask
        return selected_pts_mask
    
    @torch.no_grad()
    def prune(self,optimizer:torch.optim.Optimizer,epoch:int):
        
        xyz,scale,rot,sh_0,sh_rest,opacity=self._get_params_from_optimizer(optimizer)
        if self.bCluster:
            chunk_size=xyz.shape[-1]
            xyz,scale,rot,sh_0,sh_rest,opacity=cluster.uncluster(xyz,scale,rot,sh_0,sh_rest,opacity)

        prune_mask=self.get_prune_mask(opacity.sigmoid(),scale.exp())
        if prune_mask.sum()>0.8*opacity.shape[1]:
            assert(False) #debug
        if self.bCluster:
            N=prune_mask.sum()
            chunk_num=int(N/chunk_size)
            del_limit=chunk_num*chunk_size
            del_indices=prune_mask.nonzero()[:del_limit,0]
            prune_mask=torch.zeros_like(prune_mask)
            prune_mask[del_indices]=True
        #print("\n #prune:{0} #points:{1}".format(prune_mask.sum(),(~prune_mask).sum()))
        self._prune_optimizer(~prune_mask,optimizer)
        return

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

    # ------------------------------------------------------------------ AdaKeep

    @torch.no_grad()
    def calibrate_ADP_from_quality(self, train_psnr: float, train_ssim: float, iteration: int) -> None:
        """Set the keep ratio from achieved training-view quality.

        Fires on the calibration schedule the trainer decides ('every_densify':
        every densification epoch and every hard-prune epoch). Each call
        overwrites the keep ratio, so the controller tightens as training-view
        quality improves. Only the configuration the paper runs is implemented;
        anything else raises rather than silently differing from the fork.
        """
        dp = self.densify_params
        if dp.calibration_form != "affine":
            raise ValueError(f"only calibration_form='affine' is implemented (got {dp.calibration_form!r})")
        if dp.pstar_mode != "absolute":
            raise ValueError(f"only pstar_mode='absolute' is implemented (got {dp.pstar_mode!r})")
        self._calibrated_keep_ratio = float(
            dp.rho_a + dp.rho_b * (1.0 - float(train_ssim)) + dp.rho_c * float(train_psnr))
        self._calibrated = True
        print(f"[ADP] calib iter={iteration}: keep_ratio={self._calibrated_keep_ratio:.3f} "
              f"(affine, P*=abs, rho_a={dp.rho_a:.4f}, psnr={train_psnr:.2f}, ssim={train_ssim:.3f})")
        _wlog({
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
        """Keeps the top-keep_ratio fraction of primitives by sensitivity score."""
        keep_count = min(scores.shape[0], max(1, int(keep_ratio * scores.shape[0])))
        top_vals, top_idx = torch.topk(scores, keep_count, largest=True, sorted=False)
        prune_mask = torch.ones(scores.shape[0], device=scores.device, dtype=torch.bool)
        prune_mask[top_idx] = False
        _wlog({
            "score_mass/keep_ratio_target": keep_ratio,
            "score_mass/keep_ratio_actual": keep_count / scores.shape[0],
            "score_mass/keep_count":        keep_count,
            "score_mass/total_count":       scores.shape[0],
        }, iteration)
        return prune_mask

    def hard_prune_keep_ratio(self, rho: float) -> float:
        """Keep fraction for a hard prune, from the calibrated soft-prune ratio."""
        dp = self.densify_params
        if dp.hard_prune_form != "scale_nocap":
            raise ValueError(f"only hard_prune_form='scale_nocap' is implemented (got {dp.hard_prune_form!r})")
        return float(rho * dp.hard_prune_strength)

    @torch.no_grad()
    def get_invisible_mask(self)->torch.Tensor|None:
        """Upstream's weight-prune criterion as a mask: primitives whose fragment
        weight sum over the statistics window is zero contributed to no rendered
        pixel. Indexed in the pre-split order the statistics were collected in,
        the same order the epoch's pruning-score buffer uses, so it can be OR-ed
        into the score prune's mask when both fire in one epoch."""
        stats=StatisticsHelperInst.get_mean('fragment_weight')
        if stats is None:
            return None
        frag_weight,frag_count=stats
        weight_sum=(frag_weight*frag_count).nan_to_num(0).squeeze()
        return weight_sum==0

    @torch.no_grad()
    def prune_speedysplat(
        self,
        optimizer:     torch.optim.Optimizer,
        scores:        torch.Tensor,
        iteration:     int,
        is_hard_prune: bool = False,
        extra_prune_mask: torch.Tensor | None = None,
    ) -> None:
        if not getattr(self, "_calibrated", False):
            raise RuntimeError("calibrate_ADP_from_quality() must be called before pruning.")

        base_keep_ratio = self._calibrated_keep_ratio
        if is_hard_prune:
            keep_ratio = self.hard_prune_keep_ratio(base_keep_ratio)
        else:
            keep_ratio = base_keep_ratio
        _wlog({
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

        if extra_prune_mask is not None:
            m = min(prune_mask.shape[0], extra_prune_mask.shape[0])
            prune_mask[:m] |= extra_prune_mask[:m]

        # The score buffer covers the primitives that existed at epoch start;
        # split_and_clone ran first this epoch, so pad with False for the fresh ones.
        if prune_mask.shape[0] < N:
            prune_mask = torch.cat([prune_mask, prune_mask.new_zeros(N - prune_mask.shape[0])])
        elif prune_mask.shape[0] > N:
            raise RuntimeError("scores has more elements than current Gaussians")

        n_pruned = int(prune_mask.sum())
        if n_pruned > 0.9 * N:
            raise RuntimeError(
                f"Would prune {n_pruned}/{N} Gaussians. "
                f"keep_ratio={keep_ratio:.3f}, is_hard_prune={is_hard_prune}")

        if self.bCluster:
            del_limit   = (n_pruned // chunk_size) * chunk_size
            del_indices = prune_mask.nonzero(as_tuple=False)[:del_limit, 0]
            prune_mask  = torch.zeros_like(prune_mask)
            prune_mask[del_indices] = True

        self._prune_optimizer(~prune_mask, optimizer)

    @torch.no_grad()
    def is_stats_needed(self, epoch: int):
        # Hard-prune epochs need statistics too (score accumulation rides on the
        # stats compact_mask); mirror the clause step() uses to fire them.
        dp = self.densify_params
        return self.is_densify_actived(epoch) or (
            dp.adp_components == 'full' and dp.hard_prune and
            epoch >= dp.densify_until and
            (epoch - dp.densify_until) % dp.hard_prune_epoch_interval == 0
        )

    @torch.no_grad()
    def step(self,optimizer:torch.optim.Optimizer,epoch:int,iteration:int=0,scores:torch.Tensor|None=None):
        dp=self.densify_params
        if dp.adp_components not in ('full','none'):
            raise ValueError(f"adp_components must be 'full' or 'none' (got {dp.adp_components!r})")
        _adp_on = dp.adp_components == 'full'
        if epoch<dp.densify_until and epoch>=dp.densify_from:
            bUpdate=False
            if epoch%dp.densification_interval==0:
                self.split_and_clone(optimizer,epoch)
                _soft = _adp_on and epoch>=dp.soft_prune_from_epoch and epoch%dp.soft_prune_epoch_interval==0
                if _soft:
                    # The weight-prune mask shares the score buffer's pre-split
                    # indexing, so both prunes compose into one mask and one
                    # compaction; a separate prune between them would shift indices.
                    print(f"Soft pruning at epoch {epoch} ####")
                    self.prune_speedysplat(optimizer,scores,iteration,
                        extra_prune_mask=self.get_invisible_mask() if dp.weight_prune else None)
                elif dp.weight_prune:
                    self.prune(optimizer,epoch)
                bUpdate=True
            if epoch%dp.opacity_reset_interval==0:
                self.reset_opacity(optimizer,epoch)
                bUpdate=True
            if bUpdate:
                xyz,scale,rot,sh_0,sh_rest,opacity=self._get_params_from_optimizer(optimizer)
                StatisticsHelperInst.reset(xyz.shape[-2],xyz.shape[-1],self.is_stats_needed)
                torch.cuda.empty_cache()

        if (_adp_on and dp.hard_prune and
        epoch >= dp.densify_until and
        (epoch - dp.densify_until) % dp.hard_prune_epoch_interval == 0):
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
    def get_prune_mask(self,actived_opacity:torch.Tensor,actived_scale:torch.Tensor)->torch.Tensor:
        if self.densify_params.prune_mode == 'weight':
            prune_mask=torch.zeros(actived_opacity.shape[1],device=actived_opacity.device).bool()

            frag_weight,frag_count=StatisticsHelperInst.get_mean('fragment_weight')
            weight_sum=(frag_weight*frag_count).nan_to_num(0).squeeze()
            invisible = weight_sum==0#weight_sum<(weight_sum[weight_sum!=0].quantile(0.05))
            prune_mask[:invisible.shape[0]]|=invisible
        elif self.densify_params.prune_mode == 'threshold':
            prune_mask=super(DensityControllerTamingGS,self).get_prune_mask(actived_opacity,actived_scale)
        
        return prune_mask
    
    @torch.no_grad()
    def calibrate_ADP_from_quality(self, train_psnr: float, train_ssim: float, iteration: int) -> None:
        super().calibrate_ADP_from_quality(train_psnr, train_ssim, iteration)
        # Adaptive densification target: T_adapt = t_min + (T - t_min) * rho.
        dp = self.densify_params
        self._adaptive_target_primitives = int(
            dp.t_min + (self.target_points_num - dp.t_min) * self._calibrated_keep_ratio)
        print(f"[ADP] calib iter={iteration}: adaptive_target={self._adaptive_target_primitives} "
              f"(original={self.target_points_num})")
        _wlog({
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

        dp=self.densify_params
        # Only count the weight prune's removals into the budget when it will run.
        prune_num=self.get_prune_mask(opacity.sigmoid(),scale.exp()).sum() if dp.weight_prune else 0

        # Adaptive target once calibration has run (calibration fires on every
        # densify epoch, before the first prune), configured target before that.
        effective_target = getattr(self, "_adaptive_target_primitives", self.target_points_num)
        cur_target_count = (effective_target - self.init_points_num) / (dp.densify_until - dp.densify_from) * (epoch-dp.densify_from)+self.init_points_num

        # Prune-aware growth (campaign 18, re-implemented from its README): on
        # epochs where a soft prune will follow, the prune deletes (1-rho) of the
        # pre-split population, so size the budget against what will survive
        # (ramp - rho*N) instead of the pre-prune total (ramp - N).
        N = xyz.shape[-1]
        _soft_follows = (dp.adp_components == 'full' and
                         epoch >= dp.soft_prune_from_epoch and
                         epoch % dp.soft_prune_epoch_interval == 0)
        if dp.prune_aware_growth and _soft_follows and getattr(self, "_calibrated", False):
            N_eff = self._calibrated_keep_ratio * N
        else:
            N_eff = N
        budget=min(max(int(cur_target_count-N_eff),1)+prune_num,N)

        score=self.get_score(xyz,scale,rot,sh_0,sh_rest,opacity)
        densify_index = torch.multinomial(score, budget, replacement=False)
        clone_index=densify_index[(scale[:,densify_index].exp().max(dim=0).values <= self.percent_dense*self.screen_extent)]
        split_index=densify_index[(scale[:,densify_index].exp().max(dim=0).values > self.percent_dense*self.screen_extent)]

        #split
        shift = torch.zeros((3, 0), device=xyz.device)
        if split_index.numel() > 0:
            stds=scale[...,split_index].exp()
            means=torch.zeros((3,stds.size(-1)),device="cuda")
            samples = torch.normal(mean=means, std=stds).unsqueeze(0)
            transform_matrix=wrapper.CreateTransformMatrix.call_fused(torch.ones_like(scale[...,split_index]),torch.nn.functional.normalize(rot[...,split_index],dim=0))
            transform_matrix=transform_matrix[:3,:3]
            shift=(samples.permute(2,0,1))@transform_matrix.permute(2,0,1)
            shift=shift.permute(1,2,0).squeeze(0)

        def _appended(split_part,clone_part):
            parts=[]
            if split_index.numel() > 0:
                parts.append(split_part)
            if clone_index.numel() > 0:
                parts.append(clone_part)
            return torch.cat(parts,dim=-1)

        append_xyz     = _appended(xyz[...,split_index]+shift if split_index.numel()>0 else None, xyz[...,clone_index])
        append_scale   = _appended((scale[...,split_index].exp() / (0.8*2)).log() if split_index.numel()>0 else None, scale[...,clone_index])
        append_rot     = _appended(rot[...,split_index],     rot[...,clone_index])
        append_sh_0    = _appended(sh_0[...,split_index],    sh_0[...,clone_index])
        append_sh_rest = _appended(sh_rest[...,split_index], sh_rest[...,clone_index])
        append_opacity = _appended(opacity[...,split_index], opacity[...,clone_index])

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
        
        #print("\n#clone:{0} #split:{1} #points:{2}".format(clone_index.sum().cpu(),split_index.sum().cpu(),xyz.shape[-1]+append_xyz.shape[-1]*append_xyz.shape[-2]))
        self._cat_tensors_to_optimizer(dict_clone,optimizer)
        return
    