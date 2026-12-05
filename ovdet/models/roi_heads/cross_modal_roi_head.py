# Copyright (c) OpenMMLab. All rights reserved.
import torch
from mmdet.registry import MODELS
from mmdet.structures.bbox import bbox2roi
from mmdet.models.roi_heads import StandardRoIHead
from mmengine.structures import InstanceData
from ovdet.methods.builder import OVD
import torch.nn.functional as F
from torch.cuda.amp import autocast


def CORAL(source, target):
    d = source.shape[1]

    # source covariance
    xm = torch.mean(source, 0, keepdim=True) - source
    xc = xm.t() @ xm

    # target covariance
    xmt = torch.mean(target, 0, keepdim=True) - target
    xct = xmt.t() @ xmt

    # frobenius norm between source and target
    loss = torch.mean(torch.mul((xc - xct), (xc - xct)))
    loss = loss/(4*d*d)

    return loss

@MODELS.register_module()
class OVDCrossModalRoIHead(StandardRoIHead):
    def __init__(self, clip_cfg=None, ovd_cfg=None, use_coral=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if clip_cfg is None:
            self.clip = None
        else:
            self.clip = MODELS.build(clip_cfg)
        if ovd_cfg is not None:
            for k, v in ovd_cfg.items():
                # self.register_module(k, OVD.build(v))   # not supported in pt1.8.1
                setattr(self, k, OVD.build(v))
        self.use_coral = use_coral

    def _bbox_forward(self, x, rois):
        # TODO: a more flexible way to decide which feature maps to use
        bbox_feats = self.bbox_roi_extractor(
            x[:self.bbox_roi_extractor.num_inputs], rois)
        if self.with_shared_head:
            bbox_feats = self.shared_head(bbox_feats)
        cls_score, bbox_pred = self.bbox_head(bbox_feats, self.clip)

        bbox_results = dict(
            cls_score=cls_score, bbox_pred=bbox_pred, bbox_feats=bbox_feats)
        return bbox_results

    def run_ovd(self, x, x_ori, batch_data_samples, rpn_results_list, ovd_name, batch_inputs,
                *args, **kwargs):
        ovd_method = getattr(self, ovd_name)

        sampling_results_list = list(map(ovd_method.sample, rpn_results_list, batch_data_samples))
        if isinstance(sampling_results_list[0], InstanceData):
            rois = bbox2roi([res.bboxes for res in sampling_results_list])
        else:
            sampling_results_list_ = []
            bboxes = []
            for sampling_results in sampling_results_list:
                bboxes.append(torch.cat([res.bboxes for res in sampling_results]))
                sampling_results_list_ += sampling_results
            rois = bbox2roi(bboxes)
            sampling_results_list = sampling_results_list_
        # print('rois.shape',rois.shape)
        
        bbox_feats = self.bbox_roi_extractor(
            x[:self.bbox_roi_extractor.num_inputs], rois)
        bbox_feats_ori = self.bbox_roi_extractor(
            x_ori[:self.bbox_roi_extractor.num_inputs], rois)
        
        if self.with_shared_head:
            bbox_feats = self.shared_head(bbox_feats)
            bbox_feats_ori = self.shared_head(bbox_feats_ori)
        
        # 生成伪词
        region_embeddings = self.bbox_head.vision_to_language(bbox_feats)      # [N, num_words, word_dim]
        region_embeddings_ori = self.bbox_head.vision_to_language(bbox_feats_ori)
        
        ovd_losses = ovd_method.get_losses(region_embeddings, region_embeddings_ori, sampling_results_list, self.clip, batch_inputs)
        
        # #######################################
        # # #用来这个跨域
        # # 1. 视觉特征一致性
        # feat_contrast_loss = self.calculate_feature_consistency_loss(bbox_feats, bbox_feats_ori)
   
        # # 3. 跨模态平衡：伪词向真词对齐
        # pseudo_align_loss = self.calculate_pseudo_real_alignment_loss(region_embeddings, region_embeddings_ori)
        
        if self.use_coral:
            loss_coral = CORAL(x, x_ori)
            ovd_losses['loss_coral'] = loss_coral
        
        # ovd_losses['loss_feat_contrast'] = 0.1*feat_contrast_loss
        # # ovd_losses['loss_pseudo_word_consistency'] = 0.3 * pseudo_word_consistency_loss
        # ovd_losses['loss_pseudo_align'] = 0.1*pseudo_align_loss
        # #######################################
        
        return ovd_losses


    def calculate_feature_consistency_loss(self, feat_aug, feat_ori, eps=1e-6):
        """特征一致性损失 (cosine) + 数值稳定性"""
        if feat_aug.shape != feat_ori.shape:
            return torch.tensor(0.0, device=feat_aug.device)

        # 全局平均池化
        feat_aug_pool = F.adaptive_avg_pool2d(feat_aug, (1, 1)).flatten(1)  # [N, C]
        feat_ori_pool = F.adaptive_avg_pool2d(feat_ori, (1, 1)).flatten(1)

        # L2 归一化 + eps 保证数值稳定
        feat_aug_norm = F.normalize(feat_aug_pool, dim=1, eps=eps)
        feat_ori_norm = F.normalize(feat_ori_pool, dim=1, eps=eps)

        # 单向梯度 (只对增强图反传)
        cosine_sim = F.cosine_similarity(feat_aug_norm, feat_ori_norm.detach(), dim=1)
        consistency_loss = 1.0 - cosine_sim.mean()

        return consistency_loss


    def calculate_pseudo_real_alignment_loss(self, region_embeddings, region_embeddings_ori, eps=1e-6):
        """跨模态伪词-真词一致性"""
        emb1 = region_embeddings.mean(dim=1)   # [N, word_dim]
        emb2 = region_embeddings_ori.mean(dim=1)

        emb1_norm = F.normalize(emb1, dim=-1, eps=eps)
        emb2_norm = F.normalize(emb2, dim=-1, eps=eps)

        cosine_sim = F.cosine_similarity(emb1_norm, emb2_norm.detach(), dim=-1)
        loss = 1.0 - cosine_sim.mean()
        return loss
