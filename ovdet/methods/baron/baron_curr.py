import torch
import torch.nn.functional as F
from mmcv.ops import roi_align
from mmengine.runner.amp import autocast
from mmdet.structures.bbox import bbox_xyxy_to_cxcywh, bbox2roi
from mmdet.registry import MODELS
from ovdet.methods.builder import OVD
from ovdet.utils import multi_apply
from .baron_kd import BaronKD, process_sampling_result_per_image
import torch.nn as nn


@OVD.register_module()
class BaronCurr(BaronKD):
    def __init__(self, **kwargs):
        super(BaronCurr, self).__init__(**kwargs)
        self.cross_attn = nn.MultiheadAttention(embed_dim=512, num_heads=4, batch_first=True)
        self.temp_patch_to_word = nn.Parameter(torch.tensor(0.07))
        self.temp_word_to_patch = nn.Parameter(torch.tensor(0.07))
        # self.attn_weight = 1.0

    def get_losses(self, pseudo_words, pseudo_words_ori, sampling_results, clip_model, images,
                   *args, **kwargs):
        image_ids = [res.img_id for res in sampling_results]
        device = pseudo_words.device
        # Note: perms = seq
        normed_boxes, spanned_boxes, origin_split, group_split, preds_split_by_perms,\
            seqs_split_split_by_origin, seqs_split_by_group = \
            multi_apply(process_sampling_result_per_image, sampling_results, device=device)
        positions = bbox_xyxy_to_cxcywh(torch.cat(normed_boxes, dim=0))
        position_embeddings = self.positional_embed(positions)
        
        pseudo_words = pseudo_words + position_embeddings
        pseudo_words_ori = pseudo_words_ori + position_embeddings
        
        word_masks = self._drop_word(pseudo_words)
        
        start_id = 0
        seq_ids = []
        for res in sampling_results:
            seq_ids_ = res['seq_ids']
            for seq_id in seq_ids_:
                seq_ids.append(seq_id + start_id)
            start_id += (max(seq_ids_) + 1)
        seq_ids = torch.tensor(seq_ids, dtype=torch.float32).to(device)   # avoid overflow
        normed_boxes_split_by_perms = [normed_boxes_.split(preds_split_by_perms_, dim=0)
                                       for normed_boxes_, preds_split_by_perms_
                                       in zip(normed_boxes, preds_split_by_perms)]
        # torch.cat(normed_boxes).split(preds_split_by_perms, dim=0)
        preds_split_by_perms = [p for b in preds_split_by_perms for p in b]
        
        word_sequences = pseudo_words.split(preds_split_by_perms, dim=0)
        word_sequences_ori = pseudo_words_ori.split(preds_split_by_perms, dim=0)
        
        word_masks = word_masks.split(preds_split_by_perms, dim=0)
        word_sequences = [seq.flatten(0, 1)[wm.flatten(0, 1)] for seq, wm in zip(word_sequences, word_masks)]
        word_sequences_ori = [seq.flatten(0, 1)[wm.flatten(0, 1)] for seq, wm in zip(word_sequences_ori, word_masks)]
        
        context_length = max([seq.shape[0] for seq in word_sequences])
        context_length_ori = max([seq.shape[0] for seq in word_sequences_ori])
        
        with autocast():
            text_encoder = clip_model.text_encoder
            # TODO: get local image tokens
            pseudo_text, end_token_ids = text_encoder.prepare_pseudo_text(
                word_sequences,
                context_length=context_length + 2)  # add start and stop token
            pseudo_text_ori, end_token_ids_ori = text_encoder.prepare_pseudo_text(
                word_sequences_ori,
                context_length=context_length_ori + 2)
            
            clip_text_features, clip_word_tokens = \
                text_encoder.encode_pseudo_text(pseudo_text, end_token_ids,
                                                text_pe=True, normalize=True,
                                                return_word_tokens=True)
            clip_text_features_ori, clip_word_tokens_ori = \
                text_encoder.encode_pseudo_text(pseudo_text_ori, end_token_ids_ori,
                                                text_pe=True, normalize=True,
                                                return_word_tokens=True)
            clip_text_features = clip_text_features.float()
            clip_text_features_ori = clip_text_features_ori.float()
            
            clip_image_features, clip_image_tokens = self._bbox_clip_image(spanned_boxes, images,
                                                                           seqs_split_by_group,
                                                                           normed_boxes_split_by_perms,
                                                                           clip_model)
        
################################################################################################################################################################
        # pseudo_aug_norm = F.normalize(clip_text_features, dim=-1)
        # pseudo_ori_norm = F.normalize(clip_text_features_ori, dim=-1)
 
        # # loss_pseudo_real_align = 1 - (pseudo_aug_norm * pseudo_ori_norm.detach()).sum(dim=-1).mean()
        # loss_pseudo_real_align = 1 - (pseudo_aug_norm * pseudo_ori_norm).sum(dim=-1).mean()

################################################################################################################################################################
        # global_clip_image_features = self.queues.get_queue('clip_image_features')
        # global_clip_text_features = self.queues.get_queue('clip_text_features')
        global_clip_image_features = self.queues.get_queue(
            'clip_image_features',  # 若配置里 mix_get=True，可不传 query_feats
            query_feats=clip_image_features  # 若想按相似度选单一 tier，则保留此行
        )
        global_clip_text_features = self.queues.get_queue(
            'clip_text_features',
            query_feats=clip_text_features
        )
        
        num_queries = clip_text_features.shape[0]
        assert clip_image_features.shape[0] == num_queries
        label_mask = seq_ids[None] == seq_ids[:, None]
        label_mask.fill_diagonal_(False)
        # mask same synced_img
        img_ids = [torch.tensor(sum(b) * [img_id])
                   for b, img_id in zip(seqs_split_split_by_origin,
                                        image_ids)]
        img_ids = torch.cat(img_ids).to(device)
        global_text_feature_img_ids = global_clip_text_features[..., -1]
        global_image_feature_img_ids = global_clip_image_features[..., -1]

        # text features as queries
        # image_keys = torch.cat([clip_image_features, global_clip_image_features[..., :-1]], dim=0)
        # similarity_matrix_0 = self.bag_temp * clip_text_features @ image_keys.T
        image_keys = torch.cat([clip_image_features, global_clip_image_features[..., :-1]], dim=0)
        similarity_matrix_0 = self.bag_temp * clip_text_features @ image_keys.T
        
        
        similarity_matrix_0[:, :num_queries][label_mask] = float('-inf')
        if global_image_feature_img_ids.shape[0] > 0:
            img_id_mask_0 = img_ids[:, None] == global_image_feature_img_ids[None]
            assert similarity_matrix_0[:, num_queries:].shape == img_id_mask_0.shape, \
                f"image_ids: {img_ids}, {image_ids}, {len(seqs_split_split_by_origin)}"
            similarity_matrix_0[:, num_queries:][img_id_mask_0] = float('-inf')
        # image features as queries
        # text_keys = torch.cat([clip_text_features, global_clip_text_features[..., :-1]], dim=0)
        # similarity_matrix_1 = self.bag_temp * clip_image_features @ text_keys.T
        text_keys = torch.cat([clip_text_features, global_clip_text_features[..., :-1]], dim=0)
        similarity_matrix_1 = self.bag_temp * clip_image_features @ text_keys.T
        
        
        similarity_matrix_1[:, :num_queries][label_mask] = float('-inf')
        if global_text_feature_img_ids.shape[0] > 0:
            img_id_mask_1 = img_ids[:, None] == global_text_feature_img_ids[None]
            similarity_matrix_1[:, num_queries:][img_id_mask_1] = float('-inf')

        label = torch.arange(num_queries).to(device)
        
        # with torch.no_grad():
        #     sim_diag_0 = similarity_matrix_0.diag().detach()
        #     sim_diag_1 = similarity_matrix_1.diag().detach()
        #     # Calculate weights: focus more on harder samples (lower similarity), but avoid outliers
        #     # focal_weight = (1 - p).abs().pow(gamma) style
        #     pt_0 = torch.exp(sim_diag_0 - sim_diag_0.max()) # slightly approximate prob
        #     pt_1 = torch.exp(sim_diag_1 - sim_diag_1.max())
        #     weights_0 = (1 - pt_0).pow(2.0) + 1.0 # Base weight 1.0 + difficult bonus
        #     weights_1 = (1 - pt_1).pow(2.0) + 1.0
            
        #     # Normalize weights to maintain loss scale
        #     weights_0 = weights_0 / weights_0.mean()
        #     weights_1 = weights_1 / weights_1.mean()

        # loss_0 = F.cross_entropy(similarity_matrix_0, label, reduction='none')
        # loss_1 = F.cross_entropy(similarity_matrix_1, label, reduction='none')

        # loss = 0.5 * (loss_0 * weights_0).mean() \
        #        + 0.5 * (loss_1 * weights_1).mean()
        
        loss = 0.5 * F.cross_entropy(similarity_matrix_0, label) \
               + 0.5 * F.cross_entropy(similarity_matrix_1, label)
        losses = dict(loss_bag=loss * self.bag_weight)

        queues_update = dict(
            clip_text_features=torch.cat(
                [clip_text_features_ori, img_ids.view(-1, 1).float()], dim=-1
            ).detach(),
            clip_image_features=torch.cat(
                [clip_image_features, img_ids.view(-1, 1).float()], dim=-1
            ).detach(),
        )
        self.queues.dequeue_and_enqueue(queues_update)

        return losses

