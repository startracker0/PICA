import torch
import torch.nn as nn
import torch.nn.functional as F

from .builder import QUEUE


def compute_hardness(max_pos: torch.Tensor,
                     queue_neg: torch.Tensor,
                     mode: str = "ratio",
                     alpha: float = 1.0,
                     eps: float = 1e-6) -> torch.Tensor:
    """计算难度分数"""
    if mode == "margin":
        return (queue_neg - alpha * max_pos).float()
    elif mode == "ratio":
        hardness = torch.log(queue_neg + eps) - torch.log(max_pos + eps)
        return hardness.float()
    else:
        raise ValueError(f"Unknown hardness mode: {mode}")


class FIFOQueue(nn.Module):
    """循环队列 (FIFO)，用于存储样本"""
    def __init__(self, capacity, dim, device=None, dtype=torch.float):
        super().__init__()
        self.capacity = capacity
        self.dim = dim
        self.register_buffer("data",
                             -torch.ones(capacity, dim, device=device, dtype=dtype),
                             persistent=True)
        self.register_buffer("ptr",
                             torch.zeros((), dtype=torch.long, device=device),
                             persistent=True)

    @torch.no_grad()
    def enqueue(self, feats: torch.Tensor):
        n = feats.shape[0]
        if n >= self.capacity:
            self.data.copy_(feats[-self.capacity:])
            self.ptr.zero_()
            return

        ptr = int(self.ptr.item())
        end = ptr + n
        if end <= self.capacity:
            self.data[ptr:end] = feats
        else:
            first = self.capacity - ptr
            self.data[ptr:] = feats[:first]
            self.data[:end - self.capacity] = feats[first:]

        self.ptr[...] = (ptr + n) % self.capacity

    def get_valid(self):
        valid = (self.data[:, -1] >= 0)
        return self.data[valid]


@QUEUE.register_module()
class CurriculumQueue(nn.Module):
    def __init__(self, names, lengths, emb_dim=512, id_length=1,
                 num_tiers=3, quality_thrs=[0.5, 0.3],
                 dynamic_tiers=True,
                 mix_get=True,  # MODIFIED: 默认启用 mix_get 以确保混合检索
                 mix_ratio=(0.4, 0.3, 0.3),
                #  topk_per_tier=1024,
                 min_dynamic_count=512,
                 min_return=1024,
                 warmup_iters=10000,  # MODIFIED: 缩短 warmup_iters 以更早激活课程
                 ramp_iters=5000,  # MODIFIED: 缩短 ramp_iters 以渐进更快
                 hardness_mode="ratio",  # margin / ratio
                 initial_steps: int = 0):
        super().__init__()
        self.names = names
        self.lengths = lengths
        self.emb_dim = emb_dim
        self.id_length = id_length
        self.num_tiers = num_tiers
        self.quality_thrs = quality_thrs
        self.dynamic_tiers = dynamic_tiers
        self.mix_get = mix_get
        self.mix_ratio = mix_ratio
        # self.topk_per_tier = topk_per_tier
        self.min_dynamic_count = min_dynamic_count
        self.min_return = min_return
        self.warmup_iters = warmup_iters
        self.ramp_iters = ramp_iters
        self.hardness_mode = hardness_mode

        self.register_buffer("_steps", torch.zeros((), dtype=torch.long), persistent=True)
        if initial_steps > 0 and int(self._steps.item()) == 0:
            self._steps.data.fill_(int(initial_steps))

        self._init_queues()

    def _step_inc(self, n: int = 1):
        self._steps += int(n)

    def _warm_progress(self) -> float:
        s = int(self._steps.item())
        if s < self.warmup_iters:
            return 0.0
        if self.ramp_iters <= 0:
            return 1.0
        return float(min(1.0, (s - self.warmup_iters) / self.ramp_iters))

    def _init_queues(self):
        self.queue_lengths = {}
        for i, name in enumerate(self.names):
            total = int(self.lengths[i])
            base = total // self.num_tiers
            lens = [base] * self.num_tiers
            lens[0] += total - base * self.num_tiers
            self.queue_lengths[name] = lens
            for tier in range(self.num_tiers):
                cap = lens[tier]
                self.add_module(
                    f"{name}_tier{tier}",
                    FIFOQueue(cap, self.emb_dim + self.id_length + 2)
                )

    def _robust_zscore(self, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        x = x.float()
        if x.numel() <= 1:
            return torch.zeros_like(x, dtype=torch.float32)
        median_val = x.median() if x.ndim == 1 else x.median(dim=0).values
        mad = (x - median_val).abs().median() if x.ndim == 1 else (x - median_val).abs().median(dim=0).values
        return (x - median_val) / (mad + eps)

    def _compute_hardness_and_quality(self, k: str, feat: torch.Tensor, queue_update: dict):
        normed_feats = F.normalize(feat[:, :self.emb_dim].float(), dim=-1)        
        if k == 'clip_image_features' and 'clip_text_features' in queue_update:
            normed_text = F.normalize(queue_update['clip_text_features'][:, :self.emb_dim].float(), dim=-1)
            sims_it = normed_feats @ normed_text.T
            
            if self.id_length > 0:
                img_ids = feat[:, self.emb_dim:self.emb_dim + self.id_length].long()
                txt_ids = queue_update['clip_text_features'][:, self.emb_dim:self.emb_dim + self.id_length].long()
                valid_img = (img_ids[:, 0] >= 0).view(-1, 1)
                valid_txt = (txt_ids[:, 0] >= 0).view(1, -1)
                pos_mask = (img_ids[:, 0:1] == txt_ids[:, 0].view(1, -1)) & valid_img & valid_txt
                has_pos = pos_mask.any(dim=1)
                max_pos = torch.where(
                    has_pos,
                    sims_it.masked_fill(~pos_mask, -1.0).max(dim=-1)[0],
                    sims_it.max(dim=-1)[0]
                )
            else:
                max_pos = sims_it.max(dim=-1)[0]

            sims_ii = normed_feats @ normed_feats.T
            N = sims_ii.shape[0]
            eye = torch.eye(N, device=sims_ii.device, dtype=torch.bool)
            same = eye if self.id_length == 0 else (
                (feat[:, self.emb_dim:self.emb_dim + self.id_length].long()[:, 0:1] ==
                 feat[:, self.emb_dim:self.emb_dim + self.id_length].long()[:, 0].view(1, -1))
                & (feat[:, self.emb_dim:self.emb_dim + self.id_length].long()[:, 0:1] >= 0)
                & (feat[:, self.emb_dim:self.emb_dim + self.id_length].long()[:, 0].view(1, -1) >= 0)
            )
            neg_mask = (~same) & (~eye)
            neg_sims = sims_ii.masked_fill(~neg_mask, -1.0)
            batch_neg = neg_sims.max(dim=-1)[0]

            # MODIFIED: 从所有层级聚合 queue_neg 以获得更准确的全局负估计
            queue_neg = batch_neg
            all_queue_embs = []
            for tier in range(self.num_tiers):
                try:
                    queue_obj: FIFOQueue = getattr(self, f"{k}_tier{tier}")
                    queue_feat = queue_obj.get_valid()
                    if queue_feat.shape[0] > 0:
                        queue_emb = F.normalize(queue_feat[:, :self.emb_dim].float(), dim=-1)
                        all_queue_embs.append(queue_emb)
                except:
                    pass
            if all_queue_embs:
                combined_queue_emb = torch.cat(all_queue_embs, dim=0)
                queue_sims = normed_feats @ combined_queue_emb.T
                queue_max = queue_sims.max(dim=-1)[0]
                queue_neg = torch.maximum(batch_neg, queue_max)

            hardness = compute_hardness(max_pos, queue_neg, mode=self.hardness_mode, alpha=1.0)
            quality_percentile = torch.quantile(max_pos.float(), 0.05)  # MODIFIED: 将 percentile 设置为 0.0 以保留更多样本
            quality_mask = max_pos > quality_percentile
            
            q = self._robust_zscore(max_pos).float()
            hardness_raw = hardness.clone()
            h_raw = self._robust_zscore(hardness_raw).float()

            hardness = torch.where(quality_mask, hardness, hardness - 2.0)  # 保留惩罚，但由于 percentile=0，几乎不丢弃
            h_used = self._robust_zscore(hardness).float()
            
            import os
            if int(self._steps.item()) % 2000 == 0:
                os.makedirs("Pearson-Spearman", exist_ok=True)
                torch.save(
                    {
                        "step": int(self._steps.item()),
                        "key": k,
                        "q": q.detach().cpu(),
                        "h_raw": h_raw.detach().cpu(),
                        "h_used": h_used.detach().cpu(),
                        "max_pos": max_pos.detach().cpu(),
                        "queue_neg": queue_neg.detach().cpu(),
                        "hardness_raw": hardness_raw.detach().cpu(),
                        "hardness_used": hardness.detach().cpu(),
                    },
                    f"Pearson-Spearman/qh_corr_{k}_{int(self._steps.item())}.pt"
                )
            return h_used, q
            # return self._robust_zscore(hardness).float(), self._robust_zscore(max_pos).float()
        
        if k == 'clip_text_features' and 'clip_image_features' in queue_update:
            # 归一化文本和图像特征
            normed_images = F.normalize(queue_update['clip_image_features'][:, :self.emb_dim].float(), dim=-1)
            sims_ti = normed_feats @ normed_images.T  # text -> image cross-similarity

            # 处理 ID 匹配，选出正样本
            if self.id_length > 0:
                txt_ids = feat[:, self.emb_dim:self.emb_dim + self.id_length].long()
                img_ids = queue_update['clip_image_features'][:, self.emb_dim:self.emb_dim + self.id_length].long()
                valid_txt = (txt_ids[:, 0] >= 0).view(-1, 1)
                valid_img = (img_ids[:, 0] >= 0).view(1, -1)
                pos_mask = (txt_ids[:, 0:1] == img_ids[:, 0].view(1, -1)) & valid_txt & valid_img
                has_pos = pos_mask.any(dim=1)
                max_pos = torch.where(
                    has_pos,
                    sims_ti.masked_fill(~pos_mask, -1.0).max(dim=-1)[0],
                    sims_ti.max(dim=-1)[0]
                )
            else:
                max_pos = sims_ti.max(dim=-1)[0]

            # 计算 batch 内负样本相似度
            sims_tt = normed_feats @ normed_feats.T
            N = sims_tt.shape[0]
            eye = torch.eye(N, device=sims_tt.device, dtype=torch.bool)
            neg_mask = ~eye
            neg_sims = sims_tt.masked_fill(~neg_mask, -1.0)
            batch_neg = neg_sims.max(dim=-1)[0]

            # 聚合 queue_neg
            queue_neg = batch_neg
            all_queue_embs = []
            for tier in range(self.num_tiers):
                try:
                    queue_obj: FIFOQueue = getattr(self, f"{k}_tier{tier}")
                    queue_feat = queue_obj.get_valid()
                    if queue_feat.shape[0] > 0:
                        queue_emb = F.normalize(queue_feat[:, :self.emb_dim].float(), dim=-1)
                        all_queue_embs.append(queue_emb)
                except:
                    pass
            if all_queue_embs:
                combined_queue_emb = torch.cat(all_queue_embs, dim=0)
                queue_sims = normed_feats @ combined_queue_emb.T
                queue_max = queue_sims.max(dim=-1)[0]
                queue_neg = torch.maximum(batch_neg, queue_max)

            # 计算 hardness 与 quality
            # hardness = compute_hardness(max_pos, queue_neg, mode=self.hardness_mode, alpha=1.0)
            # quality_percentile = torch.quantile(max_pos.float(), 0.05)
            # quality_mask = max_pos > quality_percentile
            # hardness = torch.where(quality_mask, hardness, hardness - 2.0)

            # return self._robust_zscore(hardness).float(), self._robust_zscore(max_pos).float()
            hardness = compute_hardness(max_pos, queue_neg, mode=self.hardness_mode, alpha=1.0)
            quality_percentile = torch.quantile(max_pos.float(), 0.05)
            quality_mask = max_pos > quality_percentile

            q = self._robust_zscore(max_pos).float()
            hardness_raw = hardness.clone()
            h_raw = self._robust_zscore(hardness_raw).float()

            hardness = torch.where(quality_mask, hardness, hardness - 2.0)
            h_used = self._robust_zscore(hardness).float()

            import os
            if int(self._steps.item()) % 2000 == 0:
                os.makedirs("Pearson-Spearman", exist_ok=True)
                torch.save(
                    {
                        "step": int(self._steps.item()),
                        "key": k,
                        "q": q.detach().cpu(),
                        "h_raw": h_raw.detach().cpu(),
                        "h_used": h_used.detach().cpu(),
                        "max_pos": max_pos.detach().cpu(),
                        "queue_neg": queue_neg.detach().cpu(),
                        "hardness_raw": hardness_raw.detach().cpu(),
                        "hardness_used": hardness.detach().cpu(),
                    },
                    f"Pearson-Spearman/qh_corr_{k}_{int(self._steps.item())}.pt"
                )

            return h_used, q


    @torch.no_grad()
    def enqueue(self, queue_update):
        self._step_inc(1)
        prog = self._warm_progress()
        if int(self._steps.item()) % 500 == 0:
            print(f'[CurriculumQueue] step={int(self._steps.item())} '
                  f'prog={prog:.2f} use_dynamic={(prog>0.5) and self.dynamic_tiers}')  # MODIFIED: 调整条件以更早使用动态（prog>0.5）

        for k, feat in queue_update.items():
            assert feat.size(1) == self.emb_dim + self.id_length, \
                f'{k} feat tail cols mismatch: expected emb+{self.id_length}, got {feat.size(1)}'
            valid = (feat[:, self.emb_dim:] >= 0).sum(-1) > 0
            if valid.sum() == 0:
                continue
            feat = feat[valid]
            # print('kkkkkkkk',k)
            hardness_scores, quality_scores = self._compute_hardness_and_quality(k, feat, queue_update)
            
            if int(self._steps.item()) % 500 == 0:
                print(f'hardness_scores: mean={hardness_scores.mean().item():.4f}, std={hardness_scores.std().item():.4f}, '
                    f'quality_scores: mean={quality_scores.mean().item():.4f}, std={quality_scores.std().item():.4f}')
            
            scores_to_cat = torch.stack([hardness_scores, quality_scores], dim=1)
            feat_with_scores = torch.cat([feat, scores_to_cat], dim=1)
            
            # combined_scores = quality_scores + 0.25 * hardness_scores  # MODIFIED: 提高硬度权重到 0.5
            combined_scores = quality_scores + 0.5 * hardness_scores  # MODIFIED: 提高硬度权重到 0.5
            # combined_scores = quality_scores
            
            
            # MODIFIED: 移除额外异常值过滤，以保留更多样本
            # low_q, high_q = torch.quantile(quality_scores, 0.05), torch.quantile(quality_scores, 0.95)
            # low_q, high_q = torch.quantile(quality_scores, 0.1), torch.quantile(quality_scores, 0.9)
            # quality_mask = (quality_scores >= low_q) & (quality_scores <= high_q)
            # feat = feat[quality_mask]
            # combined_scores = combined_scores[quality_mask]
            # hardness_scores = hardness_scores[quality_mask]

            if feat.shape[0] == 0:
                continue

            use_dynamic = (prog > 0.5) and self.dynamic_tiers and (hardness_scores.numel() >= max(self.num_tiers, self.min_dynamic_count))

            if use_dynamic:
                splits = torch.linspace(1.0 / self.num_tiers,
                                        (self.num_tiers - 1) / self.num_tiers,
                                        self.num_tiers - 1, device=hardness_scores.device, dtype=torch.float32)
                hs = hardness_scores.float()
                edges = torch.quantile(hs, splits).tolist()
                q_high = [float('inf')] + list(reversed(edges))
                q_low = list(reversed(edges)) + [-float('inf')]

            for tier in range(self.num_tiers):
                if use_dynamic:
                    thr_high, thr_low = q_high[tier], q_low[tier]
                else:
                    if tier != 0:
                        continue
                    thr_low, thr_high = -float('inf'), float('inf')

                mask = (hardness_scores >= thr_low) & (hardness_scores < thr_high)
                if mask.sum() == 0:
                    continue
                    
                # 使用带有分数的特征张量进行切片
                tier_feat_with_scores = feat_with_scores[mask]
                
                # --- 新增：打印分层统计信息 ---
                if int(self._steps.item()) % 500 == 0:
                    # 提取该 Tier 的 hardness score (倒数第2列)
                    h_score_tier = tier_feat_with_scores[:, -2] 
                    print(f'[Tier {tier}] count={len(h_score_tier)} '
                          f'h_mean={h_score_tier.mean().item():.4f} '
                          f'h_std={h_score_tier.std().item():.4f}')
                # ---------------------------

                tier_combined = combined_scores[mask]
                _, indices = tier_combined.sort(descending=True)
                
                sorted_tier_feats = tier_feat_with_scores[indices]
                
                # tier_feat = feat[mask]
                # tier_combined = combined_scores[mask]
                # _, indices = tier_combined.sort(descending=True)
                # tier_feats = tier_feat[indices]
                

                queue_obj: FIFOQueue = getattr(self, f"{k}_tier{tier}")
                # queue_obj.enqueue(tier_feats)
                queue_obj.enqueue(sorted_tier_feats)

    @torch.no_grad()
    def dequeue_and_enqueue(self, queue_update):
        return self.enqueue(queue_update)

    def _get_mix_ratio(self):
        prog = self._warm_progress()  # 0~1 进度
        # MODIFIED: 即使在早期，也轻微增加 hard_ratio 以渐进强调困难样本
        easy_ratio = self.mix_ratio[0] * (1 - prog * 0.8)   # 减小更慢
        hard_ratio = self.mix_ratio[2] * (prog * 1.2)        # 增大更快
        mid_ratio = self.mix_ratio[1]                        # 固定中等样本占比

        # 归一化，避免总和不是1
        total = easy_ratio + mid_ratio + hard_ratio
        return (hard_ratio/total, mid_ratio/total, easy_ratio/total)

        
    @torch.no_grad()
    def get_queue(self, key, query_feats=None, sample_count=None, top_q_percentile=1.0):
        """
        Progressive Curriculum Sampler (基于 Algorithm 1).
        
        Args:
            key (str): 队列的名称 (e.g., 'clip_image_features').
            sample_count (int, optional): 需要采样的总样本数 M. 默认为 self.min_return.
            top_q_percentile (float, optional): 每层中按质量保留的顶尖样本比例 p_q. 默认为 1.0 (保留全部).
        
        Returns:
            torch.Tensor: 采样后的特征张量.
        """
        prog = self._warm_progress()
        
        # 在 warmup 阶段，只从最简单的层级采样
        if prog == 0.0:
            # tier 0 是最难的，最后一层是最简单的
            # easy_tier_idx = self.num_tiers - 1
            # queue_obj: FIFOQueue = getattr(self, f"{key}_tier{easy_tier_idx}")
            # valid_feats = queue_obj.get_valid()
            queue_obj: FIFOQueue = getattr(self, f"{key}_tier0")
            valid_feats = queue_obj.get_valid()
            # 返回不带 hardness/quality 分数的纯特征
            return valid_feats[:, :self.emb_dim + self.id_length]

        # 1. 从所有层级收集有效的样本及其分数
        tiers_data = []
        total_available = 0
        for tier in range(self.num_tiers):
            queue_obj: FIFOQueue = getattr(self, f"{key}_tier{tier}")
            valid = queue_obj.get_valid()
            if valid.shape[0] > 0:
                tiers_data.append(valid)
                total_available += valid.shape[0]
            else:
                # 即使某一层为空，也用一个空张量占位，以保持层级索引一致
                tiers_data.append(torch.empty(0, self.emb_dim + self.id_length + 2, device=queue_obj.data.device))

        if total_available == 0:
            return torch.empty(0, self.emb_dim + self.id_length, device=getattr(self, f"{key}_tier0").data.device)

        # 2. 计算每层需要采样的数量 n_t
        total_request = sample_count if sample_count is not None else self.min_return
        total_request = min(total_request, total_available)
        
        # 使用你已有的动态比例计算方法
        ratios = self._get_mix_ratio() if self.dynamic_tiers else self.mix_ratio
        
        # 确保 ratios 长度与 num_tiers 匹配
        if len(ratios) != self.num_tiers:
             # 如果不匹配，使用固定比例
            ratios = [1.0 / self.num_tiers] * self.num_tiers

        counts_per_tier = [int(total_request * r) for r in ratios]
        # 修正由于取整造成的总数偏差
        diff = total_request - sum(counts_per_tier)
        counts_per_tier[0] += diff # 加到最难的层级上

        # 处理某一层样本不足的情况，将缺口转移给其他层
        for _ in range(2):
            for tier in range(self.num_tiers):
                available = tiers_data[tier].shape[0]
                if counts_per_tier[tier] > available:
                    shortfall = counts_per_tier[tier] - available
                    counts_per_tier[tier] = available
                    next_tier = (tier + 1) % self.num_tiers
                    counts_per_tier[next_tier] += shortfall

        # 3. 分层采样
        final_samples = []
        for tier in range(self.num_tiers):
            feats_with_scores = tiers_data[tier]
            n_t = counts_per_tier[tier]

            if feats_with_scores.shape[0] == 0 or n_t == 0:
                continue
            
            # 确保 n_t 不超过该层可用样本数
            n_t = min(n_t, feats_with_scores.shape[0])

            # 4. 在层级内部，根据 quality (最后一列) 筛选 top p_q
            quality_scores = feats_with_scores[:, -1]
            num_to_keep_top_q = max(1, int(feats_with_scores.shape[0] * top_q_percentile))
            
            # 如果该层样本数少于要采样的数量，直接取 top-k
            if feats_with_scores.shape[0] <= n_t:
                 _, top_indices = torch.topk(quality_scores, k=feats_with_scores.shape[0])
            else:
                 _, top_indices = torch.topk(quality_scores, k=num_to_keep_top_q)

            top_q_feats = feats_with_scores[top_indices]

            # 5. 从高质量样本中随机采样 n_t 个
            if top_q_feats.shape[0] > n_t:
                perm = torch.randperm(top_q_feats.shape[0], device=top_q_feats.device)[:n_t]
                sampled_feats = top_q_feats[perm]
            else:
                sampled_feats = top_q_feats
            
            final_samples.append(sampled_feats)

        if not final_samples:
            return torch.empty(0, self.emb_dim + self.id_length, device=getattr(self, f"{key}_tier0").data.device)

        # 6. 合并结果并去除分数，只返回纯特征
        combined_samples = torch.cat(final_samples, dim=0)
        return combined_samples[:, :self.emb_dim + self.id_length]