# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import logging
import os
import os.path as osp

from mmengine.config import Config, DictAction
from mmengine.logging import print_log
from mmengine.registry import RUNNERS
from mmengine.runner import Runner

from mmdet.utils import register_all_modules

import ovdet   # noqa
import torch
from mmengine.hooks import Hook
from mmengine.registry import HOOKS

@HOOKS.register_module()
class PrintOptimizerParamsHook(Hook):
    def before_train_iter(self, runner, batch_idx, data_batch=None):
        if batch_idx > 0:  # 只在第一次迭代前执行
            return
            
        name2param = {n: p for n, p in runner.model.named_parameters()}
        optim = runner.optim_wrapper.optimizer  # 现在优化器已经初始化了
        
        print("\n===== Optimizer 中的参数 =====")
        for i, pg in enumerate(optim.param_groups):
            print(f"-- param_group {i} (lr={pg['lr']:.2e}, weight_decay={pg.get('weight_decay','-')}):")
            for p in pg['params']:
                # 找到 p 的名字
                for name, param in name2param.items():
                    if param is p:
                        print("    ", name)
                        break
        print("================================\n")
        
@HOOKS.register_module()
class MemoryClearHook(Hook):
    def after_train_iter(self,
                         runner,
                         batch_idx: int,
                         data_batch: dict = None,
                         outputs: dict = None) -> None:
        if batch_idx % 250 == 0:
            torch.cuda.empty_cache()

@HOOKS.register_module()
class GradDirectionStabilityHook(Hook):
    def __init__(self, log_interval=100, save_path=None):
        self.prev_grads = None
        self.log_interval = log_interval
        self.save_path = save_path
        self.records = []

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        # 1️⃣ 收集所有梯度并 flatten
        grads = []
        for name, p in runner.model.named_parameters():
            if p.grad is not None:
                grads.append(p.grad.detach().flatten())
        if not grads:
            return
        grads = torch.cat(grads)
        grads = grads / (grads.norm() + 1e-8)

        # 2️⃣ 计算与上一步梯度方向的 cos 相似度
        if self.prev_grads is not None:
            cos_sim = torch.sum(grads * self.prev_grads).item()
            self.records.append(cos_sim)

            if batch_idx % self.log_interval == 0:
                mean_cos = sum(self.records[-self.log_interval:]) / len(self.records[-self.log_interval:])
                runner.logger.info(f"[GradDir] iter={batch_idx}, cos_sim={mean_cos:.4f}")

        # 3️⃣ 更新前一梯度
        self.prev_grads = grads

    def after_train_epoch(self, runner):
        if self.save_path and runner.rank == 0:
            save_file = os.path.join(self.save_path, f"grad_cos_epoch{runner.epoch}.pt")
            torch.save(torch.tensor(self.records), save_file)
            runner.logger.info(f"[GradDir] saved gradient cosine sims to {save_file}")


def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--amp',
        action='store_true',
        default=False,
        help='enable automatic-mixed-precision training')
    parser.add_argument(
        '--auto-scale-lr',
        action='store_true',
        help='enable automatically scaling LR.')
    parser.add_argument(
        '--resume',
        nargs='?',
        type=str,
        const='auto',
        help='If specify checkpoint path, resume from it, while if not '
        'specify, try to auto resume from the latest checkpoint '
        'in the work directory.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    # parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)

    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


def main():
    args = parse_args()

    # register all modules in mmdet into the registries
    # do not init the default scope here because it will be init in the runner
    register_all_modules(init_default_scope=False)

    # load config
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        # update configs according to CLI args if args.work_dir is not None
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        # use config filename as default work_dir if cfg.work_dir is None
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    # enable automatic-mixed-precision training
    if args.amp is True:
        optim_wrapper = cfg.optim_wrapper.type
        if optim_wrapper == 'AmpOptimWrapper':
            print_log(
                'AMP training is already enabled in your config.',
                logger='current',
                level=logging.WARNING)
        else:
            assert optim_wrapper == 'OptimWrapper', (
                '`--amp` is only supported when the optimizer wrapper type is '
                f'`OptimWrapper` but got {optim_wrapper}.')
            cfg.optim_wrapper.type = 'AmpOptimWrapper'
            cfg.optim_wrapper.loss_scale = 'dynamic'

    # enable automatically scaling LR
    if args.auto_scale_lr:
        if 'auto_scale_lr' in cfg and \
                'enable' in cfg.auto_scale_lr and \
                'base_batch_size' in cfg.auto_scale_lr:
            cfg.auto_scale_lr.enable = True
        else:
            raise RuntimeError('Can not find "auto_scale_lr" or '
                               '"auto_scale_lr.enable" or '
                               '"auto_scale_lr.base_batch_size" in your'
                               ' configuration file.')

    # resume is determined in this priority: resume from > auto_resume
    if args.resume == 'auto':
        cfg.resume = True
        cfg.load_from = None
    elif args.resume is not None:
        cfg.resume = True
        cfg.load_from = args.resume

    # 注册自定义Hook
    custom_hooks = []
    if hasattr(cfg, 'custom_hooks'):
        custom_hooks = cfg.custom_hooks
    # custom_hooks.append(dict(type='PrintOptimizerParamsHook', priority='HIGHEST'))
    custom_hooks = [
            dict(type='MemoryClearHook'),
            # dict(type='GradDirectionStabilityHook', log_interval=500, save_path='./curr_grad_logs')
        ]
    cfg.custom_hooks = custom_hooks

    # build the runner from config
    if 'runner_type' not in cfg:
        # build the default runner
        runner = Runner.from_cfg(cfg)
    else:
        # build customized runner from the registry
        # if 'runner_type' is set in the cfg
        runner = RUNNERS.build(cfg)
        
    # start training
    runner.train()


if __name__ == '__main__':
    main()
