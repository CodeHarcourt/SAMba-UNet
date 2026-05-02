# coding=utf-8
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import copy
import logging
import math

from os.path import join as pjoin

import torch
import torch.nn as nn
import numpy as np

from torch.nn import CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm
from torch.nn.modules.utils import _pair
from scipy import ndimage
from .mamba_sys import VSSM

logger = logging.getLogger(__name__)


class MambaUnet(nn.Module):
    def __init__(self, config, img_size=224, num_classes=21843, zero_head=False, vis=False):
        """基于Mamba结构的UNet模型
        Args:
            config: 模型配置对象
            img_size: 输入图像尺寸（默认224x224）
            num_classes: 分割类别数
            zero_head: 是否重置最后一层权重（迁移学习常用）
            vis: 是否可视化中间特征
        """
        super(MambaUnet, self).__init__()
        self.num_classes = num_classes
        self.zero_head = zero_head  # 是否重置分类头参数
        self.config = config

        # 构建Mamba主干网络（核心组件）
        self.mamba_unet = VSSM(
            patch_size=config.MODEL.VSSM.PATCH_SIZE,  # 图像分块大小（如4x4）
            in_chans=config.MODEL.VSSM.IN_CHANS,  # 输入通道数
            num_classes=self.num_classes,  # 类别数
            embed_dim=config.MODEL.VSSM.EMBED_DIM,  # 嵌入维度
            depths=config.MODEL.VSSM.DEPTHS,  # 各阶段深度（如[2,2,6,2]）
            mlp_ratio=config.MODEL.SWIN.MLP_RATIO,  # MLP扩展比例
            drop_rate=config.MODEL.DROP_RATE,  # 普通dropout率
            drop_path_rate=config.MODEL.DROP_PATH_RATE,  # 深度dropout率
            patch_norm=config.MODEL.SWIN.PATCH_NORM,  # 是否在分块后做归一化
            use_checkpoint=config.TRAIN.USE_CHECKPOINT)  # 是否使用梯度检查点

    def forward(self, x):
        """前向传播过程
        特殊处理单通道输入：复制为3通道（适配预训练权重）
        """
        if x.size()[1] == 1:  # 若输入为单通道（如医学图像）
            x = x.repeat(1, 3, 1, 1)  # 沿通道维度复制3份
        logits = self.mamba_unet(x)  # 通过Mamba-UNet主干
        return logits

    def load_from(self, config):
        """加载预训练权重
        支持两种格式：
        1. 直接加载VSSM官方权重
        2. 加载Swin等改造后的兼容权重
        """
        pretrained_path = config.MODEL.PRETRAIN_CKPT
        if pretrained_path is not None:
            print("pretrained_path:{}".format(pretrained_path))
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            pretrained_dict = torch.load(pretrained_path, map_location=device)
            # 情况1：直接加载无封装权重的模型（如官方VSSM）
            if "model" not in pretrained_dict:
                print("---start load pretrained modle by splitting---")
                pretrained_dict = {k[17:]: v for k, v in pretrained_dict.items()}
                # 过滤输出层权重（因类别数可能不同）
                for k in list(pretrained_dict.keys()):
                    if "output" in k:
                        print("delete key:{}".format(k))
                        del pretrained_dict[k]
                # 加载适配后的权重
                msg = self.mamba_unet.load_state_dict(pretrained_dict, strict=False)
                # print(msg)
                return
            pretrained_dict = pretrained_dict['model']  # 提取模型参数
            # 情况2：加载封装后的模型权重（如Swin改造权重）
            print("---start load pretrained modle of swin encoder---")

            model_dict = self.mamba_unet.state_dict()
            full_dict = copy.deepcopy(pretrained_dict)
            # 键名转换（适配编码器-解码器结构）
            for k, v in pretrained_dict.items():
                if "layers." in k:  # 处理编码器层
                    current_layer_num = 3 - int(k[7:8])  # 计算对应解码器层
                    current_k = "layers_up." + str(current_layer_num) + k[8:]
                    full_dict.update({current_k: v})  # 映射到解码器层
            # 过滤形状不匹配的参数
            for k in list(full_dict.keys()):
                if k in model_dict:
                    if full_dict[k].shape != model_dict[k].shape:
                        print("delete:{};shape pretrain:{};shape model:{}".format(k, v.shape, model_dict[k].shape))
                        del full_dict[k]

            # 加载适配后的参数
            msg = self.mamba_unet.load_state_dict(full_dict, strict=False)
            # print(msg)
        else:
            print("none pretrain")


class SAMbaUNet(MambaUnet):
    pass
