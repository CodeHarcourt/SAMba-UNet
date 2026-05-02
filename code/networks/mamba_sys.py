# -*- coding: utf-8 -*-
import time
import math
import copy
from functools import partial
from typing import Optional, Callable
from .Component.CGA import *
from .Component.HOACM import *
from .sam2_encoder import SAM2Encoder

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.models.layers import DropPath, trunc_normal_
from fvcore.nn import FlopCountAnalysis, flop_count_str, flop_count, parameter_count
DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"

# import mamba_ssm.selective_scan_fn (in which causal_conv1d is needed)
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
except:
    pass

# an alternative for mamba_ssm
try:
    from selective_scan import selective_scan_fn as selective_scan_fn_v1
    from selective_scan import selective_scan_ref as selective_scan_ref_v1
except:
    pass


def flops_selective_scan_ref(B=1, L=256, D=768, N=16, with_D=True, with_Z=False, with_Group=True, with_complex=False):
    """
    u: r(B D L)
    delta: r(B D L)
    A: r(D N)
    B: r(B N L)
    C: r(B N L)
    D: r(D)
    z: r(B D L)
    delta_bias: r(D), fp32
    
    ignores:
        [.float(), +, .softplus, .shape, new_zeros, repeat, stack, to(dtype), silu] 
    """
    import numpy as np
    
    # fvcore.nn.jit_handles
    def get_flops_einsum(input_shapes, equation):
        np_arrs = [np.zeros(s) for s in input_shapes]
        optim = np.einsum_path(equation, *np_arrs, optimize="optimal")[1]
        for line in optim.split("\n"):
            if "optimized flop" in line.lower():
                # divided by 2 because we count MAC (multiply-add counted as one flop)
                flop = float(np.floor(float(line.split(":")[-1]) / 2))
                return flop
    

    assert not with_complex

    flops = 0 # below code flops = 0
    if False:
        ...
        """
        dtype_in = u.dtype
        u = u.float()
        delta = delta.float()
        if delta_bias is not None:
            delta = delta + delta_bias[..., None].float()
        if delta_softplus:
            delta = F.softplus(delta)
        batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
        is_variable_B = B.dim() >= 3
        is_variable_C = C.dim() >= 3
        if A.is_complex():
            if is_variable_B:
                B = torch.view_as_complex(rearrange(B.float(), "... (L two) -> ... L two", two=2))
            if is_variable_C:
                C = torch.view_as_complex(rearrange(C.float(), "... (L two) -> ... L two", two=2))
        else:
            B = B.float()
            C = C.float()
        x = A.new_zeros((batch, dim, dstate))
        ys = []
        """

    flops += get_flops_einsum([[B, D, L], [D, N]], "bdl,dn->bdln")
    if with_Group:
        flops += get_flops_einsum([[B, D, L], [B, N, L], [B, D, L]], "bdl,bnl,bdl->bdln")
    else:
        flops += get_flops_einsum([[B, D, L], [B, D, N, L], [B, D, L]], "bdl,bdnl,bdl->bdln")
    if False:
        ...
        """
        deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))
        if not is_variable_B:
            deltaB_u = torch.einsum('bdl,dn,bdl->bdln', delta, B, u)
        else:
            if B.dim() == 3:
                deltaB_u = torch.einsum('bdl,bnl,bdl->bdln', delta, B, u)
            else:
                B = repeat(B, "B G N L -> B (G H) N L", H=dim // B.shape[1])
                deltaB_u = torch.einsum('bdl,bdnl,bdl->bdln', delta, B, u)
        if is_variable_C and C.dim() == 4:
            C = repeat(C, "B G N L -> B (G H) N L", H=dim // C.shape[1])
        last_state = None
        """
    
    in_for_flops = B * D * N   
    if with_Group:
        in_for_flops += get_flops_einsum([[B, D, N], [B, D, N]], "bdn,bdn->bd")
    else:
        in_for_flops += get_flops_einsum([[B, D, N], [B, N]], "bdn,bn->bd")
    flops += L * in_for_flops 
    if False:
        ...
        """
        for i in range(u.shape[2]):
            x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
            if not is_variable_C:
                y = torch.einsum('bdn,dn->bd', x, C)
            else:
                if C.dim() == 3:
                    y = torch.einsum('bdn,bn->bd', x, C[:, :, i])
                else:
                    y = torch.einsum('bdn,bdn->bd', x, C[:, :, :, i])
            if i == u.shape[2] - 1:
                last_state = x
            if y.is_complex():
                y = y.real * 2
            ys.append(y)
        y = torch.stack(ys, dim=2) # (batch dim L)
        """

    if with_D:
        flops += B * D * L
    if with_Z:
        flops += B * D * L
    if False:
        ...
        """
        out = y if D is None else y + u * rearrange(D, "d -> d 1")
        if z is not None:
            out = out * F.silu(z)
        out = out.to(dtype=dtype_in)
        """
    
    return flops


def selective_scan_flop_jit(inputs, outputs):
    # xs, dts, As, Bs, Cs, Ds (skip), z (skip), dt_projs_bias (skip)
    assert inputs[0].debugName().startswith("xs") # (B, D, L)
    assert inputs[2].debugName().startswith("As") # (D, N)
    assert inputs[3].debugName().startswith("Bs") # (D, N)
    with_Group = len(inputs[3].type().sizes()) == 4
    with_D = inputs[5].debugName().startswith("Ds")
    if not with_D:
        with_z = inputs[5].debugName().startswith("z")
    else:
        with_z = inputs[6].debugName().startswith("z")
    B, D, L = inputs[0].type().sizes()
    N = inputs[2].type().sizes()[1]
    flops = flops_selective_scan_ref(B=B, L=L, D=D, N=N, with_D=with_D, with_Z=with_z, with_Group=with_Group)
    return flops


class PatchEmbed2D(nn.Module):
    r""" 图像分块嵌入模块
    功能：将输入图像分割为固定大小的块，并通过卷积实现块嵌入的线性投影

    Args:
        patch_size (int): 块的大小（默认4x4像素）。若为整数，将自动转换为(patch_size, patch_size)
        in_chans (int): 输入图像的通道数（如RGB图像为3，灰度图为1）
        embed_dim (int): 线性投影后的嵌入维度（每个块将被映射到该维度）
        norm_layer (nn.Module, optional): 归一化层（如LayerNorm），默认不启用
    """
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None, **kwargs):
        super().__init__()
        # 将整数类型的patch_size转换为二维元组（高度，宽度）
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)  # 确保卷积核尺寸统一
        # 核心投影层：通过卷积实现分块嵌入
        self.proj = nn.Conv2d(in_chans,       # 输入通道数（由图像类型决定）
                              embed_dim,      # 输出通道数即嵌入维度[1,3]
                              kernel_size=patch_size,      # 卷积核尺寸等于块尺寸，实现非重叠分块
                              stride=patch_size)           # 步长等于块尺寸，确保不重叠
        if norm_layer is not None:  # 可选的归一化层（如LayerNorm）
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = self.proj(x).permute(0, 2, 3, 1)                # 执行卷积操作：将图像分块并投影到嵌入空间并进行维度重排以适应Transformer序列处理要求
        if self.norm is not None:
            x = self.norm(x)            # 应用归一化层（若启用）
        return x


class PatchMerging2D(nn.Module):
    r""" Patch Merging Layer.
    Args:
        input_resolution (tuple[int]): 输入特征图的分辨率（高度H，宽度W）
        dim (int): 输入通道数（特征维度）
        norm_layer (nn.Module, optional): 归一化层，默认为nn.LayerNorm
    """

    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim  # 保存输入通道数
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)  # 定义一个线性层，用于将4倍通道数降维到2倍通道数（无偏置）
        self.norm = norm_layer(4 * dim)  # 定义归一化层，作用于合并后的4倍通道特征

    def forward(self, x):
        B, H, W, C = x.shape  # 输入张量形状：[批大小, 高度, 宽度, 通道数]

        SHAPE_FIX = [-1, -1]  # 初始化形状修正参数，用于处理奇数分辨率的情况
        # 检查高度或宽度是否为奇数
        if (W % 2 != 0) or (H % 2 != 0):
            print(f"Warning, x.shape {x.shape} is not match even ===========", flush=True)
            SHAPE_FIX[0] = H // 2
            SHAPE_FIX[1] = W // 2

        # 通过跨步采样分割为4个子图（类似棋盘格划分）
        x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C  # 取偶数行偶数列
        x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C  # 取奇数行偶数列
        x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C  # 取偶数行奇数列
        x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C  # 取奇数行奇数列

        # 若存在奇数分辨率，裁剪子图到统一尺寸
        if SHAPE_FIX[0] > 0:
            x0 = x0[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x1 = x1[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x2 = x2[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x3 = x3[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]

        # 沿通道维度拼接4个子图 -> [B, H/2, W/2, 4*C]
        x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
        # 重塑张量形状 -> [B, H//2, W//2, 4*C]
        x = x.view(B, H//2, W//2, 4 * C)  # B H/2*W/2 4*C

        # 归一化处理
        x = self.norm(x)
        x = self.reduction(x)   # 线性降维 -> [B, H//2, W//2, 2*C]

        return x

class PatchExpand(nn.Module):
    def __init__(self, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim  # 输入特征的通道维度
        # 当dim_scale=2时，通过线性层将通道数扩展为2倍（用于后续空间维度重组）
        # 若dim_scale≠2则使用恒等映射（如用于跳过扩展的层级）
        self.expand = nn.Linear(
            dim, 2*dim, bias=False) if dim_scale == 2 else nn.Identity()
        self.norm = norm_layer(dim // dim_scale)

    def forward(self, x):
        x = self.expand(x)  # 通道扩展：例如256 -> 512
        B, H, W, C = x.shape  # 获取张量形状（批量大小, 高, 宽, 通道）
        # 空间维度重组：通过像素洗牌操作将通道数转换为空间分辨率
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', p1=2, p2=2, c=C//4)
        x= self.norm(x)  # 对重组后的特征进行归一化处理

        return x

class FinalPatchExpand_X4(nn.Module):
    def __init__(self, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand = nn.Linear(dim, 16*dim, bias=False)
        self.output_dim = dim 
        self.norm = norm_layer(self.output_dim)

    def forward(self, x):

        x = self.expand(x)
        B, H, W, C = x.shape
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', p1=self.dim_scale, p2=self.dim_scale, c=C//(self.dim_scale**2))
        x= self.norm(x)

        return x

class SS2D(nn.Module):
    def __init__(
        self,
        d_model,          # 主模型维度（例如Transformer的隐藏层维度），也就是输入数据的维度
        d_state=16,       # 状态空间维度（用于模拟动态系统状态）
        # d_state="auto", # 20240109
        d_conv=3,         # 卷积核尺寸（控制局部特征提取范围）
        expand=2,         # 内部维度扩展倍数（用于增加模型容量）
        dt_rank="auto",   # 时间步长投影的秩（"auto"时计算为d_model/16）
        dt_min=0.001,     # 最小时间步长约束（防止数值不稳定）
        dt_max=0.1,       # 最大时间步长约束
        dt_init="random",  # 时间参数初始化方式（"random"或"constant"）
        dt_scale=1.0,     # 时间参数缩放因子
        dt_init_floor=1e-4,  # 时间步长下限（避免过小值）
        dropout=0.,       # Dropout概率
        conv_bias=True,   # 卷积层是否包含偏置
        bias=False,       # 线性层是否包含偏置
        device=None,      # 计算设备
        dtype=None,       # 数据类型
        **kwargs,
    ):
        # 初始化父类并设置基础参数
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        # self.d_state = math.ceil(self.d_model / 6) if d_state == "auto" else d_model # 20240109
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)  # 扩展后的内部维度
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank  # 计算缩放的秩

        # 输入投影层（将输入分为两部分：x和门控信号z）
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,  # 深度可分离卷积
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,  # 保持空间维度不变
            **factory_kwargs,
        )
        self.act = nn.SiLU()

        # 状态空间参数投影层（将特征映射到时间步长、状态矩阵B/C）
        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs), 
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs), 
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs), 
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs), 
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0)) # (K=4, N, inner)
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0)) # (K=4, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0)) # (K=4, inner)
        del self.dt_projs  # 释放原始对象内存

        # 状态转移矩阵A（对数形式存储，保证正定性）和跳跃连接参数D
        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True) # (K=4, D, N)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True) # (K=4, D, N)

        # 核心计算版本选择（支持并行/序列化计算）
        self.forward_core = self.forward_corev0  # 默认并行计算
        # self.forward_core = self.forward_corev0_seq
        # self.forward_core = self.forward_corev1

        # 输出归一化与投影层
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        dt_proj.bias._no_reinit = True
        
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        # S4D real initialization
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    def forward_corev0(self, x: torch.Tensor):
        self.selective_scan = selective_scan_fn

        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)], dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1) # (b, k, d, l)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        # x_dbl = x_dbl + self.x_proj_bias.view(1, K, -1, 1)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)

        xs = xs.float().view(B, -1, L) # (b, k * d, l)
        dts = dts.contiguous().float().view(B, -1, L) # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L) # (b, k, d_state, l)
        Cs = Cs.float().view(B, K, -1, L) # (b, k, d_state, l)
        
        Ds = self.Ds.float().view(-1) # (k * d)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # (k * d, d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1) # (k * d)

        out_y = self.selective_scan(
            xs, dts, 
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        y = out_y[:, 0] + inv_y[:, 0] + wh_y + invwh_y
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y).to(x.dtype)

        return y
    
    def forward_corev0_seq(self, x: torch.Tensor):
        self.selective_scan = selective_scan_fn

        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)], dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1) # (b, k, d, l)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        # x_dbl = x_dbl + self.x_proj_bias.view(1, K, -1, 1)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)

        xs = xs.float().view(B, -1, L) # (b, k * d, l)
        dts = dts.contiguous().float().view(B, -1, L) # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L) # (b, k, d_state, l)
        Cs = Cs.float().view(B, K, -1, L) # (b, k, d_state, l)
        
        Ds = self.Ds.float().view(-1) # (k * d)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # (k * d, d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1) # (k * d)

        out_y = []
        for i in range(4):
            yi = self.selective_scan(
                xs[:, i], dts[:, i], 
                As[i], Bs[:, i], Cs[:, i], Ds[i],
                delta_bias=dt_projs_bias[i],
                delta_softplus=True,
            ).view(B, -1, L)
            out_y.append(yi)
        out_y = torch.stack(out_y, dim=1)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        y = out_y[:, 0] + inv_y[:, 0] + wh_y + invwh_y
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y).to(x.dtype)

        return y

    def forward_corev1(self, x: torch.Tensor):
        self.selective_scan = selective_scan_fn_v1

        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)], dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1) # (b, k, d, l)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        # x_dbl = x_dbl + self.x_proj_bias.view(1, K, -1, 1)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        # dts = dts + self.dt_projs_bias.view(1, K, -1, 1)

        xs = xs.view(B, -1, L) # (b, k * d, l)
        dts = dts.contiguous().view(B, -1, L) # (b, k * d, l)
        Bs = Bs.view(B, K, -1, L) # (b, k, d_state, l)
        Cs = Cs.view(B, K, -1, L) # (b, k, d_state, l)
        
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # (k * d, d_state)
        Ds = self.Ds.view(-1) # (k * d)
        dt_projs_bias = self.dt_projs_bias.view(-1) # (k * d)

        # print(self.Ds.dtype, self.A_logs.dtype, self.dt_projs_bias.dtype, flush=True) # fp16, fp16, fp16

        out_y = self.selective_scan(
            xs, dts, 
            As, Bs, Cs, Ds,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float16

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        y = out_y[:, 0].float() + inv_y[:, 0].float() + wh_y.float() + invwh_y.float()
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y).to(x.dtype)

        return y

    def forward(self, x: torch.Tensor, **kwargs):
        B, H, W, C = x.shape

        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1) # (b, h, w, d)

        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x)) # (b, d, h, w)
        y = self.forward_core(x)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out


class VSSBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 0,
        drop_path: float = 0,
        norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0,
        d_state: int = 16,
        **kwargs,
    ):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state, **kwargs)
        self.drop_path = DropPath(drop_path)

    def forward(self, input: torch.Tensor):
        x = input + self.drop_path(self.self_attention(self.ln_1(input)))
        return x


class VSSLayer(nn.Module):
    """ 基于Swin Transformer的单阶段基础层
    Args:
        dim (int): 输入通道数
        depth (int): 块堆叠次数（决定层的深度）
        drop (float, optional): 常规丢弃率，默认0.0
        attn_drop (float, optional): 注意力机制丢弃率，默认0.0
        drop_path (float | tuple[float], optional): 随机深度衰减率，默认0.0
        norm_layer (nn.Module, optional): 归一化层类型，默认LayerNorm
        downsample (nn.Module | None, optional): 下采样模块，默认None
        use_checkpoint (bool): 是否启用梯度检查点技术，默认False
        d_state (int): 状态维度参数（与VSSBlock设计相关），默认16
    """

    def __init__(
        self, 
        dim, 
        depth, 
        attn_drop=0.,
        drop_path=0., 
        norm_layer=nn.LayerNorm, 
        downsample=None, 
        use_checkpoint=False, 
        d_state=16,
        **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
            )
            for i in range(depth)])
        
        if True: # is this really applied? Yes, but been overriden later in VSSM!
            def _init_weights(module: nn.Module):
                for name, p in module.named_parameters():
                    if name in ["out_proj.weight"]:
                        p = p.clone().detach_() # fake init, just to keep the seed ....
                        nn.init.kaiming_uniform_(p, a=math.sqrt(5))
            self.apply(_init_weights)

        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None


    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        
        if self.downsample is not None:
            x = self.downsample(x)

        return x

class VSSLayer_up(nn.Module):
    """ 基于Swin Transformer的单阶段基础层，包含多个VSSBlock模块和上采样操作。
    Args:
        dim (int): 输入特征的通道数
        depth (int): 堆叠的VSSBlock模块数量
        drop (float, optional):
        attn_drop (float, optional): 注意力机制的dropout率，默认为0.0
        drop_path (float | tuple[float], optional): 随机深度率，默认为0.0
        norm_layer (nn.Module, optional): 归一化层类型，默认为nn.LayerNorm
        Upsample (nn.Module | None, optional): 上采样层，默认为None
        use_checkpoint (bool): 是否使用梯度检查点节省显存，默认为False
        d_state (int): SSM状态维度，默认为16
    """

    def __init__(
        self, 
        dim, 
        depth, 
        attn_drop=0.,
        drop_path=0., 
        norm_layer=nn.LayerNorm, 
        upsample=None, 
        use_checkpoint=False, 
        d_state=16,
        **kwargs,
    ):
        super().__init__()
        self.dim = dim  # 记录输入特征维度
        self.use_checkpoint = use_checkpoint  # 梯度检查点开关

        # 构建深度堆叠的VSSBlock模块列表
        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,  # 特征维度继承自上层
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,  # 随机深度策略
                norm_layer=norm_layer,  # 归一化层类型
                attn_drop_rate=attn_drop,  # 注意力dropout率
                d_state=d_state,  # SSM状态维度
            )
            for i in range(depth)])  # 根据depth参数创建多个模块
        
        if True: # is this really applied? Yes, but been overriden later in VSSM!
            def _init_weights(module: nn.Module):
                for name, p in module.named_parameters():
                    if name in ["out_proj.weight"]:
                        p = p.clone().detach_() # fake init, just to keep the seed ....
                        nn.init.kaiming_uniform_(p, a=math.sqrt(5))
            self.apply(_init_weights)

        # 上采样模块（如存在则实例化）
        if upsample is not None:
            self.upsample = PatchExpand(dim, dim_scale=2, norm_layer=nn.LayerNorm)  # 特征图放大2倍
        else:
            self.upsample = None  # 无上采样层时保持None


    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        
        if self.upsample is not None:
            x = self.upsample(x)

        return x


class VSSM(nn.Module):
    def __init__(self,
                 patch_size=4,          # 输入图像的patch划分尺寸（默认4x4）
                 in_chans=1,            # 输入通道数（例如RGB图像为3）
                 num_classes=4,         # 输出类别数（分割任务常用）（除了背景以外还有几个类别）
                 depths=[2, 2, 9, 2],   # 编码器各阶段的层数（控制模型深度）
                 dims=[96, 192, 384, 768],  # 编码器各阶段的特征维度
                 d_state=16,            # 状态空间模型（SSM）的隐藏状态维度[7](@ref)
                 drop_rate=0.,          # 通用Dropout率
                 attn_drop_rate=0.,     # 注意力机制Dropout率（未直接使用）
                 drop_path_rate=0.1,    # 随机深度衰减率（用于DropPath正则化）
                 norm_layer=nn.LayerNorm,  # 归一化层类型
                 patch_norm=True,       # 是否对patch嵌入做归一化
                 use_checkpoint=False,  # 是否启用梯度检查点（节省显存）
                 final_upsample="expand_first", # 最终上采样模式
                 **kwargs):
        super().__init__()
        # 初始化模型参数
        self.num_classes = num_classes
        self.num_layers = len(depths)   # 编码器阶段数（默认为4）
        if isinstance(dims, int):
            dims = [int(dims * 2 ** i_layer) for i_layer in range(self.num_layers)]
        self.embed_dim = dims[0]
        self.num_features = dims[-1]
        self.num_features_up = int(dims[0] * 2)
        self.dims = dims
        self.final_upsample = final_upsample

        # 1. Patch Embedding模块：将图像分割为块并投影到嵌入空间
        self.patch_embed = PatchEmbed2D(patch_size=patch_size, in_chans=in_chans, embed_dim=self.embed_dim,
            norm_layer=norm_layer if patch_norm else None)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # 2. 编码器构建（包含下采样）
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = VSSLayer(
                # dim=dims[i_layer], #int(embed_dim * 2 ** i_layer)
                dim=int(dims[0] * 2 ** i_layer),
                depth=depths[i_layer],
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state, # 20240109
                drop=drop_rate, 
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging2D if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
            )
            self.layers.append(layer)

        # 3. 解码器构建（包含上采样与跳跃连接）
        self.layers_up = nn.ModuleList()
        self.concat_back_dim = nn.ModuleList()
        for i_layer in range(self.num_layers):
            # 跳跃连接的维度匹配（通过线性变换）
            concat_linear = nn.Linear(2*int(dims[0]*2**(self.num_layers-1-i_layer)),
            int(dims[0]*2**(self.num_layers-1-i_layer))) if i_layer > 0 else nn.Identity()
            if i_layer ==0 :
                layer_up = PatchExpand(dim=int(self.embed_dim * 2 ** (self.num_layers-1-i_layer)), dim_scale=2, norm_layer=norm_layer)
            else:
                layer_up = VSSLayer_up(
                    dim= int(dims[0] * 2 ** (self.num_layers-1-i_layer)),
                    depth=depths[(self.num_layers-1-i_layer)],
                    d_state=math.ceil(dims[0] / 6) if d_state is None else d_state, # 20240109
                    drop=drop_rate, 
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[sum(depths[:(self.num_layers-1-i_layer)]):sum(depths[:(self.num_layers-1-i_layer) + 1])],
                    norm_layer=norm_layer,
                    upsample=PatchExpand if (i_layer < self.num_layers - 1) else None,
                    use_checkpoint=use_checkpoint,
                )
            self.layers_up.append(layer_up)
            self.concat_back_dim.append(concat_linear)

        self.norm = norm_layer(self.num_features)
        self.norm_up = norm_layer(self.embed_dim)

        if self.final_upsample == "expand_first":
            print("---final upsample expand_first---")
            self.up = FinalPatchExpand_X4(dim_scale=4,dim=self.embed_dim)
            self.output = nn.Conv2d(in_channels=self.embed_dim,out_channels=self.num_classes,kernel_size=1,bias=False)

        self.apply(self._init_weights)
        self.embed_dim_1 = [int(dims[0] * 2**i) for i in range(self.num_layers)]
        sam_patch_size = patch_size if isinstance(patch_size, int) else int(patch_size[0])
        sam2_cfg_name = kwargs.pop("sam2_cfg_name", "sam2_hiera_l.yaml")
        sam2_checkpoint_path = kwargs.pop("sam2_checkpoint_path", None)
        sam2_freeze = kwargs.pop("sam2_freeze", True)
        self._sam2_encoder_kwargs = dict(
            out_dims=self.embed_dim_1,
            patch_size=sam_patch_size,
            cfg_name=sam2_cfg_name,
            checkpoint_path=sam2_checkpoint_path,
            freeze=sam2_freeze,
        )
        self.SAM2_Encoder = None
        # self.fuse_convs = nn.ModuleList([
        #     # WCMF(self.embed_dim_1[i])for i in range(4)
        #     # ShuffleAttn(2 * self.embed_dim_1[i], 2 * self.embed_dim_1[i], 4) for i in range(4)
        #     nn.Conv2d(
        #         in_channels=2 * self.embed_dim_1[i],  # 假设x_mamba和SAM特征的通道数均为embed_dim
        #         out_channels=self.embed_dim_1[i],
        #         kernel_size=1
        #     )for i in range(4)
        # ])  # 假设有4个layer需要融合)
        self.fuse_convs_1 = HOACM(ch_1=96, ch_2=96, r_2=16, ch_int=192, ch_out=96, drop_rate=0.1)
        self.fuse_convs_2 = HOACM(ch_1=192, ch_2=192, r_2=16, ch_int=384, ch_out=192, drop_rate=0.1)
        self.fuse_convs_3 = HOACM(ch_1=384, ch_2=384, r_2=16, ch_int=768, ch_out=384, drop_rate=0.1)
        self.fuse_convs_4 = HOACM(ch_1=768, ch_2=768, r_2=16, ch_int=1536, ch_out=768, drop_rate=0.1)

        # self.channel_squeeze_1 = nn.AdaptiveAvgPool2d((28, 28))
        # self.channel_squeeze_2 = nn.AdaptiveAvgPool2d((14, 14))
        # self.channel_squeeze_3 = nn.AdaptiveAvgPool2d((7, 7))
        # self.channel_squeeze_4 = nn.AdaptiveAvgPool2d((7, 7))



    def _init_weights(self, m: nn.Module):
        """
        out_proj.weight which is previously initilized in VSSBlock, would be cleared in nn.Linear
        no fc.weight found in the any of the model parameters
        no nn.Embedding found in the any of the model parameters
        so the thing is, VSSBlock initialization is useless
        
        Conv2D is not intialized !!!
        """
        # print(m, getattr(getattr(m, "weight", nn.Identity()), "INIT", None), isinstance(m, nn.Linear), "======================")
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    #Encoder and Bottleneck
    def forward_features(self, x):
        x_mamba = self.patch_embed(x)
        if self.SAM2_Encoder is None:
            self.SAM2_Encoder = SAM2Encoder(**self._sam2_encoder_kwargs, device=x.device.type)
        sam_features = list(self.SAM2_Encoder(x))

        x_downsample = []
        # x_mamba = []
        for i, layer in enumerate(self.layers):

            # 执行通道拼接（需保证H/W对齐）单输入
            # fused = torch.cat([x_mamba.permute(0, 3, 1, 2), sam_features[i].permute(0, 3, 1, 2)], dim=1)
            # fused = self.fuse_convs[i](fused).permute(0, 2, 3, 1)
            # x1， x2输入
            # fused = self.fuse_convs[i](x_mamba.permute(0, 3, 1, 2), sam_features[i].permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            if i == 0:
                fused_1 = self.fuse_convs_1(sam_features[i].permute(0, 3, 1, 2), x_mamba.permute(0, 3, 1, 2), None)
                # print(self.channel_squeeze_1(fused_1).shape)
                x_downsample.append(fused_1.permute(0, 2, 3, 1))
                x_mamba = layer(x_mamba)
            if i == 1:
                fused_2 = self.fuse_convs_2(sam_features[i].permute(0, 3, 1, 2), x_mamba.permute(0, 3, 1, 2), fused_1)
                # print(self.channel_squeeze_2(fused_2).shape)
                x_downsample.append(fused_2.permute(0, 2, 3, 1))
                x_mamba = layer(x_mamba)
            if i == 2:
                fused_3 = self.fuse_convs_3(sam_features[i].permute(0, 3, 1, 2), x_mamba.permute(0, 3, 1, 2), fused_2)
                # print(self.channel_squeeze_3(fused_3).shape)
                x_downsample.append(fused_3.permute(0, 2, 3, 1))
                x_mamba = layer(x_mamba)
            if i == 3:
                fused_4 = self.fuse_convs_4(sam_features[i].permute(0, 3, 1, 2), x_mamba.permute(0, 3, 1, 2), fused_3)
                # print(self.channel_squeeze_4(fused_4).shape)
                x_downsample.append(fused_4.permute(0, 2, 3, 1))
                x_mamba = layer(x_mamba)
                # print(x_mamba.shape)
            # x_mamba = layer(x_mamba)
            # x_downsample.append(x_mamba.permute(0, 2, 3, 1))

            # x_downsample.append(x_mamba)
            # x_mamba = layer(fused)
        x_mamba = self.norm(x_mamba)
        # print(x_mamba.shape)
        # for layer in self.layers:
        #     x = layer(x)  # 先执行层计算
        #     # x_mamba.append(x)
        #     print(x.shape)
        #     x_downsample.append(x)  # 保存层输出

        # return x_mamba, x_downsample
        return x_mamba, x_downsample
    # def forward_features(self, x):
    #     x = self.patch_embed(x)
    #     print(x.shape)
    #
    #     x_downsample = []
    #     for layer in self.layers:
    #         x_downsample.append(x)
    #         x = layer(x)
    #         print(x.shape)
    #     x = self.norm(x)  # B H W C
    #     return x, x_downsample

    #Dencoder and Skip connection
    def forward_up_features(self, x, x_downsample):
        for inx, layer_up in enumerate(self.layers_up):
            if inx == 0:
                x = layer_up(x)
            else:
                x = torch.cat([x, x_downsample[3 - inx]], -1)
                x = self.concat_back_dim[inx](x)
                x = layer_up(x)

        x = self.norm_up(x)  # B H W C

        return x
    def up_x4(self, x):
        if self.final_upsample=="expand_first":
            B,H,W,C = x.shape
            x = self.up(x)
            x = x.view(B, 4*H, 4*W, -1)
            x = x.permute(0, 3, 1, 2)  # B,C,H,W
            x = self.output(x)
            
        return x
    def forward(self, x):
        x,x_downsample = self.forward_features(x)
        x = self.forward_up_features(x,x_downsample)
        x = self.up_x4(x)
        return x


    def flops(self, shape=(3, 224, 224)):
        # shape = self.__input_shape__[1:]
        supported_ops={
            "aten::silu": None, # as relu is in _IGNORED_OPS
            "aten::neg": None, # as relu is in _IGNORED_OPS
            "aten::exp": None, # as relu is in _IGNORED_OPS
            "aten::flip": None, # as permute is in _IGNORED_OPS
            "prim::PythonOp.SelectiveScanFn": selective_scan_flop_jit, # latter
        }

        model = copy.deepcopy(self)
        model.cuda().eval()

        input = torch.randn((1, *shape), device=next(model.parameters()).device)
        params = parameter_count(model)[""]
        Gflops, unsupported = flop_count(model=model, inputs=(input,), supported_ops=supported_ops)

        del model, input
        return sum(Gflops.values()) * 1e9
        return f"params {params} GFLOPs {sum(Gflops.values())}"


# APIs with VMamba2Dp =================
def check_vssm_equals_vmambadp():
    from bak.vmamba_bak1 import VMamba2Dp

    # test 1 True =================================
    torch.manual_seed(time.time()); torch.cuda.manual_seed(time.time())
    oldvss = VMamba2Dp(depths=[2,2,6,2]).half().cuda()
    newvss = VSSM(depths=[2,2,6,2]).half().cuda()
    newvss.load_state_dict(oldvss.state_dict())
    input = torch.randn((12, 3, 224, 224)).half().cuda()
    torch.cuda.manual_seed(0)
    with torch.cuda.amp.autocast():
        y1 = oldvss.forward_backbone(input)
    torch.cuda.manual_seed(0)
    with torch.cuda.amp.autocast():
        y2 = newvss.forward_backbone(input)
    print((y1 -y2).abs().sum()) # tensor(0., device='cuda:0', grad_fn=<SumBackward0>)
    
    # test 2 True ==========================================
    torch.manual_seed(0); torch.cuda.manual_seed(0)
    oldvss = VMamba2Dp(depths=[2,2,6,2]).cuda()
    torch.manual_seed(0); torch.cuda.manual_seed(0)
    newvss = VSSM(depths=[2,2,6,2]).cuda()

    miss_align = 0
    for k, v in oldvss.state_dict().items(): 
        same = (oldvss.state_dict()[k] == newvss.state_dict()[k]).all()
        if not same:
            print(k, same)
            miss_align += 1
    print("init miss align", miss_align) # init miss align 0


if __name__ == "__main__":
    # check_vssm_equals_vmambadp()
    model = VSSM().to('cuda')
    int = torch.randn(16,1,224,224).cuda()
    out = model(int)
    print(out.shape)
