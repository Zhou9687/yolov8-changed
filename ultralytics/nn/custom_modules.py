"""
自定义模块：SPDG、C2f-DRB、MFEB
用于提升 YOLOv8 在工业缺陷检测（尤其是小目标如 crazing）上的性能
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. SPDG (Space-to-Depth Guide) 模块 - 小目标检测增强
# ============================================================================
class SPD(nn.Module):
    """
    Space-to-Depth 变换
    将空间信息转换到通道维度，保留细节信息，避免下采样丢失小目标
    """
    def __init__(self, scale=2):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        B, C, H, W = x.shape
        s = self.scale
        # 重排: (B, C, H, W) -> (B, C*s*s, H/s, W/s)
        x = x.view(B, C, H // s, s, W // s, s)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        x = x.view(B, C * s * s, H // s, W // s)
        return x


class SPDG(nn.Module):
    """
    SPDG: Space-to-Depth Guide 模块
    结合 SPD 和卷积引导，专门用于保留小目标特征
    """
    def __init__(self, c1, c2, scale=2):
        super().__init__()
        self.spd = SPD(scale=scale)
        c_mid = c1 * scale * scale
        self.conv = nn.Sequential(
            nn.Conv2d(c_mid, c2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(self.spd(x))


# ============================================================================
# 2. C2f-DRB (C2f with Dense Residual Block) 模块 - 密集特征复用
# ============================================================================
class DenseResidualBlock(nn.Module):
    """
    密集残差块 (DRB)
    多层特征密集连接，增强梯度流动和特征复用
    """
    def __init__(self, c, num_layers=4, growth_rate=32):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            in_channels = c + i * growth_rate
            self.layers.append(nn.Sequential(
                nn.Conv2d(in_channels, growth_rate, 3, 1, 1, bias=False),
                nn.BatchNorm2d(growth_rate),
                nn.SiLU(inplace=True)
            ))
        self.fusion = nn.Conv2d(c + num_layers * growth_rate, c, 1, 1, 0, bias=False)

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            out = layer(torch.cat(features, dim=1))
            features.append(out)
        return self.fusion(torch.cat(features, dim=1)) + x  # 残差连接


class Bottleneck_DRB(nn.Module):
    """带 DRB 的 Bottleneck"""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = nn.Sequential(
            nn.Conv2d(c1, c_, k[0], 1, k[0] // 2, bias=False),
            nn.BatchNorm2d(c_),
            nn.SiLU(inplace=True)
        )
        self.drb = DenseResidualBlock(c_, num_layers=3, growth_rate=c_ // 4)
        self.cv2 = nn.Sequential(
            nn.Conv2d(c_, c2, k[1], 1, k[1] // 2, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True)
        )
        self.add = shortcut and c1 == c2

    def forward(self, x):
        out = self.cv2(self.drb(self.cv1(x)))
        return x + out if self.add else out


class C2f_DRB(nn.Module):
    """
    C2f-DRB: 带密集残差块的 C2f 模块
    替换原 C2f 中的 Bottleneck 为 DRB 增强版
    """
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = nn.Sequential(
            nn.Conv2d(c1, 2 * self.c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(2 * self.c),
            nn.SiLU(inplace=True)
        )
        self.cv2 = nn.Sequential(
            nn.Conv2d((2 + n) * self.c, c2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True)
        )
        self.m = nn.ModuleList(
            Bottleneck_DRB(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


# ============================================================================
# 3. MFEB (Multi-scale Feature Enhancement Block) 模块 - 多尺度特征增强
# ============================================================================
class MFEB(nn.Module):
    """
    MFEB: 多尺度特征增强块
    使用不同膨胀率的卷积捕获多尺度上下文信息
    """
    def __init__(self, c1, c2, dilations=[1, 2, 4, 8]):
        super().__init__()
        c_mid = c1 // 4
        
        # 多尺度膨胀卷积分支
        self.branches = nn.ModuleList()
        for d in dilations:
            self.branches.append(nn.Sequential(
                nn.Conv2d(c1, c_mid, 3, 1, d, dilation=d, bias=False),
                nn.BatchNorm2d(c_mid),
                nn.SiLU(inplace=True)
            ))
        
        # 全局上下文分支 (不使用 BatchNorm，因为空间尺寸为 1x1)
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, c_mid, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True)
        )
        
        # 特征融合
        self.fusion = nn.Sequential(
            nn.Conv2d(c_mid * (len(dilations) + 1), c2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True)
        )
        
        # 通道注意力
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, c2 // 4, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2 // 4, c2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        B, C, H, W = x.shape
        
        # 多尺度特征
        features = [branch(x) for branch in self.branches]
        
        # 全局特征（上采样回原尺寸）
        global_feat = self.global_branch(x)
        global_feat = F.interpolate(global_feat, size=(H, W), mode='bilinear', align_corners=False)
        features.append(global_feat)
        
        # 融合
        out = self.fusion(torch.cat(features, dim=1))
        
        # 通道注意力加权
        att = self.channel_att(out)
        return out * att


# ============================================================================
# 4. 组合模块：SPDG + C2f-DRB + MFEB
# ============================================================================
class EnhancedBlock(nn.Module):
    """
    增强检测块：组合 SPDG、C2f-DRB、MFEB
    专为工业缺陷小目标检测设计
    """
    def __init__(self, c1, c2, use_spd=True, use_mfeb=True):
        super().__init__()
        
        c_mid = c2
        
        # 可选的 SPDG（不改变空间尺寸的版本）
        if use_spd:
            self.spd_guide = nn.Sequential(
                nn.Conv2d(c1, c_mid, 3, 1, 1, bias=False),
                nn.BatchNorm2d(c_mid),
                nn.SiLU(inplace=True)
            )
        else:
            self.spd_guide = None
        
        # C2f-DRB
        self.c2f_drb = C2f_DRB(c1 if not use_spd else c_mid, c_mid, n=2, shortcut=True)
        
        # 可选的 MFEB
        if use_mfeb:
            self.mfeb = MFEB(c_mid, c2)
        else:
            self.mfeb = nn.Identity() if c_mid == c2 else nn.Conv2d(c_mid, c2, 1)

    def forward(self, x):
        if self.spd_guide is not None:
            x = self.spd_guide(x)
        x = self.c2f_drb(x)
        x = self.mfeb(x)
        return x


# ============================================================================
# 测试代码
# ============================================================================
if __name__ == "__main__":
    # 测试各模块
    x = torch.randn(1, 64, 80, 80)
    
    print("测试 SPDG 模块:")
    spdg = SPDG(64, 128, scale=2)
    out = spdg(x)
    print(f"  输入: {x.shape} -> 输出: {out.shape}")
    
    print("\n测试 C2f-DRB 模块:")
    c2f_drb = C2f_DRB(64, 128, n=2)
    out = c2f_drb(x)
    print(f"  输入: {x.shape} -> 输出: {out.shape}")
    
    print("\n测试 MFEB 模块:")
    mfeb = MFEB(64, 128)
    out = mfeb(x)
    print(f"  输入: {x.shape} -> 输出: {out.shape}")
    
    print("\n测试 EnhancedBlock 组合模块:")
    enhanced = EnhancedBlock(64, 128, use_spd=True, use_mfeb=True)
    out = enhanced(x)
    print(f"  输入: {x.shape} -> 输出: {out.shape}")
    
    # 计算参数量
    total_params = sum(p.numel() for p in enhanced.parameters())
    print(f"\n  EnhancedBlock 参数量: {total_params / 1e6:.2f}M")
    
    print("\n✓ 所有模块测试通过!")
