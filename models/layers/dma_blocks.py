import math
import torch
import torch.nn as nn
from timm.models.layers import Mlp, DropPath, trunc_normal_, lecun_normal_
from torch import Tensor
import torch.nn.functional as F
from lib.models.layers.rpe import generate_2d_concatenated_self_attention_relative_positional_encoding_index


def get_unique_indices(indices: Tensor, max_value: int) -> Tensor:
    """
    :param indices: indices of the tokens to be sampled
    :param max_value: maximum number of the tokens to be sampled
    :return: unique indices of the tokens to be sampled
    """
    sorted_indices = torch.sort(indices, dim=1)[0]

    shift_left = F.pad(sorted_indices[:, 1:], (0, 1), value=1.0)
    unique_indices = torch.where(
        (shift_left - sorted_indices) == 0,
        max_value * torch.ones_like(indices),
        sorted_indices,
    )
    unique_indices = torch.sort(unique_indices, dim=1)[0]
    return unique_indices


def candidate_elimination(attn: torch.Tensor, tokens: torch.Tensor, lens_t: int, keep_ratio: float,
                          global_index: torch.Tensor, box_mask_z: torch.Tensor, keep_ratio_fuzhu: float):
    """
    Eliminate potential background candidates for computation reduction and noise cancellation.
    Args:
        attn (torch.Tensor): [B, num_heads, L_t + L_s, L_t + L_s], attention weights
        tokens (torch.Tensor):  [B, L_t + L_s, C], template and search region tokens
        lens_t (int): length of template
        keep_ratio (float): keep ratio of search region tokens (candidates)
        global_index (torch.Tensor): global index of search region tokens
        box_mask_z (torch.Tensor): template mask used to accumulate attention weights

    Returns:
        tokens_new (torch.Tensor): tokens after candidate elimination
        keep_index (torch.Tensor): indices of kept search region tokens
        removed_index (torch.Tensor): indices of removed search region tokens
    """
    all_lens_t = lens_t * 2
    lens_s = (attn.shape[-1] - all_lens_t) // 2
    bs, hn, _, _ = attn.shape
    lens_keep = math.ceil(keep_ratio * lens_s)
    lens_keep_fuzhu = math.ceil(keep_ratio_fuzhu * lens_s)
    # print(keep_ratio)
    if lens_keep == lens_s:
        return tokens, global_index, None, None, None
    # print(lens_keep)
    attn_t_rgb_s_rgb = attn[:, :, :lens_t, all_lens_t:all_lens_t + lens_s]
    attn_t_rgb_s_tir = attn[:, :, :lens_t, all_lens_t + lens_s:]
    attn_t_tir_s_rgb = attn[:, :, lens_t:all_lens_t, all_lens_t:all_lens_t + lens_s]
    attn_t_tir_s_tir = attn[:, :, lens_t:all_lens_t, all_lens_t + lens_s:]


    if box_mask_z is not None:
        use_token = "CTR_POINT"


        if use_token == "CTR_POINT":
            # print('111')
            box_mask_z = box_mask_z.unsqueeze(1).unsqueeze(-1).expand(-1, attn_t_rgb_s_rgb.shape[1], -1,
                                                                      attn_t_rgb_s_rgb.shape[-1])
            attn_t_rgb_s_rgb = attn_t_rgb_s_rgb[box_mask_z]
            attn_t_rgb_s_rgb = attn_t_rgb_s_rgb.view(bs, hn, -1, lens_s)
            attn_t_rgb_s_rgb = attn_t_rgb_s_rgb.mean(dim=2).mean(dim=1)
            attn_t_rgb_s_tir = attn_t_rgb_s_tir[box_mask_z]
            attn_t_rgb_s_tir = attn_t_rgb_s_tir.view(bs, hn, -1, lens_s)
            attn_t_rgb_s_tir = attn_t_rgb_s_tir.mean(dim=2).mean(dim=1)
            attn_t_tir_s_rgb = attn_t_tir_s_rgb[box_mask_z]
            attn_t_tir_s_rgb = attn_t_tir_s_rgb.view(bs, hn, -1, lens_s)
            attn_t_tir_s_rgb = attn_t_tir_s_rgb.mean(dim=2).mean(dim=1)
            attn_t_tir_s_tir = attn_t_tir_s_tir[box_mask_z]
            attn_t_tir_s_tir = attn_t_tir_s_tir.view(bs, hn, -1, lens_s)
            attn_t_tir_s_tir = attn_t_tir_s_tir.mean(dim=2).mean(dim=1)
        else:
            attn_t_rgb_s_rgb = [attn_t_rgb_s_rgb[i, :, box_mask_z[i, :], :] for i in range(attn_t_rgb_s_rgb.size(0))]
            attn_t_rgb_s_rgb = [attn_t_rgb_s_rgb[i].mean(dim=1).mean(dim=0) for i in range(len(attn_t_rgb_s_rgb))]
            attn_t_rgb_s_rgb = torch.stack(attn_t_rgb_s_rgb, dim=0)

            attn_t_rgb_s_tir = [attn_t_rgb_s_tir[i, :, box_mask_z[i, :], :] for i in range(attn_t_rgb_s_tir.size(0))]
            attn_t_rgb_s_tir = [attn_t_rgb_s_tir[i].mean(dim=1).mean(dim=0) for i in range(len(attn_t_rgb_s_tir))]
            attn_t_rgb_s_tir = torch.stack(attn_t_rgb_s_tir, dim=0)

            attn_t_tir_s_rgb = [attn_t_tir_s_rgb[i, :, box_mask_z[i, :], :] for i in range(attn_t_tir_s_rgb.size(0))]
            attn_t_tir_s_rgb = [attn_t_tir_s_rgb[i].mean(dim=1).mean(dim=0) for i in range(len(attn_t_tir_s_rgb))]
            attn_t_tir_s_rgb = torch.stack(attn_t_tir_s_rgb, dim=0)

            attn_t_tir_s_tir = [attn_t_tir_s_tir[i, :, box_mask_z[i, :], :] for i in range(attn_t_tir_s_tir.size(0))]
            attn_t_tir_s_tir = [attn_t_tir_s_tir[i].mean(dim=1).mean(dim=0) for i in range(len(attn_t_tir_s_tir))]
            attn_t_tir_s_tir = torch.stack(attn_t_tir_s_tir, dim=0)
    else:
        attn_t_rgb_s_rgb = attn_t_rgb_s_rgb.mean(dim=2).mean(dim=1)
        attn_t_rgb_s_tir = attn_t_rgb_s_tir.mean(dim=2).mean(dim=1)
        attn_t_tir_s_rgb = attn_t_tir_s_rgb.mean(dim=2).mean(dim=1)
        attn_t_tir_s_tir = attn_t_tir_s_tir.mean(dim=2).mean(dim=1)


    # use sort instead of topk, due to the speed issue
    sorted_attn_t_rgb_s_rgb, indices_t_rgb_s_rgb = torch.sort(attn_t_rgb_s_rgb, dim=1, descending=True)
    sorted_attn_t_rgb_s_tir, indices_t_rgb_s_tir = torch.sort(attn_t_rgb_s_tir, dim=1, descending=True)
    sorted_attn_t_tir_s_rgb, indices_t_tir_s_rgb = torch.sort(attn_t_tir_s_rgb, dim=1, descending=True)
    sorted_attn_t_tir_s_tir, indices_t_tir_s_tir = torch.sort(attn_t_tir_s_tir, dim=1, descending=True)

    # sorted_attn, indices = torch.sort(attn_t, dim=1, descending=True)

    topk_attn_t_rgb_s_rgb, topk_idx_t_rgb_s_rgb = sorted_attn_t_rgb_s_rgb[:, :lens_keep], indices_t_rgb_s_rgb[:,
                                                                                          :lens_keep]
    topk_attn_t_rgb_s_tir, topk_idx_t_rgb_s_tir = sorted_attn_t_rgb_s_tir[:, :lens_keep_fuzhu], indices_t_rgb_s_tir[:,
                                                                                                :lens_keep_fuzhu]
    topk_attn_t_tir_s_rgb, topk_idx_t_tir_s_rgb = sorted_attn_t_tir_s_rgb[:, :lens_keep_fuzhu], indices_t_tir_s_rgb[:,
                                                                                                :lens_keep_fuzhu]
    topk_attn_t_tir_s_tir, topk_idx_t_tir_s_tir = sorted_attn_t_tir_s_tir[:, :lens_keep], indices_t_tir_s_tir[:,
                                                                                          :lens_keep]
    really_keep = (global_index != 256).sum(dim=1) * keep_ratio
    mask_really_keep = torch.ones_like(topk_idx_t_tir_s_rgb).bool()
    for index, really_num in enumerate(really_keep):
        mask_really_keep[index, :math.ceil(really_num)] = False

    topk_idx_t_rgb_s_rgb[mask_really_keep] = lens_s
    topk_idx_t_rgb_s_tir[mask_really_keep] = lens_s
    topk_idx_t_tir_s_rgb[mask_really_keep] = lens_s
    topk_idx_t_tir_s_tir[mask_really_keep] = lens_s

    topk_idx_t_rgb = torch.cat([topk_idx_t_rgb_s_rgb, topk_idx_t_rgb_s_tir], dim=1)
    topk_idx_t_tir = torch.cat([topk_idx_t_tir_s_rgb, topk_idx_t_tir_s_tir], dim=1)
    topk_idx_t_rgb = get_unique_indices(topk_idx_t_rgb, max_value=lens_s)
    topk_idx_t_tir = get_unique_indices(topk_idx_t_tir, max_value=lens_s)
    out_mask_size = torch.linspace(0, bs - 1, bs).to(attn.device).reshape(bs, 1)
    flatten_topk_idx_t_rgb = (topk_idx_t_rgb + out_mask_size * 257).reshape(1, -1)
    flatten_topk_idx_t_tir = (topk_idx_t_tir + out_mask_size * 257).reshape(1, -1)
    mask_rgb = ((flatten_topk_idx_t_rgb.view(1, -1) == flatten_topk_idx_t_tir.view(-1, 1)).any(
        dim=0)).reshape(bs, -1) * (topk_idx_t_rgb != lens_s)
    topk_idx_common_parts = torch.where(
        ~mask_rgb,
        lens_s * torch.ones_like(topk_idx_t_rgb),
        topk_idx_t_rgb
    )
    topk_idx_common_parts = torch.sort(topk_idx_common_parts)[0]

    num_of_not_len_s = (topk_idx_common_parts != lens_s).sum(dim=1)
    len_max = num_of_not_len_s.max()
    topk_idx_common_parts = topk_idx_common_parts[:, :len_max]
    global_index_pad = F.pad(global_index, (0, 1), value=256)
    keep_index_pad = global_index_pad.gather(
        dim=1,
        index=topk_idx_common_parts
    )
    removed_index = []
    for f, s in zip(global_index, keep_index_pad):
        diff = f[(f.view(1, -1) != s.view(-1, 1)).all(dim=0)]
        removed_index.append(diff[:diff.shape[0] - (diff == 256).sum()])

    attn_t_rgb = attn[:, :, :lens_t]
    attn_t_tir = attn[:, :, lens_t:all_lens_t]
    attn_s_rgb = attn[:, :, all_lens_t:(all_lens_t + lens_s)]
    attn_s_tir = attn[:, :, (all_lens_t + lens_s):]
    B, H, N, C = attn_s_rgb.shape
    tokens_s_rgb = F.pad(attn_s_rgb, (0, 0, 0, 1, 0, 0), value=0.0)
    tokens_s_tir = F.pad(attn_s_tir, (0, 0, 0, 1, 0, 0), value=0.0)
    attentive_attn_rgb = tokens_s_rgb.gather(dim=2,
                                             index=topk_idx_common_parts.unsqueeze(1).unsqueeze(-1).expand(B, H, -1, C))
    attentive_attn_tir = tokens_s_tir.gather(dim=2,
                                             index=topk_idx_common_parts.unsqueeze(1).unsqueeze(-1).expand(B, H, -1, C))
    attn_new = torch.cat([attn_t_rgb, attn_t_tir, attentive_attn_rgb, attentive_attn_tir], dim=2)

    tokens_t_rgb = tokens[:, :lens_t]
    tokens_t_tir = tokens[:, lens_t:all_lens_t]
    tokens_s_rgb = tokens[:, all_lens_t:(all_lens_t + lens_s)]
    tokens_s_tir = tokens[:, (all_lens_t + lens_s):]
    B, L, C = tokens_s_rgb.shape
    tokens_s_rgb = F.pad(tokens_s_rgb, (0, 0, 0, 1), value=0.0)
    tokens_s_tir = F.pad(tokens_s_tir, (0, 0, 0, 1), value=0.0)
    attentive_tokens_rgb = tokens_s_rgb.gather(dim=1, index=topk_idx_common_parts.unsqueeze(-1).expand(B, -1, C))
    attentive_tokens_tir = tokens_s_tir.gather(dim=1, index=topk_idx_common_parts.unsqueeze(-1).expand(B, -1, C))
    tokens_new = torch.cat([tokens_t_rgb, tokens_t_tir, attentive_tokens_rgb, attentive_tokens_tir], dim=1)

    if B != 1:
        mask_redundant_s = (topk_idx_common_parts == lens_s).long()
        mask_redundant_ss = torch.cat([mask_redundant_s, mask_redundant_s], dim=1)
        mask_redundant = F.pad(mask_redundant_ss, (all_lens_t, 0), value=0.0)
        mask_redundant_single_mode = F.pad(mask_redundant_s, (lens_t, 0), value=0.0)

        return attn_new, tokens_new, keep_index_pad, removed_index, mask_redundant.unsqueeze(
            -1), mask_redundant_single_mode.unsqueeze(-1)
    else:
        return attn_new, tokens_new, keep_index_pad, removed_index, None, None


class DMABlock(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 mlp_ratio=4.,
                 qkv_bias=False,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm,
                 keep_ratio_search=1.0, ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.keep_ratio_search = keep_ratio_search

    def forward(self,
                x,
                global_index_template,
                global_index_search,
                mask=None,
                ce_template_mask=None,
                keep_ratio_search=None,
                len_x_rgb=None,
                is_fusion=False,
                mask_redundant=None,
                mask_redundant_single_mode=None,
                ):
        removed_index_search = None
        if len_x_rgb is None:
            x_attn, _, attn = self.attn(self.norm1(x), mask, True,
                                        is_fusion=is_fusion,
                                        mask_redundant_single_mode=mask_redundant_single_mode, )
            x = x + self.drop_path(x_attn)
            if mask_redundant_single_mode is not None:
                x = x * (1 - mask_redundant_single_mode)
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            if mask_redundant_single_mode is not None:
                x = x * (1 - mask_redundant_single_mode)
            return x, global_index_template, global_index_search, removed_index_search, attn
        else:
            lens_t = global_index_template.shape[1]
            if self.keep_ratio_search < 1 and (keep_ratio_search is None or keep_ratio_search <= 1):
                keep_ratio_search = self.keep_ratio_search if keep_ratio_search is None else keep_ratio_search
            elif self.keep_ratio_search == 1:
                keep_ratio_search = 1
            keep_ratio_search_fuzhu = keep_ratio_search
            x_attn, norm_x, attn, global_index_search, removed_index_search, mask_redundant, mask_redundant_single_mode = self.attn(
                self.norm1(x), mask, True,
                is_fusion=is_fusion,
                mask_redundant=mask_redundant,
                norm_x=x,
                lens_t=lens_t,
                keep_ratio_search=keep_ratio_search,
                global_index_search=global_index_search,
                ce_template_mask=ce_template_mask,
                keep_ratio_fuzhu=keep_ratio_search_fuzhu
                )
            x = norm_x + self.drop_path(x_attn)

            if mask_redundant is not None:
                x = x * (1 - mask_redundant)
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            if mask_redundant is not None:
                x = x * (1 - mask_redundant)

            return x, global_index_template, global_index_search, removed_index_search, attn, mask_redundant, mask_redundant_single_mode


class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, mask=None):
        x = x + self.drop_path(self.attn(self.norm1(x), mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.,
                 rpe=False, z_size=7, x_size=14):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.rpe = rpe
        if self.rpe:
            relative_position_index = \
                generate_2d_concatenated_self_attention_relative_positional_encoding_index([z_size, z_size],
                                                                                           [x_size, x_size])
            self.register_buffer("relative_position_index", relative_position_index)
            # define a parameter table of relative position bias
            self.relative_position_bias_table = nn.Parameter(torch.empty((num_heads,
                                                                          relative_position_index.max() + 1)))
            trunc_normal_(self.relative_position_bias_table, std=0.02)

    @staticmethod
    def softmax_with_policy(attn, policy, eps=1e-6):
        B, N, _ = policy.size()
        B, H, N, N = attn.size()
        attn_policy = policy.reshape(B, 1, 1, N)
        eye = torch.eye(N, dtype=attn_policy.dtype, device=attn_policy.device).view(
            1, 1, N, N
        )
        attn_policy = attn_policy + (1.0 - attn_policy) * eye
        max_att = torch.max(attn, dim=-1, keepdim=True)[0]
        attn = attn - max_att

        # for stable training
        attn = attn.to(torch.float32).exp_() * attn_policy.to(torch.float32)
        attn = (attn + eps / N) / (attn.sum(dim=-1, keepdim=True) + eps)
        return attn.type_as(max_att)

    def forward(self, x,
                mask=None,
                return_attention=False,
                is_fusion=False,
                mask_redundant=None,
                mask_redundant_single_mode=None,
                norm_x=None,
                lens_t=None,
                keep_ratio_search=None,
                global_index_search=None,
                ce_template_mask=None,
                keep_ratio_fuzhu=None
                ):
        # x: B, N, C
        # mask: [B, N, ] torch.bool
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        if is_fusion and mask_redundant is not None:
            qkv = qkv * (1 - mask_redundant).unsqueeze(0).unsqueeze(
                2
            )
        q, k, v = qkv.unbind(0)  # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if self.rpe:
            relative_position_bias = self.relative_position_bias_table[:, self.relative_position_index].unsqueeze(0)
            attn += relative_position_bias

        if mask is not None:
            attn = attn.masked_fill(mask.unsqueeze(1).unsqueeze(2), float('-inf'), )

        if attn.shape[0] == 1 or (mask_redundant is None and mask_redundant_single_mode is None):
            attn = attn.softmax(dim=-1)
        # if mask_redundant is None and mask_redundant_single_mode is None:
        #     attn = attn.softmax(dim=-1)
        elif is_fusion:
            attn = self.softmax_with_policy(attn, 1 - mask_redundant)
        else:
            attn = self.softmax_with_policy(attn, 1 - mask_redundant_single_mode)
        attn = self.attn_drop(attn)

        if is_fusion:
            attn, norm_x, global_index_search, removed_index_search, mask_redundant, mask_redundant_single_mode = candidate_elimination(
                attn, norm_x,
                lens_t,
                keep_ratio_search,
                global_index_search,
                ce_template_mask,
                keep_ratio_fuzhu=keep_ratio_fuzhu)
            B, N, C = norm_x.shape
            x = (attn @ v).transpose(1, 2).reshape(B, N, C)
            x = self.proj(x)
            x = self.proj_drop(x)
            return x, norm_x, attn, global_index_search, removed_index_search, mask_redundant, mask_redundant_single_mode
        else:
            x = (attn @ v).transpose(1, 2).reshape(B, N, C)
            x = self.proj(x)
            x = self.proj_drop(x)
            return x, norm_x, attn

        # if return_attention:
        #     return x, norm_x, attn
        # else:
        #     return x, norm_x
