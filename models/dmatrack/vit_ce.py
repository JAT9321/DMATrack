import math
import logging
from functools import partial
from collections import OrderedDict
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.layers import to_2tuple
from timm.models.layers import Mlp, DropPath, trunc_normal_, lecun_normal_
from lib.models.layers.patch_embed import PatchEmbed
from .utils import combine_tokens, recover_tokens
from .vit import VisionTransformer
from ..layers.attn_blocks import CEBlock
# from ..layers.dma_blocks import DMABlock
from ..layers.dma_blocks import DMABlock

_logger = logging.getLogger(__name__)


class VisionTransformerCE(VisionTransformer):
    """ Vision Transformer with candidate elimination (CE) module

    A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`
        - https://arxiv.org/abs/2010.11929

    Includes distillation token & head support for `DeiT: Data-efficient Image Transformers`
        - https://arxiv.org/abs/2012.12877
    """

    def __init__(self,
                 img_size=224,
                 patch_size=16,
                 in_chans=3,
                 num_classes=1000,
                 embed_dim=768,
                 depth=12,
                 num_heads=12,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 representation_size=None,
                 distilled=False,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 embed_layer=PatchEmbed,
                 norm_layer=None,
                 act_layer=None,
                 weight_init='',
                 ce_loc=None,
                 ce_keep_ratio=None):
        """
        Args:
            img_size (int, tuple): input image size
            patch_size (int, tuple): patch size
            in_chans (int): number of input channels
            num_classes (int): number of classes for classification head
            embed_dim (int): embedding dimension
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            representation_size (Optional[int]): enable and set representation layer (pre-logits) to this value if set
            distilled (bool): model includes a distillation token and head as in DeiT models
            drop_rate (float): dropout rate
            attn_drop_rate (float): attention dropout rate
            drop_path_rate (float): stochastic depth rate
            embed_layer (nn.Module): patch embedding layer
            norm_layer: (nn.Module): normalization layer
            weight_init: (str): weight init scheme
        """
        # super().__init__()
        super().__init__()
        if isinstance(img_size, tuple):
            self.img_size = img_size
        else:
            self.img_size = to_2tuple(img_size)

        self.drop_templete = DropPath(attn_drop_rate) if attn_drop_rate > 0. else nn.Identity()

        self.patch_size = patch_size
        self.in_chans = in_chans

        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.num_tokens = 2 if distilled else 1
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU

        self.patch_embed = embed_layer(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if distilled else None
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        blocks = []
        ce_index = 0
        self.ce_loc = ce_loc
        for i in range(depth):
            ce_keep_ratio_i = 1.0
            if ce_loc is not None and i in ce_loc:
                ce_keep_ratio_i = ce_keep_ratio[ce_index]
                ce_index += 1
                print(ce_keep_ratio_i)

            blocks.append(
                DMABlock(
                    dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop_rate,
                    attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer,
                    keep_ratio_search=ce_keep_ratio_i)
            )

        self.blocks = nn.Sequential(*blocks)
        self.norm = norm_layer(embed_dim)

        self.init_weights(weight_init)

    def forward_features(self, z, x, mask_z=None, mask_x=None,
                         ce_template_mask=None, ce_keep_rate=None,
                         return_last_attn=False,
                         del_pre_token=None
                         ):

        x_rgb, x_tir = x[0], x[1]
        z_rgb, z_tir = z[0], z[1]
        B, H, W = x_rgb.shape[0], x_rgb.shape[2], x_rgb.shape[3]

        x_rgb = self.patch_embed(x_rgb)
        z_rgb = self.patch_embed(z_rgb)

        # attention mask handling
        # B, H, W
        if mask_z is not None and mask_x is not None:
            mask_z = F.interpolate(mask_z[None].float(), scale_factor=1. / self.patch_size).to(torch.bool)[0]
            mask_z = mask_z.flatten(1).unsqueeze(-1)

            mask_x = F.interpolate(mask_x[None].float(), scale_factor=1. / self.patch_size).to(torch.bool)[0]
            mask_x = mask_x.flatten(1).unsqueeze(-1)

            mask_x = combine_tokens(mask_z, mask_x, mode=self.cat_mode)
            mask_x = mask_x.squeeze(-1)

        if self.add_cls_token:
            cls_tokens = self.cls_token.expand(B, -1, -1)
            cls_tokens = cls_tokens + self.cls_pos_embed

        z_rgb += self.pos_embed_z
        x_rgb += self.pos_embed_x

        if self.add_sep_seg:
            x_rgb += self.search_segment_pos_embed
            z_rgb += self.template_segment_pos_embed

        x_rgb = combine_tokens(z_rgb, x_rgb, mode=self.cat_mode)

        if self.add_cls_token:
            x_rgb = torch.cat([cls_tokens, x_rgb], dim=1)

        x_rgb = self.pos_drop(x_rgb)

        x_tir = self.patch_embed(x_tir)
        z_tir = self.patch_embed(z_tir)

        # attention mask handling
        # B, H, W
        if mask_z is not None and mask_x is not None:
            mask_z = F.interpolate(mask_z[None].float(), scale_factor=1. / self.patch_size).to(torch.bool)[0]
            mask_z = mask_z.flatten(1).unsqueeze(-1)

            mask_x = F.interpolate(mask_x[None].float(), scale_factor=1. / self.patch_size).to(torch.bool)[0]
            mask_x = mask_x.flatten(1).unsqueeze(-1)

            mask_x = combine_tokens(mask_z, mask_x, mode=self.cat_mode)
            mask_x = mask_x.squeeze(-1)

        if self.add_cls_token:
            cls_tokens = self.cls_token.expand(B, -1, -1)
            cls_tokens = cls_tokens + self.cls_pos_embed

        z_tir += self.pos_embed_z
        x_tir += self.pos_embed_x

        if self.add_sep_seg:
            x_tir += self.search_segment_pos_embed
            z_tir += self.template_segment_pos_embed

        x_tir = combine_tokens(z_tir, x_tir, mode=self.cat_mode)
        if self.add_cls_token:
            x_tir = torch.cat([cls_tokens, x_tir], dim=1)

        x_tir = self.pos_drop(x_tir)

        # lens_z_tir = self.pos_embed_z.shape[1]
        # lens_x_tir = self.pos_embed_x.shape[1]
        #
        # global_index_t_tir = torch.linspace(0, lens_z_tir - 1, lens_z_tir).to(x_tir.device)
        # global_index_t_tir = global_index_t_tir.repeat(B, 1)
        #
        # global_index_s_tir = torch.linspace(0, lens_x_tir - 1, lens_x_tir).to(x_tir.device)
        # global_index_s_tir = global_index_s_tir.repeat(B, 1)
        # removed_indexes_s_tir = []

        lens_z = self.pos_embed_z.shape[1]
        lens_x = self.pos_embed_x.shape[1]
        global_index_t = torch.linspace(0, lens_z - 1, lens_z).to(x_rgb.device)
        global_index_t = global_index_t.repeat(B, 1)
        global_index_s = torch.linspace(0, lens_x - 1, lens_x).to(x_rgb.device)
        global_index_s = global_index_s.repeat(B, 1)
        removed_indexes_s = []
        mask_redundant = None
        mask_redundant_single_mode = None

        global_index_s_del = None
        # ce_keep_rate = [[1, 1], [1, 1], [0.6, 0.6], [0.6, 0.6]]
        # print(ce_keep_rate[2])
        for i, blk in enumerate(self.blocks):
            if self.ce_loc is not None and i in self.ce_loc:
                lens_x_rgb = x_rgb.shape[1]
                x_z_rgb = x_rgb[:, :64]
                x_s_rgb = x_rgb[:, 64:]
                x_z_tir = x_tir[:, :64]
                x_s_tir = x_tir[:, 64:]
                x_s = torch.cat([x_s_rgb, x_s_tir], dim=1)
                x_z = torch.cat([x_z_rgb, x_z_tir], dim=1)
                x_cat = torch.cat([x_z, x_s], dim=1)
                x_cat, global_index_t, global_index_s, removed_index_s, attn, mask_redundant, mask_redundant_single_mode = \
                    blk(x=x_cat,
                        global_index_template=global_index_t,
                        global_index_search=global_index_s,
                        mask=mask_x,
                        ce_template_mask=ce_template_mask,
                        # keep_ratio_search=ce_keep_rate[i // 3][0],
                        keep_ratio_search=ce_keep_rate,
                        len_x_rgb=lens_x_rgb,
                        is_fusion=True,
                        mask_redundant=mask_redundant,
                        mask_redundant_single_mode=mask_redundant_single_mode,

                        )
                if removed_index_s is not None:
                    removed_indexes_s.append(removed_index_s)
                lens_zz = 128
                lens_x_rgb = (x_cat.shape[1] - lens_zz) // 2
                x_rgb = torch.cat([x_cat[:, :64], x_cat[:, lens_zz:(lens_zz + lens_x_rgb)]], dim=1)
                x_tir = torch.cat([x_cat[:, 64:lens_zz], x_cat[:, (lens_zz + lens_x_rgb):]], dim=1)
            else:
                # if del_pre_token is not None and B == 1 and i == self.ce_loc[-1] + 1 and len(del_pre_token) >= 5:
                #     print("222")
                #     dd = torch.cat(del_pre_token, dim=1)
                #     num, count = torch.unique(dd, return_counts=True)
                #     num = num[count >= 5]
                #     index = (global_index_s.view(1, -1) == num.view(-1, 1)).any(dim=0)
                #
                #     global_index_s_del = global_index_s[:, index]
                #     global_index_s = global_index_s[:, ~index]
                #     index = F.pad(index, (64, 0), value=False)
                #     x_rgb = x_rgb[0, ~index]
                #     x_rgb = x_rgb.reshape(1, x_rgb.shape[0], x_rgb.shape[1])
                #     x_tir = x_tir[0, ~index]
                #     x_tir = x_tir.reshape(1, x_tir.shape[0], x_tir.shape[1])
                x_rgb, global_index_t, global_index_s, removed_index_s, attn = \
                    blk(x_rgb, global_index_t, global_index_s, mask_x, ce_template_mask, ce_keep_rate,
                        is_fusion=False,
                        mask_redundant=mask_redundant,
                        mask_redundant_single_mode=mask_redundant_single_mode)
                x_tir, global_index_t, global_index_s, removed_index_s, attn = \
                    blk(x_tir, global_index_t, global_index_s, mask_x, ce_template_mask, ce_keep_rate,
                        is_fusion=False,
                        mask_redundant=mask_redundant,
                        mask_redundant_single_mode=mask_redundant_single_mode)

        lens_x_new = global_index_s.shape[1]
        lens_z_new = global_index_t.shape[1]
        x_rgb = self.norm(x_rgb)
        z_rgb = x_rgb[:, :lens_z_new]
        x_rgb = x_rgb[:, lens_z_new:]

        x_tir = self.norm(x_tir)
        z_tir = x_tir[:, :lens_z_new]
        x_tir = x_tir[:, lens_z_new:]
        removed_indexes = None
        removed_indexes_all_ = []
        if removed_indexes_s and removed_indexes_s[0] is not None:
            # print('111')
            removed_indexes_all = []
            for i in range(B):
                removed_indexes_i = []
                for j in range(removed_indexes_s.__len__()):
                    removed_indexes_i.append(removed_indexes_s[j][i].view(1, -1))
                    removed_indexes = removed_indexes_i
                removed_indexes_cat_i = torch.cat(removed_indexes_i, dim=1)
                removed_indexes_all_.append(removed_indexes_cat_i)
                if global_index_s_del is not None:
                    removed_indexes_all.append(torch.cat([removed_indexes_cat_i, global_index_s_del], dim=1))
                else:
                    removed_indexes_all.append(removed_indexes_cat_i)
            # removed_indexes_cat = torch.cat(removed_indexes_s, dim=1)

            pruned_lens_x = lens_x - lens_x_new

            pad_x_rgb = torch.zeros([B, pruned_lens_x, x_rgb.shape[2]], device=x_rgb.device)
            x_rgb = torch.cat([x_rgb, pad_x_rgb], dim=1)
            pad_x_tir = torch.zeros([B, pruned_lens_x, x_tir.shape[2]], device=x_tir.device)
            x_tir = torch.cat([x_tir, pad_x_tir], dim=1)
            x_len_pruned = x_rgb.shape[1]
            index_all = torch.zeros(B, lens_x, device=x_rgb.device)
            global_pad_256 = (global_index_s == 256).sum(dim=1)
            for i in range(B):
                pruned_lens_x_i = removed_indexes_all[i].shape[1]
                x_rgb[i, x_len_pruned - pruned_lens_x_i:] = 0
                x_tir[i, x_len_pruned - pruned_lens_x_i:] = 0
                index_all[i, :] = torch.cat(
                    [global_index_s[i, :(lens_x_new - global_pad_256[i])], removed_indexes_all[i][0, :]])
            # index_all = torch.cat([global_index_s, removed_indexes_cat], dim=1)
            # recover original token order
            C = x_rgb.shape[-1]
            x_rgb = torch.zeros_like(x_rgb).scatter_(dim=1,
                                                     index=index_all.unsqueeze(-1).expand(B, -1, C).to(torch.int64),
                                                     src=x_rgb)
            x_tir = torch.zeros_like(x_tir).scatter_(dim=1,
                                                     index=index_all.unsqueeze(-1).expand(B, -1, C).to(torch.int64),
                                                     src=x_tir)

        x_rgb = recover_tokens(x_rgb, lens_z_new, lens_x, mode=self.cat_mode)
        x_tir = recover_tokens(x_tir, lens_z_new, lens_x, mode=self.cat_mode)

        # re-concatenate with the template, which may be further used by other modules
        x_rgb = torch.cat([z_rgb, x_rgb], dim=1)
        x_tir = torch.cat([z_tir, x_tir], dim=1)

        if del_pre_token is not None and B == 1:
            if len(del_pre_token) < 20:
                del_pre_token.append(removed_indexes_all_[0])
            else:
                del (del_pre_token[0])
                del_pre_token.append(removed_indexes_all_[0])

        if global_index_s_del is not None:
            removed_indexes.append(global_index_s_del)

        aux_dict_rgb = {
            "attn": None,
            "removed_indexes_s": removed_indexes,  # used for visualization
        }

        aux_dict_tir = {
            "attn": None,
            "removed_indexes_s": removed_indexes,  # used for visualization
        }

        return [x_rgb, x_tir], [aux_dict_rgb, aux_dict_tir], del_pre_token

    def forward(self, z, x,
                ce_template_mask=None,
                ce_keep_rate=None,
                tnc_keep_rate=None,
                return_last_attn=False,
                del_pre_token=None):

        x, aux_dict, del_pre_token = self.forward_features(z, x, ce_template_mask=ce_template_mask,
                                                           ce_keep_rate=ce_keep_rate,
                                                           del_pre_token=del_pre_token)
        return x, aux_dict, del_pre_token


def _create_vision_transformer(pretrained=False, **kwargs):
    model = VisionTransformerCE(**kwargs)

    if pretrained:
        if 'npz' in pretrained:
            model.load_pretrained(pretrained, prefix='')
        else:
            checkpoint = torch.load(pretrained, map_location="cpu")
            try:
                missing_keys, unexpected_keys = model.load_state_dict(checkpoint["net"], strict=False)
            except:
                missing_keys, unexpected_keys = model.load_state_dict(checkpoint["model"], strict=False)
            print('Load pretrained model from: ' + pretrained)

    return model


def vit_base_patch16_224_ce(pretrained=False, **kwargs):
    """ ViT-Base model (ViT-B/16) from original paper (https://arxiv.org/abs/2010.11929).
    """
    model_kwargs = dict(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer(pretrained=pretrained, **model_kwargs)
    return model


def vit_large_patch16_224_ce(pretrained=False, **kwargs):
    """ ViT-Large model (ViT-L/16) from original paper (https://arxiv.org/abs/2010.11929).
    """
    model_kwargs = dict(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, **kwargs)
    model = _create_vision_transformer(pretrained=pretrained, **model_kwargs)
    return model
