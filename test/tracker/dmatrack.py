import math

from lib.models.dmatrack import build_dmatrack
from lib.test.tracker.basetracker import BaseTracker
import torch

from lib.test.tracker.vis_utils import gen_visualization
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
# for debug
import cv2
import os

from lib.test.tracker.data_utils import Preprocessor
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond


class DMATrack(BaseTracker):
    def __init__(self, params, dataset_name):
        super(DMATrack, self).__init__(params)
        network = build_dmatrack(params.cfg, training=False)
        pre_mlp = ["backbone.blocks.3.pre_mlp.fc1.weight", "backbone.blocks.3.pre_mlp.fc1.bias",
                   "backbone.blocks.3.pre_mlp.fc2.weight", "backbone.blocks.3.pre_mlp.fc2.bias"]
        net_parm = torch.load(self.params.checkpoint, map_location='cpu')['net']
        for pre_mlp_name in pre_mlp:
            if pre_mlp_name in net_parm.keys():
                net_parm.pop(pre_mlp_name)
        network.load_state_dict(net_parm, strict=True)
        print('test dmatrack:{}'.format(self.params.checkpoint))
        self.cfg = params.cfg
        self.network = network.cuda()
        self.network.eval()
        self.preprocessor = Preprocessor()
        self.state = None

        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        # motion constrain
        self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).cuda()

        # for debug
        params.debug = False
        self.debug = params.debug
        self.use_visdom = params.debug
        self.frame_id = 0
        if self.debug:
            if not self.use_visdom:
                self.save_dir = "debug"
                if not os.path.exists(self.save_dir):
                    os.makedirs(self.save_dir)
            else:
                # self.add_hook()
                self._init_visdom(None, 1)
        # for save boxes from all queries
        self.save_all_boxes = params.save_all_boxes
        self.z_dict1 = {}

    def initialize(self, image_v, image_i, info: dict):

        # t1 = image_v
        # t1 = cv2.cvtColor(t1, cv2.COLOR_RGB2BGR)
        # bbox1 = info['init_bbox']
        # x, y, w, h = bbox1
        # t1 = cv2.rectangle(t1, (int(x), int(y)), (int(x + w), int(y + h)), color=(0, 0, 255), thickness=2)
        # new_t1 = cv2.cvtColor(t1, cv2.COLOR_BGR2RGB)
        # image_v = new_t1
        #
        # t1 = image_i
        # t1 = cv2.cvtColor(t1, cv2.COLOR_RGB2BGR)
        # bbox1 = info['init_bbox']
        # x, y, w, h = bbox1
        # t1 = cv2.rectangle(t1, (int(x), int(y)), (int(x + w), int(y + h)), color=(0, 0, 255), thickness=2)
        # new_t1 = cv2.cvtColor(t1, cv2.COLOR_BGR2RGB)
        # image_i = new_t1

        # forward the template once
        z_patch_arr_rgb, resize_factor_rgb, z_amask_arr_rgb = sample_target(image_v, info['init_bbox'],
                                                                            self.params.template_factor,
                                                                            output_sz=self.params.template_size)

        z_patch_arr_tir, resize_factor_tir, z_amask_arr_tir = sample_target(image_i, info['init_bbox'],
                                                                            self.params.template_factor,
                                                                            output_sz=self.params.template_size)

        self.z_patch_arr_rgb = z_patch_arr_rgb
        self.z_patch_arr_tir = z_patch_arr_tir

        template_rgb = self.preprocessor.process(z_patch_arr_rgb, z_amask_arr_rgb)
        template_tir = self.preprocessor.process(z_patch_arr_tir, z_amask_arr_tir)
        with torch.no_grad():
            self.z_dict1_rgb = template_rgb
            self.z_dict1_tir = template_tir
            self.z_dict = [self.z_dict1_rgb, self.z_dict1_tir]
        self.box_mask_z = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            template_bbox_rgb = self.transform_bbox_to_crop(info['init_bbox'], resize_factor_rgb,
                                                            template_rgb.tensors.device).squeeze(1)
            self.box_mask_z_rgb = generate_mask_cond(self.cfg, 1, template_rgb.tensors.device, template_bbox_rgb)

            template_bbox_tir = self.transform_bbox_to_crop(info['init_bbox'], resize_factor_tir,
                                                            template_tir.tensors.device).squeeze(1)
            self.box_mask_z_tir = generate_mask_cond(self.cfg, 1, template_tir.tensors.device, template_bbox_tir)

            self.box_mask_z = [self.box_mask_z_rgb, self.box_mask_z_tir]
            self.box_mask_z = self.box_mask_z[0]
        # save states
        self.state = info['init_bbox']
        self.frame_id = 0
        if self.save_all_boxes:
            '''save all predicted boxes'''
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    def track(self, image_v, image_i, info: dict = None, seq_name=None, del_pre_token=None):
        H, W, _ = image_v.shape
        self.frame_id += 1
        x_patch_arr_rgb, resize_factor_rgb, x_amask_arr_rgb = sample_target(image_v, self.state,
                                                                            self.params.search_factor,
                                                                            output_sz=self.params.search_size)  # (x1, y1, w, h)
        x_patch_arr_tir, resize_factor_tir, x_amask_arr_tir = sample_target(image_i, self.state,
                                                                            self.params.search_factor,
                                                                            output_sz=self.params.search_size)  # (x1, y1, w, h)

        search_rgb = self.preprocessor.process(x_patch_arr_rgb, x_amask_arr_rgb)
        search_tir = self.preprocessor.process(x_patch_arr_tir, x_amask_arr_tir)

        with torch.no_grad():
            x_dict_rgb = search_rgb
            x_dict_tir = search_tir

            x_dict = [x_dict_rgb, x_dict_tir]
            # merge the template and the search
            # run the transformer
            # out_dict = self.network.forward(
            #     template=self.z_dict1.tensors, search=x_dict.tensors, ce_template_mask=self.box_mask_z)
            out_dict = self.network.forward(
                template=[self.z_dict[0].tensors, self.z_dict[1].tensors],
                search=[x_dict[0].tensors, x_dict[1].tensors], ce_template_mask=self.box_mask_z,
                del_pre_token=del_pre_token
            )

        # add hann windows
        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        pred_boxes = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'])
        pred_boxes = pred_boxes.view(-1, 4)
        # Baseline: Take the mean of all pred boxes as the final result
        pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor_rgb).tolist()  # (cx, cy, w, h) [0,1]
        # get the final box result
        self.state = clip_box(self.map_box_back(pred_box, resize_factor_rgb), H, W, margin=10)

        # for debug
        if self.debug:
            if not self.use_visdom:
                x1, y1, w, h = self.state
                image_BGR = cv2.cvtColor(image_v, cv2.COLOR_RGB2BGR)
                cv2.rectangle(image_BGR, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color=(0, 0, 255), thickness=2)
                save_path = os.path.join(self.save_dir, "%04d.jpg" % self.frame_id)
                cv2.imwrite(save_path, image_BGR)
            else:
                self.visdom.register((image_v, info['gt_bbox'].tolist(), self.state), 'Tracking', 1, 'Tracking_rgb')
                self.visdom.register((image_i, info['gt_bbox'].tolist(), self.state), 'Tracking', 1, 'Tracking_tir')

                self.visdom.register(torch.from_numpy(x_patch_arr_rgb).permute(2, 0, 1), 'image', 1,
                                     'search_region_rgb')
                self.visdom.register(torch.from_numpy(self.z_patch_arr_rgb).permute(2, 0, 1), 'image', 1,
                                     'template_rgb')
                self.visdom.register(torch.from_numpy(x_patch_arr_tir).permute(2, 0, 1), 'image', 1,
                                     'search_region_tir')
                self.visdom.register(torch.from_numpy(self.z_patch_arr_tir).permute(2, 0, 1), 'image', 1,
                                     'template_tir')
                self.visdom.register(pred_score_map.view(self.feat_sz, self.feat_sz), 'heatmap', 1, 'score_map')
                self.visdom.register((pred_score_map * self.output_window).view(self.feat_sz, self.feat_sz), 'heatmap',
                                     1, 'score_map_hann')

                if 'removed_indexes_s' in out_dict['rm'][0] and out_dict['rm'][0]['removed_indexes_s']:
                    removed_indexes_s_v = out_dict['rm'][0]['removed_indexes_s']
                    removed_indexes_s_v = [removed_indexes_s_i.cpu().numpy() for removed_indexes_s_i in
                                           removed_indexes_s_v]
                    removed_indexes_s_t = out_dict['rm'][1]['removed_indexes_s']
                    removed_indexes_s_t = [removed_indexes_s_i.cpu().numpy() for removed_indexes_s_i in
                                           removed_indexes_s_t]
                    masked_search = gen_visualization(x_patch_arr_rgb, removed_indexes_s_v, x_patch_arr_tir,
                                                      removed_indexes_s_t,
                                                      seq_name=seq_name)
                    self.visdom.register(torch.from_numpy(masked_search[0]).permute(2, 0, 1), 'image', 1,
                                         'masked_search_rgb')
                    self.visdom.register(torch.from_numpy(masked_search[1]).permute(2, 0, 1), 'image', 1,
                                         'masked_search_tir')

                while self.pause_mode:
                    if self.step:
                        self.step = False
                        break
        del_token_v_t = None
        # if 'removed_indexes_s' in out_dict['rm'][0] and out_dict['rm'][0]['removed_indexes_s']:
        #     removed_indexes_s_v = out_dict['rm'][0]['removed_indexes_s']
        #     removed_indexes_s_v = [removed_indexes_s_i.cpu().numpy() for removed_indexes_s_i in removed_indexes_s_v]
        #     removed_indexes_s_t = out_dict['rm'][1]['removed_indexes_s']
        #     removed_indexes_s_t = [removed_indexes_s_i.cpu().numpy() for removed_indexes_s_i in removed_indexes_s_t]
        #     del_token_v_t = gen_visualization(x_patch_arr_rgb, removed_indexes_s_v, x_patch_arr_tir,
        #                                       removed_indexes_s_t,
        #                                       seq_name=seq_name)

        # masked_search = gen_visualization(x_patch_arr_tir, removed_indexes_s_v, is_rgb=False,
        #                                   seq_name=seq_name)

        if self.save_all_boxes:
            '''save all predictions'''
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor_rgb,
                                                resize_factor_rgb)
            all_boxes_save = all_boxes.view(-1).tolist()  # (4N, )
            return {"target_bbox": self.state,
                    "all_boxes": all_boxes_save}
        else:
            return {"target_bbox": self.state, "del_token_v_t": del_token_v_t,
                    "del_pre_token": out_dict['del_pre_token']}

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1)  # (N,4) --> (N,)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)

    def add_hook(self):
        conv_features, enc_attn_weights, dec_attn_weights = [], [], []

        for i in range(12):
            self.network.backbone.blocks[i].attn.register_forward_hook(
                # lambda self, input, output: enc_attn_weights.append(output[1])
                lambda self, input, output: enc_attn_weights.append(output[1])
            )

        self.enc_attn_weights = enc_attn_weights


def get_tracker_class():
    return DMATrack
