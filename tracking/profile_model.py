import os
import sys

prj_path = os.path.join(os.path.dirname(__file__), '..')
if prj_path not in sys.path:
    sys.path.append(prj_path)

import argparse
import torch
from thop import profile
from thop.utils import clever_format
import time
import importlib


def parse_args():
    """
    args for profiling.
    """
    parser = argparse.ArgumentParser(description='Parse args for profiling')
    parser.add_argument('--script', type=str, default='dmatrack',
                        choices=['dmatrack'],
                        help='training script name')
    parser.add_argument('--config', type=str, default='vitb_256_mae_ce_32x4_ep300', help='yaml configure file name')
    args = parser.parse_args()

    return args


def evaluate_vit(model, template, search):
    '''Speed Test'''
    template_ = [template, template]
    search_ = [search, search]
    template, search = template_, search_

    box_mask_z = torch.zeros(1, 64, dtype=torch.bool)
    box_mask_z[0, 27] = True

    macs1, params1 = profile(model, inputs=(template, search, box_mask_z),
                             custom_ops=None, verbose=False)
    macs, params = clever_format([macs1, params1], "%.3f")
    print('overall macs is ', macs)
    print('overall params is ', params)

    T_w = 500
    T_t = 1000
    print("testing speed ...")
    torch.cuda.synchronize()
    with torch.no_grad():
        # warm up
        for i in range(T_w):
            _ = model(template, search, ce_template_mask=box_mask_z)
        start = time.time()
        for i in range(T_t):
            _ = model(template, search, ce_template_mask=box_mask_z)
        torch.cuda.synchronize()
        end = time.time()
        avg_lat = (end - start) / T_t
        print("The average overall latency is %.2f ms" % (avg_lat * 1000))
        print("FPS is %.2f fps" % (1. / avg_lat))


if __name__ == "__main__":
    device = "cuda:0"
    torch.cuda.set_device(device)

    args = parse_args()
    '''update cfg'''
    prj_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    yaml_fname = os.path.join(prj_dir, 'experiments/%s/%s.yaml' % (args.script, args.config))
    config_module = importlib.import_module('lib.config.%s.config' % args.script)
    cfg = config_module.cfg
    config_module.update_config_from_file(yaml_fname)

    '''set some values'''
    bs = 1
    z_sz = cfg.TEST.TEMPLATE_SIZE
    x_sz = cfg.TEST.SEARCH_SIZE

    model_module = importlib.import_module('lib.models')
    model = model_module.build_dmatrack(cfg, training=False)
    model = model.to(device)

    # get the template and search
    template = torch.randn(bs, 3, z_sz, z_sz).to(device)
    search = torch.randn(bs, 3, x_sz, x_sz).to(device)

    evaluate_vit(model, template, search)
