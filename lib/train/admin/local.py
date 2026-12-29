import os


class EnvironmentSettings:
    """Path settings for training. Modify the paths below for your environment."""

    def __init__(self):
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../'))

        self.workspace_dir = project_root
        self.tensorboard_dir = os.path.join(project_root, 'tensorboard/')
        self.pretrained_networks = os.path.join(project_root, 'pretrained_networks/')

        data_dir = '/path/to/RGBTDatasets/'
        self.lasher_dir = os.path.join(data_dir, 'LasHeR/')
        self.LasHeR_dir = self.lasher_dir
        self.lasher_trainingset_dir = self.lasher_dir
        self.lasher_testingset_dir = self.lasher_dir
        self.rgbt234_dir = os.path.join(data_dir, 'RGBT234/')
        self.rgbt210_dir = os.path.join(data_dir, 'RGBT210/')
        self.gtot_dir = os.path.join(data_dir, 'GTOT/')

        self.lasot_dir = ''
        self.got10k_dir = ''
        self.got10k_val_dir = ''
        self.trackingnet_dir = ''
        self.coco_dir = ''
        self.lvis_dir = ''
        self.sbd_dir = ''
        self.imagenet_dir = ''
        self.imagenetdet_dir = ''
        self.ecssd_dir = ''
        self.hkuis_dir = ''
        self.msra10k_dir = ''
        self.davis_dir = ''
        self.youtubevos_dir = ''
