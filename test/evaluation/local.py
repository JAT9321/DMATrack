import os
from lib.test.evaluation.environment import EnvSettings


def local_env_settings():
    settings = EnvSettings()
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../'))

    settings.prj_dir = project_root
    settings.save_dir = os.path.join(project_root, 'output')
    settings.results_path = os.path.join(project_root, 'tracking_results/')
    settings.network_path = os.path.join(project_root, 'output/test/networks')
    settings.result_plot_path = os.path.join(project_root, 'output/test/result_plots')
    settings.segmentation_path = ''

    data_dir = '/path/to/RGBTDatasets/'
    settings.lasher_path = os.path.join(data_dir, 'LasHeR/')
    settings.lashertestingset_path = settings.lasher_path
    settings.rgbt234_path = os.path.join(data_dir, 'RGBT234/')
    settings.rgbt210_path = os.path.join(data_dir, 'RGBT210/')
    settings.gtot_path = os.path.join(data_dir, 'GTOT/')

    return settings
