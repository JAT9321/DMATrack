import numpy as np
from lib.test.evaluation.data import Sequence, Sequence_RGBT, BaseDataset, SequenceList
from lib.test.utils.load_text import load_text
import os


class RGBT234Dataset(BaseDataset):
    # RGBt234 dataset
    def __init__(self):
        super().__init__()
        self.base_path = self.env_settings.rgbt234_path
        # print(self.base_path)
        self.sequence_list = self._get_sequence_list()

    def get_sequence_list(self):
        return SequenceList([self._construct_sequence(s) for s in self.sequence_list])

    def _construct_sequence(self, sequence_info):
        sequence_path = sequence_info['path']
        anno_path = sequence_info['anno_path']
        ground_truth_rect = load_text(str(anno_path), delimiter=['', '\t', ','], dtype=np.float64)
        img_list_v = sorted([p for p in os.listdir(os.path.join(sequence_path, 'visible')) if
                             os.path.splitext(p)[1] in ['.jpg', '.png', '.bmp']])
        frames_v = [os.path.join(sequence_path, 'visible', img) for img in img_list_v]

        img_list_i = sorted([p for p in os.listdir(os.path.join(sequence_path, 'infrared')) if
                             os.path.splitext(p)[1] in ['.jpg', '.png', '.bmp']])
        frames_i = [os.path.join(sequence_path, 'infrared', img) for img in img_list_i]
        # Convert gt
        if ground_truth_rect.shape[1] > 4:
            gt_x_all = ground_truth_rect[:, [0, 2, 4, 6]]
            gt_y_all = ground_truth_rect[:, [1, 3, 5, 7]]

            x1 = np.amin(gt_x_all, 1).reshape(-1, 1)
            y1 = np.amin(gt_y_all, 1).reshape(-1, 1)
            x2 = np.amax(gt_x_all, 1).reshape(-1, 1)
            y2 = np.amax(gt_y_all, 1).reshape(-1, 1)

            ground_truth_rect = np.concatenate((x1, y1, x2 - x1, y2 - y1), 1)
        return Sequence_RGBT(sequence_info['name'], frames_v, frames_i, 'rgbt234', ground_truth_rect)

    def __len__(self):
        return len(self.sequence_info_list)

    def _get_sequence_list(self):
        sequence_list = [
            'mancross1',
            'baketballwaliking',
            'car',
            'kite2',
            'manonelecbike',
            'walkingtogether',
            'child1',
            'walking41',
            'baby',
            'threeman2',
            'threepeople',
            'elecbikewithhat',
            'boundaryandfast',
            'elecbike2',
            'threewoman2',
            'walkingmantiny',

            'glass2',
            'cycle1',
            'cycle2',
            'cycle3',
            'cycle4',  # yes
            'cycle5',
            'dog1',
            'blackwoman',
            'car3',
            'car4',
            'man2',
            'car10',

            'manypeople1',
            'manypeople2',
            'orangeman1',
            'single1',
            'single3',

            'tricycle1',
            'twoman2',
            'twowoman1',
            'whiteman1',
            'woman1',
            'woman2',
            'woman3',
            'afterrain',
            'aftertree',
            'baginhand',

            'balancebike',
            'basketball2',
            'bicyclecity',
            'bike',
            'bikeman',
            'bikemove1',
            'biketwo',
            'bluebike',
            'blueCar',
            'bus6',
            'call',
            'car20',
            'car37',
            'car41',
            'car66',
            'caraftertree',
            'carLight',
            'carnotfar',
            'carnotmove',
            'carred',
            'child',
            'child3',
            'child4',
            'children2',
            'children3',
            'children4',
            'crossroad',
            'crouch',
            'diamond',
            'dog',
            'dog10',
            'dog11',
            'elecbike',
            'elecbike3',
            'elecbike10',
            'elecbikechange2',
            'elecbikeinfrontcar',
            'elecbikewithlight',
            'elecbikewithlight1',
            'face1',
            'floor-1',
            'flower1',
            'flower2',
            'fog',
            'fog6',
            'glass',
            'graycar2',
            'green',
            'greentruck',
            'greyman',
            'greywoman',
            'guidepost',
            'hotglass',
            'hotkettle',
            'inglassandmobile',
            'jump',
            'kettle',

            'kite4',
            'luggage',
            'man3',
            'man4',
            'man5',
            'man7',
            'man8',
            'man9',
            'man22',
            'man23',
            'man24',
            'man26',
            'man28',
            'man29',
            'man45',
            'man55',
            'man68',
            'man69',
            'man88',
            'manafterrain',
            'mancross',
            'mancrossandup',
            'mandrivecar',
            'manfaraway',
            'maninblack',
            'maninglass',
            'maningreen2',
            'maninred',
            'manlight',
            'manoccpart',
            'manonboundary',

            'manontricycle',
            'manout2',
            'manup',
            'manwithbag',
            'manwithbag4',
            'manwithbasketball',
            'manwithluggage',
            'manwithumbrella',
            'manypeople',
            'mobile',
            'night2',
            'nightcar',
            'nightrun',
            'nightthreepeople',
            'notmove',
            'oldman',
            'oldman2',
            'oldwoman',
            'people',
            'people1',
            'people3',
            'playsoccer',
            'push',
            'rainingwaliking',
            'raningcar',
            'redbag',
            'redcar',
            'redcar2',
            'redmanchange',
            'rmo',
            'run',
            'run1',
            'run2',
            'scooter',
            'shake',
            'shoeslight',
            'soccer',
            'soccer2',
            'soccerinhand',
            'straw',
            'stroller',
            'supbus',
            'supbus2',
            'takeout',
            'tallman',
            'threeman',
            'together',
            'toy1',
            'toy3',
            'toy4',
            'tree2',
            'tree3',
            'tree5',
            'trees',
            'tricycle',
            'tricycle2',
            'tricycle6',
            'tricycle9',
            'tricyclefaraway',
            'tricycletwo',
            'twoelecbike',
            'twoelecbike1',
            'twoman',
            'twoman1',
            'twoperson',
            'twowoman',
            'walking40',

            'walkingman',
            'walkingman1',
            'walkingman12',
            'walkingman20',
            'walkingman41',
            'walkingnight',

            'walkingtogether1',
            'walkingtogetherright',
            'walkingwithbag1',
            'walkingwithbag2',
            'walkingwoman',
            'whitebag',
            'whitecar',
            'whitecar3',
            'whitecar4',
            'whitecarafterrain',
            'whitesuv',
            'woamn46',
            'woamnwithbike',
            'woman',
            'woman4',
            'woman6',
            'woman48',
            'woman89',
            'woman96',
            'woman99',
            'woman100',
            'womancross',
            'womanfaraway',
            'womaninblackwithbike',
            'womanleft',
            'womanpink',
            'womanred',
            'womanrun',
            'womanwithbag6',
            'yellowcar']

        sequence_info_list = []
        for i in range(len(sequence_list)):
            sequence_info = {}
            sequence_info["name"] = sequence_list[i]
            sequence_info["path"] = self.base_path + sequence_info["name"]
            # sequence_info["startFrame"] = int('1')
            # print(end_frame[i])
            # sequence_info["endFrame"] = end_frame[i]

            # sequence_info["nz"] = int('6')
            # sequence_info["ext"] = 'jpg'
            sequence_info["anno_path"] = sequence_info["path"] + '/init.txt'
            # sequence_info["object_class"] = 'person'
            sequence_info_list.append(sequence_info)
        return sequence_info_list
