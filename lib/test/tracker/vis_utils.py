import random

import numpy as np
import matplotlib.pyplot as plt

count = 0


############## used for visulize eliminated tokens #################
def get_keep_indices(decisions):
    keep_indices = []
    for i in range(3):
        if i == 0:
            keep_indices.append(decisions[i])
        else:
            keep_indices.append(keep_indices[-1][decisions[i]])
    return keep_indices


def gen_masked_tokens(tokens, indices, alpha=0.2):
    # indices = [i for i in range(196) if i not in indices]
    indices = indices[0].astype(int)
    tokens = tokens.copy()
    tokens[indices] = alpha * tokens[indices] + (1 - alpha) * 255
    return tokens


def recover_image(tokens, H, W, Hp, Wp, patch_size):
    # image: (C, 196, 16, 16)
    image = tokens.reshape(Hp, Wp, patch_size, patch_size, 3).swapaxes(1, 2).reshape(H, W, 3)
    return image


def pad_img(img):
    height, width, channels = img.shape
    im_bg = np.ones((height, width + 8, channels)) * 255
    im_bg[0:height, 0:width, :] = img
    return im_bg


def gen_visualization(image_v, mask_indices_v, image_t, mask_indices_t, patch_size=16, is_rgb=True, seq_name=None):
    # image [224, 224, 3]
    # mask_indices, list of masked token indices

    # mask mask_indices need to cat
    # mask_indices = mask_indices[::-1]
    # num_stages = len(mask_indices)
    # for i in range(1, num_stages):
    #     mask_indices[i] = np.concatenate([mask_indices[i-1], mask_indices[i]], axis=1)
    #
    # # keep_indices = get_keep_indices(decisions)
    # image = np.asarray(image)
    # H, W, C = image.shape
    # Hp, Wp = H // patch_size, W // patch_size
    # image_tokens = image.reshape(Hp, patch_size, Wp, patch_size, 3).swapaxes(1, 2).reshape(Hp * Wp, patch_size, patch_size, 3)
    #
    # stages = [
    #     recover_image(gen_masked_tokens(image_tokens, mask_indices[i]), H, W, Hp, Wp, patch_size)
    #     for i in range(num_stages)
    # ]
    # imgs = [image] + stages
    # imgs = [pad_img(img) for img in imgs]
    # viz = np.concatenate(imgs, axis=1)
    # return viz
    num_stages_v = len(mask_indices_v)
    count_remove_v = mask_indices_v[0].shape[1]
    for i in range(1, num_stages_v):
        count_remove_v += mask_indices_v[i].shape[1]
        mask_indices_v[i] = np.concatenate([mask_indices_v[i - 1], mask_indices_v[i]], axis=1)

    num_stages_t = len(mask_indices_t)
    count_remove_t = mask_indices_t[0].shape[1]
    for i in range(1, num_stages_t):
        count_remove_t += mask_indices_t[i].shape[1]
        mask_indices_t[i] = np.concatenate([mask_indices_t[i - 1], mask_indices_t[i]], axis=1)

    image_v = np.asarray(image_v)
    H, W, C = image_v.shape
    Hp, Wp = H // patch_size, W // patch_size
    image_tokens = image_v.reshape(Hp, patch_size, Wp, patch_size, 3).swapaxes(1, 2).reshape(Hp * Wp, patch_size,
                                                                                             patch_size, 3)
    stages = [
        recover_image(gen_masked_tokens(image_tokens, mask_indices_v[i]), H, W, Hp, Wp, patch_size)
        for i in range(num_stages_v)
    ]
    imgs_v = [image_v] + stages

    # return viz

    image_t = np.asarray(image_t)
    H, W, C = image_t.shape
    Hp, Wp = H // patch_size, W // patch_size
    image_tokens = image_t.reshape(Hp, patch_size, Wp, patch_size, 3).swapaxes(1, 2).reshape(Hp * Wp, patch_size,
                                                                                             patch_size, 3)
    stages = [
        recover_image(gen_masked_tokens(image_tokens, mask_indices_t[i]), H, W, Hp, Wp, patch_size)
        for i in range(num_stages_t)
    ]
    imgs_t = [image_t] + stages

    # global count
    # plt.imshow(imgs_v[3])
    # plt.text(0.1, 0.1, str(count_remove_v))
    # plt.savefig(
    #     "/media/data3/zhaogaotian/DMATrackDeeq/IMAGE/DMA_{}_count{}_v.png".format(seq_name, count))
    # # plt.show()
    # plt.cla()
    # plt.imshow(imgs_t[3])
    # plt.text(0.1, 0.1, str(count_remove_t))
    # plt.savefig(
    #     "/media/data3/zhaogaotian/DMATrackDeeq/IMAGE/DMA_{}_count{}_i.png".format(seq_name, count))
    # # plt.show()
    # plt.cla()
    # # if count == 61:
    # count = count + 1

    imgs_v = [pad_img(img) for img in imgs_v]
    imgs_t = [pad_img(img) for img in imgs_t]
    viz_v = np.concatenate(imgs_v, axis=1)
    viz_t = np.concatenate(imgs_t, axis=1)

    return [viz_v, viz_t]

    # if abs(count_remove_v - count_remove_t) >= 20:
    #     # print(count_remove)
    #     # keep_indices = get_keep_indices(decisions)
    #     image_v = np.asarray(image_v)
    #     H, W, C = image_v.shape
    #     Hp, Wp = H // patch_size, W // patch_size
    #     image_tokens = image_v.reshape(Hp, patch_size, Wp, patch_size, 3).swapaxes(1, 2).reshape(Hp * Wp, patch_size,
    #                                                                                              patch_size, 3)
    #
    #     stages = [
    #         recover_image(gen_masked_tokens(image_tokens, mask_indices_v[i]), H, W, Hp, Wp, patch_size)
    #         for i in range(num_stages_v)
    #     ]
    #     imgs_v = [image_v] + stages
    #
    #     image_t = np.asarray(image_t)
    #     H, W, C = image_t.shape
    #     Hp, Wp = H // patch_size, W // patch_size
    #     image_tokens = image_t.reshape(Hp, patch_size, Wp, patch_size, 3).swapaxes(1, 2).reshape(Hp * Wp, patch_size,
    #                                                                                              patch_size, 3)
    #     stages = [
    #         recover_image(gen_masked_tokens(image_tokens, mask_indices_t[i]), H, W, Hp, Wp, patch_size)
    #         for i in range(num_stages_t)
    #     ]
    #     imgs_t = [image_t] + stages
    #     global count
    #     plt.imshow(imgs_v[3])
    #     plt.text(0.1, 0.1, str(count_remove_v))
    #     plt.savefig(
    #         "/media/data2/zhaogaotian/DMATrackATSRGBT/image/ats/ats_{}_count{}_v.png".format(seq_name, count))
    #     # plt.show()
    #     plt.cla()
    #     plt.imshow(imgs_t[3])
    #     plt.text(0.1, 0.1, str(count_remove_t))
    #     plt.savefig(
    #         "/media/data2/zhaogaotian/DMATrackATSRGBT/image/ats/ats_{}_count{}_i.png".format(seq_name, count))
    #     # plt.show()
    #     plt.cla()
    #     count = count + 1

    # global count
    #
    # if count % 100 == 0 or count % 101 == 0:
    #     plt.imshow(imgs[3])
    #     plt.text(0.1, 0.1, str(count_remove))
    #     plt.savefig(
    #         "/media/data2/zhaogaotian/DMATrackATSRGBT/image/ats_{}.png".format(seq_name))
    #     # plt.show()
    #     plt.cla()
    # count = count + 1
    #
    # imgs = [pad_img(img) for img in imgs]
    # viz = np.concatenate(imgs, axis=1)

    # return viz
    # return [count_remove_v, count_remove_t]  # if abs(count_remove_v - count_remove_t) >= 20 else [-1, -1]
