# -*- coding: utf-8 -*-
import numpy as np
import torch
from medpy import metric
from scipy.ndimage import zoom


def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    if pred.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        return dice, hd95
    else:
        return 0, 0


# def test_single_volume(image, label, net, classes, patch_size=[256, 256]):
#     # 处理输入数据的维度
#     image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
#
#     # 检查维度并打印，以便调试
#     # print(f"Image shape after squeeze: {image.shape}")
#
#     # 确保我们有正确的维度格式
#     if len(image.shape) == 3:  # 如果是 [C, H, W]
#         image = image[0]  # 取单个通道 - 现在是 [H, W]
#
#     # 现在处理2D图像
#     x, y = image.shape[0], image.shape[1]
#     image_resized = zoom(image, (patch_size[0] / x, patch_size[1] / y), order=0)
#
#     # 转换为PyTorch张量并添加批次和通道维度
#     input_tensor = torch.from_numpy(image_resized).unsqueeze(0).unsqueeze(0).float().cuda()
#
#     # 模型预测
#     net.eval()
#     with torch.no_grad():
#         out = torch.argmax(torch.softmax(
#             net(input_tensor), dim=1), dim=1).squeeze(0)
#         out = out.cpu().detach().numpy()
#         prediction = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
#
#     # 计算各类别指标
#     metric_list = []
#     for i in range(1, classes):
#         metric_list.append(calculate_metric_percase(
#             prediction == i, label == i))
#     return metric_list
#
#
# def test_single_volume_ds(image, label, net, classes, patch_size=[256, 256]):
#     # 处理输入数据的维度
#     image, label = image.squeeze(0).cpu().detach().numpy(), label.squeeze(0).cpu().detach().numpy()
#
#     # 检查维度并打印，以便调试
#     # print(f"Image shape after squeeze: {image.shape}")
#
#     # 确保我们有正确的维度格式
#     if len(image.shape) == 3:  # 如果是 [C, H, W]
#         image = image[0]  # 取单个通道 - 现在是 [H, W]
#
#     # 现在处理2D图像
#     x, y = image.shape[0], image.shape[1]
#     image_resized = zoom(image, (patch_size[0] / x, patch_size[1] / y), order=0)
#
#     # 转换为PyTorch张量并添加批次和通道维度
#     input_tensor = torch.from_numpy(image_resized).unsqueeze(0).unsqueeze(0).float().cuda()
#
#     # 模型预测
#     net.eval()
#     with torch.no_grad():
#         output_main, _, _, _ = net(input_tensor)
#         out = torch.argmax(torch.softmax(
#             output_main, dim=1), dim=1).squeeze(0)
#         out = out.cpu().detach().numpy()
#         prediction = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
#
#     # 计算各类别指标
#     metric_list = []
#     for i in range(1, classes):
#         metric_list.append(calculate_metric_percase(
#             prediction == i, label == i))
#     return metric_list


def test_single_volume(image, label, net, classes, patch_size=[256, 256]):
    image, label = image.squeeze(0).cpu().detach(
    ).numpy(), label.squeeze(0).cpu().detach().numpy()
    prediction = np.zeros_like(label)
    for ind in range(image.shape[0]):
        slice = image[ind, :, :]
        x, y = slice.shape[0], slice.shape[1]
        slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=0)
        input = torch.from_numpy(slice).unsqueeze(
            0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            out = torch.argmax(torch.softmax(
                net(input), dim=1), dim=1).squeeze(0)
            out = out.cpu().detach().numpy()
            pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
            prediction[ind] = pred
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(
            prediction == i, label == i))
    return metric_list


def test_single_volume_ds(image, label, net, classes, patch_size=[256, 256]):
    image, label = image.squeeze(0).cpu().detach(
    ).numpy(), label.squeeze(0).cpu().detach().numpy()
    prediction = np.zeros_like(label)
    for ind in range(image.shape[0]):
        slice = image[ind, :, :]
        x, y = slice.shape[0], slice.shape[1]
        slice = zoom(slice, (patch_size[0] / x, patch_size[1] / y), order=0)
        input = torch.from_numpy(slice).unsqueeze(
            0).unsqueeze(0).float().cuda()
        net.eval()
        with torch.no_grad():
            output_main, _, _, _ = net(input)
            out = torch.argmax(torch.softmax(
                output_main, dim=1), dim=1).squeeze(0)
            out = out.cpu().detach().numpy()
            pred = zoom(out, (x / patch_size[0], y / patch_size[1]), order=0)
            prediction[ind] = pred
    metric_list = []
    for i in range(1, classes):
        metric_list.append(calculate_metric_percase(
            prediction == i, label == i))
    return metric_list
