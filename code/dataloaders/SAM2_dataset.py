import torchvision.transforms.functional as F
import numpy as np
import random
import os
from PIL import Image
from torchvision.transforms import InterpolationMode
from torch.utils.data import Dataset
from torchvision import transforms
import imageio
from PIL import Image


class ToTensor(object):

    def __call__(self, data):
        image, label = data['image'], data['label']
        # print('image.shape' + str(F.to_tensor(image).shape))
        # print('label.sahpe' + str(F.to_tensor(label).squeeze(0).shape))
        return {'image': F.to_tensor(image), 'label': F.to_tensor(label).squeeze(0)}


class Resize(object):

    def __init__(self, size):
        self.size = size

    def __call__(self, data):
        image, label = data['image'], data['label']

        return {'image': F.resize(image, self.size),
                'label': F.resize(label, self.size, interpolation=InterpolationMode.BICUBIC)}


class RandomHorizontalFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data):
        image, label = data['image'], data['label']

        if random.random() < self.p:
            return {'image': F.hflip(image), 'label': F.hflip(label)}

        return {'image': image, 'label': label}


class RandomVerticalFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data):
        image, label = data['image'], data['label']

        if random.random() < self.p:
            return {'image': F.vflip(image), 'label': F.vflip(label)}

        return {'image': image, 'label': label}


class Normalize(object):
    def __init__(self, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        self.mean = mean
        self.std = std

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        image = F.normalize(image, self.mean, self.std)
        return {'image': image, 'label': label}


class FullDataset(Dataset):
    # 数据加载有问题，目前无法正常读取分割结果
    def __init__(self, image_root, gt_root, size, mode):
        self.images = [image_root + f for f in os.listdir(image_root) if
                       f.endswith('.jpg') or f.endswith('.png') or f.endswith('.tif')]
        self.gts = [gt_root + f for f in os.listdir(gt_root) if
                    f.endswith('.jpg') or f.endswith('.png') or f.endswith('.tif')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
        if mode == 'train':
            self.transform = transforms.Compose([
                Resize((size, size)),
                RandomHorizontalFlip(p=0.5),
                RandomVerticalFlip(p=0.5),
                ToTensor(),
                Normalize()
            ])
        else:
            self.transform = transforms.Compose([
                Resize((size, size)),
                ToTensor(),
                Normalize()
            ])

    def __getitem__(self, idx):
        if idx >= len(self.images) or idx >= len(self.gts):
            raise IndexError("Index out of range")
        image = self.rgb_loader(self.images[idx])
        label = self.binary_loader(self.gts[idx])
        data = {'image': image, 'label': label}
        data = self.transform(data)
        return data

    def __len__(self):
        return len(self.images)

    def rgb_loader(self, path):
        if path.endswith('.tif'):
            img = imageio.imread(path)
            return Image.fromarray(img)
        else:
            with open(path, 'rb') as f:
                img = Image.open(f)
                return img.convert('RGB')

    def binary_loader(self, path):
        if path.endswith('.tif'):
            img = imageio.imread(path)
            return Image.fromarray(img).convert('L')
        else:
            with open(path, 'rb') as f:
                img = Image.open(f)
                return img.convert('L')


class TestDataset:
    def __init__(self, image_root, gt_root, size):
        self.images = [image_root + f for f in os.listdir(image_root) if
                       f.endswith('.jpg') or f.endswith('.png') or f.endswith('.tif')]
        self.gts = [gt_root + f for f in os.listdir(gt_root) if
                    f.endswith('.jpg') or f.endswith('.png') or f.endswith('.tif')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
        self.transform = transforms.Compose([
            Resize((size, size)),  # 使用自定义Resize类处理字典
            ToTensor(),
            Normalize()
        ])
        self.gt_transform = transforms.ToTensor()
    #     self.size = len(self.images)
    #     self.index = 0
    #
    # def load_data(self):
    #     image = self.rgb_loader(self.images[self.index])
    #     image = self.transform(image) # .unsqueeze(0)
    #
    #     gt = self.binary_loader(self.gts[self.index])
    #     gt = np.array(gt)
    #
    #     name = self.images[self.index].split('/')[-1]
    #
    #     self.index += 1
    #     return image, gt, name
    def __len__(self):
        return len(self.images)  # 必须实现以返回数据总量

    def __getitem__(self, idx):
        image = self.rgb_loader(self.images[idx])
        # image = self.transform(image)
        gt = self.binary_loader(self.gts[idx])
        # gt = np.array(gt)
        # name = self.images[idx].split('/')[-1]
        data = {'image': image, 'label': gt}
        data = self.transform(data)
        return data  # 返回与DataLoader兼容的数据结构

    def rgb_loader(self, path):
        if path.endswith('.tif'):
            img = imageio.imread(path)
            return Image.fromarray(img)
        else:
            with open(path, 'rb') as f:
                img = Image.open(f)
                return img.convert('RGB')

    def binary_loader(self, path):
        if path.endswith('.tif'):
            img = imageio.imread(path)
            return Image.fromarray(img).convert('L')
        else:
            with open(path, 'rb') as f:
                img = Image.open(f)
                return img.convert('L')