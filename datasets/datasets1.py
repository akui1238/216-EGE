import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class DriveDataset(Dataset):
    def __init__(self, root: str, train: bool, transforms=None):
# "--data-path", default="DRIVE"
# train = True,
# transforms = get_transform(train=True, mean=mean, std=std))

        super(DriveDataset, self).__init__()
        data_root = os.path.join(root, "aug" if train else "test")
        assert os.path.exists(data_root), f"path '{data_root}' does not exists."
        self.transforms = transforms
        img_names = [i for i in os.listdir(os.path.join(data_root, "images")) if i.endswith(".tif")]
        self.img_list = [os.path.join(data_root, "images", i) for i in img_names]
        self.manual = [os.path.join(data_root, "1st_manual", i.split("_")[0] + "_manual1.gif")
                       for i in img_names]
        # check files
        for i in self.manual:
            if os.path.exists(i) is False:
                print(f"file {i} does not exists.")

    def __getitem__(self, idx):
        img = Image.open(self.img_list[idx]).convert('RGB')
        mask = Image.open(self.manual[idx]).convert('L')
        if self.transforms is not None:
            img, mask = self.transforms(img, mask)

        return img, mask

    def __len__(self):
        return len(self.img_list)


    @staticmethod
    def collate_fn(batch):
        images, targets = list(zip(*batch))
        batched_imgs = cat_list(images, fill_value=0)
        batched_targets = cat_list(targets, fill_value=255)
        return batched_imgs, batched_targets

'''
该函数是一个静态方法，
用于将一个批次的数据（包含图像和目标）进行整理，
将不同尺寸的图像和目标分别组合成统一形状的批次张量。
'''

def cat_list(images, fill_value=0):
    max_size = tuple(max(s) for s in zip(*[img.shape for img in images]))
    batch_shape = (len(images),) + max_size
    batched_imgs = images[0].new(*batch_shape).fill_(fill_value)
    for img, pad_img in zip(images, batched_imgs):
        pad_img[..., :img.shape[-2], :img.shape[-1]].copy_(img)
    return batched_imgs

'''
cat_list 函数能够将不同尺寸的图像组合成一个统一形状的批次张量，方便后续的深度学习处理。

'''

class Chasedb1Datasets:
    def __init__(self, root: str, train: bool, transforms=None):
        super().__init__()
        self.train = train  # 新增：保存 train 参数为实例属性

        data_root = os.path.join(root, "aug" if train else "test")
        assert os.path.exists(data_root), f"path '{data_root}' does not exists."
        self.transforms = transforms
        img_names = [i for i in os.listdir(os.path.join(data_root, "images")) if i.endswith(".jpg")]
        self.img_list = [os.path.join(data_root, "images", i) for i in img_names]
        self.manual = [os.path.join(data_root, "1st_label", i.split(".")[0] + "_1stHO.png")
                       for i in img_names]
        # check files
        for i in self.manual:
            if os.path.exists(i) is False:
                print(f"file {i} does not exists.")

    # def __getitem__(self, idx):
    #     img = Image.open(self.img_list[idx]).convert('RGB')
    #     manual = Image.open(self.manual[idx]).convert('L')
    #     if self.transforms is not None:
    #         img, manual = self.transforms(img, manual)
    #
    #     return img, manual
    #
    # def __len__(self):
    #     return len(self.img_list)

    def __getitem__(self, idx):
        img = Image.open(self.img_list[idx%(len(self.img_list))]).convert('RGB')
        # 值为0和255
        mask = Image.open(self.manual[idx%(len(self.img_list))]).convert('L')
        if self.transforms is not None:
            img, mask = self.transforms(img, mask)

        return img, mask

    def __len__(self):
        if self.train:
            return len(self.img_list)*5
        return len(self.img_list)*5



#      下面两个函数是图片弄成batch批次、 FCN里面讲了
#     @staticmethod
#     def collate_fn(batch):
#         images, targets, thicks, thins = list(zip(*batch))
#         batched_imgs = cat_list(images, fill_value=0)
#         batched_targets = cat_list(targets, fill_value=255)
#         return batched_imgs, batched_targets
    @staticmethod
    def collate_fn(batch):
        images, targets = list(zip(*batch))
        batched_imgs = cat_list(images, fill_value=0)
        batched_targets = cat_list(targets, fill_value=255)
        return batched_imgs, batched_targets


def cat_list(images, fill_value=0):
    max_size = tuple(max(s) for s in zip(*[img.shape for img in images]))
    batch_shape = (len(images),) + max_size
    batched_imgs = images[0].new(*batch_shape).fill_(fill_value)
    for img, pad_img in zip(images, batched_imgs):
        pad_img[..., :img.shape[-2], :img.shape[-1]].copy_(img)
    return batched_imgs


class STAREDataset(Dataset):
    def __init__(self, root: str, train: bool, transforms=None):
        super(STAREDataset, self).__init__()
        self.train = train  # 新增：保存 train 参数为实例属性

        data_root = os.path.join(root, "aug" if train else "test")
        assert os.path.exists(data_root), f"path '{data_root}' does not exists."
        self.transforms = transforms
        img_names = [i for i in os.listdir(os.path.join(data_root, "images1")) if i.endswith(".ppm")]
        self.img_list = [os.path.join(data_root, "images1", i) for i in img_names]
        self.manual = [os.path.join(data_root, "1st_labels_ah", i.split(".")[0] + ".ah.ppm")
                       for i in img_names]
        # check files
        for i in self.manual:
            if os.path.exists(i) is False:
                print(f"file {i} does not exists.")

    def __getitem__(self, idx):
        img = Image.open(self.img_list[idx%(len(self.img_list))]).convert('RGB')
        # 值为0和255
        mask = Image.open(self.manual[idx%(len(self.img_list))]).convert('L')
        if self.transforms is not None:
            img, mask = self.transforms(img, mask)

        return img, mask

    def __len__(self):
        if self.train:
            return len(self.img_list)
        return len(self.img_list)
        # return len(self.img_list) * 5


# 下面两个函数是图片弄成batch批次、 FCN里面讲了
#     @staticmethod
#     def collate_fn(batch):
#         images, targets = list(zip(*batch))
#         batched_imgs = cat_list(images, fill_value=0)
#         batched_targets = cat_list(targets, fill_value=255)
#         return batched_imgs, batched_targets
#
#
# def cat_list(images, fill_value=0):
#     max_size = tuple(max(s) for s in zip(*[img.shape for img in images]))
#     batch_shape = (len(images),) + max_size
#     batched_imgs = images[0].new(*batch_shape).fill_(fill_value)
#     for img, pad_img in zip(images, batched_imgs):
#         pad_img[..., :img.shape[-2], :img.shape[-1]].copy_(img)
#     return batched_imgs


class FIVESDataset(Dataset):
    def __init__(self, root: str, train: bool, transforms=None):
        super(FIVESDataset, self).__init__()
        self.train = train  # 新增：保存 train 参数为实例属性

        data_root = os.path.join(root, "train" if train else "test")
        assert os.path.exists(data_root), f"path '{data_root}' does not exists."
        self.transforms = transforms
        img_names = [i for i in os.listdir(os.path.join(data_root, "Original")) if i.endswith(".png")]
        self.img_list = [os.path.join(data_root, "Original", i) for i in img_names]
        self.ground_truth = [os.path.join(data_root, "Ground truth", i) for i in img_names]
        # check files
        for i in self.ground_truth:
            if os.path.exists(i) is False:
                print(f"file {i} does not exists.")

    def __getitem__(self, idx):
        img = Image.open(self.img_list[idx % (len(self.img_list))]).convert('RGB')
        # 假设 Ground truth 图片是单通道，值为0和255
        mask = Image.open(self.ground_truth[idx % (len(self.img_list))]).convert('L')
        if self.transforms is not None:
            img, mask = self.transforms(img, mask)

        return img, mask

    def __len__(self):
        return len(self.img_list)

class HRFDataset(Dataset):
    def __init__(self, root: str, train: bool, transforms=None):
        super(HRFDataset, self).__init__()
        data_root = os.path.join(root, "aug" if train else "test")
        assert os.path.exists(data_root), f"path '{data_root}' does not exist."
        self.train = train  # 新增：保存 train 参数为实例属性
        self.transforms = transforms
        # 修改此处以包含JPG和jpg格式的图像
        img_names = [i for i in os.listdir(os.path.join(data_root, "images")) if i.lower().endswith((".jpg", ".jpeg"))]
        self.img_list = [os.path.join(data_root, "images", i) for i in img_names]
        # 生成对应的tif格式标签文件路径
        self.manual = [os.path.join(data_root, "manual1", i.split(".")[0] + ".tif") for i in img_names]
        # check files
        for i in self.manual:
            if not os.path.exists(i):
                print(f"File {i} does not exist.")

    def __getitem__(self, idx):
        img = Image.open(self.img_list[idx%(len(self.img_list))]).convert('RGB')
        # 值为0和255
        mask = Image.open(self.manual[idx%(len(self.img_list))]).convert('L')
        if self.transforms is not None:
            img, mask = self.transforms(img, mask)

        return img, mask

    def __len__(self):
        if self.train:
            return len(self.img_list) * 5
        return len(self.img_list)

    # def __len__(self):
    #     return len(self.img_list)* 5

#     # 下面两个函数是图片弄成batch批次、 FCN里面讲了
#     @staticmethod
#     def collate_fn(batch):
#         images, targets = list(zip(*batch))
#         batched_imgs = cat_list(images, fill_value=0)
#         batched_targets = cat_list(targets, fill_value=255)
#         return batched_imgs, batched_targets
#
#
# def cat_list(images, fill_value=0):
#     max_size = tuple(max(s) for s in zip(*[img.shape for img in images]))
#     batch_shape = (len(images),) + max_size
#     batched_imgs = images[0].new(*batch_shape).fill_(fill_value)
#     for img, pad_img in zip(images, batched_imgs):
#         pad_img[..., :img.shape[-2], :img.shape[-1]].copy_(img)
#     return batched_imgs

class DGSDataset(Dataset):
    def __init__(self, root: str, train: bool, transforms=None):
        super(DGSDataset, self).__init__()
        # 修正数据根目录，训练集使用"train"而非"aug"
        data_root = os.path.join(root, "train" if train else "test")
        assert os.path.exists(data_root), f"path '{data_root}' does not exist."
        self.train = train
        self.transforms = transforms

        # 只处理png格式的图像
        img_dir = os.path.join(data_root, "images")
        img_names = [i for i in os.listdir(img_dir) if i.lower().endswith(".png")]
        self.img_list = [os.path.join(img_dir, i) for i in img_names]

        # 处理掩码文件路径，匹配规则：drishtiGS_098.png -> drishtiGS_098_ODsegSoftmap.png
        mask_dir = os.path.join(data_root, "ODmasks")
        self.manual = []
        for img_name in img_names:
            # 提取文件名前缀（去除.png）
            prefix = img_name.split(".")[0]
            # 构建对应的掩码文件名
            mask_name = f"{prefix}_ODsegSoftmap.png"
            mask_path = os.path.join(mask_dir, mask_name)
            self.manual.append(mask_path)

        # 检查掩码文件是否存在
        for img_path, mask_path in zip(self.img_list, self.manual):
            if not os.path.exists(mask_path):
                print(f"Warning: Mask file for {img_path} not found at {mask_path}")

    def __getitem__(self, idx):
        img = Image.open(self.img_list[idx%(len(self.img_list))]).convert('RGB')
        # 值为0和255
        mask = Image.open(self.manual[idx%(len(self.img_list))]).convert('L')
        if self.transforms is not None:
            img, mask = self.transforms(img, mask)

        return img, mask

    # def __len__(self):
    #     if self.train:
    #         return len(self.img_list)*5
    #     return len(self.img_list)

    def __len__(self):
        if self.train:
            return len(self.img_list)
        return len(self.img_list)


class ALL3Dataset(Dataset):
    def __init__(self, root: str, train: bool, transforms=None):
        super(ALL3Dataset, self).__init__()
        self.train = train
        self.transforms = transforms

        # 确定数据根目录（all-3下的aug或test）
        data_root = os.path.join(root, "aug" if train else "test")
        assert os.path.exists(data_root), f"路径 '{data_root}' 不存在。"

        # 根据训练/测试模式设置图像和标签的格式
        if train:
            img_extensions = (".jpg", ".ppm", ".JPG")  # aug/images1支持的格式
        else:
            img_extensions = (".jpg", ".ppm")  # test/images1支持的格式

        label_extensions = (".tif", ".ppm", ".png")  # 所有标签文件夹支持的格式

        # 图像和标签文件夹路径
        img_dir = os.path.join(data_root, "images1")
        label_dir = os.path.join(data_root, "1st_labels_ah")
        assert os.path.exists(img_dir), f"图像文件夹 '{img_dir}' 不存在。"
        assert os.path.exists(label_dir), f"标签文件夹 '{label_dir}' 不存在。"

        # 收集所有图像文件，并过滤出有对应标签的图像
        self.img_list = []
        self.manual = []

        # 预存所有标签的basename（不含扩展名），加速匹配
        label_basenames = set()
        for label_filename in os.listdir(label_dir):
            if label_filename.lower().endswith(label_extensions):
                # 提取标签的basename（不含路径和扩展名）
                label_basename = os.path.splitext(label_filename)[0]
                label_basenames.add(label_basename)

        # 遍历图像文件，只保留有对应标签的图像
        for img_filename in os.listdir(img_dir):
            if img_filename.lower().endswith(img_extensions):
                # 提取图像的basename（不含路径和扩展名）
                img_basename = os.path.splitext(img_filename)[0]

                # 检查是否存在对应的标签
                if img_basename in label_basenames:
                    # 找到图像路径
                    img_path = os.path.join(img_dir, img_filename)
                    self.img_list.append(img_path)

                    # 找到对应的标签路径（遍历标签文件确认格式）
                    for label_filename in os.listdir(label_dir):
                        if (os.path.splitext(label_filename)[0] == img_basename and
                                label_filename.lower().endswith(label_extensions)):
                            label_path = os.path.join(label_dir, label_filename)
                            self.manual.append(label_path)
                            break
                else:
                    print(f"警告：图像 '{img_filename}' 未找到对应的标签文件，已跳过")

        # 确保图像和标签数量一致
        assert len(self.img_list) == len(self.manual), \
            f"图像数量（{len(self.img_list)}）与标签数量（{len(self.manual)}）不一致"

    def __getitem__(self, idx):
        # 处理索引（取模确保不越界）
        idx = idx % len(self.img_list)

        # 读取图像和标签
        img = Image.open(self.img_list[idx]).convert('RGB')
        mask = Image.open(self.manual[idx]).convert('L')

        # 应用转换
        if self.transforms is not None:
            img, mask = self.transforms(img, mask)

        return img, mask

    def __len__(self):
        if self.train:
            return len(self.img_list) * 5
        return len(self.img_list)
