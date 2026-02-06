import os
import shutil
from tqdm import tqdm

# 原始数据路径
src_images_dir = "/home/sc1321/FileRecive/HTSM_Oil_Spill_Segmentation/Oil Spill Detection Dataset/test/images"  # 替换为你的 images 文件夹路径
src_labels_dir = "/home/sc1321/FileRecive/HTSM_Oil_Spill_Segmentation/Oil Spill Detection Dataset/test/labels"  # 替换为你的 labels 文件夹路径

# 目标数据路径
dst_data_dir = "/home/sc1321/FileRecive/HTSM_Oil_Spill_Segmentation/dataset_reshape"  # 替换为你希望存放转换后数据的路径
mode = "Test-400"  # 目标数据的模式（如 Training-400）

# 创建目标文件夹结构
dst_mode_dir = os.path.join(dst_data_dir, mode)
os.makedirs(dst_mode_dir, exist_ok=True)

# 获取 images 和 labels 文件列表
images = sorted([f for f in os.listdir(src_images_dir) if f.endswith(".jpg")])
labels = sorted([f for f in os.listdir(src_labels_dir) if f.endswith(".png")])

# 检查文件数量是否一致
if len(images) != len(labels):
    raise ValueError("Images and labels folder must have the same number of files!")

# 遍历图片和标签，重组数据集结构
for img_file, label_file in tqdm(zip(images, labels), total=len(images), desc="Processing dataset"):
    # 检查文件名是否匹配
    img_name = os.path.splitext(img_file)[0]
    label_name = os.path.splitext(label_file)[0]
    if img_name != label_name:
        raise ValueError(f"Image and label name mismatch: {img_file} and {label_file}")

    # 创建子文件夹
    sample_folder = os.path.join(dst_mode_dir, img_name)
    os.makedirs(sample_folder, exist_ok=True)

    # 拷贝图像和标签到目标结构
    src_img_path = os.path.join(src_images_dir, img_file)
    src_label_path = os.path.join(src_labels_dir, label_file)
    dst_img_path = os.path.join(sample_folder, f"{img_name}_cropped.jpg")
    dst_label_path = os.path.join(sample_folder, f"{img_name}_seg_cup_1_cropped.jpg")

    shutil.copy(src_img_path, dst_img_path)  # 拷贝图像文件
    shutil.copy(src_label_path, dst_label_path)  # 拷贝标签文件

print(f"Dataset restructured successfully at {dst_data_dir}!")
