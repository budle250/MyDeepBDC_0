import os
import json
import numpy as np
import scipy.io as sio
from glob import glob
from tqdm import tqdm

# ================= 配置区域 =================
# 请修改为你存放数据的实际根目录
# 结构假设: .../dataset_img/0_dB/AM/1.png
# 结构假设: .../dataset_seq/0_dB/AM/1.mat

# 这里填你生成的数据集的根路径
ROOT_IMG_DIR = r'D:\Signal Jamming Recognition\a_new\data\dataset_img'
ROOT_SEQ_DIR = r'D:\Signal Jamming Recognition\a_new\data\dataset_seq'

# 输出文件路径
OUTPUT_FEATURE_FILE = 'data/radar_features.npy'
OUTPUT_JSON_FILE = 'data/radar_all_data.json'


# ===========================================

def build_index():
    print(f"Scanning images from: {ROOT_IMG_DIR}...")

    # 存储特征的字典: {'filename': feature_vector (np.array)}
    feature_lookup = {}

    # 存储数据集结构的字典: {'ClassName': [image_path1, image_path2, ...]}
    dataset_json = {}

    # 统计
    count_success = 0
    count_fail = 0

    # 遍历所有子文件夹 (递归查找所有png)
    # 假设结构是 SNR/Class/Image
    img_files = glob(os.path.join(ROOT_IMG_DIR, '**', '*.png'), recursive=True)

    print(f"Found {len(img_files)} images. Starting feature extraction...")

    for img_path in tqdm(img_files):
        try:
            # 1. 解析路径信息
            # 示例 img_path: .../dataset_img/-20_dB/AM/1.png
            # 我们需要推导出对应的 mat 路径: .../dataset_seq/-20_dB/AM/1.mat

            rel_path = os.path.relpath(img_path, ROOT_IMG_DIR)
            mat_rel_path = rel_path.replace('.png', '.mat')
            mat_path = os.path.join(ROOT_SEQ_DIR, mat_rel_path)

            if not os.path.exists(mat_path):
                # 尝试容错：有时候后缀是大写或其他情况？通常不用，先报错
                # print(f"Missing .mat file for {img_path}")
                count_fail += 1
                continue

            # 2. 读取 .mat 文件
            mat_data = sio.loadmat(mat_path)

            if 'feature_vector' not in mat_data:
                print(f"Warning: 'feature_vector' not found in {mat_path}")
                count_fail += 1
                continue

            # 提取特征 (确保是 1D 数组 float32)
            feat_vec = mat_data['feature_vector'].flatten().astype(np.float32)

            # 3. 存入字典
            # 使用文件名(包含部分路径以防重名)作为Key，或者直接用绝对路径
            # DeepBDC通常使用相对路径或文件名。为了安全，我们使用 img_path (绝对路径) 作为key
            feature_lookup[img_path] = feat_vec

            # 4. 构建 JSON 结构
            # 获取类别名称 (通常是倒数第二级文件夹名? 或者是 SNR_Class 组合?)
            # 你的路径结构是: dataset_img/All_dB/AM/1.png -> Class is AM
            # 或者: dataset_img/-20_dB/AM/1.png

            # 获取父文件夹名作为类别名
            parent_dir = os.path.dirname(img_path)
            class_name = os.path.basename(parent_dir)

            # 如果你想把不同SNR视为同一类 (推荐)，就用 AM
            # 如果你想把不同SNR视为不同类 (细粒度)，可以用 -20dB_AM
            # 这里默认使用 干扰类型名 (AM, FM...) 作为类别

            if class_name not in dataset_json:
                dataset_json[class_name] = []
            dataset_json[class_name].append(img_path)

            count_success += 1

        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            count_fail += 1

    print(f"\nProcessing Complete.")
    print(f"Successfully indexed: {count_success} samples.")
    print(f"Failed/Missing: {count_fail} samples.")

    # 保存 .npy 索引文件
    np.save(OUTPUT_FEATURE_FILE, feature_lookup)
    print(f"Saved feature index to {OUTPUT_FEATURE_FILE}")

    # 保存 .json 数据列表
    with open(OUTPUT_JSON_FILE, 'w') as f:
        json.dump(dataset_json, f, indent=4)
    print(f"Saved dataset json to {OUTPUT_JSON_FILE}")


if __name__ == '__main__':
    build_index()