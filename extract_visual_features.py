import os
import cv2
import numpy as np
import json
from glob import glob
from tqdm import tqdm
from scipy.stats import skew, kurtosis

# ================= 配置区域 =================
# 指向你那个“只有图片”的旧数据集根目录
ROOT_IMG_DIR = r'D:\Signal Jamming Recognition\a_new\dataset\test'

# 输出文件路径
OUTPUT_FEATURE_FILE = 'data/radar_features.npy'
OUTPUT_JSON_FILE = 'data/radar_all_data.json'


# ===========================================

def extract_texture_features(image_path):
    """
    从图片中提取手工视觉特征 (7维)
    代替原本的物理特征
    """
    # 1. 读取图片
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return None

    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # --- 特征 1-2: 像素强度分布 (模拟信号分布) ---
    # 虽然是像素值，但在时频图上，亮度代表能量
    pixels = img_gray.flatten()
    feat_skew = skew(pixels)
    feat_kurt = kurtosis(pixels)

    # --- 特征 3: 图像熵 (Entropy) ---
    # 衡量纹理的复杂/混乱程度
    p = np.histogram(pixels, bins=256, range=(0, 256), density=True)[0]
    p = p[p > 0]
    feat_entropy = -np.sum(p * np.log2(p))

    # --- 特征 4: 对比度 (Contrast) - 简易版 ---
    # 衡量纹理的清晰度
    feat_contrast = np.std(pixels)

    # --- 特征 5: 边缘强度 (Canny Edge Ratio) ---
    # 衡量是否有明显的线条（瞄准式干扰线条多，噪声少）
    edges = cv2.Canny(img_gray, 100, 200)
    feat_edge_ratio = np.sum(edges > 0) / pixels.size

    # --- 特征 6-7: 颜色/高频分量 ---
    # 简单的频率统计
    f = np.fft.fft2(img_gray)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-8)
    feat_spec_mean = np.mean(magnitude_spectrum)
    feat_spec_std = np.std(magnitude_spectrum)

    # 组合成 7维 向量
    return np.array([feat_skew, feat_kurt, feat_entropy, feat_contrast,
                     feat_edge_ratio, feat_spec_mean, feat_spec_std], dtype=np.float32)


def build_index():
    print(f"Scanning images from: {ROOT_IMG_DIR}...")

    feature_lookup = {}
    dataset_json = {}

    img_files = glob(os.path.join(ROOT_IMG_DIR, '**', '*.png'), recursive=True)
    if len(img_files) == 0:
        # 尝试查找 jpg
        img_files = glob(os.path.join(ROOT_IMG_DIR, '**', '*.jpg'), recursive=True)

    print(f"Found {len(img_files)} images. Extracting Visual Features...")

    success_count = 0

    for img_path in tqdm(img_files):
        try:
            # 提取视觉特征
            feat_vec = extract_texture_features(img_path)

            if feat_vec is None:
                continue

            # 存入字典
            feature_lookup[img_path] = feat_vec

            # 构建 JSON 结构
            parent_dir = os.path.dirname(img_path)
            class_name = os.path.basename(parent_dir)  # 获取类别名 (例如 AM, FM)

            if class_name not in dataset_json:
                dataset_json[class_name] = []
            dataset_json[class_name].append(img_path)

            success_count += 1

        except Exception as e:
            print(f"Error: {e}")

    print(f"Done. Indexed {success_count} images.")

    # 保存
    np.save(OUTPUT_FEATURE_FILE, feature_lookup)
    with open(OUTPUT_JSON_FILE, 'w') as f:
        json.dump(dataset_json, f, indent=4)
    print("Saved .npy and .json files.")


if __name__ == '__main__':
    build_index()