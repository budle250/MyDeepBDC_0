import os
import shutil
from tqdm import tqdm  # 如果没有装 tqdm，可以用 pip install tqdm 安装，或者删掉相关装饰器


def merge_radar_dataset(source_root, target_root):
    """
    功能：将层级为 root/SNR/Class/Image 的数据集
    展平为 root/Class/Image (包含所有SNR的图片)

    并自动重命名文件以防冲突：例如 '10dB_original_name.jpg'
    """
    # 1. 检查源路径
    if not os.path.exists(source_root):
        print(f"❌ Error: 源路径不存在 -> {source_root}")
        print("请检查路径是否正确，注意反斜杠需转义或使用 r''")
        return

    # 2. 创建目标路径
    if not os.path.exists(target_root):
        os.makedirs(target_root)
        print(f"✅ Created target directory: {target_root}")
    else:
        print(f"⚠️ Target directory exists: {target_root}")
        print("Existing files might be overwritten.")

    # 3. 扫描所有 SNR 文件夹 (假设第一层文件夹是 dB)
    # 过滤掉非文件夹项
    snr_folders = [d for d in os.listdir(source_root) if os.path.isdir(os.path.join(source_root, d))]

    if not snr_folders:
        print(f"❌ No folders found in {source_root}. Is the path correct?")
        return

    print(f"Found {len(snr_folders)} SNR levels: {snr_folders}")

    total_files = 0
    total_errors = 0

    # 4. 遍历并复制
    # 如果没有 tqdm，就把 'tqdm(snr_folders, ...)' 改成 'snr_folders'
    for snr in tqdm(snr_folders, desc="Processing SNRs"):
        snr_path = os.path.join(source_root, snr)

        # 扫描该 SNR 下的类别文件夹
        class_folders = [d for d in os.listdir(snr_path) if os.path.isdir(os.path.join(snr_path, d))]

        for cls_name in class_folders:
            src_class_path = os.path.join(snr_path, cls_name)
            dst_class_path = os.path.join(target_root, cls_name)

            # 如果目标类别文件夹不存在，创建它
            if not os.path.exists(dst_class_path):
                os.makedirs(dst_class_path)

            # 复制图片
            for img_name in os.listdir(src_class_path):
                # 过滤常见图片格式
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
                    src_file = os.path.join(src_class_path, img_name)

                    # 关键步骤：重命名！防止不同 SNR 下有同名文件互相覆盖
                    # 新文件名格式: [SNR]_[原始文件名]
                    new_img_name = f"{snr}_{img_name}"
                    dst_file = os.path.join(dst_class_path, new_img_name)

                    try:
                        shutil.copy2(src_file, dst_file)
                        total_files += 1
                    except Exception as e:
                        print(f"Error copying {src_file}: {e}")
                        total_errors += 1

    print("-" * 50)
    print(f"🎉 Success! Merged {total_files} images into: \n  -> {target_root}")
    if total_errors > 0:
        print(f"⚠️ {total_errors} files failed to copy.")
    print("-" * 50)
    print("Next Step: Update your run_radar_pipeline.py with the new path.")


if __name__ == "__main__":
    # --- 配置区域 (已根据你的信息预填) ---

    # 你的原始数据路径 (包含 0dB, 5dB 等文件夹)
    # 注意：Windows 路径前加 r 以防止转义问题
    raw_data_path = r"D:\Signal Jamming Recognition\a_new\dataset\test"

    # 生成的新数据集路径 (会自动创建)
    # 建议放在 dataset 下的一个新目录，比如 'combined_all_snr'
    combined_data_path = r"D:\Signal Jamming Recognition\a_new\dataset\combined_all_snr"

    print("Starting data merge process...")
    merge_radar_dataset(raw_data_path, combined_data_path)