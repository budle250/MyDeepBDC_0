import json
import random
import os

# ================= 配置区域 =================
JSON_FILE = 'data/radar_all_data.json'
OUTPUT_DIR = 'data/'

# 请严格根据你想要发论文的设置来填！
# 必须确保名字和你文件夹里的类别名（如 'AM', 'FM'）一致
TRAIN_CLASSES = ['COMB', 'IS', 'NP', 'SMSP']  # 示例：填你的4个训练类
VAL_CLASSES = ['CN']  # 示例：填你的1个验证类
TEST_CLASSES = ['MT', 'AM', 'CI']  # 示例：填你的3个测试类


# ===========================================

def split_data():
    with open(JSON_FILE, 'r') as f:
        all_data = json.load(f)

    # 检查类别是否存在
    existing_classes = list(all_data.keys())
    print(f"Detected classes in dataset: {existing_classes}")

    datasets = {
        'train': {},
        'val': {},
        'test': {}
    }

    # 分配数据
    for cls_name, img_list in all_data.items():
        # 简单清洗一下类别名（防止路径带来的差异）
        # 这里假设 JSON 里的 key 就是纯净的类别名

        if cls_name in TRAIN_CLASSES:
            datasets['train'][cls_name] = img_list
        elif cls_name in VAL_CLASSES:
            datasets['val'][cls_name] = img_list
        elif cls_name in TEST_CLASSES:
            datasets['test'][cls_name] = img_list
        else:
            print(f"Warning: Class '{cls_name}' is not assigned to any split! Ignoring.")

    # 保存
    for split_name, data_dict in datasets.items():
        if len(data_dict) == 0:
            print(f"Error: {split_name} set is empty! Check your class names.")
            continue

        out_path = os.path.join(OUTPUT_DIR, f'radar_{split_name}.json')
        with open(out_path, 'w') as f:
            json.dump(data_dict, f, indent=4)
        print(f"Saved {split_name} set with {len(data_dict)} classes to {out_path}")


if __name__ == '__main__':
    split_data()