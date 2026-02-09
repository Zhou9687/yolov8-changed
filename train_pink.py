"""训练脚本 - Pink 数据集"""

import os
import sys
import argparse
from pathlib import Path

# 避免 OpenMP 运行时冲突引起的错误（见：libiomp5md.dll already initialized）
# 设置此环境变量为临时兼容方案，必须在导入任何使用 OpenMP 的库之前设置
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

# 注意：避免在模块顶层导入可能使用 multiprocessing/torch 的大型库（如 `ultralytics` / `torch`），
# 因为 Windows 下 DataLoader 的子进程会重新导入主模块，导致重复导入或阻塞。
# 我们将在需要时（函数内部）再导入 `YOLO`。


def train_pink_dataset(args):
    """训练 Pink 数据集"""
    
    print("=" * 80)
    print("Pink 数据集训练")
    print("=" * 80)
    print()
    print(f"模型: {args.model}")
    print(f"数据集配置: {args.data}")
    print(f"训练轮数: {args.epochs}")
    print(f"图像尺寸: {args.imgsz}")
    print(f"批次大小: {args.batch}")
    print("=" * 80)
    
    # 延迟导入 heavy 库，防止在 spawn 子进程中重复导入造成阻塞
    from ultralytics import YOLO

    # 加载模型
    model = YOLO(args.model)
    
    # 训练参数
    train_args = {
        'data': args.data,
        'epochs': args.epochs,
        'imgsz': args.imgsz,
        'batch': args.batch,
        'device': args.device,
        'workers': args.workers,
        'project': args.project,
        'name': args.name,
        'exist_ok': args.exist_ok,
        'patience': args.patience,
        'save': True,
        'save_period': args.save_period,
        'cache': args.cache,
        'val': True,
        'plots': True,
        'verbose': True,
        # 优化器参数
        'optimizer': 'SGD',
        'lr0': args.lr0,
        'lrf': args.lrf,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        # 数据增强参数
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 0.0,
        'translate': 0.1,
        'scale': 0.5,
        'shear': 0.0,
        'perspective': 0.0,
        'flipud': 0.0,
        'fliplr': 0.5,
        'mosaic': args.mosaic,
        'mixup': 0.0,
        'copy_paste': 0.0,
    }
    
    # （无额外可选参数）
    
    # 开始训练
    print("\n开始训练...\n")
    results = model.train(**train_args)
    
    print("\n" + "=" * 80)
    print("训练完成！")
    print("=" * 80)
    
    # 返回结果
    return results


def main():
    parser = argparse.ArgumentParser(description='训练 Pink 数据集')
    
    # 基础参数
    parser.add_argument('--model', type=str, default='ultralytics/models/v8/yolov8-enhanced.yaml',
                        help='模型配置或权重路径 (默认: yolov8n.pt)')
    parser.add_argument('--data', type=str, default='D:\\Project\\check\\yolov8-main\\datasets\\pink_merged\\dataset.yaml',
                        help='数据集配置文件路径 (默认: datasets/pink/dataset.yaml)')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数 (默认: 100)')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='图像尺寸 (默认: 640)')
    parser.add_argument('--batch', type=int, default=16,
                        help='批次大小 (默认: 16)')
    parser.add_argument('--device', type=str, default='0',
                        help='设备 (默认: 0, 使用 cpu 表示CPU)')
    parser.add_argument('--workers', type=int, default=8,
                        help='数据加载线程数 (默认: 8)')
    
    # 学习率参数
    parser.add_argument('--lr0', type=float, default=0.01,
                        help='初始学习率 (默认: 0.01)')
    parser.add_argument('--lrf', type=float, default=0.01,
                        help='最终学习率倍数 (默认: 0.01)')
    
    # 数据增强参数
    parser.add_argument('--mosaic', type=float, default=1.0,
                        help='Mosaic 数据增强概率 (默认: 1.0)')
    
    # 输出参数
    parser.add_argument('--project', type=str, default='runs/pink_merged/yolov8-enhanced',
                        help='项目保存路径 (默认: runs/pink_merged/yolov8-enhanced)')
    parser.add_argument('--name', type=str, default='train',
                        help='实验名称 (默认: train)')
    parser.add_argument('--exist-ok', action='store_true',
                        help='允许覆盖已存在的项目/名称')
    
    # 其他参数
    parser.add_argument('--patience', type=int, default=50,
                        help='早停耐心值 (默认: 50)')
    parser.add_argument('--save-period', type=int, default=-1,
                        help='保存检查点的间隔 (默认: -1, 仅保存最后一个)')
    parser.add_argument('--cache', type=str, default='',
                        help='是否缓存图像 (可选: ram, disk, 或留空)')
    # 如果要使用预训练权重，请直接传入权重文件（.pt）到 --model 参数
    
    args = parser.parse_args()
    
    # 执行训练
    train_pink_dataset(args)


if __name__ == '__main__':
    main()
