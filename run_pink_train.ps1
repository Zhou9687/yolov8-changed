# Pink 数据集快速训练脚本
# 使用默认参数快速启动训练

Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "Pink 数据集训练脚本" -ForegroundColor Cyan
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host ""

# 配置参数
$MODEL = "yolov8n.pt"           # 模型文件
$DATA = "datasets/pink/dataset.yaml"  # 数据集配置文件
$EPOCHS = 100                    # 训练轮数
$IMGSZ = 640                     # 图像尺寸
$BATCH = 16                      # 批次大小
$DEVICE = "0"                    # GPU设备编号（使用 cpu 表示CPU）
$WORKERS = 0                     # Windows 上推荐 0，避免 DataLoader 多进程异常
$PROJECT = "runs/pink"           # 结果保存路径
$NAME = "train"                  # 实验名称

Write-Host "训练配置:" -ForegroundColor Green
Write-Host "  模型: $MODEL"
Write-Host "  数据集: $DATA"
Write-Host "  训练轮数: $EPOCHS"
Write-Host "  图像尺寸: $IMGSZ"
Write-Host "  批次大小: $BATCH"
Write-Host "  设备: $DEVICE"
Write-Host "  workers: $WORKERS"
Write-Host "  结果保存: $PROJECT/$NAME"
Write-Host ""

# 检查模型文件是否存在
if (-not (Test-Path $MODEL)) {
    Write-Host "警告: 模型文件 '$MODEL' 不存在！将自动下载。" -ForegroundColor Yellow
    Write-Host ""
}

# 检查数据集配置文件
if (-not (Test-Path $DATA)) {
    Write-Host "错误: 数据集配置文件 '$DATA' 不存在！" -ForegroundColor Red
    Write-Host "请确保数据集路径正确。" -ForegroundColor Red
    exit 1
}

Write-Host "开始训练..." -ForegroundColor Green
Write-Host ""

# 运行训练脚本
python train_pink.py `
    --model $MODEL `
    --data $DATA `
    --epochs $EPOCHS `
    --imgsz $IMGSZ `
    --batch $BATCH `
    --device $DEVICE `
    --workers $WORKERS `
    --project $PROJECT `
    --name $NAME `
    --pretrained

Write-Host ""
Write-Host "=====================================" -ForegroundColor Cyan
Write-Host "训练脚本执行完成！" -ForegroundColor Cyan
Write-Host "=====================================" -ForegroundColor Cyan
