# config/settings.py

class Task1Config:
    """任务1配置参数"""
    
    # 时段划分参数
    MIN_SEGMENTS = 4
    MAX_SEGMENTS = 8
    SMOOTHING_WINDOW = 3
    
    # 交通相位经验比例
    PHASE_RATIOS = {
        '直行': 0.65,
        '左转': 0.25,
        '右转': 0.10
    }
    
    # 数据处理参数
    CHUNK_SIZE = 50000  # 考虑800万数据的分块读取
    
    # 可视化参数
    FIGURE_SIZE = (15, 12)
    DPI = 300
