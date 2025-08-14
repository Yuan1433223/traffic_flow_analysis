# config/attachments_config.py
"""
附件信息精确配置模块 - 优化版
基于附件1和附件3的具体内容提取，针对四个关键问题进行优化
"""

class AttachmentConfig:
    """附件配置类 - 基于真实附件内容，优化版"""
    
    # =============== 附件1 第一张表：行驶方向的基本信息 ===============
    DIRECTION_MAPPING = {
        1: "由东向西",    # east-west
        2: "由西向东",    # west-east  
        3: "由南向北",    # south-north
        4: "由北向南"     # north-south
    }
    
    # 优化：增加详细的相位映射
    DIRECTION_TO_TRAFFIC_PHASE = {
        1: {"phase_type": "直行", "direction": "东西向", "priority": "主要"},
        2: {"phase_type": "直行", "direction": "东西向", "priority": "主要"},
        3: {"phase_type": "直行", "direction": "南北向", "priority": "次要"},
        4: {"phase_type": "直行", "direction": "南北向", "priority": "次要"}
    }
    
    # 新增：转弯相位定义
    TURNING_PHASES = {
        "东西左转": {"from_directions": [1, 2], "turn_type": "left", "conflict_level": "high"},
        "南北左转": {"from_directions": [3, 4], "turn_type": "left", "conflict_level": "medium"},
        "东西右转": {"from_directions": [1, 2], "turn_type": "right", "conflict_level": "low"},
        "南北右转": {"from_directions": [3, 4], "turn_type": "right", "conflict_level": "low"}
    }
    
    # =============== 附件1 第二张表：交叉口之间距离信息 ===============
    JINGZHONG_ROAD_DISTANCES = {
        "环北路-纬一路": 520, "纬一路-纬中路": 510, "纬中路-环南路": 710
    }
    
    WEIZHONG_ROAD_DISTANCES = {
        "环西路-经一路": 460, "经一路-经二路": 340, "经二路-经三路": 440,
        "经三路-经中路": 420, "经中路-景区出入口": 530, "景区出入口-经四路": 560,
        "经四路-经五路": 430, "经五路-环东路": 270
    }
    
    ALL_INTERSECTION_DISTANCES = {
        **JINGZHONG_ROAD_DISTANCES, **WEIZHONG_ROAD_DISTANCES,
        "环北路-经中路": 200, "环南路-经中路": 200,
        "环西路-纬中路": 250, "环东路-纬中路": 250, "经中路-纬中路": 420
    }
    
    # =============== 附件3：交通管控措施优化配置 ===============
    CONTROL_PERIOD = {
        "start_date": "2024-05-01",
        "end_date": "2024-05-05", 
        "duration_days": 5,
        "is_holiday": True,
        "event_type": "五一黄金周"
    }
    
    # 优化：详细的管控路段配置
    CONTROLLED_SEGMENTS = {
        "环北路-经中路": {"restriction_level": "高", "expected_reduction": 0.7},
        "环东路-纬中路": {"restriction_level": "中", "expected_reduction": 0.5}, 
        "经中路-纬中路": {"restriction_level": "高", "expected_reduction": 0.8},
        "环西路-纬中路": {"restriction_level": "中", "expected_reduction": 0.4},
        "环南路-经中路": {"restriction_level": "高", "expected_reduction": 0.6}
    }

class DataProcessingConfig:
    """数据处理配置 - 优化版"""
    
    DATA_COLUMNS = {
        "direction": "方向", "time": "时间", "plate": "车牌号", "intersection": "交叉口"
    }
    
    DATA_SCALE = {
        "sample_size": 100, "total_size": 8000000, "scale_ratio": 80000
    }
    
    # 优化：更精细的时段配置
    TIME_SEGMENT_CONFIG = {
        "holiday_segments": {
            "深夜低峰": [0, 1, 2, 3, 4, 5],
            "晨间准备": [6, 7, 8],
            "上午高峰": [9, 10, 11, 12],
            "下午平峰": [13, 14, 15],
            "晚间高峰": [16, 17, 18, 19],
            "夜间缓解": [20, 21, 22, 23]
        },
        "weekday_segments": {
            "深夜低峰": [0, 1, 2, 3, 4, 5, 6],
            "早高峰": [7, 8, 9],
            "上午平峰": [10, 11, 12, 13, 14],
            "晚高峰": [17, 18, 19],
            "夜间平峰": [20, 21, 22, 23]
        }
    }
    
    # 优化：合理的巡游检测阈值
    CRUISING_DETECTION = {
        "min_observations": 6,              # 降低到6次观测
        "min_time_span_minutes": 45,        # 45分钟时间跨度
        "min_revisits": 3,                  # 3次重访
        "speed_range": (5, 20),             # 5-20km/h速度范围
        "scenic_area_ratio": 0.4,           # 40%景区活动比例
        "direction_change_threshold": 0.3,   # 30%方向变化率
        "target_cruising_rate": 0.15        # 目标巡游率15%
    }
    
    # 新增：信号优化参数
    SIGNAL_OPTIMIZATION = {
        "cycle_length_range": (60, 180),    # 信号周期60-180秒
        "min_green_time": 15,               # 最小绿灯时间15秒
        "yellow_time": 3,                   # 黄灯时间3秒
        "all_red_time": 2,                  # 全红时间2秒
        "pedestrian_time": 25               # 行人过街时间25秒
    }

# 新增：效果评估基准数据
class ControlEffectConfig:
    """管控效果评估配置"""
    
    BASELINE_METRICS = {
        "average_speed_kph": 25,            # 基准平均速度25km/h
        "average_delay_seconds": 120,       # 基准平均延误120秒
        "intersection_capacity": 800,       # 交叉口通行能力800辆/小时
        "queue_length_vehicles": 15         # 基准排队长度15辆
    }
    
    CONTROL_TARGETS = {
        "speed_improvement": 0.20,          # 目标速度提升20%
        "delay_reduction": 0.25,            # 目标延误减少25%
        "capacity_increase": 0.15,          # 目标通行能力提升15%
        "queue_reduction": 0.30             # 目标排队长度减少30%
    }

def get_optimized_config():
    """获取优化后的完整配置"""
    return {
        "attachment": AttachmentConfig(),
        "data_processing": DataProcessingConfig(),
        "control_effect": ControlEffectConfig()
    }


# =============== 便捷访问函数 ===============
def get_direction_mapping():
    """获取方向编号到方向描述的映射"""
    return AttachmentConfig.DIRECTION_MAPPING

def get_direction_to_phase_mapping():
    """获取方向到交通相位的映射"""
    return AttachmentConfig.DIRECTION_TO_TRAFFIC_PHASE

def get_intersection_distances():
    """获取所有交叉口距离信息"""
    return AttachmentConfig.ALL_INTERSECTION_DISTANCES

def get_control_measures():
    """获取完整管控措施信息"""
    return AttachmentConfig.CONTROL_MEASURES

def get_control_period():
    """获取管控时间期间"""
    return AttachmentConfig.CONTROL_PERIOD

def get_data_config():
    """获取数据处理配置"""
    return DataProcessingConfig()

def print_config_summary():
    """打印配置摘要"""
    print("=== 附件信息配置摘要 ===")
    print(f"方向编号映射: {len(AttachmentConfig.DIRECTION_MAPPING)}种方向")
    print(f"距离信息: {len(AttachmentConfig.ALL_INTERSECTION_DISTANCES)}个路段距离")
    print(f"管控期间: {AttachmentConfig.CONTROL_PERIOD['start_date']} 至 {AttachmentConfig.CONTROL_PERIOD['end_date']}")
    print(f"管控路段: {len(AttachmentConfig.CONTROLLED_SEGMENTS)}个")
    print(f"进入路线: {len(AttachmentConfig.ENTRY_ROUTES)}条")
    print(f"驶出路线: {len(AttachmentConfig.EXIT_ROUTES)}条")
    print(f"数据规模: {DataProcessingConfig.DATA_SCALE['total_size']:,}条记录")
