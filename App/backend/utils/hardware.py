import psutil
try:
    import GPUtil
except ImportError:
    GPUtil = None

def get_hardware_stats():
    stats = {
        "cpu": psutil.cpu_percent(),
        "ram": psutil.virtual_memory().percent,
        "gpu": 0
    }
    if GPUtil:
        gpus = GPUtil.getGPUs()
        if gpus:
            stats["gpu"] = gpus[0].load * 100
    return stats