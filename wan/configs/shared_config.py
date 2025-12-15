# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import torch
from easydict import EasyDict

def enable_flash_attention():
    """Return bfloat16 when the active GPU supports it, else float16."""
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        try:
            device_index = torch.cuda.current_device()
        except Exception:
            device_index = 0
        try:
            major, _ = torch.cuda.get_device_capability(device_index)
        except Exception:
            major = 0
        if major >= 8:
            return True
    return False
Enable_Flash_Attention = enable_flash_attention()
print(f"wan shared config enable_flash_attention: {Enable_Flash_Attention}")

DEFAULT_DTYPE = torch.bfloat16 if Enable_Flash_Attention else torch.float16
print(f"wan shared config default param_dtype: {DEFAULT_DTYPE}")
#------------------------ Wan shared config ------------------------#
wan_shared_cfg = EasyDict()

# t5
wan_shared_cfg.t5_model = 'umt5_xxl'
wan_shared_cfg.t5_dtype = DEFAULT_DTYPE
wan_shared_cfg.text_len = 512

# transformer
wan_shared_cfg.param_dtype = DEFAULT_DTYPE

# inference
wan_shared_cfg.num_train_timesteps = 1000
wan_shared_cfg.sample_fps = 16
wan_shared_cfg.sample_neg_prompt = '色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走'