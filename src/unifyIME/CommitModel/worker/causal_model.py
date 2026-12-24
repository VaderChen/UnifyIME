"""直接載入本機的 MLX 語言模型，不經過 mlx_lm 的通用入口。

mlx_lm 的套件入口會連帶匯入 transformers、下載工具和文字生成程式，常駐約 30 MiB，本程式都用不到。
"""
from importlib import import_module
from importlib.util import find_spec
import json
import sys
from types import ModuleType

import mlx.core as mx
import mlx.nn as nn


def _models_only():
    # 只登錄套件路徑，不執行套件入口。已由其他程式完整匯入時沿用原套件。
    if 'mlx_lm' in sys.modules:
        return
    spec = find_spec('mlx_lm')
    if spec is None:
        raise ImportError('執行環境缺少 mlx_lm')
    package = ModuleType('mlx_lm')
    package.__spec__ = spec
    package.__path__ = list(spec.submodule_search_locations)
    sys.modules['mlx_lm'] = package


_models_only()
from mlx_lm.models.base import create_attention_mask, create_ssm_mask  # noqa: E402,F401
from mlx_lm.models.cache import ArraysCache, KVCache, make_prompt_cache  # noqa: E402,F401


def load_model(path):
    config = json.loads((path / 'config.json').read_text())
    architecture = import_module('mlx_lm.models.' + config['model_type'])
    model = architecture.Model(architecture.ModelArgs.from_dict(config))
    files = sorted(path.glob('model*.safetensors'))
    if not files:
        raise FileNotFoundError(f'找不到模型權重：{path}')
    weights = {}
    for file in files:
        weights.update(mx.load(str(file)))
    weights = model.sanitize(weights)
    if quantization := config.get('quantization'):
        nn.quantize(model, group_size=quantization['group_size'], bits=quantization['bits'],
                    mode=quantization.get('mode', 'affine'),
                    class_predicate=lambda name, module: hasattr(module, 'to_quantized')
                    and f'{name}.scales' in weights)
    model.eval()
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    return model
