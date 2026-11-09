from torch import nn
from torch.utils.hooks import RemovableHandle

from src.models.donut import Donut


class HyperDonut:
    """Manages hooks on Donut base model."""

    def __init__(self, model: Donut):
        self.model = model
        self.cache = {}
        self.overwrite = {}
        self.active_handles: dict[str, RemovableHandle] = {}

    def get_forward_pre_hook(self, key, info: str | int | None = None):
        def hook(module, args, kwargs):
            if info is None:
                print(
                    key,
                    tuple(getattr(a, "shape", type(a).__name__) for a in args),
                    {k: getattr(v, "shape", type(v).__name__) for k, v in kwargs.items()},
                )
                return None
            elif isinstance(info, int):
                x = args[info].detach()
            else:
                x = kwargs[info].detach()
            self.cache[key].append(x)
            if self.overwrite.get(key):
                y = self.overwrite[key].pop(0)
                if info is None:
                    raise NotImplementedError
                elif isinstance(info, int):
                    return tuple(x if (i != info) else y for i, x in enumerate(args)), kwargs
                return args, {**kwargs, info: y}
            return None

        return hook

    def get_forward_hook(self, key, info: int | None = None):
        def hook(module, args, output):
            x = output if info is None else output[info]
            self.cache[key].append(x.detach())
            if self.overwrite.get(key):
                y = self.overwrite[key].pop(0)
                if info is None:
                    return y
                return tuple(y if i == info else o for i, o in enumerate(output))
            return None

        return hook

    def get_layer(self, key: str) -> tuple[nn.Module, bool, str | int | None]:
        decoder = self.model.model.decoder
        special = {
            "EMB": (decoder, True, "encoder_hidden_states"),
            "INP": (decoder.model.decoder.layernorm_embedding, True, 0),
            "OUT": (decoder.lm_head, False, None),
        }
        if key in special:
            return special[key]

        code, l = key[:-1], int(key[-1])
        layer = self.model.model.decoder.model.decoder.layers[l]
        return {
            "SI": (layer.self_attn_layer_norm, True, 0),
            "SQ": (layer.self_attn.q_proj, False, None),
            "SK": (layer.self_attn.k_proj, False, None),
            "SV": (layer.self_attn.v_proj, False, None),
            "SA": (layer.self_attn, False, 1),
            "SAV": (layer.self_attn.out_proj, False, None),
            "SO": (layer.encoder_attn_layer_norm, True, 0),
            "CI": (layer.encoder_attn_layer_norm, True, 0),
            "CQ": (layer.encoder_attn.q_proj, False, None),
            "CK": (layer.encoder_attn.k_proj, False, None),
            "CV": (layer.encoder_attn.v_proj, False, None),
            "CA": (layer.encoder_attn, False, 1),
            "CAV": (layer.encoder_attn.out_proj, False, None),
            "CO": (layer.final_layer_norm, True, 0),
            "MI": (layer.final_layer_norm, True, 0),
            "MX": (layer.fc2, False, None),
            "MO": (layer, False, None),
        }[code]

    def set_hooks(
        self,
        where: list[str],
    ):
        for key in where:
            if key not in self.active_handles:
                self.cache[key] = []
                layer, pre, info = self.get_layer(key)
                if pre:
                    handle = layer.register_forward_pre_hook(self.get_forward_pre_hook(key, info), with_kwargs=True)
                    self.active_handles[key] = handle
                else:
                    assert not isinstance(info, str), f"{key}: forward hook with {info} (str)"
                    handle = layer.register_forward_hook(self.get_forward_hook(key, info))
                    self.active_handles[key] = handle

    def clear(
        self,
        remove_handles: bool = True,
    ):
        if remove_handles:
            for handle in self.active_handles.values():
                handle.remove()
            self.active_handles = {}

        self.cache = {}
        self.overwrite = {}
