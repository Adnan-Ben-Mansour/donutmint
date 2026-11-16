"""HyperDonut manages hooks on the Donut base model.

Activations are named {special_key} or {key}{layer}, we use forward_pre_hook or forward_hook based on the type of activations.

Supported activations:
- special_keys: EMB, INP, OUT;
- keys for each layer: SI, SQ, SK, SV, SA, SAV, SO, CI, CQ, CK, CV, CA, CAV, CO, MI, MX, MO.

Read activations:
1. empty the cache using hdonut.clear(True).
2. set hooks using hdonut.set_hooks(keys).
3. do any computation using hdonut.model.
4. read activations in hdonut.cache[key]:
A list of Tensors. Each element is a new call.

Write activations:
1. empty the cache using hdonut.clear(True).
2. set hooks using hdonut.set_hooks(keys).
3. on those keys, set hdonut.overwrite[key] = [Tensor_1, ..., Tensor_N].
4. at each call, the first element is used (pop(0)) and replaces the activation.
5. the original activation goes into the cache.

"""

from torch import nn
from torch.utils.hooks import RemovableHandle
from transformers.models.mbart import modeling_mbart

from src.interp.hooked_decoder_layer_forward import hooked_decoder_layer_forward
from src.interp.hooked_eager_attention import hooked_eager_attention_forward
from src.models.donut import Donut


class HyperDonut:
    """Manages hooks on Donut base model."""

    all_modules: list[str] = ["EMB", "INP", "OUT"] + [
        f"{code}{l}"
        for l in range(4)
        for code in [
            "SI",
            "SQ",
            "SK",
            "SV",
            "SA",
            "SAV",
            "SO",
            "CI",
            "CQ",
            "CK",
            "CV",
            "CA",
            "CAV",
            "CO",
            "MI",
            "MX",
            "MO",
        ]
    ]

    def __init__(self, model: Donut):
        self.model = model
        self.cache = {}
        self.overwrite = {}
        self.active_handles: dict[str, RemovableHandle] = {}

        decoder_layers = self.model.model.decoder.model.decoder.layers

        modeling_mbart.eager_attention_forward = hooked_eager_attention_forward  # ty: ignore[invalid-assignment]
        modeling_mbart.MBartDecoderLayer.forward = hooked_decoder_layer_forward
        for layer in decoder_layers:
            layer.hook_si = nn.Identity()
            layer.hook_ciso = nn.Identity()
            layer.hook_mico = nn.Identity()
            for attn in (layer.self_attn, layer.encoder_attn):
                impl = attn.config._attn_implementation
                assert impl == "eager", f"attn_implementation must be 'eager', got {impl!r}"
                attn.hook_pattern = nn.Identity()

    def get_forward_pre_hook(
        self,
        key,
        info: str | int | None = None,
    ):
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

    def get_forward_hook(
        self,
        key,
        info: int | None = None,
    ):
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
            "SI": (layer.hook_si, False, None),
            "SQ": (layer.self_attn.q_proj, False, None),
            "SK": (layer.self_attn.k_proj, False, None),
            "SV": (layer.self_attn.v_proj, False, None),
            "SA": (layer.self_attn.hook_pattern, False, None),
            "SAV": (layer.self_attn.out_proj, False, None),
            "SO": (layer.hook_ciso, False, None),
            "CI": (layer.hook_ciso, False, None),
            "CQ": (layer.encoder_attn.q_proj, False, None),
            "CK": (layer.encoder_attn.k_proj, False, None),
            "CV": (layer.encoder_attn.v_proj, False, None),
            "CA": (layer.encoder_attn.hook_pattern, False, None),
            "CAV": (layer.encoder_attn.out_proj, False, None),
            "CO": (layer.hook_mico, False, None),
            "MI": (layer.hook_mico, False, None),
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

    @staticmethod
    def layer_of_key(key: str) -> tuple[int, int]:
        if key in ("EMB", "INP"):
            return (-1, 0)
        elif key == "OUT":
            return (4, 0)
        tab = {
            "SI": 0,
            "SQ": 1,
            "SK": 1,
            "SV": 1,
            "SA": 2,
            "SO": 4,
            "CI": 5,
            "CQ": 6,
            "CK": 6,
            "CV": 6,
            "CA": 7,
            "CO": 9,
            "MI": 10,
            "MX": 11,
            "MO": 12,
        }
        return (int(key[-1]), tab[key[:2]] + len(key) - 3)

    @staticmethod
    def before(
        key1: str,
        key2: str,
    ):
        l1 = HyperDonut.layer_of_key(key1)
        l2 = HyperDonut.layer_of_key(key2)
        if key2[:2] in ("CV", "CK"):
            return key1 == "EMB"
        if key1[:2] == "CV" and key2 == "CA" + key1[-1]:
            return False
        if key1 == "EMB" and key2[-1] == "0":
            return key2[0] != "S" and key2[:2] not in ("CI", "CQ")
        if key1[:2] == "SV" and key2[:2] == "SA" and len(key2) == 3:
            return l1[0] < l2[0]

        return l1 < l2
