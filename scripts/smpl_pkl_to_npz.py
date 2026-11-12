"""把 SMPL 官方 .pkl 模型转成 .npz（只放行 numpy 类型的受限反序列化）。

为什么要这一步
--------------
SMPL 官方模型是 pickle 格式，`pickle.load` 一个外部文件等于允许它执行任意
代码（`__reduce__` 可以构造任意可调用对象）。模型是从 HuggingFace 拉的，
不是用户点名的源，所以不能直接 `pickle.load`。

这里用**受限 Unpickler**：`find_class` 只放行 numpy 的 dtype/ndarray 相关
名字，其余一律拒绝。SMPL pkl 里实际只有 numpy 数组和少量 numpy 标量类型，
不需要任何自定义类。转成 npz 之后，后续代码走 `np.load`（无代码执行能力）。

用法：
    python3 smpl_pkl_to_npz.py in.pkl out.npz
"""
from __future__ import annotations

import argparse
import io
import pickle
import sys
import types

import numpy as np

#: 只放行这些 numpy 内部名字（SMPL pkl 实际用到的全部类型）
_ALLOWED = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy", "uint8"), ("numpy", "int32"), ("numpy", "int64"),
    ("numpy", "float32"), ("numpy", "float64"), ("numpy", "bool_"),
    ("numpy", "bytes_"), ("numpy", "object_"),
    # SMPL pkl 顶层是 OrderedDict，J_regressor 有时是 scipy 稀疏矩阵。
    # _reconstructor 只能实例化"能通过 find_class 拿到的类"，而 find_class
    # 对白名单外一律拒绝，所以放开它不会扩大可执行面。
    ("copy_reg", "_reconstructor"),
    ("collections", "OrderedDict"),
    ("scipy.sparse.csc", "csc_matrix"), ("scipy.sparse.csr", "csr_matrix"),
    ("scipy.sparse", "csc_matrix"), ("scipy.sparse", "csr_matrix"),
    ("scipy.sparse._csr", "csr_matrix"), ("scipy.sparse._csc", "csc_matrix"),
    ("scipy.sparse._base", "spmatrix"),
    # object 本身无可执行面（_reconstructor 的第一个参数仍受 find_class 限制）
    ("__builtin__", "object"), ("builtins", "object"),
    # chumpy.ch.Ch 由本文件的 _install_chumpy_stub() 提供，不是第三方包
    ("chumpy.ch", "Ch"),
    # 内建容器：只承载数据，不构成执行面
    ("__builtin__", "set"), ("builtins", "set"),
    ("__builtin__", "list"), ("builtins", "list"),
    ("__builtin__", "dict"), ("builtins", "dict"),
    ("__builtin__", "tuple"), ("builtins", "tuple"),
}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"拒绝反序列化 {module}.{name}（白名单外，可能是代码执行载荷）")


def _restricted_load(fp: io.BufferedReader) -> object:
    return _RestrictedUnpickler(fp, encoding="latin1").load()


def _install_chumpy_stub() -> None:
    """装一个极简 chumpy 桩，只用来接住 SMPL pkl 里的 Ch 对象。

    SMPL 官方 pkl 把部分字段存成 `chumpy.ch.Ch`（带 autograd 的数组包装）。
    不装真正的 chumpy：那是第三方代码，没必要为读几个数组引进来。
    桩只提供 `__setstate__`（把 state 塞进 __dict__），
    下载的文件只能往这个类里填数据，没有任何可执行面。
    """
    chumpy_mod = types.ModuleType("chumpy")
    ch_mod = types.ModuleType("chumpy.ch")

    class Ch:  # noqa: D401
        def __setstate__(self, state):
            self.__dict__.update(state if isinstance(state, dict) else {"x": state})

    ch_mod.Ch = Ch
    chumpy_mod.ch = ch_mod
    sys.modules.setdefault("chumpy", chumpy_mod)
    sys.modules.setdefault("chumpy.ch", ch_mod)


def _ch_to_array(v):
    """把桩 Ch 实例里的数据抠成 ndarray。"""
    for attr in ("x", "r", "data", "_arr"):
        if hasattr(v, attr):
            try:
                return np.asarray(getattr(v, attr))
            except Exception:  # noqa: BLE001
                continue
    return np.asarray(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args()

    _install_chumpy_stub()
    with open(args.src, "rb") as f:
        data = _restricted_load(f)

    if not isinstance(data, dict):
        print(f"[ERR] 顶层不是 dict（{type(data)}），放弃", file=sys.stderr)
        return 1

    out = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            out[k] = v
        elif isinstance(v, (np.generic, int, float, bytes, str)):
            out[k] = np.asarray(v)
        elif type(v).__name__ == "Ch":
            out[k] = _ch_to_array(v)
        elif hasattr(v, "toarray"):        # scipy 稀疏矩阵 → 稠密
            out[k] = np.asarray(v.toarray())
        else:
            print(f"[skip] {k}: {type(v).__name__}（非数组，忽略）", file=sys.stderr)
    np.savez(args.dst, **out)
    print(f"[ok] {args.src} → {args.dst}: {len(out)} 个字段，"
          f"{sum(v.nbytes for v in out.values()) / 1e6:.1f} MB")
    for k in ("J_regressor", "kintree_table", "v_template", "weights", "f"):
        if k in out:
            print(f"     {k}: {out[k].shape} {out[k].dtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
