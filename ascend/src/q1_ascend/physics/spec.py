"""Fixed-Q1 model and option fingerprint for reproducible physics adapters."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco

from .topology import Q1_NQ, Q1_NV


def _enum_name(value: Any, prefix: str) -> str:
    return str(value.name).removeprefix(prefix)


@dataclass(frozen=True)
class Q1Spec:
    xml_path: str
    xml_sha256: str
    nq: int
    nv: int
    nu: int
    nbody: int
    body_ids: tuple[int, ...]
    body_names: tuple[str, ...]
    timestep: float
    integrator: str
    solver: str
    cone: str
    jacobian: str
    gravity: tuple[float, float, float]
    iterations: int
    tolerance: float
    impratio: float

    @classmethod
    def from_model(
        cls,
        model: Any,
        xml_path: str | Path,
        body_ids: tuple[int, ...] | None = None,
    ) -> Q1Spec:
        path = Path(xml_path).resolve()
        if (model.nq, model.nv) != (Q1_NQ, Q1_NV):
            raise ValueError("Q1Spec 仅支持 nq=29/nv=28 模型")
        if body_ids is None:
            terrain_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
            body_ids = tuple(i for i in range(1, model.nbody) if i != terrain_id)
        if len(body_ids) != 26 or len(set(body_ids)) != len(body_ids):
            raise ValueError("Q1Spec 需要 26 个不重复 robot body")
        names = tuple(str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)) for i in body_ids)
        return cls(
            xml_path=str(path),
            xml_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            nq=int(model.nq),
            nv=int(model.nv),
            nu=int(model.nu),
            nbody=int(model.nbody),
            body_ids=tuple(body_ids),
            body_names=names,
            timestep=float(model.opt.timestep),
            integrator=_enum_name(mujoco.mjtIntegrator(model.opt.integrator), "mjINT_"),
            solver=_enum_name(mujoco.mjtSolver(model.opt.solver), "mjSOL_"),
            cone=_enum_name(mujoco.mjtCone(model.opt.cone), "mjCONE_"),
            jacobian=_enum_name(mujoco.mjtJacobian(model.opt.jacobian), "mjJAC_"),
            gravity=tuple(float(value) for value in model.opt.gravity),
            iterations=int(model.opt.iterations),
            tolerance=float(model.opt.tolerance),
            impratio=float(model.opt.impratio),
        )

    def fingerprint(self) -> dict:
        return {
            "xml_path": self.xml_path,
            "xml_sha256": self.xml_sha256,
            "nq": self.nq,
            "nv": self.nv,
            "nu": self.nu,
            "nbody": self.nbody,
            "body_ids": list(self.body_ids),
            "body_names": list(self.body_names),
            "timestep": self.timestep,
            "integrator": self.integrator,
            "solver": self.solver,
            "cone": self.cone,
            "jacobian": self.jacobian,
            "gravity": list(self.gravity),
            "iterations": self.iterations,
            "tolerance": self.tolerance,
            "impratio": self.impratio,
        }
