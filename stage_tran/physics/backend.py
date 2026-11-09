"""Select the original post-processing statements without rewriting the solver."""

import ast
import copy
import math
from pathlib import Path


def _is_self_attribute(node, name):
    return (isinstance(node, ast.Attribute) and node.attr == name
            and isinstance(node.value, ast.Name) and node.value.id == "self")


def _is_contact_counter(node):
    return isinstance(node, ast.Subscript) and _is_self_attribute(node.value, "contact_counter")


class _TimeConstants(ast.NodeTransformer):
    def __init__(self, contact_confirmation_seconds, floor_lerp):
        self.contact_confirmation_seconds = contact_confirmation_seconds
        self.floor_lerp = floor_lerp
        self.changed = {"counter_increment": 0, "counter_threshold": 0, "floor_lerp": 0}

    def visit_Assign(self, node):
        node = self.generic_visit(node)
        if (self.contact_confirmation_seconds is not None and len(node.targets) == 1
                and _is_contact_counter(node.targets[0]) and isinstance(node.value, ast.IfExp)):
            increment = node.value.body
            if (isinstance(increment, ast.BinOp) and isinstance(increment.op, ast.Add)
                    and _is_contact_counter(increment.left)
                    and isinstance(increment.right, ast.Constant) and increment.right.value == 1
                    and isinstance(node.value.orelse, ast.Constant) and node.value.orelse.value == 0):
                increment.right = ast.copy_location(
                    ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()), attr="dt", ctx=ast.Load()),
                    increment.right)
                self.changed["counter_increment"] += 1
        return node

    def visit_Compare(self, node):
        node = self.generic_visit(node)
        if (self.contact_confirmation_seconds is not None and _is_contact_counter(node.left)
                and len(node.ops) == 1 and isinstance(node.ops[0], ast.GtE)
                and len(node.comparators) == 1 and isinstance(node.comparators[0], ast.Constant)
                and node.comparators[0].value == 5):
            node.comparators[0] = ast.copy_location(
                ast.Constant(value=float(self.contact_confirmation_seconds)), node.comparators[0])
            self.changed["counter_threshold"] += 1
        return node

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if (self.floor_lerp is not None and isinstance(node.func, ast.Attribute)
                and node.func.attr == "lerp" and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "math" and isinstance(node.func.value.value, ast.Name)
                and node.func.value.value.id == "art" and len(node.args) == 3
                and isinstance(node.args[0], ast.Subscript)
                and isinstance(node.args[0].value, ast.Name) and node.args[0].value.id == "cjoint"
                and _is_self_attribute(node.args[1], "floor_y")
                and isinstance(node.args[2], ast.Constant) and node.args[2].value == 0.1):
            node.args[2] = ast.copy_location(ast.Constant(value=float(self.floor_lerp)), node.args[2])
            self.changed["floor_lerp"] += 1
        return node


def compile_postprocess(source_path, namespace, *, contact_confirmation_seconds=None, floor_lerp=None):
    if (contact_confirmation_seconds is not None
            and (not math.isfinite(contact_confirmation_seconds) or contact_confirmation_seconds <= 0)):
        raise ValueError("Contact confirmation duration must be finite and positive")
    if floor_lerp is not None and (not math.isfinite(floor_lerp) or not 0 <= floor_lerp <= 1):
        raise ValueError("Floor interpolation weight must be finite and in [0,1]")
    path = Path(source_path)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "GPNet")
    frame = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "forward_frame")
    starts = [i for i, node in enumerate(frame.body) if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Name) and target.id == "cjoint" for target in node.targets)]
    if len(starts) != 1:
        raise RuntimeError("GlobalPose forward_frame no longer has the expected cjoint entry")
    body = copy.deepcopy(frame.body[starts[0]:])
    names = {node.attr for statement in body for node in ast.walk(statement) if isinstance(node, ast.Attribute)}
    if not {"last_cjoint", "physics_model", "update_state", "contact_counter"}.issubset(names):
        raise RuntimeError("GlobalPose post-processing structure changed")
    arguments = ast.arguments(posonlyargs=[], args=[ast.arg(arg=name) for name in
                              ("self", "pose", "pRJ", "vWR", "stationary_prob")],
                              vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[])
    function = ast.FunctionDef(name="original_postprocess", args=arguments, body=body,
                              decorator_list=[], returns=None, type_comment=None)
    if contact_confirmation_seconds is not None or floor_lerp is not None:
        adaptation = _TimeConstants(contact_confirmation_seconds, floor_lerp)
        function = adaptation.visit(function)
        expected = {"counter_increment": int(contact_confirmation_seconds is not None),
                    "counter_threshold": int(contact_confirmation_seconds is not None),
                    "floor_lerp": int(floor_lerp is not None)}
        if adaptation.changed != expected:
            raise RuntimeError("GlobalPose time constants no longer have the expected structure: "
                               + repr(adaptation.changed))
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    scope = dict(namespace)
    exec(compile(module, str(path), "exec"), scope)
    return scope["original_postprocess"]


"""Python 3.8 worker. Uses GlobalPose-main/net.py unchanged; no neural weights."""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback


def stationary_probabilities(values):
    """Pass all five predictions through; accept the explicit legacy foot layout."""
    import torch

    probability = torch.as_tensor(values, dtype=torch.float32)
    if probability.shape not in ((2,), (5,)):
        raise ValueError("Expected five stationary probabilities or two legacy foot probabilities")
    if not torch.isfinite(probability).all() or (probability < 0).any() or (probability > 1).any():
        raise ValueError("Stationary probabilities must be finite and in [0,1]")
    if probability.shape == (5,):
        return probability
    stationary = torch.zeros(5)
    stationary[1:3] = probability
    return stationary


def load_backend(globalpose_root, smpl_path, physics_fps=60):
    if physics_fps not in (30, 60):
        raise ValueError("Physics FPS must be 30 or 60")
    rate = int(physics_fps)
    root = Path(globalpose_root).resolve()
    # Keep DLL directory handles alive for the lifetime of the worker.
    dll_handles = [os.add_dll_directory(str(root / "carticulate"))] if os.name == "nt" else []
    sys.path.insert(0, str(root))
    import numpy as np
    import torch
    import carticulate as cart
    from qpsolvers import available_solvers
    

    if "osqp" not in available_solvers:
        raise RuntimeError("Python 3.8 environment needs qpsolvers with osqp")
    torch.set_num_threads(4)
    spec = importlib.util.spec_from_file_location("trans_global_original_net", root / "net.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    if rate == 60:
        postprocess = compile_postprocess(root / "net.py", vars(original))
    else:
        postprocess = compile_postprocess(root / "net.py", vars(original),
                                         contact_confirmation_seconds=5.0 / 60.0, floor_lerp=0.19)

    class Backend(original.GPNet):
        original_postprocess = postprocess
        physics_fps = rate
        substeps = 2 if rate == 60 else 1
        if rate == 30:
            dt = 1.0 / 30.0
            # Preserve kp*dt^2 and kd*dt; this preset is not fitted to GT.
            kp_pose = kp_tran = 900
            kd_pose = kd_tran = 30
            alpha_pd = 0.0

        def __init__(self):
            torch.nn.Module.__init__(self)
            self.body_model = original.art.ParametricModel(str(smpl_path))
            # The existing asset may have 300 shape PCs. Physics uses zero shape
            # and GlobalPose expects 10; adapt the in-memory model only.
            self.body_model._shapedirs = self.body_model._shapedirs[..., :10]
            shape = torch.zeros(10)
            digest = hashlib.sha256()
            for path in (Path(smpl_path), root / "articulate" / "model.py", root / "carticulate" / "utils.py"):
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
            cache = Path(__file__).with_name(".cache") / (digest.hexdigest() + ".npz")
            try:
                with np.load(str(cache), allow_pickle=False) as data:
                    properties = [data[name].copy() for name in ("mass", "com", "inertia")]
                if [value.shape for value in properties] != [(24,), (24, 3), (24, 3, 3)]:
                    raise ValueError("Unexpected cached physical property dimensions")
                if not all(np.isfinite(value).all() for value in properties) or not (properties[0] > 0).all():
                    raise ValueError("Invalid cached physical properties")
                mass, com, inertia = properties
            except (OSError, ValueError, KeyError):
                properties = self.body_model.physical_properties(shape)
                mass, com, inertia = [value.numpy() for value in properties]
                try:
                    cache.parent.mkdir(exist_ok=True)
                    np.savez(str(cache), mass=mass, com=com, inertia=inertia)
                except OSError:
                    pass
            joints = self.body_model.get_zero_pose_joint_and_vertex(shape)[0]
            armature = cart.DynamicArmature()
            armature.n_joints = len(self.body_model._J)
            armature.name = "trans_global"
            armature.parent = [-1] + self.body_model.parent[1:]
            armature.bone = self.body_model.joint_position_to_bone_vector(joints)[0].numpy()
            armature.gravity = np.array([0., -9.8, 0.])
            armature.mass, armature.com, armature.inertia = mass, com, inertia
            self.physics_model = cart.DynamicModel(armature)
            self.B = np.array([[self.mu, -self.mu, 0., 0.], [1., 1., 1., 1.],
                               [0., 0., self.mu, -self.mu]]) / np.sqrt(1 + self.mu ** 2)
            self.previous_pose = None
            self.output_offset = np.zeros(3)
            self._dll_handles = dll_handles
            torch.set_num_threads(1)
            self._zero_bones = self.body_model.joint_position_to_bone_vector(
                self.body_model.get_zero_pose_joint_and_vertex(torch.zeros(1, 10))[0])

        def relative_joints(self, pose):
            local = original.art.math.transformation_matrix(pose[None], self._zero_bones)
            transforms = self.body_model.forward_kinematics_T(local)
            return original.art.math.decode_transformation_matrix(transforms)[1][0]

        def rate_metadata(self):
            return {"physics_fps": self.physics_fps, "dt": self.dt, "substeps": self.substeps,
                    "gains": {name: getattr(self, name) for name in
                              ("kp_pose", "kd_pose", "kp_tran", "kd_tran", "alpha_pd")}}

        @torch.no_grad()
        def step(self, request):
            pose = torch.tensor(request["pose"], dtype=torch.float32).reshape(24, 3, 3)
            velocity = torch.tensor(request["velocity"], dtype=torch.float32).reshape(3)
            stationary_prob = stationary_probabilities(request["contact_prob"])
            if not all(torch.isfinite(value).all() for value in (pose, velocity)):
                raise ValueError("Nonfinite physics input")
            if request.get("reset") or self.previous_pose is None:
                joints = self.relative_joints(pose)
                floor = request.get("floor_y")
                self.floor_y = float(joints[[10, 11], 1].min()) if floor is None else float(floor)
                self.contact = np.zeros(5, dtype=bool)
                self.contact_counter = np.zeros(5, dtype=int if self.physics_fps == 60 else float)
                self.last_cjoint = joints[list(self.j_contact)].clone()
                self.is_init = False
                pRJ = joints[1:].mm(pose[0])
                refined_pose, refined_tran = self.original_postprocess(pose, pRJ, velocity, stationary_prob)
                seed = np.asarray(request["translation"], dtype=float)
                if request.get("new_sequence", True) or self.previous_pose is None:
                    self.output_offset = refined_tran.numpy() - seed
                else:
                    # Recover the dynamic state in the original world frame;
                    # rebasing the output alone would silently move the floor.
                    self.physics_model.set_state_R(pose.numpy(), seed + self.output_offset, np.zeros(75))
                    refined_pose, refined_tran, _ = self.physics_model.get_state_R()
                    refined_pose, refined_tran = torch.from_numpy(refined_pose), torch.from_numpy(refined_tran)
            elif self.physics_fps == 60:
                # Both endpoints have already arrived; no lookahead or predicted IMUs.
                delta = original.art.math.rotation_matrix_to_axis_angle(
                    self.previous_pose.transpose(1, 2).bmm(pose))
                for fraction in (0.5, 1.0):
                    target = self.previous_pose.bmm(original.art.math.axis_angle_to_rotation_matrix(delta * fraction))
                    joints = self.relative_joints(target)
                    pRJ = joints[1:].mm(target[0])
                    refined_pose, refined_tran = self.original_postprocess(target, pRJ, velocity, stationary_prob)
            else:
                joints = self.relative_joints(pose)
                pRJ = joints[1:].mm(pose[0])
                refined_pose, refined_tran = self.original_postprocess(pose, pRJ, velocity, stationary_prob)
            self.previous_pose = pose.clone()
            translation = refined_tran.numpy() - self.output_offset
            state_velocity = self.physics_model.get_state_R()[2]
            if not (np.isfinite(refined_pose.numpy()).all() and np.isfinite(translation).all()
                    and np.isfinite(state_velocity).all()):
                raise RuntimeError("Nonfinite GlobalPose physics state")
            return {"ok": True, "pose": refined_pose.tolist(), "translation": translation.tolist(),
                    "contact": self.contact.tolist(), "stationary_prob": stationary_prob.tolist(),
                    "floor_y": self.floor_y, "status": "tracking", **self.rate_metadata()}

    return Backend()
