"""Jetson compatibility entry: shared spawn transport, JIT geometry enabled."""
from optusbproj_ubuntu.real_robot_process_ik import (
    ProcessIK as _ProcessIK, describe as _describe, build, solve_arms, _forbid_devices)


def describe(solver):
    return _describe(solver, accelerated=True)


class ProcessIK(_ProcessIK):
    @classmethod
    def from_solver(cls, solver):
        return cls(describe(solver))
