"""Audit stages."""
from . import audit as A


def stage_audit_start():
    return A.short(A.run("start"))


def stage_audit_end():
    return A.short(A.run("end"))
