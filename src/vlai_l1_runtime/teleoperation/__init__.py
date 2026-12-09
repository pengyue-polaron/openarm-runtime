"""VLAI L1 teleoperation and OpenArm OSS control adapters."""

from .lifecycle import remove_orphaned_xair_control_socket, run_xair_side
from .openarm_bimanual_policy import OpenArmBimanualPolicyClient
from .openarm_oss import ManagedOpenArmRuntime
from .xair import (
    XAirBimanualAssembler,
    XAirDependencyReport,
    XAirSingleSideAssembler,
    XAirStatePacket,
    XAirStateReceiver,
    describe_xair_side,
    prepare_xair_assets,
    render_xair_control_config,
    request_xair_adjust_position,
    verify_xair_dependency,
    xair_control_socket_path,
)

# Canonical hardware-neutral aliases for the 152-byte VL1S Unix DGRAM state stream.
TeleopStatePacket = XAirStatePacket
TeleopStateReceiver = XAirStateReceiver

__all__ = [
    "ManagedOpenArmRuntime",
    "OpenArmBimanualPolicyClient",
    "TeleopStatePacket",
    "TeleopStateReceiver",
    "XAirBimanualAssembler",
    "XAirDependencyReport",
    "XAirSingleSideAssembler",
    "XAirStatePacket",
    "XAirStateReceiver",
    "describe_xair_side",
    "prepare_xair_assets",
    "remove_orphaned_xair_control_socket",
    "render_xair_control_config",
    "request_xair_adjust_position",
    "run_xair_side",
    "verify_xair_dependency",
    "xair_control_socket_path",
]
