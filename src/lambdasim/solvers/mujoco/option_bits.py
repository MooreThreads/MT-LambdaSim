# Copyright 2026 Moore Threads
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Translate MuJoCo's versioned flag enums at the host-to-device boundary."""

import mujoco
from mujoco_ektro._src.types import DisableBit, EnableBit


def backend_flags(enabled, disabled):
    """Translate supported model flags to the MuJoCo-Ektro option masks."""
    device_enable = device_disable = 0
    for raw, enum, prefix, dest in (
        (enabled, mujoco.mjtEnableBit, "mjENBL_", EnableBit),
        (disabled, mujoco.mjtDisableBit, "mjDSBL_", DisableBit),
    ):
        for key, bit in enum.__members__.items():
            if not key.startswith(prefix):
                continue
            name = key[len(prefix) :]
            on = bool(int(raw) & int(bit))
            if on:
                if name not in dest.__members__:
                    raise NotImplementedError(f"unsupported MuJoCo flag {key}")
                if dest is EnableBit:
                    device_enable |= int(dest[name])
                else:
                    device_disable |= int(dest[name])
    return device_enable, device_disable
