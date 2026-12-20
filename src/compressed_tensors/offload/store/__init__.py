# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Unified onloading and offloading: a single module tree whose offloaded slots are
described by `Home`s, and one primitive, `TensorStore.onload`, which moves them.
See README.md in this directory for the design.
"""

# flake8: noqa

from .backends import Backend, CPUBackend, DeviceBackend, DiskBackend
from .dispatch import (
    dispatch_for_inference,
    from_offloaded_model,
    remove_inference_hooks,
)
from .homes import Checkpoint, Derived, DerivedOutput, Home, Init, Stored, leaves
from .store import MissingHomeError, TensorStore, attach_store, get_store
