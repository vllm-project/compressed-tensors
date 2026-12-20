# `compressed_tensors.offload.store`

One model, explicit residency, lazy tensor recipes.

## Concepts

| Concept | What it is |
|---|---|
| **Slot** | One parameter or buffer of one module, `(module, name)` |
| **Resident** | The slot holds a real tensor on its execution device |
| **Offloaded** | The slot holds a meta placeholder; its value is described by a `Home` |
| **`Home`** | How to produce a slot's value: `Stored`, `Checkpoint`, `Init`, or `Derived` |
| **`Backend`** | Owns stored bytes: `CPUBackend(shared=...)`, `DiskBackend`, `DeviceBackend` |
| **`TensorStore`** | Maps slots to homes and moves tensors with `onload` |

```mermaid
flowchart LR
    subgraph Model["Model (one module tree)"]
        S1["layers.0.q_proj.weight<br/>(meta)"]
        S2["layers.0.norm.weight<br/>(meta)"]
        S3["layers.0.q_proj.weight_scale<br/>(meta)"]
    end
    subgraph Store["TensorStore"]
        H1["Stored"]
        H2["Derived(1 + w)"]
        H3["Init(fill=1)"]
        H4["Checkpoint(file, key)"]
    end
    subgraph Backends
        B1["CPUBackend"]
        B2["DiskBackend"]
        F["safetensors files"]
    end
    S1 --> H1 --> B1
    S2 --> H2 --> H4 --> F
    S3 --> H3
    H1 -.->|"new / replaced tensors"| B2
```

## The one primitive

```python
store = TensorStore(CPUBackend())
store.adopt(model)                     # real tensors -> homes, slots -> meta

with store.onload(modules, "cuda"):    # resolve homes, swap real tensors into slots
    module.weight.mul_(scales)         # plain torch: read, assign, replace, delete
# exit: finalizers run, every slot is written back to its home, slots become meta
```

```mermaid
sequenceDiagram
    participant P as Caller (pipeline / hook)
    participant S as TensorStore
    participant H as Homes
    participant M as Modules
    P->>S: prefetch(next_modules)
    S-->>H: stage leaves in background (disk -> pinned cpu)
    P->>S: onload(modules, device)
    S->>H: resolve(device, memo)
    Note over H: memo shares tied tensors and derived groups
    H-->>S: tensors on device
    S->>M: swap tensors into slots (Parameter identity kept)
    P->>M: calibrate / edit weights with plain torch
    P->>S: exit scope
    S->>M: run finalizers (may replace module)
    S->>H: write back each slot (new tensors get a new Stored home)
    S->>M: slots -> meta
```

## Slot lifecycle

```mermaid
stateDiagram-v2
    [*] --> Resident: module built with real tensors
    Resident --> Offloaded: adopt()
    [*] --> Offloaded: register(home) / derive()
    Offloaded --> Resident: onload() resolves home
    Resident --> Offloaded: scope exit writes back
    Offloaded --> Offloaded: prefetch() stages home
```

## How it replaces the existing offload API

| Existing | Store |
|---|---|
| `OffloadCache` in `module._parameters` | plain dicts; offloaded slots are meta |
| `{CPU, Device, Disk}Cache` x `{local, distributed}` | `Backend`s; sharing is a backend option |
| `offload_module` forward wrapper | `dispatch_for_inference` forward hooks |
| `disable_offloading`, `keep_onloaded_values` | per-scope memo |
| `disable_onloading` | slots are meta outside a scope; inspect homes instead |
| `update_offload_parameter`, `align_module_device` | plain torch inside `onload` |
| `register_offload_module`, `get_cache_init_kwargs` | new tensors are adopted on scope exit |
| `stage_module_offload`, `is_staged` | `prefetch` |
| `from_accelerate` | `from_offloaded_model` (and later, `Checkpoint` homes at load) |
