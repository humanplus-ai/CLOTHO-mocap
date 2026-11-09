# Serial Receiver Integration

This directory was extracted from the user-supplied baseline archive
`CLOTHO-mocap-main (1).zip`. This integration adds garment147 reception while
preserving legacy341 decoding and the baseline FGP/LIP/StageTran pipeline.

## Run

Use the baseline's Python dependencies, model weights and Unity resources.
The ZIP does not include the external weights or Unity executable. The commands
below use the existing workspace Python environment; they do not load source
modules from the existing project.

```powershell
Set-Location E:\fgp-trans\integration\receiver\CLOTHO-mocap-main

# New garment receiver: 147-byte packets.
E:\fgp-trans\.env\python.exe online_lip_garment.py --port COM4 --baud 460800

# Original receiver: 341-byte packets.
E:\fgp-trans\.env\python.exe online_lip_original.py --port COM4 --baud 460800
```

Equivalent explicit commands:

```powershell
E:\fgp-trans\.env\python.exe 'online_fgp+LIP.py' --input serial --protocol garment147 --port COM4 --baud 460800
E:\fgp-trans\.env\python.exe 'online_fgp+LIP.py' --input serial --protocol legacy341 --port COM4 --baud 460800
```

The unified LIP entry now defaults to live garment147 input. Select offline
input with `--input offline --offline-path PATH`; see `README_INFERENCE.md`.
The two protocol launchers also default to serial input. The default
`MultiPortManager()` retains legacy341 so unchanged ASIP/GlobalPose callers keep
their original protocol. Those other model entries have not been migrated to
the new LIP health-check loop.

## Receiver-Only Check

These commands need only NumPy and pyserial. They do not load models or Unity.
Stop any other program using COM4 before running them.

```powershell
E:\fgp-trans\.env\python.exe -m hardware_boot.receive_085_COM --protocol garment147 --port COM4 --baud 460800 --seconds 5
E:\fgp-trans\.env\python.exe -m hardware_boot.receive_085_COM --protocol legacy341 --port COM4 --baud 460800 --seconds 5
```

The receiver-only command samples for the requested duration and reports decoded
frames. Per-garment freshness checking is available through
`MultiPortManager.check_health()` and is called by the LIP live loop.

## Protocols and Sampling

| Setting | garment147 | legacy341 |
| --- | --- | --- |
| Packet size | 147 bytes per garment packet | 341 bytes for combined data |
| Encoding | int16 acceleration and quaternion | float32 acceleration and quaternion |
| Acceleration conversion | divide by 256 | preserve original values |
| Quaternion conversion | divide by 16384, xyzw to wxyz, normalize | xyzw to wxyz, preserve original values |
| Routing | link 0 upper, link 1 lower by default | split the combined packet into upper/lower |
| Unused slot | lower physical slot 3 by default | combined physical slot 9 |
| Published arrays | upper 6x7, lower 5x7 | upper 6x7, lower 5x7 |

Use `--upper-link 1` when garment links are reversed and
`--lower-missing-slot N` when the unused lower slot differs. Model sensor ordering
continues to come from the unchanged `Utils/config.py`.

The receiver uses independent latest-valid-frame buffers. It does not add a
low-pass filter, interpolation, timestamp pairing or resampling. Upper and lower
frames may have different arrival times, and a frame may be sampled more than
once. Host arrival timestamps are not verified hardware acquisition timestamps.
Packet structure checks do not constitute checksum validation.

Calibration keeps the baseline's independent arithmetic means over up to the
last 60 upper/lower samples. Calibration axes and Unity conventions are unchanged
in this integration.

## Disconnects and Shutdown

The LIP serial path waits up to `--serial-timeout 30` seconds for both garments.
Once data is available, it checks receiver threads and each garment's last valid
arrival. A dead receiver or `--serial-stale-timeout 2` seconds without valid data
stops inference with a nonzero exit. Invalid packets do not refresh freshness.
Restart and recalibrate after reconnecting. Ctrl+C requests receiver shutdown
and closes the owned serial ports.

The five-second calibration countdown, FGP, LIP, existing two-foot StageTran,
model configuration and Unity behavior remain those of the baseline. This
integration does not include c129, five-point GRU, CUDA Graph, mounting-axis
calibration changes, Unity fixes or additional model weights.

## Changed Files

Modified baseline files:

- `hardware_boot/receive_085_COM.py`
- `online_fgp+LIP.py`
- `README.md` (link to this document)

New files:

- `hardware_boot/receive_085_legacy.py`
- `online_lip_garment.py`
- `online_lip_original.py`
- `README_RECEIVER.md`

These are the files to review for a receiver-only Git branch. Paths are relative
to the extracted project root, not to the parent workspace.

## Validation

Local tests (not included in this branch) covered fragmented/corrupt streams,
packet routing, scaling, calibration means, legacy decoder and handler calls,
launchers and LIP arguments, simulated serial threads for both protocols, health
checks and port shutdown.

Physical serial hardware, model inference and Unity rendering have not been
tested from this extracted directory. Their baseline external resources are not
included in the archive.
