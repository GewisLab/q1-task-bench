# mjlab backend protocol contribution bundle

Vendor-neutral proposal for a replaceable physics backend:

- `src/mjlab/sim/backend.py`: capabilities, model metadata, data-view and backend protocols.
- `src/mjlab/sim/reference_backend.py`: real MuJoCo-C reference backend used by tests.
- `tests/test_backend_protocol.py`: protocol, step/forward/reset and unsupported-capability tests.

No Torch, Warp, CUDA, Ascend, or Q1-specific dimensions are required. The official
working tree is not modified. Copy into a temporary upstream fork after issue
review, then add the MJWarp adapter and changelog entry.
