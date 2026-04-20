# `lcc-lib`

`lcc-lib` is a small reusable Python library for LCC-inspired secure aggregation and secure clustering. The sibling `lcc_fl` directory was used only as a mathematical reference for finite-field quantization and Lagrange-style encoding/decoding; the code in this package is redesigned around reusable library boundaries instead of notebook-style workload coupling.

## What is implemented

- Protocol-first secure aggregation for NumPy vectors or tensor lists:
  - flatten -> quantize -> share -> helper aggregate -> reconstruct -> unflatten
  - deterministic in-process helper/shareholder simulation
  - secure sum and mean building blocks for higher-level integrations
- Secure grouped reductions for clustering:
  - grouped sums
  - grouped counts
  - grouped means / centroid updates
- A simple secure k-means-style loop where label assignment is local/plaintext and centroid updates are reconstructed securely from helper-node responses
- A small local runtime simulator for helper availability
- Pytest tests that compare secure outputs against plaintext baselines

## Architecture

```text
src/lcc_lib/
  aggregation/             # protocol-first secure aggregation entrypoints
  quantization/            # float <-> finite-field conversion
  coding/                  # finite-field math, quantization, encoding, decoding
  protocols/               # compatibility layer plus grouped reduction/clustering
  runtime/                 # in-memory helper runtime and legacy simulator
  adapters/                # future integration notes for Flower
  utils/                   # validation and shared math helpers
```

The important separation is:

- `quantization/`: deterministic real-to-field conversion
- `coding/`: low-level finite-field and share-coding primitives
- `aggregation/`: the stable secure aggregation API used by external projects
- `runtime/`: helper transport/runtime simulation only

## Security model and scope

This first version targets an honest-but-curious setting:

- client values are masked with random polynomial shares over a finite field
- helpers only see encoded shares
- the aggregate is reconstructed from at least `privacy_threshold + 1` helper responses
- missing helper responses are tolerated as long as the reconstruction threshold is met

Not implemented in this version:

- malicious helper detection/correction
- cryptographic transport/authentication
- direct Flower integration
- optimized straggler scheduling

## Secure aggregation in this implementation

Each client encodes its local update as the value of a polynomial at helper evaluation points:

- the secret is placed at a distinguished point, `x = 0`
- random masks occupy additional source points
- helpers receive polynomial evaluations, sum them locally, and return only aggregated coded values
- the decoder interpolates the aggregated polynomial at `x = 0` to recover the aggregate

This is LCC-inspired because it uses Lagrange-coded interpolation matrices and the same encode -> helper compute -> decode workflow, but it is packaged as a reusable secure aggregation library rather than a task-specific oracle.

The current public secure-aggregation entrypoint is:

- `lcc_lib.aggregation.secure_aggregator.SecureAggregator`

with companion public modules:

- `lcc_lib.quantization.quantizer`
- `lcc_lib.coding.field_ops`
- `lcc_lib.coding.share_codec`
- `lcc_lib.runtime.in_memory_helpers`

## Secure clustering in this implementation

The clustering pipeline is practical by design:

- label assignment is performed locally in plaintext
- centroid updates are computed securely via grouped reductions
- grouped sums and grouped counts are reconstructed from helper responses
- centroids are recomputed from those secure grouped aggregates

This keeps the protocol reusable for federated clustering while avoiding unnecessary complexity in the first version.

## Running

Demo:

```bash
cd lcc-lib
python3 main.py
```

Tests:

```bash
cd lcc-lib
python3 -m pytest
```

Minimal secure aggregation example:

```python
import numpy as np

from lcc_lib.aggregation.secure_aggregator import SecureAggregationConfig, SecureAggregator
from lcc_lib.coding.field_ops import FieldConfig
from lcc_lib.coding.share_codec import ShareEncodingConfig
from lcc_lib.quantization.quantizer import QuantizationConfig

aggregator = SecureAggregator(
    SecureAggregationConfig(
        field_config=FieldConfig(modulus=2_147_483_647),
        quantization=QuantizationConfig(field_modulus=2_147_483_647, scale=65536),
        encoding=ShareEncodingConfig(num_helpers=5, privacy_threshold=2, reconstruction_threshold=3, seed=7),
    )
)

result = aggregator.aggregate(
    [np.array([0.5, 1.0]), np.array([1.5, -0.25])],
    round_id=1,
)
print(result.aggregated_flat_vector)
```

## Flower-oriented design notes

The public objects are shaped so they can later sit behind Flower strategies:

- `SecureAggregator`
- `GroupedSecureReducer`
- `SecureClustering`
- explicit config dataclasses for helper topology and quantization

Later Flower integration would mainly need transport/adaptation code to move client payloads into these protocol services and map decoded aggregates back into strategy updates.
