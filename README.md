# `lcc-lib`

`lcc-lib` is a small reusable Python library for LCC-inspired secure aggregation and secure clustering. The sibling `lcc_fl` directory was used only as a mathematical reference for finite-field quantization and Lagrange-style encoding/decoding; the code in this package is redesigned around reusable library boundaries instead of notebook-style workload coupling.

## What is implemented

- Protocol-first secure aggregation for NumPy vectors or tensor lists:
  - flatten -> quantize -> share -> helper aggregate -> reconstruct -> unflatten
  - deterministic in-process helper/shareholder simulation
  - direct sums and arithmetic means with `SecureAggregator`
  - client-side encoding and server-side weighted sums with `ClientPayloadEncoder` and `EncodedShareAggregator`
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

- `quantization/`: deterministic real-to-field conversion
- `coding/`: low-level finite-field and share-coding primitives
- `aggregation/`: the direct and pre-encoded aggregation APIs
- `runtime/`: helper transport/runtime simulation only

## Security model and scope

This library provides deterministic, in-process simulations of Lagrange-coded aggregation. Use simulated inputs to evaluate the protocol. The client encoder uses a deterministic, non-cryptographic seed derivation that can reuse masks across clients or repeated encodings for a client and round. The simulation provides no production privacy guarantee, authenticated transport, or malicious-helper detection.

The decoder requires the configured reconstruction threshold, which defaults to `privacy_threshold + 1`. Both aggregation entry points in `lcc_lib.aggregation` currently require every configured helper to receive a share from every contributing client. The compatibility API used by `main.py` can simulate missing helper responses as long as its reconstruction threshold is met.

## Secure aggregation in this implementation

![Encoded aggregation architecture showing client-side encoding, helper-side share summation, and weighted sum reconstruction](assets/figure.svg)

Each client encodes its local update as the value of a polynomial at helper evaluation points:

- the secret is placed at a distinguished point, which defaults to `x = 0`
- random masks occupy additional source points
- helpers receive polynomial evaluations, sum them locally, and return only aggregated coded values
- the decoder interpolates the aggregated polynomial at the secret point to recover the aggregate

This is LCC-inspired because it uses Lagrange-coded interpolation matrices and the same encode -> helper compute -> decode workflow, but it is packaged as a reusable secure aggregation library rather than a task-specific oracle.

The aggregation APIs in `lcc_lib.aggregation` support NumPy arrays and lists of tensors. All clients in a round must use matching tensor layouts.

- `SecureAggregator.aggregate()` takes plaintext inputs and simulates the full round. It returns a sum by default or an arithmetic mean with `compute_mean=True`.
- `ClientPayloadEncoder.encode()` returns an `EncodedClientUpdate` containing tensor layout metadata and one share per helper.
- `EncodedShareAggregator.aggregate_encoded()` takes the encoded updates and reconstructs the weighted sum through the in-process helper runtime.

## Secure clustering in this implementation

The clustering pipeline is practical by design:

- label assignment is performed locally in plaintext
- centroid updates are computed securely via grouped reductions
- grouped sums and grouped counts are reconstructed from helper responses
- centroids are recomputed from those secure grouped aggregates

This keeps the protocol reusable for federated clustering while avoiding unnecessary complexity in the first version.

## Running

Use Python 3.12 or later. From the repository root, install the library and its test dependencies, then run the tests.

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

Run `python main.py` to see aggregation and clustering through the package-root compatibility API.

### Direct aggregation

```python
import numpy as np

from lcc_lib.aggregation import SecureAggregationConfig, SecureAggregator
from lcc_lib.coding.field_ops import FieldConfig
from lcc_lib.coding.share_codec import ShareEncodingConfig
from lcc_lib.quantization.quantizer import QuantizationConfig

aggregator = SecureAggregator(
    SecureAggregationConfig(
        field_config=FieldConfig(modulus=2_147_483_647),
        quantization=QuantizationConfig(field_modulus=2_147_483_647, scale=65536),
        encoding=ShareEncodingConfig(
            num_helpers=5, privacy_threshold=2, reconstruction_threshold=3, seed=7
        ),
    )
)

result = aggregator.aggregate(
    [np.array([0.5, 1.0]), np.array([1.5, -0.25])],
    round_id=1,
)
print(result.aggregated_flat_vector)  # [2.   0.75]
```

### Client-side encoding and weighted sums

Use the same configuration and round ID on the client and aggregator sides. Use a unique client ID for each contributor in the round. Callers must keep the configuration and round ID in sync because encoded updates omit them.

```python
import numpy as np

from lcc_lib.aggregation import (
    ClientPayloadEncoder,
    EncodedShareAggregator,
    SecureAggregationConfig,
)

config = SecureAggregationConfig()
encoder = ClientPayloadEncoder(config)
aggregator = EncodedShareAggregator(config)
round_id = 1

updates = [
    encoder.encode(np.array([0.5, 1.0]), client_id="a", round_id=round_id, weight=2.0),
    encoder.encode(np.array([1.5, -0.25]), client_id="b", round_id=round_id, weight=1.0),
]
result = aggregator.aggregate_encoded(updates, round_id=round_id)

print(result.aggregated_flat_vector)  # [2.5  1.75]
```

Each client multiplies its input by `weight` before quantization. The encoded aggregator always returns a weighted sum, even when `compute_mean=True`. To obtain a weighted mean, divide by the known, nonzero sum of weights. The result's `max_abs_error` is `NaN` because the aggregator has no plaintext baseline.

The encoder checks the signed field range for each client separately. Callers must also ensure that the sum of the rounded, scaled contributions for each component stays within `[-(p - 1) / 2, (p - 1) / 2]`, where `p` is the field modulus. A sum outside that range can wrap silently.

## Flower-oriented design notes

The public objects are shaped so they can later sit behind Flower strategies:

- `SecureAggregator`
- `GroupedSecureReducer`
- `SecureClustering`
- explicit config dataclasses for helper topology and quantization

A Flower integration would need a transport for helper shares, authenticated client and round identities, and an adapter that maps decoded aggregates back to strategy updates.
