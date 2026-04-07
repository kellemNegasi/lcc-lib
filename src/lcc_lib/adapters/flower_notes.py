"""Notes for future Flower integration.

The current package intentionally keeps network/runtime concerns outside the
secure protocol layer. A future Flower strategy adapter would typically:

1. receive NumPy model updates from clients
2. pass them into `SecureAggregator`
3. map the decoded secure aggregate back into Flower strategy outputs
4. reuse `GroupedSecureReducer` or `SecureClustering` for federated clustering

No Flower dependency is included in this first version.
"""
