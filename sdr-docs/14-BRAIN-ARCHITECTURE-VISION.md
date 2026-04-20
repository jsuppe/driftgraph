# 14 — Brain Architecture Vision

## The long-term goal

A large-scale online distributed SDR-based neural network modeled after human brain architecture. Not a replacement for transformers, but a complementary system where graph walks handle memory and association while matrix multiplication handles generation and prediction.

## Brain regions mapped to system components

### Neocortex → Network of SDR graphs

The neocortex has ~150,000 cortical columns, each about 1mm across. Each column learns a model of one aspect of the world. Columns in the same region share a modality (visual cortex columns all process vision) but each column learns different features.

**Mapping:** Each cortical column is a node in a regional SDR graph. Lateral connections between columns are graph edges. Each region (visual, auditory, motor, language) is a separate SDR graph. Within-region communication is lateral graph edges; between-region communication goes through the thalamic router.

The six-layered structure of each column maps to the hierarchical node structure: generation-0 nodes are like layer-4 input cells, refinement children are like layers 2/3 which send outputs to other columns.

### Hippocampus → Rapid memory buffer (our existing graph)

The hippocampus does rapid one-shot memory formation. When you experience something new, the hippocampus stores it immediately in a sparse pattern. This is exactly our spawn mechanism — one-shot node creation from a single input.

Over time (during sleep), important memories are consolidated — replayed back to the neocortex for slow integration into cortical models. This maps to our consolidation mechanism, but with a twist: in the brain, consolidation is a separate offline process (sleep), not inline with learning. A brain-inspired system might have a "sleep mode" where graph nodes are reviewed and either consolidated into cortical graphs or pruned.

The hippocampus is also where adult neurogenesis happens — new nodes being added to an existing network. This is the biological basis for our entire architecture.

**Two-speed learning:** Fast hippocampal binding for episodes (our spawn mechanism), slow cortical integration for general knowledge (our update mechanism with high importance protection). The brain uses both simultaneously, and so does our system.

### Thalamus → Attention router

Almost every signal between cortical regions passes through the thalamus. It's not just a relay — it gates what information flows where, based on attention and relevance.

**Mapping:** A learned routing table that maps activation patterns to destinations. When visual cortex activates a pattern, the thalamic router decides which other graphs need to see it. This isn't matrix multiplication (dense, every-to-every like transformer attention) — it's a sparse SDR overlap query against routing patterns.

"Does this visual pattern need to go to the language graph? The motor graph? Both?" The routing table itself could be an SDR graph, learning associations between cross-modal patterns.

### Basal ganglia → Action selection (reinforcement learning)

The basal ganglia evaluates competing action plans and selects one. In a distributed SDR system, this would be the mechanism that determines which graph walk led to a good outcome and reinforces those pathways.

**Mapping:** Reinforcement signals from outcomes (reward/punishment) propagate backward through the graph, strengthening edges on successful paths and weakening edges on unsuccessful ones. This is similar to our confusion penalty mechanism but generalized to arbitrary outcomes.

### Cerebellum → Prediction and timing

The cerebellum maintains a forward model: given the current state, what happens next? It sends prediction errors back to cortex when reality differs from prediction.

**Mapping:** The graph's temporal associations (which patterns follow which) naturally form a predictive model. When the next input doesn't match the predicted pattern (high novelty, low overlap with expected neighbors), a prediction error signal triggers enhanced learning — more aggressive spawning and updating.

## Graph walk vs matrix multiplication

### The fundamental difference

In a transformer, the core operation is: take a query, compute similarity against all keys, weight values by those similarities. This is O(N²) in sequence length, dense, and perfectly parallelizable on GPUs.

In the brain, the core operation is: a pattern activates, it spreads along connected pathways, and the network settles into a response. This is sparse (only active nodes participate), sequential (activation spreads over time), and energy-efficient.

### The tension

Graph walks are naturally sparse and interpretable but slow on current hardware (GPUs are designed for dense parallel operations). Matrix multiplication is dense and opaque but fast.

### The hybrid solution

A practical architecture uses both:
- SDR graph walks for memory retrieval and association (where sparsity is an advantage — you don't need to check every memory, just the ones connected to the current context)
- Matrix multiplication for generative/predictive computation (where parallelism matters — generating the next token requires dense computation over the vocabulary)

The graph tells the transformer what to attend to. The transformer does the actual generation. This is architecturally similar to retrieval-augmented generation, but with a self-organizing, growing, online-learning retrieval backend instead of a static vector database.

## Implementation considerations

### Distribution across machines

A network of SDR graphs (one per cortical region) naturally distributes across machines. Each region runs on its own server. The thalamic router handles cross-machine communication. Messages between regions are sparse SDR patterns — low bandwidth, high information density.

### Hardware alignment

SDR operations (bitwise AND, popcount, sparse index lookup) are simple and fast on CPUs. They don't benefit from GPU parallelism. A distributed SDR system might run better on a cluster of CPUs than on GPUs — which aligns with the brain's own architecture (many slow processors vs few fast ones).

Neuromorphic hardware (Intel Loihi, IBM TrueNorth) is specifically designed for sparse activation patterns and local learning rules. The SDR graph architecture maps naturally to neuromorphic chips, which could be a path to energy-efficient deployment.

## What needs to happen first

1. **Validate the substrate** (this paper — done)
2. **Biological encoders** (demonstrate modality-agnostic operation)
3. **Temporal learning** (extend from single-frame classification to sequence prediction)
4. **Multi-graph coordination** (two graphs communicating through a routing layer)
5. **Transformer integration** (graph context injected into transformer attention)
6. **Full brain architecture** (all regions, all connections, sleep consolidation)

Each step is a potential paper. The research arc could sustain multiple years of work.
