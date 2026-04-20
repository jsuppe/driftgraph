# 13 — Future Applications

## Continuous awareness substrate

The long-term vision: a system that takes in continuous sensory streams (audio, video, sensor data) and builds a living, growing representation of what it's experiencing, in real time, all the time. Not a classifier, not a search engine — a *mind* that accumulates experience.

The SDR graph's properties align naturally: it takes streaming patterns, recognizes what it's seen before, spawns nodes for novel patterns, builds associations through temporal co-occurrence, and grows structure that represents relationships. The benchmark validates the substrate; continuous awareness is what it's built for.

## Log analysis and development agents

### The use case

When an OLMo training run (or any ML training pipeline) throws an error at 3am, you want a system that remembers every past error, knows what usually comes before it, and can tell you what fixed it last time.

### Where the SDR graph wins over simpler tools

A validation matrix was developed comparing the SDR graph against simpler alternatives (Elasticsearch, vector databases, grep) across 7 capabilities:

| Capability | SDR graph | Simpler alternative | Winner |
|---|---|---|---|
| Find similar past log patterns | SDR overlap search, fuzzy | Elasticsearch, vector DB | Tie |
| Detect temporal sequences | Graph edges encode co-occurrence | Vector DB has no temporal model | Graph |
| Link logs to code locations | Stores metadata, but needs parsing | Grep/Zoekt for log strings | Simple |
| Learn from debugging sessions | Corrections reshape graph edges | No standard tool does this | Graph |
| Anomaly detection | Spawn event IS the anomaly signal | Statistical detectors need retraining | Graph |
| Compress log history | Nodes compress thousands of similar lines | Store everything or sample randomly | Graph |
| Provide context to LLM agent | Graph walk returns structured neighborhood | RAG returns flat similar chunks | Graph |

The graph wins on 5 of 7 capabilities. The wins are in the capabilities hardest to get any other way.

### Integration with existing tools

The system would layer on top of existing infrastructure: Zoekt for code search, Elasticsearch for raw log search, SDR graph for the learned intelligence layer. The graph connects to Zoekt via the existing android-source-explorer-mcp server wrapping Gerrit and Zoekt.

### Organizational memory

A further extension: connecting the log graph to Jira tickets, Slack conversations, git commits, and debugging sessions. The architecture would have two layers: a structured knowledge graph (Neo4j or SQLite) for explicit typed relationships (ticket X linked to log session Y), and the SDR graph within the log domain for fuzzy temporal pattern matching. The SDR graph provides the "looks like" intelligence; the structured layer provides the organizational context.

## Audio-native LLM inference

### The problem with current audio LLMs

Current pipeline: audio → transcribe to text → process text → generate text → synthesize audio. Transcription destroys information: tone, emphasis, hesitation, speaker identity, background sounds, emotional state.

### The proposal

Skip text entirely. Audio patterns get SDR-encoded by the biological cochlear encoder, go directly into the graph. The model learns to associate audio patterns with meanings without text as an intermediary.

The graph becomes the memory and association engine. A generative model (transformer) still handles generation. The graph tells the transformer what to attend to; the transformer does the computation.

### What's required

1. A cochlear SDR encoder that runs in real-time (<50ms latency)
2. An SDR graph that ingests streaming audio patterns
3. A bridge between graph context and transformer attention
4. Training data: paired audio + meaning without text intermediary

Items 1 and 2 exist or are straightforward to build. Items 3 and 4 are research problems.

## Graph-augmented OLMo

### Concept

Instead of storing everything in model weights, OLMo has a growing SDR graph as external memory. During training and inference, the model queries the graph for relevant context. The graph learns associations online — unlike a static vector database, it self-organizes.

### Architecture

- OLMo's transformer generates query representations
- Queries are SDR-encoded and matched against the graph
- Graph returns neighborhood context (matched nodes + graph walk)
- Context is injected as additional attention keys/values
- The graph grows during training as the model encounters new patterns

### What makes this different from RAG

RAG retrieves similar chunks from a static index. This system learns associations — "every time concept A appeared, concept B followed" — through the graph's temporal co-occurrence edges. The memory improves with use.

## Subvocal EMG speech recognition

An existing hardware project: a subvocal EMG speech recognition pendant (choker form factor, ADS1299 AFE, nRF5340, flex PCB, bone conduction mic for ground-truth labeling). The SDR graph could serve as the pattern memory for EMG signal classification — encoding EMG patterns as SDRs and learning to associate them with speech sounds through the growing graph. The always-on, online-learning properties of the SDR graph make it a natural fit for a wearable device that needs to adapt to its user over time.
