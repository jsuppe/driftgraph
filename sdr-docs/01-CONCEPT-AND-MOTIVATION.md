# 01 — Concept and Motivation

## The original idea

The project started with a question: what happens if you combine sparse distributed representations with a growing graph database, where learning creates new nodes locally instead of just altering existing weights?

The initial framing (verbatim from the session): "I am interested in SDR with applications to online neural networks. I am wondering about SDR in the context of locality of reference in large graph database, where backprop creates additional neurons locally instead of altering initial nodes. I'm wondering we should have a hybrid approach where we both update weights and add new notes at spawning, because inherently, everything is on a sparse graph."

## The plain-English version

Instead of a traditional neural network with a fixed grid of neurons that get tweaked during training, imagine a living graph that can grow. Every concept lives as a pattern spread across many nodes (the SDR part — like how the brain doesn't store "dog" in one neuron, it's a constellation of them).

When the network learns something new, it does two things simultaneously: it adjusts the strength of connections on nearby nodes that already exist (normal learning), and it sprouts new nodes right there in the neighborhood where the learning is happening (like a tree growing a new branch where the sunlight is).

Rather than updating nodes one at a time in a chain (which is slow), updates ripple across a cluster of related nodes simultaneously — like dropping a pebble in a pond.

## Why it could matter

Traditional models are fixed-size and retrained expensively. This system is online — always learning, always growing, never needing to stop and retrain from scratch. The graph database gives a natural way to store and traverse it efficiently. The system requires no backpropagation, no replay buffer, and produces an interpretable structure where you can examine which nodes represent which concepts.

## The biological parallel

This directly parallels two known biological mechanisms: adult neurogenesis (the hippocampus grows new neurons in regions of active learning) and synaptic plasticity (existing connections strengthen or weaken based on experience). The SDR encoding mirrors the sparse distributed coding observed throughout the neocortex, where only ~2% of neurons are active at any time and concepts are represented by their pattern of activity.

## What makes it novel

No existing work combines all of these pieces. HTM does SDR + local learning but has fixed architecture (no node spawning). Neurogenesis Deep Learning does node spawning but in traditional layer-based networks (no graph, no SDR). Progressive Networks grow architecture but rigidly (not local graph growth). Dynamic GNNs operate on graphs that change but as input data, not as the learning substrate itself. EWC protects old weights but without structural growth.

The synthesis — SDR encoding on a graph where learning simultaneously updates local weights AND spawns new nodes, with multi-node simultaneous updates — is genuinely novel territory.
