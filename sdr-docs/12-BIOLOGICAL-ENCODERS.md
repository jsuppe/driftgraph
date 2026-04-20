# 12 — Biological Encoders

## Motivation

The current system uses a pretrained ResNet-18 as its feature extractor — a powerful but biologically implausible component. Replacing it with encoders modeled on actual biological sensory pathways would make the entire pipeline biologically inspired end-to-end, strengthening the paper's thesis and opening the door to modalities (audio, sensor data) where pretrained neural networks don't exist.

## How the brain encodes vision

The mammalian visual pathway has well-characterized stages that map directly to implementable algorithms:

### Stage 1: Retinal processing (Difference of Gaussians)

Retinal ganglion cells don't send raw pixel values. Each cell compares the center of its receptive field against the surround — bright center on dark surround activates ON-center cells, dark center on bright surround activates OFF-center cells. This is computationally a Difference of Gaussians (DoG) filter applied to small overlapping patches.

**Implementation:** Apply DoG filters at multiple scales to the input image. Output is a contrast map — edges and boundaries are enhanced, uniform regions are suppressed.

### Stage 2: V1 simple cells (Gabor filter bank)

Primary visual cortex (V1) neurons are selective for oriented edges. A neuron fires for a vertical edge at position (x,y) but stays silent for a horizontal edge at the same position. These receptive fields are well-modeled by Gabor filters — sinusoidal gratings multiplied by Gaussian envelopes.

**Implementation:** Bank of Gabor filters at 8 orientations × 4 scales = 32 feature channels. Each channel responds to edges of a specific orientation and frequency at each spatial position.

### Stage 3: V1 complex cells (local max pooling)

Complex cells respond to edges regardless of exact position within their receptive field. They pool over the responses of simple cells with similar orientation preferences, providing local translation invariance.

**Implementation:** Max pooling within each Gabor channel over local spatial regions.

### Stage 4: Lateral inhibition (winner-take-all → SDR)

The most active neurons suppress their neighbors, ensuring only a sparse set fires at any time. This is the mechanism that produces sparse distributed representations in cortex.

**Implementation:** Take the top-k most active features across all channels. Set those to 1, everything else to 0. The result is an SDR.

## How the brain encodes audio

The auditory pathway has equally well-characterized stages:

### Stage 1: Cochlear decomposition (gammatone filterbank)

The cochlea is a frequency analyzer. Hair cells along the basilar membrane respond to different frequencies — low frequencies at one end (apex), high at the other (base). This tonotopic mapping is well-modeled by a gammatone filterbank.

**Implementation:** 64 gammatone filters spanning 20 Hz to 8000 Hz, applied to 25ms windows with 10ms hop. Output is a time-frequency representation similar to a spectrogram but with biologically accurate frequency resolution.

### Stage 2: Cochlear nucleus (onset detection)

The brain cares about change, not steady state. The cochlear nucleus detects onsets — "a 440Hz tone just started" rather than "a 440Hz tone is present." This is temporal derivative computation.

**Implementation:** Half-wave rectified temporal derivative of each frequency channel. Sustained tones produce near-zero output; transients produce strong responses.

### Stage 3: Lateral inhibition (spectral contrast)

Adjacent frequency bands inhibit each other, enhancing spectral peaks and suppressing noise floors. This improves the contrast between different sounds.

**Implementation:** Each frequency band's activity is divided by the average activity of its neighbors. Peaks become relatively stronger.

### Stage 4: Winner-take-all → SDR

Same as vision: top-k across all frequency-time bins produces the sparse binary output.

## The key property: modality-agnostic output

Both encoders produce the same output format: a 2048-bit SDR with ~80 active bits. The graph memory doesn't know or care whether the input was a picture, a sound, or anything else. It only sees sparse binary patterns.

This means multimodal integration happens naturally: patterns from different modalities that co-occur in time become graph neighbors because they're stored close together temporally. A doorbell-sound SDR and a person-at-door visual SDR develop strong edges simply through co-occurrence.

## Implementation plan

Both encoders are implementable in pure numpy — no neural network training required:

```
Visual: DoG(patches) → Gabor(8 orient × 4 scale) → MaxPool → TopK → SDR
Audio:  Gammatone(64ch, 25ms) → d/dt → SpectralContrast → TopK → SDR
```

### Validation experiment

Run the Gabor-based visual encoder on CIFAR-100 alongside the ResNet encoder. If the biological encoder gets within range (e.g., within 5-10 points), the paper can claim a fully biologically-inspired pipeline. If the gap is large, it becomes future work.

### Audio validation

Feed <linux-host>'s microphone through the gammatone encoder for 24 hours. Does the graph learn the acoustic structure of the environment? Does it distinguish office ambient noise from kitchen? Does it learn that the doorbell is followed by dog barking?
