# Distributed SDR Architecture — Experiment Roadmap

## What we have now

- Single SDR graph memory, single machine
- CIFAR-100 benchmark (20 tasks, 100 classes, validated)
- Text SDR encoder experiment (stage 1, ready to run)
- All code runs on one process

## What we need to test

1. Can multiple specialized graph regions outperform a single monolithic graph?
2. Can a thalamic router reduce unnecessary cross-region queries?
3. Can myelination (access-pattern-based node migration) reduce cross-region latency?

## Experiment 1: Multi-region graph (validates the substrate)

### Concept

Split the monolithic graph into K regions. Each region owns a subset
of classes. When a query arrives, it could go to any region — but
only one region has the right answer. Without a router, you'd query
all regions (expensive). With a router, you query 1-2 regions (cheap).

### Implementation

```
class GraphRegion:
    """One region of the distributed graph. Same as SDRGraphMemory 
    but with a region_id and awareness of its partition."""
    def __init__(self, region_id, sdr_dim=2048, ...):
        self.region_id = region_id
        self.memory = SDRGraphMemory(sdr_dim=sdr_dim, ...)
        self.access_log = []  # for myelination analysis
    
    def query(self, sdr):
        result = self.memory.classify(sdr)
        self.access_log.append({
            'sdr_hash': hash(sdr.tobytes()),
            'matched_node': result,
            'timestamp': time.time(),
        })
        return result


class DistributedSDRGraph:
    """Multiple regions with a router layer."""
    def __init__(self, num_regions=4, sdr_dim=2048):
        self.regions = [GraphRegion(i, sdr_dim) for i in range(num_regions)]
        self.router = ThalamicRouter(num_regions, sdr_dim)
    
    def learn(self, sdr, label, region_id=None):
        if region_id is None:
            region_id = self.router.assign_region(sdr, label)
        self.regions[region_id].memory.learn(sdr, label)
        self.router.learn_routing(sdr, region_id)
    
    def classify(self, sdr):
        # Without router: query ALL regions (baseline)
        # With router: query only predicted regions
        target_regions = self.router.route(sdr)
        
        votes = {}
        for rid in target_regions:
            result = self.regions[rid].query(sdr)
            if result is not None:
                votes[result] = votes.get(result, 0) + 1
        
        return max(votes, key=votes.get) if votes else None
```

### What we measure

- Accuracy: multi-region vs single monolithic graph
- Queries saved: how many regions does the router skip?
- Routing accuracy: does the router send queries to the right region?

### How to run on CIFAR-100

Split 100 classes into K=4 regions of 25 classes each.
During training, each class's data goes to its assigned region.
During testing, the router must figure out which region to query.

Baseline: query all 4 regions, take majority vote.
With router: query 1-2 regions based on router prediction.

Success: router achieves >90% routing accuracy AND total accuracy
matches or exceeds the monolithic graph.


## Experiment 2: Thalamic router (validates selective forwarding)

### Concept

The router is itself a small SDR graph. It learns associations between
input patterns and destination regions. When a new query arrives,
the router encodes it, matches against its routing graph, and returns
the top-K most likely destination regions.

### Implementation

```
class ThalamicRouter:
    def __init__(self, num_regions, sdr_dim=2048, router_sdr_dim=512):
        self.num_regions = num_regions
        # Small, fast routing graph
        # Uses lower-dimensional SDRs for speed
        self.routing_graph = SDRGraphMemory(
            sdr_dim=router_sdr_dim,
            match_threshold=0.15,  # permissive - better to over-route
            prune_after=999999,
        )
        # Dimensionality reduction for routing
        # Full SDR (2048) → routing SDR (512)
        self.route_projection = np.random.default_rng(99).standard_normal(
            (sdr_dim, router_sdr_dim)).astype(np.float32)
        norms = np.linalg.norm(self.route_projection, axis=0, keepdims=True)
        self.route_projection /= (norms + 1e-8)
        
        # Suppression thresholds (reticular nucleus)
        self.thresholds = np.ones(num_regions) * 0.15
        self.region_activity = np.zeros(num_regions)
    
    def _to_route_sdr(self, full_sdr):
        """Project full SDR to compact routing SDR."""
        projected = full_sdr.astype(np.float32) @ self.route_projection
        route_sdr = np.zeros(512, dtype=np.uint8)
        top_k = np.argpartition(projected, -20)[-20:]
        route_sdr[top_k] = 1
        return route_sdr
    
    def learn_routing(self, sdr, correct_region):
        """Learn that this SDR pattern belongs in this region."""
        route_sdr = self._to_route_sdr(sdr)
        self.routing_graph.learn(route_sdr, label=correct_region)
    
    def route(self, sdr, max_regions=2):
        """Decide which regions to query for this SDR."""
        route_sdr = self._to_route_sdr(sdr)
        
        # Get routing graph's prediction
        nearest = self.routing_graph._find_nearest(route_sdr, k=10)
        
        # Aggregate votes by region
        region_scores = np.zeros(self.num_regions)
        for node_id, score in nearest:
            node = self.routing_graph.nodes[node_id]
            if node.label is not None:
                region_scores[node.label] += score
        
        # Apply suppression (reticular nucleus)
        region_scores -= self.thresholds
        
        # Return top-K regions with positive scores
        candidates = np.argsort(region_scores)[::-1]
        result = []
        for r in candidates[:max_regions]:
            if region_scores[r] > 0:
                result.append(int(r))
        
        # Fallback: if router has no idea, query all
        if not result:
            result = list(range(self.num_regions))
        
        return result
    
    def update_suppression(self, active_region, confidence):
        """Reticular nucleus: suppress other regions when one is confident."""
        self.region_activity *= 0.95  # decay
        self.region_activity[active_region] += confidence
        
        for r in range(self.num_regions):
            if r != active_region and self.region_activity[active_region] > 0.8:
                self.thresholds[r] = min(0.5, self.thresholds[r] + 0.01)
            else:
                self.thresholds[r] = max(0.10, self.thresholds[r] - 0.005)
    
    def assign_region(self, sdr, label):
        """Assign a class to a region (used during training setup)."""
        # Simple: hash the label to a region
        # Better: cluster classes by SDR similarity
        return label % self.num_regions
```

### What we measure

- Routing accuracy: % of queries routed to the correct region
- Queries saved: average regions queried per classification (target: <2 out of K)
- Routing speed: time to make routing decision vs time to query a region
- Suppression effect: does the reticular mechanism improve or hurt?

### Key questions this answers

- Can a small SDR graph (512d, ~1000 nodes) learn to route for a 
  large memory graph (2048d, ~13000 nodes)?
- How quickly does routing accuracy converge?
- Does suppression help in practice or just add noise?


## Experiment 3: Myelination (validates access-pattern optimization)

### Concept

Track which nodes are accessed together across regions.
Identify "hot cross-links" (frequent traversals between regions).
Simulate node migration and measure latency reduction.

### Implementation

```
class MyelinationTracker:
    """Tracks cross-region access patterns and recommends migrations."""
    
    def __init__(self, num_regions):
        self.num_regions = num_regions
        # cross_region_traffic[i][j] = count of queries that 
        # needed both region i and region j
        self.cross_traffic = np.zeros((num_regions, num_regions), dtype=int)
        
        # Per-node access counts from each region
        # node_affinity[node_id] = {region_id: access_count}
        self.node_affinity = defaultdict(lambda: defaultdict(int))
        
        # Track query sequences
        self.recent_queries = []  # (timestamp, region_id, node_id)
    
    def record_access(self, region_id, node_id, timestamp):
        """Record that a node in region_id was accessed."""
        self.node_affinity[node_id][region_id] += 1
        self.recent_queries.append((timestamp, region_id, node_id))
        
        # Check for cross-region patterns in recent window
        window = [q for q in self.recent_queries[-20:] 
                  if timestamp - q[0] < 1.0]
        regions_in_window = set(q[1] for q in window)
        for r1 in regions_in_window:
            for r2 in regions_in_window:
                if r1 < r2:
                    self.cross_traffic[r1, r2] += 1
    
    def recommend_migrations(self, top_k=10):
        """Find nodes that would benefit from being replicated 
        to another region."""
        candidates = []
        for node_id, affinities in self.node_affinity.items():
            if len(affinities) < 2:
                continue
            
            # Find home region (most accesses)
            home = max(affinities, key=affinities.get)
            home_count = affinities[home]
            
            # Find best migration target
            for region, count in affinities.items():
                if region != home and count > home_count * 0.3:
                    # This node is accessed significantly from another region
                    candidates.append({
                        'node_id': node_id,
                        'home_region': home,
                        'target_region': region,
                        'home_accesses': home_count,
                        'target_accesses': count,
                        'benefit_score': count / (home_count + count),
                    })
        
        candidates.sort(key=lambda c: c['benefit_score'], reverse=True)
        return candidates[:top_k]
    
    def simulate_migration(self, distributed_graph, migrations):
        """Simulate moving nodes and measure latency improvement."""
        # Before: count cross-region hops for recent queries
        before_hops = sum(1 for _, r, n in self.recent_queries[-1000:]
                         if self._is_cross_region(r, n, distributed_graph))
        
        # Apply migrations (replicate nodes to target regions)
        for m in migrations:
            src = distributed_graph.regions[m['home_region']]
            dst = distributed_graph.regions[m['target_region']]
            node = src.memory.nodes.get(m['node_id'])
            if node:
                # Progressive replication: copy node to target
                dst.memory.learn(node.sdr, node.label)
        
        # After: recount (queries to migrated nodes now hit local region)
        after_hops = sum(1 for _, r, n in self.recent_queries[-1000:]
                        if self._is_cross_region(r, n, distributed_graph))
        
        return {
            'migrations': len(migrations),
            'before_cross_hops': before_hops,
            'after_cross_hops': after_hops,
            'reduction': (before_hops - after_hops) / max(before_hops, 1),
        }
```

### What we measure

- Cross-region traffic volume before and after migration
- Which nodes are migration candidates (are they semantically meaningful?)
- Latency reduction from progressive replication
- How quickly the system converges to optimal placement

### Key questions this answers

- Do access patterns form stable clusters (myelination is worthwhile)?
- Or are access patterns random (myelination wastes effort)?
- How many nodes need to migrate to capture most of the benefit?
  (expect 80/20 rule: 20% of nodes account for 80% of cross-traffic)


## Execution plan

### Phase A: Multi-region + router (1-2 days)

Build DistributedSDRGraph and ThalamicRouter.
Run on CIFAR-100 with K=4 regions.
Measure routing accuracy and queries saved.

Deliverable: "Router correctly predicts target region X% of the time,
reducing queries by Y% with no accuracy loss."

### Phase B: Myelination tracking (1 day)

Add MyelinationTracker to Phase A system.
Run CIFAR-100, collect access patterns.
Generate migration recommendations.
Simulate migrations, measure cross-region traffic reduction.

Deliverable: "Z% of cross-region traffic is eliminated by migrating
N nodes (W% of total), following an 80/20 pattern."

### Phase C: Combined + scaling analysis (1-2 days)

Run both together. Measure combined effect.
Extrapolate: at 1000 classes across 10 regions, what would
the routing accuracy and migration benefit look like?

Deliverable: architecture specification for a truly distributed
SDR graph with biological optimization.


## What this proves for the paper / future work

If Experiment 1 works: multi-region SDR graphs are viable.
If Experiment 2 works: sparse routing beats broadcast.
If Experiment 3 works: access-pattern-based optimization beats static partitioning.

All three together: the biological brain's architecture (cortical regions +
thalamic routing + myelination) isn't just a metaphor — it's an engineering
blueprint for distributed graph memory systems.

This becomes paper #2 in the research arc.
