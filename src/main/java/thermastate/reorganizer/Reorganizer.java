/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

package thermastate.reorganizer;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import thermastate.agent.LeafAgent;
import thermastate.index.ColdInnerNode;
import thermastate.index.HotWriteLeaf;
import thermastate.index.Index;
import thermastate.index.InnerNode;
import thermastate.index.Leaf;
import thermastate.index.Node;
import thermastate.monitor.LeafStats;
import thermastate.monitor.MonitorSummary;
import thermastate.monitor.TemperatureMonitor;

/**
 * Background reorganizer — bridges monitoring signals to rebuild actions.
 */
public final class Reorganizer implements Runnable {

    private static final Logger LOG = LoggerFactory.getLogger(Reorganizer.class);
    private static final long DEFAULT_INTERVAL_MS = 2000;
    /** Highest-level (whole-tree) rebuild period. Override with thermastate.reorg.top.interval.ms. */
    private static final long DEFAULT_TOP_REBUILD_INTERVAL_MS = 5L * 60L * 1000L;

    private final Index index;
    private final TemperatureMonitor monitor;
    private final ActivityTracker activityTracker;
    private final IntervalActivityTracker intervalActivityTracker = new IntervalActivityTracker();
    private final DriftDetector driftDetector;
    private final IntervalLock intervalLock;
    private final long intervalMs;
    private long topRebuildIntervalNs;
    private long lastTopRebuildNs;

    private LeafAgent leafAgent;

    private volatile boolean running;
    private Thread thread;

    private final AtomicLong scanCount = new AtomicLong();
    private final AtomicLong rebuildCount = new AtomicLong();
    private final AtomicLong deltaRebuildCount = new AtomicLong();
    private final AtomicLong deltaOpsReplayed = new AtomicLong();
    private final AtomicLong agentDecisionCount = new AtomicLong();
    private final AtomicLong heuristicFallbackCount = new AtomicLong();
    private volatile int lastCandidateCount;
    private volatile int lastIntervalCandidateCount;
    private volatile double lastDriftScore;
    private volatile boolean globalRebuildSignaled;

    /** Package-private test hook invoked during lock-free Phase 2 of subtree rebuild. */
    volatile Runnable phase2Hook;

    private volatile Map<Leaf, LeafStats> lastLeafStats;

    public Reorganizer(Index index, TemperatureMonitor monitor,
                       ActivityTracker activityTracker, DriftDetector driftDetector,
                       IntervalLock intervalLock) {
        this(index, monitor, activityTracker, driftDetector, intervalLock, DEFAULT_INTERVAL_MS);
    }

    public Reorganizer(Index index, TemperatureMonitor monitor,
                       ActivityTracker activityTracker, DriftDetector driftDetector,
                       IntervalLock intervalLock, long intervalMs) {
        this.index = index;
        this.monitor = monitor;
        this.activityTracker = activityTracker;
        this.driftDetector = driftDetector;
        this.intervalLock = intervalLock;
        this.intervalMs = intervalMs;
        this.topRebuildIntervalNs = Math.max(0L,
            Long.getLong("thermastate.reorg.top.interval.ms", DEFAULT_TOP_REBUILD_INTERVAL_MS))
            * 1_000_000L;
        this.lastTopRebuildNs = System.nanoTime();
        index.setIntervalLock(intervalLock);
        index.setDriftDetector(driftDetector);
    }

    public void setLeafAgentModel(String modelPath) {
        if (modelPath != null && !modelPath.isEmpty() && index.getModelPath() == null) {
            index.setModelPath(modelPath);
        }
        try {
            this.leafAgent = LeafAgent.load(modelPath);
            LOG.info("Reorganizer: LeafAgent loaded from {}", modelPath);
        } catch (Exception e) {
            LOG.warn("Reorganizer: failed to load LeafAgent from {} — "
                     + "falling back to heuristic. Cause: {}",
                     modelPath, e.getMessage());
            this.leafAgent = null;
        }
    }

    public boolean hasLeafAgent() { return leafAgent != null; }
    public long getAgentDecisionCount() { return agentDecisionCount.get(); }
    public long getHeuristicFallbackCount() { return heuristicFallbackCount.get(); }
    public long getDeltaRebuildCount() { return deltaRebuildCount.get(); }
    public long getDeltaOpsReplayed() { return deltaOpsReplayed.get(); }

    public synchronized void start() {
        if (running) return;
        running = true;
        lastTopRebuildNs = System.nanoTime();
        thread = new Thread(this, "thermastate-reorganizer");
        thread.setDaemon(true);
        thread.start();
        LOG.info("Reorganizer started (interval={}ms, topRebuild={}ms, agent={})",
                 intervalMs, topRebuildIntervalNs / 1_000_000L,
                 leafAgent != null ? "RL" : "heuristic");
    }

    public synchronized void stop() {
        running = false;
        if (thread != null) {
            thread.interrupt();
            try {
                thread.join(5000);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            thread = null;
        }
        if (leafAgent != null) {
            leafAgent.close();
            leafAgent = null;
        }
        LOG.info("Reorganizer stopped (scans={} rebuilds={} agentDecisions={} heuristic={})",
                 scanCount.get(), rebuildCount.get(),
                 agentDecisionCount.get(), heuristicFallbackCount.get());
    }

    @Override
    public void run() {
        while (running) {
            try {
                Thread.sleep(intervalMs);
                if (!running) break;
                scan();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                break;
            }
        }
    }

    void scan() {
        scanCount.incrementAndGet();

        MonitorSummary summary = monitor.getSummary();
        if (summary == null || summary.totalOps() == 0) {
            if (topRebuildDue()) {
                rebuildTopLevel("interval " + (topRebuildIntervalNs / 1_000_000L) + "ms");
            }
            return;
        }

        Map<Leaf, LeafStats> leafStats = new HashMap<>();
        for (LeafStats s : summary.leafStats()) {
            leafStats.put(s.node(), s);
        }

        activityTracker.update(leafStats, summary.totalOps());
        Set<Leaf> candidates = activityTracker.getCandidates();
        lastCandidateCount = candidates.size();
        lastLeafStats = leafStats;

        // Aggregate per-leaf access to interval roots (leaf's direct parent routing node)
        Map<Node, Long> intervalOps = new HashMap<>();
        for (Map.Entry<Leaf, LeafStats> e : leafStats.entrySet()) {
            Index.ParentRef ref = index.findParent(e.getKey());
            if (ref == null) continue;
            Node intervalRoot = ref.parent;
            long ops = e.getValue().readCount() + e.getValue().writeCount();
            intervalOps.merge(intervalRoot, ops, Long::sum);
        }
        intervalActivityTracker.update(intervalOps, summary.totalOps());
        Set<Node> candidateIntervals = new HashSet<>(intervalActivityTracker.getCandidates());
        // Merge size-driven forced rebuilds (single-node ceiling overflow)
        candidateIntervals.addAll(index.drainForcedRebuilds());
        lastIntervalCandidateCount = candidateIntervals.size();

        int u_t = driftDetector.update(candidates);
        lastDriftScore = driftDetector.getDriftScore();

        LOG.debug("scan #{}: candidates={} intervals={} drift={} u_t={}",
                  scanCount.get(), lastCandidateCount, lastIntervalCandidateCount,
                  String.format("%.3f", lastDriftScore), u_t);

        if (!candidateIntervals.isEmpty()) {
            executeSubtreeRebuilds(candidateIntervals, leafStats);
        }

        if (driftDetector.shouldGlobalRebuild()) {
            rebuildTopLevel(String.format(
                "drift g_t=%s u_t=%d/%d checks=%d/%d",
                String.format("%.3f", lastDriftScore),
                u_t, driftDetector.totalRegions(),
                driftDetector.getConsecutiveCheckCount(), DriftDetector.P_CHECKS));
        } else if (topRebuildDue()) {
            rebuildTopLevel("interval " + (topRebuildIntervalNs / 1_000_000L) + "ms");
        }
    }

    private boolean topRebuildDue() {
        return System.nanoTime() - lastTopRebuildNs >= topRebuildIntervalNs;
    }

    /** Replace the root tree. The next interval rebuild is 5 minutes after this attempt. */
    private void rebuildTopLevel(String reason) {
        globalRebuildSignaled = true;
        lastTopRebuildNs = System.nanoTime();
        LOG.info("Top-level rebuild triggered ({})", reason);
        try {
            if (GlobalRebuilder.rebuild(index)) {
                LOG.info("Top-level rebuild complete");
            }
        } catch (Exception e) {
            LOG.warn("Top-level rebuild failed: {}", e.getMessage());
        }
    }

    void setTopRebuildIntervalMs(long intervalMs) {
        this.topRebuildIntervalNs = Math.max(0L, intervalMs) * 1_000_000L;
    }

    /**
     * Three-phase asynchronous subtree reconstruction (paper Stage 2):
     *
     * <pre>
     * Phase 1 (brief write lock over subtree routers):
     *   - Attach per-leaf DeltaBuffer to every HotWriteLeaf in the subtree.
     *   - Record writeEpoch across subtree routers.
     *   - For subtrees containing non-HotWrite leaves, snapshot entries briefly;
     *     for pure HotWriteLeaf subtrees, base arrays are now frozen so even
     *     snapshotting runs lock-free in Phase 2.
     *
     * Phase 2 (lock-free Copy-on-Rebuild):
     *   - Online reads/writes remain unblocked (HotWriteLeaf writes go to delta).
     *   - Snapshot (if pure HotWriteLeaf), sort, run LeafAgent / heuristic layout,
     *     build newSubtree, and pre-register its routing locks.
     *
     * Phase 3 (brief write lock: ref.parent -> subtree routers, top-down):
     *   - Verify intervalRoot is still attached and not retired.
     *   - If any non-delta mutation occurred during Phase 2, refresh snapshot safely.
     *   - Replay all HotWriteLeaf delta buffers onto newSubtree in FIFO order.
     *   - Atomically swap child pointer, mark old subtree retired, clear pendingDelta.
     * </pre>
     */
    private void executeSubtreeRebuilds(Set<Node> candidateIntervals,
                                        Map<Leaf, LeafStats> stats) {
        for (Node intervalRoot : candidateIntervals) {
            if (!(intervalRoot instanceof InnerNode || intervalRoot instanceof ColdInnerNode)) {
                continue;
            }
            if (intervalRoot.isRetired()) continue;

            try {
                rebuildSingleInterval(intervalRoot, stats);
            } catch (Exception e) {
                LOG.warn("Subtree rebuild failed for {}: {}", intervalRoot, e.getMessage());
            }
        }
    }

    private void rebuildSingleInterval(Node intervalRoot, Map<Leaf, LeafStats> stats) {
        Index.ParentRef ref = index.findParent(intervalRoot);
        if (ref == null) return;

        // Collect subtree routers in deterministic top-down preorder for deadlock-free locking
        List<Node> subtreeRouters = index.collectRoutingNodesPreorder(intervalRoot);
        if (subtreeRouters.isEmpty()) return;

        Map<HotWriteLeaf, Leaf.DeltaBuffer> deltas = new LinkedHashMap<>();
        List<Index.IntEntry> snapshotEntries = null;
        long snapshotEpoch = 0;
        boolean hasNonHotWriteLeaves = false;
        float regionFr = 0.5f;
        float regionFw = 0.5f;
        boolean deltasInstalled = false;

        // ── Phase 1: brief write lock to install HotWriteLeaf delta logs ──
        lockAllWrite(subtreeRouters);
        try {
            if (intervalRoot.isRetired()) return;

            List<Leaf> leaves = index.collectLeavesInSubtree(intervalRoot);
            if (leaves.isEmpty()) return;

            // Aggregate observed read/write frequencies for this interval
            long totalReads = 0;
            long totalWrites = 0;
            for (Leaf leaf : leaves) {
                LeafStats ls = (stats != null) ? stats.get(leaf) : null;
                if (ls != null) {
                    totalReads += ls.readCount();
                    totalWrites += ls.writeCount();
                }
                if (leaf instanceof HotWriteLeaf) {
                    HotWriteLeaf hw = (HotWriteLeaf) leaf;
                    Leaf.DeltaBuffer db = new Leaf.DeltaBuffer();
                    hw.pendingDelta = db;
                    deltas.put(hw, db);
                } else {
                    hasNonHotWriteLeaves = true;
                }
            }
            deltasInstalled = !deltas.isEmpty();

            long totalRw = totalReads + totalWrites;
            if (totalRw > 0) {
                regionFr = (float) totalReads / totalRw;
                regionFw = (float) totalWrites / totalRw;
            }

            snapshotEpoch = sumWriteEpoch(subtreeRouters);

            // If non-HotWrite leaves exist, take a quick memory copy under the brief lock
            // because those leaves do not divert writes into a delta log.
            if (hasNonHotWriteLeaves) {
                snapshotEntries = index.snapshotSubtreeEntries(intervalRoot);
            }
        } finally {
            unlockAllWrite(subtreeRouters);
        }

        boolean published = false;
        try {
            // ── Phase 2: lock-free Copy-on-Rebuild ──
            if (snapshotEntries == null) {
                // Pure HotWriteLeaf subtree: base arrays are frozen while pendingDelta != null
                snapshotEntries = index.snapshotSubtreeEntries(intervalRoot);
            }

            if (snapshotEntries.isEmpty() && !deltasInstalled) {
                return;
            }

            boolean[] usedAgent = new boolean[1];
            Node newSubtree = snapshotEntries.isEmpty()
                ? null
                : index.buildSubtreeFromSnapshot(
                      intervalRoot, snapshotEntries, regionFr, regionFw, usedAgent);

            if (newSubtree != null) {
                index.registerSubtreeLocks(newSubtree);
            }

            // Optional hook for concurrent integration tests during lock-free Phase 2
            Runnable hook = this.phase2Hook;
            if (hook != null) {
                hook.run();
            }

            // ── Phase 3: brief write lock to replay deltas & atomically publish ──
            List<Node> publishLocks = buildPublishLockOrder(ref.parent, subtreeRouters);
            lockAllWrite(publishLocks);
            try {
                Node current = index.childAt(ref);
                if (current != intervalRoot || intervalRoot.isRetired()) {
                    // Tree structure changed (e.g. global rebuild); preserve any delta ops
                    // onto the old leaves before detaching (no-op if retired globally).
                    return;
                }

                // Safety check: if any non-delta mutation (non-HW leaf write or gap fill)
                // happened during lock-free Phase 2, refresh from current state under lock.
                long currentEpoch = sumWriteEpoch(subtreeRouters);
                if (currentEpoch != snapshotEpoch || newSubtree == null) {
                    List<Index.IntEntry> latest = index.snapshotSubtreeEntries(intervalRoot);
                    if (latest.isEmpty() && allDeltasEmpty(deltas)) {
                        return;
                    }
                    if (!latest.isEmpty()) {
                        newSubtree = index.buildSubtreeFromSnapshot(
                            intervalRoot, latest, regionFr, regionFw, usedAgent);
                    } else {
                        // Only delta writes exist on an initially empty HotWriteLeaf subtree
                        newSubtree = InnerNode.create(
                            Math.max(1, intervalRoot.capacity()),
                            intervalRoot.lower(), intervalRoot.upper());
                    }
                    index.registerSubtreeLocks(newSubtree);
                }

                // Replay all HotWriteLeaf delta logs onto the new subtree
                int replayed = 0;
                for (Leaf.DeltaBuffer delta : deltas.values()) {
                    replayed += index.replayDeltaToSubtree(newSubtree, delta);
                }

                // Atomic publication + retire old subtree
                index.replaceChild(ref.parent, ref.position, newSubtree);
                index.markSubtreeRetired(intervalRoot);

                // Clear pendingDelta while holding exclusive write lock
                for (HotWriteLeaf hw : deltas.keySet()) {
                    hw.pendingDelta = null;
                }
                published = true;

                rebuildCount.incrementAndGet();
                if (deltasInstalled) {
                    deltaRebuildCount.incrementAndGet();
                }
                if (replayed > 0) {
                    deltaOpsReplayed.addAndGet(replayed);
                }
                if (usedAgent[0]) {
                    agentDecisionCount.incrementAndGet();
                } else {
                    heuristicFallbackCount.incrementAndGet();
                }

                LOG.info("Subtree rebuilt [{}]: interval=[{},{}] fanout {}->{} fr={} fw={} deltaOps={}",
                         usedAgent[0] ? "RL" : "heuristic",
                         intervalRoot.lower(), intervalRoot.upper(),
                         intervalRoot.capacity(), newSubtree.capacity(),
                         String.format("%.2f", regionFr), String.format("%.2f", regionFw),
                         replayed);
            } finally {
                unlockAllWrite(publishLocks);
            }

            intervalActivityTracker.reset(intervalRoot);
        } finally {
            // Rollback safeguard: if Phase 2/3 aborted before publication, replay any
            // buffered delta ops back onto their original HotWriteLeaves and clear pendingDelta.
            if (!published && deltasInstalled) {
                lockAllWrite(subtreeRouters);
                try {
                    for (Map.Entry<HotWriteLeaf, Leaf.DeltaBuffer> e : deltas.entrySet()) {
                        HotWriteLeaf hw = e.getKey();
                        Leaf.DeltaBuffer db = e.getValue();
                        hw.pendingDelta = null;
                        if (!db.isEmpty()) {
                            db.replay(hw);
                        }
                    }
                } finally {
                    unlockAllWrite(subtreeRouters);
                }
            }
        }
    }

    private void lockAllWrite(List<Node> nodes) {
        for (int i = 0; i < nodes.size(); i++) {
            intervalLock.writeLock(nodes.get(i));
        }
    }

    private void unlockAllWrite(List<Node> nodes) {
        for (int i = nodes.size() - 1; i >= 0; i--) {
            intervalLock.writeUnlock(nodes.get(i));
        }
    }

    private static List<Node> buildPublishLockOrder(Node parent, List<Node> subtreeRouters) {
        List<Node> order = new ArrayList<>(subtreeRouters.size() + 1);
        if (parent != null) {
            order.add(parent);
        }
        for (Node n : subtreeRouters) {
            if (n != parent) {
                order.add(n);
            }
        }
        return order;
    }

    private static long sumWriteEpoch(List<Node> routers) {
        long sum = 0;
        for (Node n : routers) {
            sum += n.writeEpoch();
        }
        return sum;
    }

    private static boolean allDeltasEmpty(Map<HotWriteLeaf, Leaf.DeltaBuffer> deltas) {
        for (Leaf.DeltaBuffer db : deltas.values()) {
            if (!db.isEmpty()) return false;
        }
        return true;
    }

    public long getScanCount() { return scanCount.get(); }
    public long getRebuildCount() { return rebuildCount.get(); }
    public boolean isRunning() { return running; }
    public int getLastCandidateCount() { return lastCandidateCount; }
    public int getLastIntervalCandidateCount() { return lastIntervalCandidateCount; }
    public double getLastDriftScore() { return lastDriftScore; }
    public boolean globalRebuildSignaled() { return globalRebuildSignaled; }

    public void forceScan() {
        scan();
    }
}
