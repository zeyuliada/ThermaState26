/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

package thermastate.reorganizer;

import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import thermastate.index.HotWriteLeaf;
import thermastate.index.Index;
import thermastate.index.InnerNode;
import thermastate.index.Leaf;
import thermastate.index.Node;

/**
 * Concurrent three-phase Global Rebuilder (paper Stage 3).
 *
 * <p>Triggered when {@link DriftDetector} signals {@code g_t >= tau_g} for {@code P}
 * consecutive checks. Builds the entire replacement tree off the critical access path
 * so online reads and writes are never exposed to an empty or half-built root:
 *
 * <pre>
 * Phase 1 (brief write lock over old tree routers):
 *   - Attach per-leaf DeltaBuffer to every HotWriteLeaf in the old tree.
 *   - Record writeEpoch across all routers.
 *   - Snapshot non-HotWrite leaves briefly (pure HotWriteLeaf trees snapshot lock-free).
 *
 * Phase 2 (lock-free background offline build):
 *   - Sort snapshot and call {@link Index#buildTreeOffline(List)} to build a complete
 *     new root tree (Route Agent 4-feature GA + Temperature Pass + Leaf Agent / Collapse)
 *     WITHOUT mutating {@code index.root}.
 *   - Online reads/writes continue seamlessly on the old tree.
 *
 * Phase 3 (brief write lock over old tree routers):
 *   - Verify oldRoot is still current; if any non-delta leaf mutated during Phase 2,
 *     safely refresh newRoot from latest state.
 *   - Replay all HotWriteLeaf delta buffers onto newRoot in strict FIFO order.
 *   - Atomically publish {@code newRoot} via {@link Index#publishGlobalRoot},
 *     retiring {@code oldRoot} and clearing {@code pendingDelta}.
 * </pre>
 *
 * The ValueBundleBlock is NOT touched — bundle IDs remain valid throughout.
 */
public final class GlobalRebuilder {

    private static final Logger LOG = LoggerFactory.getLogger(GlobalRebuilder.class);

    /** Package-private test hook invoked during lock-free Phase 2 of global rebuild. */
    static volatile Runnable phase2Hook;

    private static final AtomicLong globalRebuildCount = new AtomicLong();
    private static final AtomicLong globalDeltaOpsReplayed = new AtomicLong();

    private GlobalRebuilder() {}

    public static long getGlobalRebuildCount() { return globalRebuildCount.get(); }
    public static long getGlobalDeltaOpsReplayed() { return globalDeltaOpsReplayed.get(); }

    /** Rebuild the entire index tree safely under concurrency. Returns true if published. */
    public static boolean rebuild(Index index) {
        if (index == null) return false;
        IntervalLock lock = index.getIntervalLock();
        if (lock == null) {
            return rebuildLockFree(index);
        }
        return rebuildConcurrent(index, lock);
    }

    private static boolean rebuildLockFree(Index index) {
        InnerNode oldRoot = index.root();
        List<Index.IntEntry> entries = index.snapshotSubtreeEntries(oldRoot);
        if (entries.isEmpty()) {
            LOG.info("Global rebuild skipped: tree is empty");
            return false;
        }
        entries.sort(Comparator.comparingDouble(e -> e.key));
        try {
            InnerNode newRoot = index.buildTreeOffline(entries);
            if (newRoot == null) return false;
            index.publishGlobalRoot(oldRoot, newRoot);
            globalRebuildCount.incrementAndGet();
            LOG.info("Global rebuild complete (lock-free): {} entries, new root fanout={}",
                     entries.size(), newRoot.capacity());
            return true;
        } catch (Exception e) {
            LOG.error("Global rebuild failed: {}", e.getMessage());
            return false;
        }
    }

    private static boolean rebuildConcurrent(Index index, IntervalLock lock) {
        InnerNode oldRoot = index.root();
        if (oldRoot == null || oldRoot.isRetired()) return false;

        List<Node> allRouters = index.collectRoutingNodesPreorder(oldRoot);
        if (allRouters.isEmpty()) return false;

        Map<HotWriteLeaf, Leaf.DeltaBuffer> deltas = new LinkedHashMap<>();
        List<Index.IntEntry> snapshotEntries = null;
        long snapshotEpoch = 0L;
        boolean hasNonHotWriteLeaves = false;
        boolean deltasInstalled = false;

        // ── Phase 1: brief write lock to attach HotWriteLeaf delta logs ──
        lockAllWrite(lock, allRouters);
        try {
            if (index.root() != oldRoot || oldRoot.isRetired()) return false;

            List<Leaf> leaves = index.collectLeavesInSubtree(oldRoot);
            if (leaves.isEmpty()) {
                LOG.info("Global rebuild skipped: tree has no leaves");
                return false;
            }

            for (Leaf leaf : leaves) {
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
            snapshotEpoch = sumWriteEpoch(allRouters);

            if (hasNonHotWriteLeaves) {
                snapshotEntries = index.snapshotSubtreeEntries(oldRoot);
            }
        } finally {
            unlockAllWrite(lock, allRouters);
        }

        boolean published = false;
        try {
            // ── Phase 2: lock-free offline global tree build ──
            if (snapshotEntries == null) {
                // Pure HotWriteLeaf tree: base arrays are frozen while pendingDelta != null
                snapshotEntries = index.snapshotSubtreeEntries(oldRoot);
            }
            if (snapshotEntries.isEmpty() && !deltasInstalled) {
                LOG.info("Global rebuild skipped: tree is empty");
                return false;
            }

            snapshotEntries.sort(Comparator.comparingDouble(e -> e.key));
            LOG.info("Global rebuild: {} entries snapshot (offline Phase 2)", snapshotEntries.size());

            InnerNode newRoot = snapshotEntries.isEmpty()
                ? null
                : index.buildTreeOffline(snapshotEntries);

            Runnable hook = phase2Hook;
            if (hook != null) {
                hook.run();
            }

            // ── Phase 3: brief write lock to replay deltas & atomically swap root ──
            lockAllWrite(lock, allRouters);
            try {
                if (index.root() != oldRoot || oldRoot.isRetired()) {
                    return false;
                }

                long currentEpoch = sumWriteEpoch(allRouters);
                if (currentEpoch != snapshotEpoch || newRoot == null) {
                    List<Index.IntEntry> latest = index.snapshotSubtreeEntries(oldRoot);
                    if (latest.isEmpty() && allDeltasEmpty(deltas)) {
                        return false;
                    }
                    if (!latest.isEmpty()) {
                        latest.sort(Comparator.comparingDouble(e -> e.key));
                        newRoot = index.buildTreeOffline(latest);
                    } else {
                        newRoot = InnerNode.create(
                            Math.max(1, oldRoot.capacity()),
                            oldRoot.lower(), oldRoot.upper());
                        index.registerSubtreeLocks(newRoot);
                    }
                }

                int replayed = 0;
                for (Leaf.DeltaBuffer db : deltas.values()) {
                    replayed += index.replayDeltaToSubtree(newRoot, db);
                }

                // Atomic root publication + retire old tree + refresh DriftDetector
                index.publishGlobalRoot(oldRoot, newRoot);

                for (HotWriteLeaf hw : deltas.keySet()) {
                    hw.pendingDelta = null;
                }
                published = true;

                globalRebuildCount.incrementAndGet();
                if (replayed > 0) {
                    globalDeltaOpsReplayed.addAndGet(replayed);
                }

                LOG.info("Global rebuild complete: {} entries, new root fanout={}, deltaOps={}",
                         snapshotEntries.size(), newRoot.capacity(), replayed);
                return true;
            } finally {
                unlockAllWrite(lock, allRouters);
            }
        } catch (Exception e) {
            LOG.error("Global rebuild failed: {}", e.getMessage());
            return false;
        } finally {
            // Rollback safeguard: replay buffered delta ops back onto old leaves if aborted
            if (!published && deltasInstalled) {
                lockAllWrite(lock, allRouters);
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
                    unlockAllWrite(lock, allRouters);
                }
            }
        }
    }

    private static void lockAllWrite(IntervalLock lock, List<Node> nodes) {
        for (int i = 0; i < nodes.size(); i++) {
            lock.writeLock(nodes.get(i));
        }
    }

    private static void unlockAllWrite(IntervalLock lock, List<Node> nodes) {
        for (int i = nodes.size() - 1; i >= 0; i--) {
            lock.writeUnlock(nodes.get(i));
        }
    }

    private static long sumWriteEpoch(List<Node> routers) {
        long sum = 0L;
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
}
