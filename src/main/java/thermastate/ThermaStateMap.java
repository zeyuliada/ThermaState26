/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

package thermastate;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.function.BiConsumer;

import thermastate.coldstart.ColdStart;

import thermastate.index.Configuration;
import thermastate.index.Index;
import thermastate.index.InnerNode;
import thermastate.index.KeyEncoder;
import thermastate.monitor.TemperatureMonitor;
import thermastate.profile.StageTimer;
import thermastate.reorganizer.ActivityTracker;
import thermastate.reorganizer.DriftDetector;
import thermastate.reorganizer.IntervalLock;
import thermastate.reorganizer.Reorganizer;

/**
 * ThermaState learning-index-backed key-value map.
 *
 * Two-step lookup per the paper:
 *   1. index.get(encodedKey) → int bundleId
 *   2. block.getValue(bundleId) → V
 *
 * Keys are pre-encoded via {@link KeyEncoder#encode(int, int, long) ⟨kg, sid, uk⟩}.
 *
 * <p><b>Bootstrap phase:</b> When model paths are configured, the map starts in
 * bootstrap mode — writes are buffered in a TreeMap until the threshold is reached,
 * then a one-shot {@link Index#bulkLoad} builds the Agent-optimized tree. Subsequent
 * reads and writes go through the normal Index path.
 *
 * <p><b>Background adaptation loop:</b> When {@link #enableAdaptation(long)} is
 * called, a {@link TemperatureMonitor} + {@link Reorganizer} pipeline is wired to
 * the underlying {@link Index} and runs off the critical access path (starting
 * automatically after bootstrap completes, or immediately if bootstrap is disabled).
 *
 * @param <V> value type
 */
public class ThermaStateMap<V> implements Serializable, AutoCloseable {

    private static final Configuration DEFAULT_CONF;

    static {
        DEFAULT_CONF = new Configuration();
        DEFAULT_CONF.rootFanOut = 16;
        for (int r = 0; r < Configuration.INNER_FANOUT_ROW; r++) {
            for (int j = 0; j < Configuration.INNER_FANOUT_COLUMN; j++) {
                DEFAULT_CONF.fanOuts[r][j] = 4;
            }
        }
    }

    /** Default bootstrap threshold — collect this many unique keys before bulkLoad. */
    public static final int DEFAULT_BOOTSTRAP_THRESHOLD = 1000;
    /** Default background reorganization scan interval (2 seconds per paper). */
    public static final long DEFAULT_REORG_INTERVAL_MS = 2000L;

    private final Index index;
    private ValueBundleBlock<V> block;

    // ── Bootstrap phase ──
    private boolean bootstrapComplete;
    private TreeMap<Double, V> bootstrapBuffer;
    /** Reads and writes seen for each key before the tree exists. [0]=reads, [1]=writes. */
    private Map<Double, long[]> bootstrapHits;
    private int bootstrapThreshold;

    private ColdStart coldStart;
    private ColdStart.Config coldConfig;
    private final ReentrantReadWriteLock publishLock = new ReentrantReadWriteLock();

    // ── Model paths for Agent-driven bulkLoad & LeafAgent rebuild ──
    private String globalModelPath;
    private String globalScalarPath;
    private String leafModelPath;

    // ── Background adaptation loop (runtime only, not serialized) ──
    private transient TemperatureMonitor monitor;
    private transient ActivityTracker activityTracker;
    private transient DriftDetector driftDetector;
    private transient IntervalLock intervalLock;
    private transient Reorganizer reorganizer;
    private transient boolean adaptationEnabled;
    private transient volatile boolean closed;

    public static long hashUserKey(Object key) {
        return ((long) key.hashCode()) & 0xFFFF_FFFFL;
    }

    public static <V> ThermaStateMap<V> create() {
        return create(DEFAULT_CONF);
    }

    /** Create with full 52-bit KeyEncoder domain {@code [0, 2^52)}. */
    public static <V> ThermaStateMap<V> create(Configuration conf) {
        return new ThermaStateMap<>(conf, KeyEncoder.MIN_ENCODED_KEY, KeyEncoder.MAX_ENCODED_KEY);
    }

    /** Create scoped precisely to a Flink subtask's {@code [startKeyGroup, endKeyGroup]} range. */
    public static <V> ThermaStateMap<V> createForKeyGroupRange(
            Configuration conf, int startKeyGroup, int endKeyGroup) {
        if (startKeyGroup < 0 || endKeyGroup < startKeyGroup) {
            return create(conf);
        }
        double lo = KeyEncoder.keyGroupLower(startKeyGroup);
        double hi = KeyEncoder.keyGroupUpper(endKeyGroup);
        return new ThermaStateMap<>(conf, lo, hi);
    }

    public Configuration getConfiguration() {
        return index.getConfig();
    }

    public Index.IndexStats getStats() {
        finishBootstrap();
        return index.getStats();
    }

    public static Configuration defaultConfiguration() {
        return DEFAULT_CONF;
    }

    public ThermaStateMap(Configuration conf, double keyMin, double keyMax) {
        this.index = new Index(conf, keyMin, keyMax);
        this.block = new ValueBundleBlock<>();
        this.bootstrapComplete = true;   // no bootstrap by default
        this.bootstrapBuffer = null;
        this.bootstrapThreshold = 0;
    }

    // ── Bootstrap configuration ────────────────────────────────────────

    /**
     * Enable the cold-start bootstrap phase.
     * Writes are buffered until {@code threshold} unique keys are collected,
     * then a one-shot {@link Index#bulkLoad} builds the Agent-optimized tree.
     */
    public void enableBootstrap(int threshold) {
        this.bootstrapThreshold = threshold;
        this.bootstrapBuffer = new TreeMap<>();
        this.bootstrapHits = new HashMap<>();
        this.bootstrapComplete = false;
    }

    /** Set model paths for Agent-driven tree construction during bootstrap. */
    public void setModelPaths(String globalModelPath, String globalScalarPath, String leafModelPath) {
        this.globalModelPath = globalModelPath;
        this.globalScalarPath = globalScalarPath;
        this.leafModelPath = leafModelPath;
        index.setGlobalModelPath(globalModelPath, globalScalarPath);
        index.setModelPath(leafModelPath);
        if (reorganizer != null && leafModelPath != null && !leafModelPath.isEmpty()) {
            reorganizer.setLeafAgentModel(leafModelPath);
        }
    }

    public String getGlobalModelPath() { return globalModelPath; }
    public String getLeafModelPath() { return leafModelPath; }
    public boolean isBootstrapComplete() { return bootstrapComplete; }
    public int getBootstrapBufferSize() {
        return bootstrapBuffer != null ? bootstrapBuffer.size() : 0;
    }

    /**
     * Serve on the current tree at once, count key accesses, and publish one
     * replacement tree from a background thread after the frequency settles.
     */
    public void enableColdStart(ColdStart.Config config) {
        if (coldStart != null) return;
        this.coldConfig = config == null ? new ColdStart.Config() : config;
        this.coldStart = new ColdStart(this.coldConfig, this::publishColdTree);
    }

    public ColdStart coldStart() { return coldStart; }

    // ── Background adaptation loop lifecycle ──────────────────────────

    /** Enable online TemperatureMonitor + Reorganizer background adaptation (2s default). */
    public void enableAdaptation() {
        enableAdaptation(DEFAULT_REORG_INTERVAL_MS);
    }

    /**
     * Wire TemperatureMonitor, ActivityTracker, DriftDetector, IntervalLock, and
     * Reorganizer onto this map's Index. Starts immediately if already in online
     * mode, or automatically upon {@link #completeBootstrap()} when bootstrapping.
     */
    public synchronized void enableAdaptation(long scanIntervalMs) {
        if (closed || adaptationEnabled) return;
        long effectiveInterval = Math.max(20L, scanIntervalMs);

        this.monitor = new TemperatureMonitor(3, index.lower(), index.upper());
        this.activityTracker = new ActivityTracker();
        this.driftDetector = new DriftDetector();
        this.intervalLock = new IntervalLock();
        index.setMonitor(this.monitor);

        this.reorganizer = new Reorganizer(
            index, this.monitor, this.activityTracker,
            this.driftDetector, this.intervalLock, effectiveInterval);
        if (leafModelPath != null && !leafModelPath.isEmpty()) {
            this.reorganizer.setLeafAgentModel(leafModelPath);
        }

        this.adaptationEnabled = true;
        if (bootstrapComplete) {
            this.reorganizer.start();
        }
    }

    /** Stop the background Reorganizer thread if running. */
    public synchronized void stopAdaptation() {
        if (reorganizer != null && reorganizer.isRunning()) {
            reorganizer.stop();
        }
    }

    @Override
    public synchronized void close() {
        closed = true;
        stopAdaptation();
        if (coldStart != null) coldStart.close();
    }

    public boolean isAdaptationEnabled() { return adaptationEnabled; }
    public TemperatureMonitor getMonitor() { return monitor; }
    public Reorganizer getReorganizer() { return reorganizer; }
    public IntervalLock getIntervalLock() { return intervalLock; }
    public DriftDetector getDriftDetector() { return driftDetector; }

    // ── CRUD ───────────────────────────────────────────────────────────

    public V get(double encodedKey) {
        boolean timing = StageTimer.ENABLED;
        long t0 = timing ? System.nanoTime() : 0L;
        boolean locked = lockService();
        try {
            if (!bootstrapComplete) {
                long[] hits = bootstrapHits.get(encodedKey);
                if (hits != null) hits[0]++;
                return bootstrapBuffer.get(encodedKey);
            }
            int bundleId = index.get(encodedKey);
            if (bundleId < 0) return null;
            noteAccess(encodedKey);
            return block.getValue(bundleId);
        } finally {
            if (locked) publishLock.readLock().unlock();
            if (timing) {
                StageTimer.shared(StageTimer.partition() + ".mapGet").add(System.nanoTime() - t0);
            }
        }
    }

    public void put(double encodedKey, V value) {
        boolean timing = StageTimer.ENABLED;
        long t0 = timing ? System.nanoTime() : 0L;
        boolean locked = lockService();
        try {
            if (!bootstrapComplete) {
                bootstrapBuffer.put(encodedKey, value);
                long[] hits = bootstrapHits.computeIfAbsent(encodedKey, k -> new long[2]);
                hits[1]++;
                if (bootstrapBuffer.size() >= bootstrapThreshold) {
                    completeBootstrap();
                }
                return;
            }
            int bundleId = index.get(encodedKey);
            if (bundleId >= 0) {
                block.setValue(bundleId, value);
            } else {
                int newId = block.add(encodedKey, value);
                index.put(encodedKey, newId);
            }
            noteAccess(encodedKey);
        } finally {
            if (locked) publishLock.readLock().unlock();
            if (timing) {
                StageTimer.shared(StageTimer.partition() + ".mapPut").add(System.nanoTime() - t0);
            }
        }
    }

    private boolean lockService() {
        ColdStart current = coldStart;
        if (current == null || current.isPublished()) return false;
        publishLock.readLock().lock();
        return true;
    }

    private void noteAccess(double encodedKey) {
        ColdStart current = coldStart;
        if (current != null) current.record(encodedKey);
    }

    private void publishColdTree(Map<Double, Long> weights) {
        List<Index.IntEntry> entries = new ArrayList<>();
        index.forEach((key, bundleId) -> entries.add(new Index.IntEntry(
            key, bundleId, weights.getOrDefault(key, 1L))));
        entries.sort((a, b) -> Double.compare(a.key, b.key));
        String leafModel = index.getModelPath();
        index.setModelPath(null);
        index.setMaxBuildDepth(coldConfig.maxDepth);
        InnerNode rebuilt = index.buildTreeOffline(entries);
        if (rebuilt == null) {
            index.setModelPath(leafModel);
            return;
        }
        publishLock.writeLock().lock();
        try {
            Set<Double> present = new HashSet<>();
            for (Index.IntEntry entry : entries) present.add(entry.key);
            index.forEach((key, bundleId) -> {
                if (present.add(key)) index.ingestInto(rebuilt, key, bundleId);
            });
            index.publishGlobalRoot(index.root(), rebuilt);
        } finally {
            publishLock.writeLock().unlock();
            index.setModelPath(leafModel);
        }
    }

    public V remove(double encodedKey) {
        if (!bootstrapComplete) {
            return bootstrapBuffer.remove(encodedKey);
        }
        int bundleId = index.get(encodedKey);
        if (bundleId < 0) return null;
        V old = block.getValue(bundleId);
        block.setValue(bundleId, null);
        index.erase(encodedKey);
        return old;
    }

    public boolean containsKey(double encodedKey) {
        if (!bootstrapComplete) {
            return bootstrapBuffer.containsKey(encodedKey);
        }
        int bundleId = index.get(encodedKey);
        return bundleId >= 0 && block.getValue(bundleId) != null;
    }

    public void putAll(double[] encodedKeys, V[] values) {
        for (int i = 0; i < encodedKeys.length; i++) {
            put(encodedKeys[i], values[i]);
        }
    }

    public int size() {
        if (!bootstrapComplete) {
            return bootstrapBuffer.size();
        }
        return index.size();
    }

    public void forEach(BiConsumer<Double, V> action) {
        if (!bootstrapComplete) {
            for (Map.Entry<Double, V> e : bootstrapBuffer.entrySet()) {
                action.accept(e.getKey(), e.getValue());
            }
            return;
        }
        index.forEach((key, bundleId) -> {
            V val = block.getValue(bundleId);
            if (val != null) {
                action.accept(key, val);
            }
        });
    }

    /**
     * Take a consistent point-in-time snapshot of all live {@code (encodedKey, value)}
     * entries under {@code publishLock.readLock()}. Safe against concurrent background
     * tree publication; works in both bootstrap and online modes.
     */
    public List<Map.Entry<Double, V>> snapshotEntries() {
        publishLock.readLock().lock();
        try {
            List<Map.Entry<Double, V>> out = new ArrayList<>();
            if (!bootstrapComplete) {
                if (bootstrapBuffer != null) {
                    for (Map.Entry<Double, V> e : bootstrapBuffer.entrySet()) {
                        if (e.getValue() != null) {
                            out.add(new java.util.AbstractMap.SimpleImmutableEntry<>(
                                e.getKey(), e.getValue()));
                        }
                    }
                }
                return out;
            }
            index.forEach((key, bundleId) -> {
                V val = block.getValue(bundleId);
                if (val != null) {
                    out.add(new java.util.AbstractMap.SimpleImmutableEntry<>(key, val));
                }
            });
            return out;
        } finally {
            publishLock.readLock().unlock();
        }
    }

    /**
     * Restore a single entry during checkpoint recovery without triggering an
     * intermediate bootstrap {@code bulkLoad} before all handles are loaded.
     */
    public void restoreEntry(double encodedKey, V value) {
        if (value == null) return;
        publishLock.readLock().lock();
        try {
            if (!bootstrapComplete && bootstrapBuffer != null) {
                bootstrapBuffer.put(encodedKey, value);
                bootstrapHits.computeIfAbsent(encodedKey, k -> new long[]{0L, 1L});
                return;
            }
            int bundleId = index.get(encodedKey);
            if (bundleId >= 0) {
                block.setValue(bundleId, value);
            } else {
                int newId = block.add(encodedKey, value);
                index.put(encodedKey, newId);
            }
        } finally {
            publishLock.readLock().unlock();
        }
    }

    /** @return bootstrap threshold configured on this map (0 if disabled). */
    public int getBootstrapThreshold() {
        return bootstrapThreshold;
    }

    public Index getIndex() {
        return index;
    }

    public ValueBundleBlock<V> getBlock() {
        return block;
    }

    // ── Bootstrap completion ───────────────────────────────────────────

    /**
     * Force-complete the bootstrap phase (no-op if already complete or not enabled).
     * Called automatically when the buffer reaches the threshold; call this
     * explicitly to finalize after a bounded data ingestion (e.g. end of a test).
     */
    public synchronized void finishBootstrap() {
        if (bootstrapComplete || bootstrapBuffer == null) return;
        completeBootstrap();
    }

    private synchronized void completeBootstrap() {
        if (bootstrapComplete || bootstrapBuffer == null || bootstrapBuffer.isEmpty()) {
            bootstrapComplete = true;
            bootstrapBuffer = null;
            if (adaptationEnabled && !closed && reorganizer != null && !reorganizer.isRunning()) {
                reorganizer.start();
            }
            return;
        }

        // Sort entries by encoded key
        List<Map.Entry<Double, V>> sorted = new ArrayList<>(bootstrapBuffer.entrySet());
        sorted.sort(Map.Entry.comparingByKey());

        // Assign bundleIds in sorted order, build IntEntry list for bulkLoad
        List<Index.IntEntry> entries = new ArrayList<>(sorted.size());
        long totalHits = 0;
        for (Map.Entry<Double, V> e : sorted) {
            int bundleId = block.add(e.getKey(), e.getValue());
            long[] hits = bootstrapHits.get(e.getKey());
            long weight = hits == null ? 1L : Math.max(1L, hits[0] + hits[1]);
            totalHits += weight;
            entries.add(new Index.IntEntry(e.getKey(), bundleId, weight));
        }
        System.out.printf("[ThermaState] bootstrap observed %,d accesses over %,d keys%n",
            totalHits, entries.size());

        // Agent-driven tree construction (Route Agent + Temperature Pass + Leaf Agent / Cold Collapse)
        index.bulkLoad(entries);

        bootstrapBuffer.clear();
        bootstrapBuffer = null;
        bootstrapHits = null;
        bootstrapComplete = true;

        // Start background adaptation loop now that the initial tree is built
        if (adaptationEnabled && !closed && reorganizer != null && !reorganizer.isRunning()) {
            reorganizer.start();
        }
    }
}
