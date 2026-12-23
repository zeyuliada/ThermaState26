/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

package thermastate.coldstart;

import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.LongAdder;

/**
 * Serves on the current tree immediately and counts per-key accesses.
 * When the per-window frequency stops moving, one replacement tree is built
 * on a background thread and published once.
 */
public final class ColdStart {

    public static final class Config {
        public int windowOps = 4_096;
        public int stableWindows = 3;
        public double maxVariation = 0.15;
        public long minOps = 4_096;
        public int maxDepth = 8;
        /** Test hook. Runs on the builder thread before the tree is constructed. */
        public Runnable beforeBuild;
    }

    private final Config config;
    private final Publisher publisher;
    private final ExecutorService executor;
    private final ConcurrentHashMap<Double, LongAdder> counts = new ConcurrentHashMap<>();
    private final AtomicLong ops = new AtomicLong();
    private final AtomicBoolean scheduled = new AtomicBoolean();
    private final AtomicBoolean published = new AtomicBoolean();
    private volatile Thread builderThread;

    private Map<Double, Long> previousCounts;
    private Map<Double, Double> previousShare;
    private long previousTotal;
    private int streak;

    public ColdStart(Config config, Publisher publisher) {
        this.config = config;
        this.publisher = publisher;
        this.executor = Executors.newSingleThreadExecutor(r -> {
            Thread thread = new Thread(r, "thermastate-coldstart");
            thread.setDaemon(true);
            return thread;
        });
    }

    public void record(double key) {
        if (published.get() || scheduled.get()) return;
        counts.computeIfAbsent(key, k -> new LongAdder()).increment();
        long n = ops.incrementAndGet();
        if (config.windowOps > 0 && n % config.windowOps == 0) {
            consider(n);
        }
    }

    public boolean isScheduled() { return scheduled.get(); }
    public boolean isPublished() { return published.get(); }
    public Thread builderThread() { return builderThread; }
    public long ops() { return ops.get(); }

    public void close() {
        executor.shutdownNow();
    }

    private void consider(long total) {
        if (scheduled.get() || published.get() || total < config.minOps) return;
        synchronized (this) {
            if (scheduled.get() || published.get()) return;
            Map<Double, Long> now = snapshot();
            if (previousCounts == null) {
                previousCounts = now;
                previousTotal = total;
                return;
            }
            Map<Double, Double> share = windowShare(previousCounts, previousTotal, now, total);
            if (previousShare != null) {
                double distance = variation(previousShare, share);
                streak = distance <= config.maxVariation ? streak + 1 : 0;
                if (streak >= config.stableWindows && scheduled.compareAndSet(false, true)) {
                    executor.execute(() -> build(now));
                }
            }
            previousShare = share;
            previousCounts = now;
            previousTotal = total;
        }
    }

    private void build(Map<Double, Long> weights) {
        builderThread = Thread.currentThread();
        try {
            if (config.beforeBuild != null) config.beforeBuild.run();
            publisher.publish(weights);
            published.set(true);
        } catch (RuntimeException e) {
            scheduled.set(false);
            throw e;
        }
    }

    private Map<Double, Long> snapshot() {
        Map<Double, Long> copy = new HashMap<>(counts.size());
        for (Map.Entry<Double, LongAdder> e : counts.entrySet()) {
            copy.put(e.getKey(), e.getValue().sum());
        }
        return copy;
    }

    /** Total variation between the access shares of two successive windows. */
    static double variation(Map<Double, Double> before, Map<Double, Double> after) {
        double sum = 0.0;
        for (Map.Entry<Double, Double> e : after.entrySet()) {
            sum += Math.abs(e.getValue() - before.getOrDefault(e.getKey(), 0.0));
        }
        for (Map.Entry<Double, Double> e : before.entrySet()) {
            if (!after.containsKey(e.getKey())) sum += e.getValue();
        }
        return 0.5 * sum;
    }

    private static Map<Double, Double> windowShare(Map<Double, Long> before, long beforeTotal,
                                                   Map<Double, Long> after, long afterTotal) {
        long deltaTotal = afterTotal - beforeTotal;
        Map<Double, Double> share = new HashMap<>();
        if (deltaTotal <= 0) return share;
        for (Map.Entry<Double, Long> e : after.entrySet()) {
            long delta = e.getValue() - before.getOrDefault(e.getKey(), 0L);
            if (delta > 0) share.put(e.getKey(), delta / (double) deltaTotal);
        }
        return share;
    }

    @FunctionalInterface
    public interface Publisher {
        void publish(Map<Double, Long> weights);
    }
}
