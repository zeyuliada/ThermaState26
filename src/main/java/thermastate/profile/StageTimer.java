/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

package thermastate.profile;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.LongAdder;

/**
 * Per-stage latency counters. Enabled with {@code -Dthermastate.profile=true}.
 * {@code extra} is stage-specific (tree hops for index lookups).
 */
public final class StageTimer {

    public static final boolean ENABLED = Boolean.getBoolean("thermastate.profile");

    private static final ConcurrentHashMap<String, StageTimer> SHARED = new ConcurrentHashMap<>();
    private static final ThreadLocal<String> PARTITION = new ThreadLocal<>();

    private final String name;
    private final LongAdder nanos = new LongAdder();
    private final LongAdder calls = new LongAdder();
    private final LongAdder extra = new LongAdder();

    private StageTimer(String name) {
        this.name = name;
    }

    public static void bind(String partition) {
        PARTITION.set(partition);
    }

    public static String partition() {
        String p = PARTITION.get();
        return p == null ? "unbound" : p;
    }

    public static StageTimer shared(String name) {
        return SHARED.computeIfAbsent(name, StageTimer::new);
    }

    public void add(long elapsedNanos) {
        nanos.add(elapsedNanos);
        calls.increment();
    }

    public void add(long elapsedNanos, long extraValue) {
        nanos.add(elapsedNanos);
        calls.increment();
        extra.add(extraValue);
    }

    public static List<Snap> capture() {
        List<Snap> rows = new ArrayList<>();
        for (Map.Entry<String, StageTimer> e : SHARED.entrySet()) {
            StageTimer timer = e.getValue();
            rows.add(new Snap(e.getKey(), timer.calls.sum(), timer.nanos.sum(), timer.extra.sum()));
        }
        rows.sort(Comparator.comparing(s -> s.name));
        return rows;
    }

    public static String formatDelta(List<Snap> before) {
        Map<String, Snap> prior = new ConcurrentHashMap<>();
        if (before != null) {
            for (Snap snap : before) prior.put(snap.name, snap);
        }
        List<Snap> now = capture();
        StringBuilder out = new StringBuilder();
        for (Snap snap : now) {
            Snap was = prior.get(snap.name);
            long calls = snap.calls - (was == null ? 0 : was.calls);
            long nanos = snap.nanos - (was == null ? 0 : was.nanos);
            long extra = snap.extra - (was == null ? 0 : was.extra);
            if (calls <= 0) continue;
            double avgUs = nanos / 1000.0 / calls;
            double avgExtra = extra / (double) calls;
            out.append(String.format(
                "[stage] %-22s calls=%,12d  avg=%8.3f us  extra/call=%8.2f%n",
                snap.name, calls, avgUs, avgExtra));
        }
        return out.toString();
    }

    public static final class Snap {
        public final String name;
        public final long calls;
        public final long nanos;
        public final long extra;

        Snap(String name, long calls, long nanos, long extra) {
            this.name = name;
            this.calls = calls;
            this.nanos = nanos;
            this.extra = extra;
        }
    }
}
