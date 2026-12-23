/*
 * Copyright (c) 2025-2026 ADA Lab, Soochow University
 */

package thermastate.state;

import org.apache.flink.runtime.state.VoidNamespace;

import java.util.HashMap;
import java.util.Map;

/**
 * One index entry per user key. Open windows hang off that entry, and clearing
 * a window removes only that window's payload.
 */
final class NamespaceTable {

    private NamespaceTable() {}

    static Object get(Object stored, Object namespace) {
        Map<Object, Object> slots = cast(stored);
        if (slots == null) {
            return null;
        }
        return slots.get(slot(namespace));
    }

    static Object put(Object stored, Object namespace, Object value) {
        Map<Object, Object> slots = cast(stored);
        if (slots == null) {
            slots = new HashMap<>();
        }
        slots.put(slot(namespace), value);
        return slots;
    }

    /** @return the remaining table, or null when the last window was removed */
    static Object remove(Object stored, Object namespace) {
        Map<Object, Object> slots = cast(stored);
        if (slots == null) {
            return null;
        }
        slots.remove(slot(namespace));
        return slots.isEmpty() ? null : slots;
    }

    /** Return a shallow copy of the namespace slots for snapshot isolation. */
    static Map<Object, Object> copy(Object stored) {
        Map<Object, Object> slots = cast(stored);
        if (slots == null || slots.isEmpty()) {
            return new HashMap<>();
        }
        return new HashMap<>(slots);
    }

    /** Wrap restored namespace slots into the stored representation. */
    static Object fromMap(Map<Object, Object> slots) {
        if (slots == null || slots.isEmpty()) {
            return null;
        }
        return new HashMap<>(slots);
    }

    private static Object slot(Object namespace) {
        return namespace == null ? VoidNamespace.get() : namespace;
    }

    @SuppressWarnings("unchecked")
    private static Map<Object, Object> cast(Object stored) {
        return (Map<Object, Object>) stored;
    }
}
