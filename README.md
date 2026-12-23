# ThermaState

ThermaState is a temperature-aware learned index used as a keyed state backend for Apache Flink. Online access goes through hybrid internal nodes and three leaf types: hot-read, hot-write, and cold. In the background, a Route Agent adjusts global routing and a Leaf Agent adjusts local leaves. Reorganization runs off the access path.

Runtime models are in `ThermaIndex/data/model/`. If the native inference library cannot be found, the Java side falls back to heuristic tree construction.
