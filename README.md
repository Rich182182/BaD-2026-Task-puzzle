# Longest Digit Puzzle Solver

Exact solver for building the longest single-row sequence from numeric string fragments joined by matching 2-digit prefixes and suffixes (each fragment is used at most once).

## Requirements
- **Python 3.10+**
- Standard library only (`collections`, `heapq`, `sys`, `time`) — no external packages needed

## Usage

Run with the default input file (`source.txt` in the current directory):
```bash
python solve.py
```

Run with a custom input file (supported via command-line argument):
```bash
python solve.py path/to/custom_input.txt
```

- **Input:** plain text file with one numeric fragment per line (at least 2 digits each; blank lines are ignored).
- **Output:** saves the longest sequence to `result.txt` (overwrites if it already exists) and prints execution time, piece/character counts, and verification status.

## Approach
The task is solved as a longest-trail problem on a directed multigraph where nodes are 2-digit prefixes/suffixes (`p[:2]`, `p[-2:]`) and fragments are directed edges:
- **Preprocessing:** collapses self-loops (`p[:2] == p[-2:]`) to be collected upon first visit to a node and groups parallel edges between the same node pair.
- **Branch-and-Bound DFS:** searches optimal trails with forced single-move transitions and memoized upper bounds.
- **Min-Cost Flow (Johnson potentials):** computes exact upper bounds on the remaining usable length and edges from the current state.
- **Hierholzer's algorithm:** builds valid Eulerian trails from the flow solution as candidate lower bounds.
- **Verification:** checks fragment uniqueness, 2-digit overlaps, and final string reconstruction before saving `result.txt`.

## Last Run (`source.txt`)
- **Elapsed:** 2.297s
- **Total pieces:** 142
- **Input total chars:** 852
- **Longest chain length (pieces):** 67
- **Result total chars:** 270
- **Verification:** OK

## AI Usage
AI assistance was used to optimize the solution, add full verification, and serve as a refresher on file handling in Python.
