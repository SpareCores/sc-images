# Glossary

Terms specific to the Hardware Info image are listed here in alphabetical order.
Common terms such as `lscpu` and `lsblk` are defined in the
[Spare Cores Glossary](https://docs.sparecores.com/glossary), which also lists
the terms each image uses.

- **hwloc** (Portable Hardware Locality): An open-source library with
  command-line tools that detects a machine's hardware topology, including
  processor packages (sockets), NUMA (Non-Uniform Memory Access) nodes,
  caches, cores, and hardware threads, as well as attached devices. Parallel
  programs use it to place their threads and memory close to each other.
  [hwloc](https://www.open-mpi.org/projects/hwloc/)
- **LIKWID** (Like I Knew What I'm Doing): A set of command-line tools for
  performance-oriented programmers on Linux, developed at the Erlangen National
  High Performance Computing Center. Its tools show the topology of a machine,
  pin threads to cores, read hardware performance counters, and run
  micro-benchmarks. [LIKWID on GitHub](https://github.com/RRZE-HPC/likwid)
- **`lshw`** (Hardware Lister): A Linux command that reports the hardware
  configuration of a machine, such as its CPUs, memory, firmware, buses, disks,
  and network adapters, as a tree of nodes. It reads sources such as `/proc`,
  `/sys`, and the DMI (Desktop Management Interface) tables, and prints text,
  XML, or JSON. It reports more details when run as root than when run as a
  normal user.
  [Ubuntu man page](https://manpages.ubuntu.com/manpages/noble/man1/lshw.1.html)
