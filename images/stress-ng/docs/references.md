# Glossary

Terms specific to the stress-ng image are listed here in alphabetical order.
Common terms such as SCore, SIMD, and vCPU are defined in the
[Spare Cores Glossary](https://docs.sparecores.com/glossary), which also lists
the terms each image uses.

- **stress-ng bogo ops/s** (bogus operations per second): The throughput
  metric of `stress-ng`: how many times a stressor completes its own unit of
  work per second. Each stressor defines that unit differently, so the values
  compare only within one stressor and one `stress-ng` version.
  [stress-ng man page](https://manpages.ubuntu.com/manpages/noble/man1/stress-ng.1.html)
- **stress-ng div16 method**: A method of the `stress-ng` `cpu` stressor,
  selected with `--cpu-method div16`, in which each operation runs 50,000
  16-bit unsigned integer divisions. Integer division takes many CPU cycles
  and depends little on memory, so it loads the core's arithmetic units
  directly.
  [stress-ng man page](https://manpages.ubuntu.com/manpages/noble/man1/stress-ng.1.html)
- **stress-ng metrc line**: A line in which `stress-ng --metrics` prints a
  stressor's results when the run ends, tagged `metrc`: the bogo ops count,
  the real, user, and system time, and the bogo ops/s, among other columns.
  [stress-ng man page](https://manpages.ubuntu.com/manpages/noble/man1/stress-ng.1.html)
- **stress-ng stressor**: One stress test of `stress-ng`, such as `cpu`,
  `memcpy`, or `fork`, selected with a command-line option of the same name
  and run by one or more worker processes.
  [stress-ng man page](https://manpages.ubuntu.com/manpages/noble/man1/stress-ng.1.html)
