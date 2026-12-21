# Glossary

Terms specific to the Redis image are listed here in alphabetical
order.
Common terms such as Redis, `nice`, and `resource-tracker` are defined in the
[Spare Cores Glossary](https://docs.sparecores.com/glossary), which also lists
the terms each image uses.

- **Redis pipelining**: A technique in which a client sends several Redis
  commands without waiting for the reply to each one, then reads all replies
  together. It reduces the number of network round trips and system calls per
  command, which raises throughput, while each command waits longer for its
  reply. [Redis docs](https://redis.io/docs/latest/develop/use/pipelining/)
- **Redis SET command**: The Redis command that stores a string value under a
  key, replacing any existing value. Options can set an expiry time, or store
  the value only if the key does or does not exist yet.
  [Redis docs](https://redis.io/docs/latest/commands/set/)
