# EmbodiedBench compatibility patch

MemCompiler uses EmbodiedBench commit
`9be4e980e9cd6bcb38373cd4aab7c32724bdd401` plus
`alfred_sync.patch`. The patch contains the post-action RGB synchronization,
per-worker X-screen handling, ALFRED action parsing, and environment feedback
changes required by the released ALFRED pipeline.

Apply it with:

```bash
bash third_party/embodiedbench/setup.sh /path/to/EmbodiedBench
```

The setup script refuses to patch an unrelated revision or a dirty checkout.
