# Recovery96 accuracy sweep and authorized continuation

All four five-epoch pilots completed their registered full60 DEVELOPMENT flights.
These are repeatedly inspected development layouts, not a fresh confirmation set.
Source/checkpoint identities, finite metrics, zero new swap and local/NAS hashes
were reverified before selecting the continuation.

| Recipe | Index /100 | Navigation /20 | Recovery /40 | Collisions | Exits | Timeouts |
|---|---:|---:|---:|---:|---:|---:|
| Previous recovery epoch10 |48.55|5|40|9|0|6|
| Control |50.9875|6|39|10|0|5|
| Quarter learning rates |58.525|8|40|9|0|3|
| Turn/finish weights |60.25|9|38|10|0|3|
| Full-history hardcase replacement |31.40|0|40|12|0|8|

Turn/finish weighting has the highest registered index, while quarter learning
rates preserve all40recovery successes. The higher-index candidate gains six
navigation families versus the parent but loses two: crate_yard and double_chicane.
Its ten collisions are navigation collisions; one navigation and two recovery
flights time out. This is promising navigation progress, not reliable navigation.
The hardcase recipe regressed; do not combine it with the winning recipe or infer
that every possible DAgger mixture is ineffective from this one comparison.

The automatic continuation did not run. Its process inventory falsely classified
the unrelated studio metrics collector as model work because the filename
contained `collect`. The original eight-hour deadline then expired. Preserve the
failed supervisor state and original campaign timestamps. The fix recognizes
invoked project entrypoints instead of generic filename substrings; monitoring
and dashboard commands are covered by regression tests.

The user subsequently explicitly authorized a new long run from the highest
index checkpoint. The9/20navigation and38/40recovery tradeoff was disclosed in
the launch update.
This supersedes the earlier automatic40/40recovery selection gate for this
specific continuation. It does not silently renew the old overnight supervisor.

Continue `turn_finish_balance` from its completed pilot epoch5 to branch epoch50:
45more epochs, exact model/AdamW/RNG/source/data identity, effectiveB2/micro1/T128,
all model weights trainable with frozen BatchNorm running statistics. Keep the
existing cosine learning-rate taper and unweighted validation reports. Preserve
the pilot checkpoint SHA256
`b4c3840e7500985bb25192a425f9359c1c0d62ed967b674817cb81c15a3ff0ac`.

Use the original immutable learner source `bfb74a048d56a5ef711e49bc967f17ffdc201ce3`.
Record a separate explicit authorization and fresh launch deadline; retain the
trainer's original cumulative eight-hour cap for this branch. Consequently the
new run has at most roughly7hours20minutes after its already consumed pilot time.
Evaluate full60 everyfiveepochs, mirror each epoch to mounted NAS, preserve the
best flight checkpoint separately from latest50, and stop on new swap/nonfinite
metrics/failed evaluations. The new private runtime handoff and actual processes
are authoritative; never start a duplicate from this document.
