# One Infinite Song

Two independent pipelines:

* **bootstrap/** – SEED_CORPUS training (pop priors). Run once to produce artifacts.
* **runtime/**   – FEED_CORPUS ingestion + live generative streaming.

See `conf/bootstrap.yaml` and `conf/runtime.yaml` for settings.
