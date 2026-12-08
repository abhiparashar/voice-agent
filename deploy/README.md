# deploy

- `compose/` — Phase 1 dev stack: LiveKit server, livekit-sip, Redis, agent, model services.
- `helm/` — Phase 6: one chart per service; GPU node pools per model service; autoscaling on active streams / queue depth.
- `terraform/` — cloud infra in an Indian region (primary + failover).
