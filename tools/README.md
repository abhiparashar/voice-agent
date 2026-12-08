# tools

Tool backends the agent calls. Phase 1: mocks (`verify_identity`, `lookup_order`, `create_ticket`, `schedule_callback`, `send_sms`, `transfer_to_human`, `search_knowledge` → [`services/rag`](../services/rag/)) with a stateful in-memory DB per conversation — the same mocks the eval harness uses.

**Contract:** JSON args → JSON result over HTTP/gRPC; 2 s timeout; idempotent; irreversible actions require spoken confirmation in the dialog layer.
