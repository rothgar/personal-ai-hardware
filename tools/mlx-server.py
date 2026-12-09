#!/usr/bin/env python3
"""Fixed-length, raw-completions benchmark wrapper around mlx_lm.server:
- Raise ThreadingHTTPServer accept backlog from 5 to 128 so c=16/32 bursts do not reset on macOS.
- Clear eos_token_ids unconditionally (mlx_lm.server does not read ignore_eos) and disable thinking,
  Harmony, and tool-call transitions on TokenizerWrapper so both batched and single-stream paths keep
  generating to max_tokens and emit raw tokens on /v1/completions.
"""
import http.server
import mlx_lm.server as s
import mlx_lm.tokenizer_utils as t

http.server.ThreadingHTTPServer.request_queue_size = 128
_noop = lambda self, v: None
t.TokenizerWrapper.eos_token_ids = property(lambda self: set(), _noop)
t.TokenizerWrapper.has_thinking = property(lambda self: False, _noop)
t.TokenizerWrapper.has_tool_calling = property(lambda self: False, _noop)
t.TokenizerWrapper.response_initial_state = property(lambda self: None, _noop)
t.TokenizerWrapper.response_transitions = property(lambda self: {}, _noop)
t.TokenizerWrapper.structural_markers = property(lambda self: (), _noop)

if __name__ == "__main__":
    s.main()
