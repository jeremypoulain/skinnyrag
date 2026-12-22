"""Self-hosted Decider scoring server, started with ``skinnyrag serve-decider``.

The server needs the ``[server]`` extra and a CUDA GPU. It serves the pinned Decider checkpoint on
127.0.0.1 by default, so reach it through an SSH tunnel.
"""
